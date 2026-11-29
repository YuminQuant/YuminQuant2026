"""Fixed GSM features, residual indicator mixing and full-section stock attention."""
from pathlib import Path
from time import perf_counter

import numpy as np

from yq_ml_alpha.features.gsm_alpha import GSM_COLUMNS, GsmAlphaProvider
from yq_ml_alpha.features.neutralization import apply_rust_neutralization
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _params(raw):
    params = dict(raw, sequence_length=1)
    for key in ("indicator_width", "attention_heads", "batch_size", "query_block_size", "epochs", "patience"):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f"GSM {key} must be a positive integer")
    if params["indicator_width"] % params["attention_heads"]:
        raise ValueError("GSM per-branch width must be divisible by attention_heads")
    for key in ("lr", "grad_clip", "eps", "rank_weight_half_life"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"GSM {key} must be finite and positive")
    if type(params["gradient_checkpointing"]) is not bool:
        raise ValueError("GSM gradient_checkpointing must be boolean")
    return params


def _network(torch, nn, branch_count, params):
    from torch.nn.functional import scaled_dot_product_attention
    from torch.utils.checkpoint import checkpoint

    class IndicatorMixing(nn.Module):
        def __init__(self):
            super().__init__()
            width = params["indicator_width"]
            self.project = nn.Linear(len(GSM_COLUMNS), width)
            self.mix = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                     nn.GELU(), nn.Linear(width, width))

        def forward(self, values):
            hidden = self.project(values)
            return hidden + self.mix(hidden)

    class GsmAlpha(nn.Module):
        def __init__(self):
            super().__init__()
            self.branches = nn.ModuleList(IndicatorMixing() for _ in range(branch_count))
            self.width = params["indicator_width"] * branch_count
            self.heads = params["attention_heads"]
            self.qkv = nn.Linear(self.width, 3 * self.width)
            self.out = nn.Linear(self.width, self.width)
            self.norm = nn.LayerNorm(self.width)
            self.score = nn.Linear(self.width, 1)

        def forward(self, values):
            encoded = torch.cat([
                torch.cat([encoder(block) for block in branch.split(params["batch_size"])])
                for encoder, branch in zip(self.branches, values.split(len(GSM_COLUMNS), dim=1))
            ], dim=1)
            q, k, v = self.qkv(encoded).reshape(-1, 3, self.heads, self.width // self.heads).permute(1, 2, 0, 3)
            q, k, v = (value.unsqueeze(0).contiguous() for value in (q, k, v))
            recompute = self.training and params["gradient_checkpointing"]
            messages = [
                checkpoint(scaled_dot_product_attention, block, k, v, use_reentrant=False)
                if recompute else scaled_dot_product_attention(block, k, v)
                for block in q.split(params["query_block_size"], dim=2)
            ]
            # Each query block still attends to every stock on the same date.
            mixed = torch.cat(messages, dim=2)[0].transpose(0, 1).reshape(-1, self.width)
            return self.score(encoded + self.norm(self.out(mixed))).squeeze(1)

    return GsmAlpha()


def _weighted_ic(torch, score, target, half_life, eps):
    order = torch.argsort(score.detach(), descending=True, stable=True)
    # Keep the same ranks while accumulating the weighted moments in float64.
    x, y = score[order].double(), target[order].double()
    # Average ranks ensure identical predictions receive identical weights.
    _, counts = torch.unique_consecutive(x.detach(), return_counts=True)
    average_rank = counts.cumsum(0) - (counts + 1) / 2
    rank = average_rank.repeat_interleave(counts, output_size=len(x))
    weight = torch.exp2(-rank.double() / (half_life * len(x)))
    weight = weight / weight.sum()
    x = x - (x * weight).sum()
    y = y - (y * weight).sum()
    product = (weight * x.square()).sum() * (weight * y.square()).sum()
    return (weight * x * y).sum() / product.clamp_min(eps ** 2).sqrt()


class GsmAlphaModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "gsm_alpha" or config.features.columns != "__all__":
            raise ValueError("GSM requires its versioned branch features")
        return GsmAlphaProvider(config)

    def _values(self, source, date, frame):
        daily = source.day(int(date))
        if not np.array_equal(daily.index.to_numpy(copy=False), frame.ts_code.to_numpy(copy=False)):
            raise ValueError(f"GSM attention requires the full ordered cross-section on {date}")
        return daily.to_numpy(copy=False)

    def _scores(self, torch, bundle, date, frame, device, *, training):
        values = self._values(self._source(bundle), date, frame)
        return self.model(torch.from_numpy(values).to(device))

    def predict_bundle(self, bundle, context):
        score = super().predict_bundle(bundle, context)
        if score.empty:
            return score
        for indices in bundle.frame.groupby("trade_date", sort=False).indices.values():
            values = score.iloc[indices].to_numpy(dtype=np.float64, copy=True)
            score.iloc[indices] = zscore_observed(values[:, None], mad5=True, fill_value=np.nan)[:, 0]
        return apply_rust_neutralization(bundle.frame, score, self.params["output_neutralize"])

    def _sections(self, torch, bundle, label):
        source = self._source(bundle)
        residual = apply_rust_neutralization(bundle.frame, bundle.frame[label], self.params["label_neutralize"])
        sections = []
        for date, frame in bundle.frame.groupby("trade_date", sort=True):
            y = residual.loc[frame.index].to_numpy(dtype=np.float64, na_value=np.nan)
            observed = np.flatnonzero(np.isfinite(y))
            if len(observed) < 2:
                continue
            target = y[observed]
            std = target.std()
            if std <= self.params["eps"]:
                continue
            values = self._values(source, date, frame)
            sections.append((int(date), torch.from_numpy(values), torch.from_numpy(observed),
                             torch.from_numpy(((target - target.mean()) / std).astype(np.float32))))
        if not sections:
            raise ValueError("GSM split contains no usable neutralized cross-sections")
        return sections

    def _epoch(self, torch, sections, device, optimizer=None):
        training = optimizer is not None
        self.model.train(training)
        loss_sum = torch.zeros((), device=device)

        def section_loss(values, observed, target):
            prediction = self.model(values).index_select(0, observed)
            return -_weighted_ic(torch, prediction, target, self.params["rank_weight_half_life"],
                                 self.params["eps"])

        def backward(values, observed, target):
            optimizer.zero_grad(set_to_none=True)
            loss = section_loss(values, observed, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params["grad_clip"],
                                           error_if_nonfinite=True)
            return loss.detach()

        with torch.set_grad_enabled(training):
            for date, values, observed, target in sections:
                values, observed, target = values.to(device), observed.to(device), target.to(device)
                if not training:
                    loss_sum += section_loss(values, observed, target)
                    continue
                try:
                    loss = backward(values, observed, target)
                except RuntimeError as error:
                    if device.type != "cuda" or "non-finite, so it cannot be clipped" not in str(error):
                        raise
                    from torch.nn.attention import SDPBackend, sdpa_kernel

                    # Retry the same section before advancing the optimizer.
                    print(f"gsm-alpha date={date} retry_attention=math reason=nonfinite_gradient", flush=True)
                    with sdpa_kernel(SDPBackend.MATH):
                        loss = backward(values, observed, target)
                optimizer.step()
                loss_sum += loss
        return float(loss_sum / len(sections))

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        params = self.params = _params(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        branches = self.input_dim // len(GSM_COLUMNS)
        if (self.input_dim not in (len(GSM_COLUMNS), 2 * len(GSM_COLUMNS)) or context.model_search
                or train.frame.empty or valid.frame.empty
                or train.frame.trade_date.max() >= valid.frame.trade_date.min()):
            raise ValueError("GSM requires fixed parameters and chronological nonempty splits")
        started = perf_counter()
        training = self._sections(torch, train, context.label_column)
        validation = self._sections(torch, valid, context.label_column)
        print(f"gsm-alpha prepared train_dates={len(training)} valid_dates={len(validation)} "
              f"elapsed_s={perf_counter() - started:.2f}", flush=True)
        _set_seed(torch, params["seed"])
        device = _device(torch, params["device"])
        self.model = _network(torch, nn, branches, params).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params["lr"])
        diagnostics = _diagnostics(context)
        best, state, best_epoch, stale = np.inf, None, 0, 0
        self.loss_history = []
        for epoch in range(1, params["epochs"] + 1):
            order = np.random.default_rng(params["seed"] + epoch).permutation(len(training))
            train_loss = self._epoch(torch, [training[i] for i in order], device, optimizer)
            valid_loss = self._epoch(torch, validation, device)
            if not np.isfinite([train_loss, valid_loss]).all():
                raise ValueError(f"nonfinite GSM weighted IC at epoch {epoch}")
            improved = valid_loss < best
            if improved:
                best, state, best_epoch, stale = valid_loss, _cpu_state_dict(self.model), epoch, 0
            else:
                stale += 1
            self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch,
                train_loss=train_loss, valid_loss=valid_loss, valid_weighted_ic=-valid_loss,
                is_best=improved, stale_epochs=stale, elapsed_seconds=perf_counter() - started))
            if diagnostics["print_epoch"]:
                print(f"gsm-alpha epoch={epoch} train_weighted_ic={-train_loss:.6g} "
                      f"valid_weighted_ic={-valid_loss:.6g} stale={stale}/{params['patience']}", flush=True)
            if stale >= params["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.to("cpu").eval()
        self.model_info = dict(window_id=context.artifact_dir.name, params=params,
                               branches=self._source(train).branches, best_epoch=best_epoch,
                               best_valid_weighted_ic=-best, train_dates=len(training),
                               valid_dates=len(validation), loss="negative_score_rank_weighted_pearson")

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="gsm_alpha", version=1, params=self.params,
            feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("kind") != "gsm_alpha" or saved.get("version") != 1:
            raise ValueError("unsupported GSM checkpoint")
        model = cls()
        model.params = _params(saved["params"])
        model.feature_columns = list(saved["feature_columns"])
        model.input_dim = len(model.feature_columns)
        model.model = _network(torch, nn, model.input_dim // len(GSM_COLUMNS), model.params)
        model.model.load_state_dict(saved["state_dict"])
        model.model.eval()
        model.model_info, model.loss_history = saved["model_info"], saved["loss_history"]
        return model
