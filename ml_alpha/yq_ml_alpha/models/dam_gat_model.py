"""Huaan DAM-GAT with two formal-factor branches and signed attribute messages."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.transforms import _zscore_series
from yq_ml_alpha.models.torch_support import (
    TorchAlphaModel, _cpu_state_dict, _device, _set_seed, _torch_modules,
)
from yq_ml_alpha.output import artifact_io


_GROUPS = ("price_volume", "fundamental_analyst")
_KIND = "hazq_dam_gat"


def _params(values):
    params = dict(values)
    for name in ("fusion_width", "gru_width", "graph_heads", "graph_width",
                 "batch_size", "query_chunk_size", "peer_chunk_size", "epochs", "patience"):
        if type(params[name]) is not int or params[name] <= 0:
            raise ValueError(f"DAM-GAT {name} must be a positive integer")
    for name in ("lr", "eps", "negative_slope", "weight_decay", "min_delta", "dropout"):
        if not np.isfinite(params[name]) or params[name] < 0:
            raise ValueError(f"DAM-GAT {name} must be finite and nonnegative")
    if params["lr"] == 0 or params["eps"] == 0 or params["dropout"] >= 1:
        raise ValueError("DAM-GAT needs positive lr/eps and dropout below 1")
    return params


def build_dam_gat(torch, nn, widths, params):
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint

    fused = params["fusion_width"]
    hidden = params["gru_width"]
    heads = params["graph_heads"]
    width = params["graph_width"]

    class DamGat(nn.Module):
        def __init__(self):
            super().__init__()
            self.market = nn.Linear(widths[0], fused)
            self.fundamental = nn.Linear(widths[1], fused)
            self.interaction = nn.Bilinear(fused, fused, fused, bias=False)
            self.fusion = nn.Linear(2 * fused, fused)
            self.gru = nn.GRU(sum(widths) + fused, hidden, batch_first=True)
            self.dropout = nn.Dropout(params["dropout"])
            self.edge_query = nn.Linear(hidden, heads * width, bias=False)
            self.edge_peer = nn.Linear(hidden, heads * width, bias=False)
            self.edge_vector = nn.Parameter(torch.empty(heads, width))
            nn.init.xavier_uniform_(self.edge_vector)
            self.gate_query = nn.Linear(hidden, heads * width)
            self.gate_peer = nn.Linear(hidden, heads * width, bias=False)
            self.peer_value = nn.Linear(hidden, heads * width, bias=False)
            self.output = nn.Linear(hidden + heads * width, 1)

        def encode(self, values, device):
            values = values.to(device)
            market, fundamental = values.split(widths, dim=-1)
            a, b = self.market(market), self.fundamental(fundamental)
            mixed = torch.tanh(self.interaction(a, b) + self.fusion(torch.cat((a, b), dim=-1)))
            _, state = self.gru(torch.cat((values, mixed), dim=-1))
            return self.dropout(state[-1])

        def _heads(self, layer, encoded):
            return layer(encoded).reshape(-1, heads, width)

        def _aggregate(self, edge_query, edge_peer, gate_query, gate_peer, value, start):
            count = len(edge_peer)
            logits = F.leaky_relu(
                edge_query[:, None, :] + edge_peer[None, :, :], negative_slope=params["negative_slope"],
            )
            query_ids = torch.arange(start, start + len(gate_query), device=logits.device)
            peers = torch.arange(count, device=logits.device)
            logits = logits.masked_fill((query_ids[:, None] == peers)[..., None], -torch.inf)
            # Every query attends to the entire eligible market. Tiles slice already normalized weights.
            attention = logits.softmax(dim=1)
            spillover = gate_query.new_zeros(gate_query.shape)
            for first in range(0, count, params["peer_chunk_size"]):
                rows = slice(first, first + params["peer_chunk_size"])
                gates = torch.tanh(gate_query[:, None, :, :] + gate_peer[None, rows, :, :])
                message = gates * value[None, rows, :, :]
                spillover = spillover + torch.einsum("qjh,qjhd->qhd", attention[:, rows], message)
            return torch.sigmoid(spillover).flatten(1)

        def score(self, encoded):
            if len(encoded) <= 1:
                spillover = encoded.new_zeros((len(encoded), heads * width))
            else:
                edge_query = (self._heads(self.edge_query, encoded) * self.edge_vector).sum(-1)
                edge_peer = (self._heads(self.edge_peer, encoded) * self.edge_vector).sum(-1)
                gate_query = self._heads(self.gate_query, encoded)
                gate_peer = self._heads(self.gate_peer, encoded)
                value = self._heads(self.peer_value, encoded)
                messages = []
                for start in range(0, len(encoded), params["query_chunk_size"]):
                    rows = slice(start, start + params["query_chunk_size"])
                    args = (edge_query[rows], edge_peer, gate_query[rows], gate_peer, value, start)
                    if self.training and params["gradient_checkpointing"]:
                        message = checkpoint(self._aggregate, *args, use_reentrant=False)
                    else:
                        message = self._aggregate(*args)
                    messages.append(message)
                spillover = torch.cat(messages)
            return self.output(torch.cat((encoded, spillover), dim=-1)).squeeze(-1)

    return DamGat()


def _sections(bundle, source, label_column):
    """Prepare row indices and labels once; unlabelled stocks remain graph nodes."""
    sections = []
    for date, rows in bundle.frame.groupby("trade_date", sort=True):
        raw = pd.to_numeric(rows[label_column], errors="coerce").to_numpy(dtype=np.float64)
        keep = np.flatnonzero(np.isfinite(raw))
        if len(keep) < 2 or np.ptp(raw[keep]) == 0:
            continue
        target = _zscore_series(pd.Series(raw[keep]).rank(method="average", pct=True))
        sections.append((source.prepare_window(int(date), rows.ts_code), len(rows),
                         keep, target.to_numpy(dtype=np.float32)))
    if not sections:
        raise ValueError("DAM-GAT requires cross-sections with nonconstant labels")
    return sections


class DamGatAlphaModel(TorchAlphaModel):
    prediction_replay_safe = True
    prediction_inputs_readonly = True

    def __init__(self):
        super().__init__()
        self.feature_columns = []
        self.widths = ()

    def fit(self, train_data, valid_data, context):
        raise ValueError("DAM-GAT requires a grouped factor sequence bundle")

    def predict(self, data, context):
        raise ValueError("DAM-GAT requires a grouped factor sequence bundle")

    def _source(self, bundle):
        source = bundle.tensor_source
        groups = getattr(source, "groups", ())
        if (tuple(group[0] for group in groups) != _GROUPS
                or tuple(group[2] - group[1] for group in groups) != self.widths
                or source.columns != self.feature_columns
                or list(bundle.feature_columns) != self.feature_columns):
            raise ValueError("DAM-GAT expects the fitted price-volume and fundamental/analyst factor groups")
        return source

    def _forward(self, torch, source, window, count, device):
        from torch.utils.checkpoint import checkpoint

        chunks = []
        for values in source.window_batches(window, count, self.params["batch_size"]):
            tensor = torch.from_numpy(values)
            if self.model.training and self.params["gradient_checkpointing"]:
                hidden = checkpoint(self.model.encode, tensor, device, use_reentrant=False)
            else:
                hidden = self.model.encode(tensor, device)
            chunks.append(hidden)
        return self.model.score(torch.cat(chunks))

    def _labeled_scores(self, torch, source, section, device):
        window, length, selected, target = section
        scores = self._forward(torch, source, window, length, device)
        return scores[torch.from_numpy(selected).to(device)], target

    def _ic(self, torch, scores, target):
        centered = scores - scores.mean()
        scale = torch.linalg.vector_norm(centered) * torch.linalg.vector_norm(target)
        return (centered * target).sum() / scale.clamp_min(self.params["eps"])

    def _validate(self, torch, source, sections, device):
        ic, rank_ic = [], []
        with torch.no_grad():
            for section in sections:
                scores, target = self._labeled_scores(torch, source, section, device)
                scores = scores.cpu()
                ic.append(self._ic(torch, scores, torch.from_numpy(target)).item())
                ranked = pd.Series(scores.numpy()).rank(method="average").to_numpy(dtype=np.float32)
                rank_ic.append(self._ic(torch, torch.from_numpy(ranked), torch.from_numpy(target)).item())
        return float(np.mean(ic)), float(np.mean(rank_ic))

    def fit_bundle(self, train, valid, context):
        if context.model_search:
            raise ValueError("DAM-GAT does not use model.search")
        self.params = _params(context.model_params)
        self.feature_columns = list(context.feature_columns)
        groups = getattr(train.tensor_source, "groups", ())
        self.widths = tuple(group[2] - group[1] for group in groups)
        source, valid_source = self._source(train), self._source(valid)
        if train.frame.trade_date.max() >= valid.frame.trade_date.min():
            raise ValueError("DAM-GAT validation must follow training dates")
        training = _sections(train, source, context.label_column)
        validation = _sections(valid, valid_source, context.label_column)
        torch, nn = _torch_modules()
        _set_seed(torch, self.params["seed"])
        device = _device(torch, self.params["device"])
        self.model = build_dam_gat(torch, nn, self.widths, self.params).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params["lr"],
                                     weight_decay=self.params["weight_decay"])
        best, best_state, best_epoch, stale = -np.inf, None, 0, 0
        self.loss_history = []
        started = perf_counter()
        for epoch in range(1, self.params["epochs"] + 1):
            self.model.train()
            total = torch.zeros((), device=device)
            for section in training:
                optimizer.zero_grad(set_to_none=True)
                scores, target = self._labeled_scores(torch, source, section, device)
                loss = 1 - self._ic(torch, scores, torch.from_numpy(target).to(device))
                loss.backward()
                optimizer.step()
                total += loss.detach()
            self.model.eval()
            metric, rank_ic = self._validate(torch, valid_source, validation, device)
            train_loss = total.item() / len(training)
            if not np.isfinite([train_loss, metric, rank_ic]).all():
                raise ValueError(f"nonfinite DAM-GAT loss in epoch {epoch}")
            improved = metric > best + self.params["min_delta"]
            if improved:
                best, best_state, best_epoch, stale = metric, _cpu_state_dict(self.model), epoch, 0
            else:
                stale += 1
            self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch,
                                          train_loss=train_loss, valid_ic=metric, valid_rank_ic=rank_ic, best_ic=best,
                                          is_best=improved, stale_epochs=stale, train_date_count=len(training),
                                          elapsed_seconds=perf_counter() - started))
            if context.diagnostics.get("print_epoch", False):
                print(f"dam-gat window={context.artifact_dir.name} epoch={epoch} loss={train_loss:.6g} "
                      f"valid_ic={metric:.6g} valid_rank_ic={rank_ic:.6g} dates={len(training)} stale={stale}",
                      flush=True)
            if stale >= self.params["patience"]:
                break
        self.model.cpu().load_state_dict(best_state)
        self.model_info = dict(model_class=type(self).__name__, alpha_id=context.alpha_id, params=self.params,
                               feature_columns=self.feature_columns, group_widths=self.widths,
                               sequence_length=source.length, history_lag=source.history_lag, device=str(device),
                               best_epoch=best_epoch, best_valid_ic=best, epochs_run=len(self.loss_history),
                               train_dates=len(training), valid_dates=len(validation),
                               loss="one_minus_date_pearson_ic_on_rank_zscore")

    def predict_bundle(self, bundle, context):
        if self.model is None:
            raise RuntimeError("DAM-GAT is not fitted")
        if list(context.feature_columns) != self.feature_columns:
            raise ValueError("DAM-GAT prediction feature order changed")
        source = self._source(bundle)
        torch, _ = _torch_modules()
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        frame = bundle.frame.reset_index(drop=True)
        scores = np.empty(len(frame), dtype=np.float32)
        try:
            with torch.no_grad():
                for date, rows in frame.groupby("trade_date", sort=True):
                    window = source.prepare_window(int(date), rows.ts_code)
                    result = self._forward(torch, source, window, len(rows), device)
                    scores[rows.index.to_numpy()] = result.cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite DAM-GAT predictions")
            return pd.Series(scores, index=bundle.frame.index)
        finally:
            if not getattr(self, "_prediction_active", False):
                self.model.cpu()

    def save(self, path):
        if self.model is None:
            raise RuntimeError("cannot save an unfitted DAM-GAT")
        artifact_io.torch_save(dict(version=1, model_kind=_KIND, params=self.params,
                                    feature_columns=self.feature_columns, widths=self.widths,
                                    state_dict=_cpu_state_dict(self.model), model_info=self.model_info,
                                    loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        saved = artifact_io.torch_load(path, map_location="cpu")
        if saved.get("version") != 1 or saved.get("model_kind") != _KIND:
            raise ValueError("unsupported DAM-GAT checkpoint")
        model = cls()
        model.params = _params(saved["params"])
        model.feature_columns = saved["feature_columns"]
        model.widths = tuple(saved["widths"])
        torch, nn = _torch_modules()
        model.model = build_dam_gat(torch, nn, model.widths, model.params)
        model.model.load_state_dict(saved["state_dict"])
        model.model.eval()
        model.model_info, model.loss_history = saved["model_info"], saved["loss_history"]
        return model
