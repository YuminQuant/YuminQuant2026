"""DWZQ small quarterly GRU/MLP regressors and equal-weight prediction ensemble."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.quarterly_financial import VARIANTS, QuarterlyFinancialProvider
from yq_ml_alpha.features.transforms import normalize_observed
from yq_ml_alpha.models.base import AlphaModel
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io as io


def _network(nn, input_size, params):
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            width = params["gru_width"]
            layers = params["gru_layers"]
            self.encoder = (nn.GRU(input_size, width, num_layers=layers, batch_first=True,
                                   dropout=params["dropout"] if layers > 1 else 0) if width else None)
            first, second = params["mlp_widths"]
            self.head = nn.Sequential(
                nn.Linear(width or input_size, first), nn.ReLU(), nn.Dropout(params["dropout"]),
                nn.Linear(first, second), nn.ReLU(), nn.Dropout(params["dropout"]), nn.Linear(second, 1),
            )

        def forward(self, values):
            hidden = self.encoder(values)[1][-1] if self.encoder is not None else values[:, 0]
            return self.head(hidden).squeeze(-1)

    return Network()


class QuarterlyFinancialAlphaModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "quarterly_financial":
            raise ValueError("DWZQ requires a quarterly financial PIT provider")
        if config.label.id != "future_vwap_return_20d" or config.label.lookahead_days != 21:
            raise ValueError("DWZQ requires a 20-day VWAP label with the 21-session maturity")
        return QuarterlyFinancialProvider(config)

    def _sections(self, bundle, column):
        source = self._source(bundle)
        sections = []
        for date, frame in bundle.frame.groupby("trade_date", sort=True):
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
            valid = np.isfinite(values)
            if valid.sum() < 2:
                continue
            target = normalize_observed(values[valid, None], mad5=True, fill_value=0).ravel()
            if not np.any(target):
                continue
            window = source.prepare_window(int(date), frame.ts_code, training=True)
            sections.append((window, np.flatnonzero(valid), target))
        if not sections:
            raise ValueError("DWZQ requires nonconstant labels on usable dates")
        return sections

    def _score_window(self, torch, window, device):
        pieces = []
        batch = self.params["batch_size"]
        for start in range(0, len(window), batch):
            values = torch.from_numpy(window[start:start + batch]).to(device)
            pieces.append(self.model(values))
        return torch.cat(pieces)

    def _scores(self, torch, bundle, date, frame, device, *, training):
        source = self._source(bundle)
        return self._score_window(torch, source.prepare_window(int(date), frame.ts_code), device)

    def fit_bundle(self, train, valid, context):
        self.params = dict(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        if context.model_search or not self.input_dim:
            raise ValueError("DWZQ requires explicit model parameters and financial columns")
        torch, nn = _torch_modules()
        _set_seed(torch, self.params["seed"])
        device = _device(torch, self.params["device"])
        source, valid_source = self._source(train), self._source(valid)
        self.model = _network(nn, self.input_dim, self.params).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params["lr"])
        self.loss_history = []
        best_loss, best_state, stale, best_epoch = np.inf, None, 0, 0
        diagnostics = _diagnostics(context)
        try:
            training = self._sections(train, context.label_column)
            validation = self._sections(valid, context.label_column)
            started = perf_counter()
            for epoch in range(1, self.params["epochs"] + 1):
                losses = []
                for sections, learn in ((training, True), (validation, False)):
                    self.model.train(learn)
                    total = torch.zeros((), device=device)
                    with torch.set_grad_enabled(learn):
                        for window, keep, target in sections:
                            if learn:
                                optimizer.zero_grad(set_to_none=True)
                            scores = self._score_window(torch, window, device)
                            loss = full_date_ic_loss(scores[torch.from_numpy(keep).to(device)],
                                                     torch.from_numpy(target).to(device), self.params["eps"])
                            if learn:
                                loss.backward()
                                optimizer.step()
                            total += loss.detach()
                    losses.append(total.item() / len(sections))
                train_loss, valid_loss = losses
                if not np.isfinite(losses).all():
                    raise ValueError(f"nonfinite DWZQ IC loss in epoch {epoch}")
                improved = valid_loss < best_loss
                if improved:
                    best_loss, best_state, stale, best_epoch = valid_loss, _cpu_state_dict(self.model), 0, epoch
                else:
                    stale += 1
                self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch,
                                              train_loss=train_loss, valid_loss=valid_loss,
                                              valid_ic=1-valid_loss, is_best=improved, stale_epochs=stale,
                                              elapsed_seconds=perf_counter()-started))
                if diagnostics["print_epoch"]:
                    print(f"quarterly-financial variant={source.variant} window={context.artifact_dir.name} "
                          f"epoch={epoch} train_ic={1-train_loss:.6f} valid_ic={1-valid_loss:.6f} "
                          f"train_dates={len(training)} valid_dates={len(validation)} stale={stale}", flush=True)
                if stale >= self.params["patience"]:
                    break
        finally:
            source.training.clear()
            valid_source.training.clear()
            source.raw_inputs.clear()
            valid_source.raw_inputs.clear()
        self.model.cpu().eval()
        self.model.load_state_dict(best_state)
        self.model_info = dict(variant=source.variant, train_dates=len(training), valid_dates=len(validation),
                               best_epoch=best_epoch, best_valid_ic=1-best_loss, loss="one_minus_pearson_ic")

    def save(self, path):
        path = Path(path)
        io.mkdir(path.parent, parents=True, exist_ok=True)
        io.torch_save(dict(kind="dwzq_quarterly_financial", version=1, params=self.params,
                           feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
                           loss_history=self.loss_history, model_info=self.model_info), path)

    @classmethod
    def load(cls, path):
        _, nn = _torch_modules()
        saved = io.torch_load(path, map_location="cpu")
        if saved.get("kind") != "dwzq_quarterly_financial" or saved.get("version") != 1:
            raise ValueError("incompatible DWZQ financial checkpoint")
        model = cls()
        model.params, model.feature_columns = saved["params"], saved["feature_columns"]
        model.input_dim = len(model.feature_columns)
        model.model = _network(nn, model.input_dim, model.params)
        model.model.load_state_dict(saved["state_dict"])
        model.model.eval()
        model.loss_history, model.model_info = saved["loss_history"], saved["model_info"]
        return model


class QuarterlyFinancialEnsemble(AlphaModel):
    prediction_replay_safe = True
    prediction_cpu_parallel = True

    @staticmethod
    def prediction_components(config):
        return tuple(f"fund_{variant}" for variant in VARIANTS)

    @classmethod
    def run_factor_workflow(cls, config, **options):
        raise ValueError("Supply the seven DWZQ component configs together with the ensemble to factor-predict")

    @staticmethod
    def combine_predictions(components):
        keys = ["trade_date", "ts_code"]
        frame = pd.concat([
            values.set_index(keys)["score"].rename(name) for name, values in components.items()
        ], axis=1, join="inner")
        frame = frame.loc[np.isfinite(frame.to_numpy()).all(axis=1)]
        scaled = normalize_observed(frame.to_numpy(), mad5=True, fill_value=0)
        return pd.Series(scaled.mean(axis=1), name="score", index=frame.index).reset_index()
