"""Western Securities GRU with a market-cap-weighted Barra exposure penalty."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.ai_hi_style import BarraStyleSource
from yq_ml_alpha.features.gru_wls_inputs import GruWlsProvider
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss, soft_cross_section_rank
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


def _parameters(raw):
    params = dict(raw)
    sizes = ("sequence_length", "hidden_size", "num_layers", "head_width", "batch_size",
             "epochs", "patience", "rank_bins")
    if any(type(params[key]) is not int or params[key] < 1 for key in sizes) or params["rank_bins"] < 2:
        raise ValueError("GRU WLS model dimensions, epochs and rank bin count must be positive")
    if not 0 <= params["dropout"] < 1 or not 0 <= params["risk_weight"] <= 1:
        raise ValueError("GRU WLS dropout or risk loss weight is out of range")
    for key in ("lr", "eps", "rank_scale", "wls_rcond", "grad_clip"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"GRU WLS {key} must be finite and positive")
    if not np.isfinite(params["risk_threshold"]) or params["risk_threshold"] < 0:
        raise ValueError("GRU WLS risk threshold must be finite and nonnegative")
    return params


def _networks(nn, widths, params):
    class Network(nn.Module):
        def __init__(self, width):
            super().__init__()
            hidden = params["hidden_size"]
            layers = params["num_layers"]
            self.gru = nn.GRU(width, hidden, num_layers=layers, batch_first=True,
                              dropout=params["dropout"] if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Linear(hidden, params["head_width"]), nn.ReLU(),
                                      nn.Linear(params["head_width"], 1))

        def forward(self, x):
            return self.head(self.gru(x)[1][-1]).squeeze(-1)

    return nn.ModuleDict({name: Network(width) for name, width in widths.items()})


def _wls_projection(styles, market_cap, rcond):
    """Precompute the slope weights for a WLS regression with an intercept."""
    valid = np.isfinite(styles).all(axis=1) & np.isfinite(market_cap) & (market_cap > 0)
    rows = np.flatnonzero(valid)
    if len(rows) <= styles.shape[1]:
        return None
    weight = market_cap[rows].astype(np.float64)
    weight /= weight.sum()
    values = styles[rows].astype(np.float64)
    values -= weight @ values
    root = np.sqrt(weight)
    return rows, (np.linalg.pinv(values * root[:, None], rcond=rcond) * root).astype(np.float32)


@dataclass
class _Section:
    date: int
    inputs: object
    observed: object
    label_rank: object
    risk_rows: object
    risk_projection: object


def _branch_inputs(source, branch, date, symbols):
    history = source if branch == "moneyflow" else source.bars
    values = history.get(date, symbols)
    return values.reshape(len(symbols), -1, history.shape[-1])


class GruWlsLossControlAlphaModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "gru_wls_inputs":
            raise ValueError("GRU WLS LossControl requires gru_wls_inputs")
        return GruWlsProvider(config)

    def _forward(self, torch, network, inputs, device, training):
        from torch.utils.checkpoint import checkpoint

        def score(host, token):
            return network(host.to(device)) + token * 0

        chunks = inputs.split(self.params["batch_size"])
        if training and self.params["gradient_checkpointing"]:
            token = torch.zeros((), device=device, requires_grad=True)
            return torch.cat([checkpoint(score, block, token, use_reentrant=True) for block in chunks])
        return torch.cat([network(block.to(device)) for block in chunks])

    @staticmethod
    def _risk_days(source, dates):
        barra = BarraStyleSource(source.barra_root, source.barra_columns)
        cap_column = source.market_cap_column

        def load(date):
            styles = barra.day(date)
            with transient_parquet_tables():
                cap = read_keyed_daily(source.market_cap_root, date, [cap_column]).set_index("ts_code")
            return styles.join(cap[cap_column], how="inner")

        with closing(artifact_io.ordered_io_map(load, dates, root=source.barra_root)) as reads:
            return dict(zip(dates, reads))

    def _prepare(self, torch, bundle, risk_days, branch):
        from scipy.stats import rankdata

        source = self._source(bundle)
        sections = []
        for date, frame in bundle.frame.groupby("trade_date", sort=True):
            date = int(date)
            frame = frame.loc[frame.ts_code.isin(source.branch_symbols(date)[branch])]
            labels = frame[bundle.label_column].to_numpy(dtype=np.float32, na_value=np.nan)
            observed = np.flatnonzero(np.isfinite(labels))
            if len(observed) < 2 or np.ptp(labels[observed]) == 0:
                continue
            stocks = pd.Index(frame.ts_code)
            exposures = risk_days[date].reindex(stocks)
            styles = exposures[source.barra_columns].to_numpy(dtype=np.float64, na_value=np.nan)
            market_cap = exposures[source.market_cap_column].to_numpy(dtype=np.float64, na_value=np.nan)
            projection = _wls_projection(styles, market_cap, self.params["wls_rcond"])
            if projection is None:
                raise ValueError(f"GRU WLS {branch} has insufficient stocks with Barra and market cap on {date}")
            rows, slopes = projection
            rank = rankdata(labels[observed]).astype(np.float32)
            inputs = _branch_inputs(source, branch, date, stocks)
            sections.append(_Section(date, *map(torch.from_numpy, (inputs, observed, rank, rows, slopes))))
        if not sections:
            raise ValueError(f"GRU WLS {branch} has no usable supervised dates")
        return sections

    def _loss(self, torch, scores, section, device, training):
        params = self.params
        observed = scores.index_select(0, section.observed.to(device))
        if training:
            rank = soft_cross_section_rank(torch, observed, params["rank_bins"], params["rank_scale"], params["eps"])
        else:
            from scipy.stats import rankdata

            rank = torch.as_tensor(rankdata(observed.cpu().numpy()), device=device, dtype=scores.dtype)
        negative_ic = full_date_ic_loss(rank, section.label_rank.to(device), params["eps"]) - 1
        centered = scores - scores.mean()
        standardized = centered / centered.square().mean().add(params["eps"]).sqrt()
        slopes = section.risk_projection.to(device) @ standardized.index_select(0, section.risk_rows.to(device))
        risk = (slopes.abs().max() - params["risk_threshold"]).relu()
        return (1 - params["risk_weight"]) * negative_ic + params["risk_weight"] * risk, -negative_ic, risk

    def _epoch(self, torch, network, sections, device, optimizer=None):
        training = optimizer is not None
        network.train(training)
        totals = torch.zeros(3, device=device)
        with torch.set_grad_enabled(training):
            for section in sections:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                scores = self._forward(torch, network, section.inputs, device, training)
                loss, ic, risk = self._loss(torch, scores, section, device, training)
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), self.params["grad_clip"],
                                                   error_if_nonfinite=True)
                    optimizer.step()
                totals += torch.stack((loss.detach(), ic.detach(), risk.detach()))
        return (totals / len(sections)).cpu().tolist()

    def _fit_branch(self, torch, branch, training, validation, device, context):
        params = self.params
        network = self.model[branch].to(device)
        optimizer = torch.optim.Adam(network.parameters(), lr=params["lr"])
        best, state, best_epoch, stale = np.inf, None, 0, 0
        started = perf_counter()
        log = _diagnostics(context)["print_epoch"]
        for epoch in range(1, params["epochs"] + 1):
            order = np.random.default_rng(params["seed"] + epoch).permutation(len(training))
            train_loss, train_ic, train_risk = self._epoch(
                torch, network, [training[i] for i in order], device, optimizer)
            valid_loss, valid_ic, valid_risk = self._epoch(torch, network, validation, device)
            if not np.isfinite([train_loss, valid_loss]).all():
                raise ValueError(f"nonfinite GRU WLS loss for {branch} at epoch {epoch}")
            improved = valid_loss < best
            if improved:
                best, state, best_epoch, stale = valid_loss, _cpu_state_dict(network), epoch, 0
            else:
                stale += 1
            elapsed = perf_counter() - started
            self.loss_history.append(dict(window_id=context.artifact_dir.name, branch=branch, epoch=epoch,
                train_loss=train_loss, train_rankic_approx=train_ic, train_risk=train_risk, valid_loss=valid_loss,
                valid_rankic=valid_ic, valid_risk=valid_risk, is_best=improved, stale_epochs=stale,
                elapsed_seconds=elapsed))
            if log:
                print(f"gru-wls branch={branch} epoch={epoch} train_loss={train_loss:.6g} "
                      f"valid_loss={valid_loss:.6g} valid_rankic={valid_ic:.6g} valid_risk={valid_risk:.6g} "
                      f"stale={stale}/{params['patience']} elapsed_s={elapsed:.1f}", flush=True)
            if stale >= params["patience"]:
                break
        network.load_state_dict(state)
        network.to("cpu").eval()
        return dict(best_epoch=best_epoch, best_valid_loss=best, train_dates=len(training), valid_dates=len(validation))

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        self.params = params = _parameters(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        source = self._source(train)
        if (context.model_search or source is not self._source(valid) or train.frame.empty or valid.frame.empty
                or train.frame.trade_date.max() >= valid.frame.trade_date.min()):
            raise ValueError("GRU WLS requires fixed parameters and chronological, nonempty splits")
        dates = sorted(set(train.frame.trade_date).union(valid.frame.trade_date))
        risk = self._risk_days(source, dates)
        self.widths = {"moneyflow": source.shape[-1], "bar15m": source.bars.shape[-1]}
        _set_seed(torch, params["seed"])
        self.model = _networks(nn, self.widths, params)
        self.loss_history = []
        self.model_info = {"window_id": context.artifact_dir.name, "risk_weights": source.market_cap_column,
                           "barra_columns": source.barra_columns, "params": params, "branches": {}}
        device = _device(torch, params["device"])
        for branch in self.widths:
            started = perf_counter()
            train_sections = self._prepare(torch, train, risk, branch)
            valid_sections = self._prepare(torch, valid, risk, branch)
            print(f"gru-wls branch={branch} prepared_train={len(train_sections)} "
                  f"prepared_valid={len(valid_sections)} elapsed_s={perf_counter() - started:.2f}", flush=True)
            self.model_info["branches"][branch] = self._fit_branch(
                torch, branch, train_sections, valid_sections, device, context)
            del train_sections, valid_sections

    def _scores(self, torch, bundle, date, frame, device, *, training):
        source = self._source(bundle)
        stocks = pd.Index(frame.ts_code)
        combined = torch.zeros(len(stocks), dtype=torch.float32, device=device)
        count = torch.zeros_like(combined)
        for branch, history_stocks in source.branch_symbols(int(date)).items():
            rows = np.flatnonzero(stocks.isin(history_stocks))
            if not len(rows):
                continue
            inputs = torch.from_numpy(_branch_inputs(source, branch, int(date), stocks[rows]))
            scores = self._forward(torch, self.model[branch], inputs, device, training=False)
            centered = scores - scores.mean()
            normalized = centered / centered.square().mean().add(self.params["eps"]).sqrt()
            indices = torch.from_numpy(rows).to(device)
            combined.index_add_(0, indices, normalized)
            count.index_add_(0, indices, torch.ones_like(normalized))
        return combined / count.clamp_min(1)

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="gru_wls_loss_control", version=1, params=self.params,
            feature_columns=self.feature_columns, widths=self.widths, state_dict=_cpu_state_dict(self.model),
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        _, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("kind") != "gru_wls_loss_control" or saved.get("version") != 1:
            raise ValueError("unsupported GRU WLS LossControl checkpoint")
        model = cls()
        model.params, model.widths = saved["params"], saved["widths"]
        model.feature_columns = list(saved["feature_columns"])
        model.input_dim = len(model.feature_columns)
        model.model = _networks(nn, model.widths, model.params)
        model.model.load_state_dict(saved["state_dict"])
        model.model.eval()
        model.model_info, model.loss_history = saved["model_info"], saved["loss_history"]
        return model
