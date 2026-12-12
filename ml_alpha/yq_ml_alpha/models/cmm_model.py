"""Characteristic-managed momentum and reversal on the raw weekly bar panel."""
from __future__ import annotations

import math

import numpy as np

from yq_ml_alpha.features.bar_panel import _feature_columns
from yq_ml_alpha.features.neutralization import neutralized_label_frame
from yq_ml_alpha.features.resnet_panel import ResNetPanelProvider, _read_required
from yq_ml_alpha.features.transforms import _zscore_series, zscore_observed
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, _negative_ic_loss, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel


class CMMWeekAlphaModel(BarPanelAlphaModel):
    @classmethod
    def make_feature_provider(cls, config):
        features = config.features
        if features.type != "resnet_panel":
            return None
        if features.params.get("week_preprocess") != "mad5_zscore":
            raise ValueError("CMM week_preprocess must be mad5_zscore")
        return CMMWeekPanelProvider(features.root, features.columns, features.params)

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        if params.get("loss", "negative_pearson_ic") != "negative_pearson_ic":
            raise ValueError("CMM loss must be negative_pearson_ic")
        if (params["sequence_length"], params["input_size"]) != (30, 7):
            raise ValueError("CMM requires 30 weekly bars and a separate daily return channel; retrain legacy weights")
        params["return_lookback"] = int(params["return_lookback"])
        params["half_life"] = float(params["half_life"])
        if not 1 <= params["return_lookback"] <= params["sequence_length"]:
            raise ValueError("CMM return_lookback must fit the bar history")
        if not math.isfinite(params["half_life"]) or params["half_life"] <= 0:
            raise ValueError("CMM half_life must be finite and positive")
        return params

    def _build_regressor(self, nn):
        import torch

        params = self.params
        lookback = params["return_lookback"]

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                hidden = params["hidden_size"]
                self.encoder = nn.GRU(6, hidden, params["num_layers"], batch_first=True,
                                      dropout=params["dropout"] if params["num_layers"] > 1 else 0.0)
                self.momentum = nn.Linear(hidden, 1)
                self.reversal = nn.Linear(hidden, 1)
                self.gate = nn.Linear(hidden, lookback)
                ages = torch.arange(lookback - 1, -1, -1, dtype=torch.float32)
                self.register_buffer("decay", torch.exp2(-ages / params["half_life"]))

            def return_weights(self, inputs):
                # These are two separate time axes packed into the public bar tensor.
                # For an endpoint T, candles end at T-145, T-140, ..., T, while
                # daily returns run from T-29 through T, without a five-day stride.
                candles, daily = inputs.split((6, 1), dim=-1)
                returns = daily[:, -lookback:, 0]
                _, states = self.encoder(candles)
                hidden = states[-1]
                momentum, reversal = self.momentum(hidden), self.reversal(hidden)
                gate = torch.sigmoid(self.gate(hidden))
                positive = torch.softmax(momentum * returns + self.decay, dim=-1)
                negative = torch.softmax(reversal * returns + self.decay, dim=-1)
                return gate * positive - (1.0 - gate) * negative

            def forward(self, inputs):
                if inputs.ndim != 3 or inputs.shape[1:] != (params["sequence_length"], params["input_size"]):
                    raise ValueError("CMM expects [N, 30, 7] with six weekly columns and one daily return column")
                if len(inputs) <= params["batch_size"]:
                    weights = self.return_weights(inputs)
                else:
                    weights = torch.cat([self.return_weights(block) for block in inputs.split(params["batch_size"])])
                return (weights * inputs[:, -lookback:, 6]).sum(dim=-1)

        return Model()

    def _training_loss(self, torch, inputs, target):
        return _negative_ic_loss(torch, self.model(inputs), target)

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        spec = str(context.model_params.get("label_neutralize", "none"))
        if valid_data.empty:
            raise ValueError("CMM requires validation data for IC weight selection")

        train_data = neutralized_label_frame(train_data, context.label_column, spec)
        valid_data = neutralized_label_frame(valid_data, context.label_column, spec)
        valid_label_counts = valid_data.groupby("trade_date")[context.label_column].count()
        if not valid_label_counts.ge(2).any():
            raise ValueError("CMM requires a validation date with at least two usable labels")
        fit_bar_panel(
            self, train_data, valid_data, context,
            train_tensor=train_tensor, valid_tensor=valid_tensor, validation_loss=_negative_ic_loss,
            loss_name="negative_datewise_pearson_ic", train_loss_log_key="cmm_train_negative_ic",
            missing_loss_error="CMM could not compute finite IC loss",
            train_full_date=True, require_valid_loss=True,
            prepared_inputs=train_tensor is not None and valid_tensor is not None,
        )
        self.model_info.update(validation_loss="negative_datewise_pearson_ic",
                               label_neutralize=spec,
                               return_lookback=self.params["return_lookback"],
                               half_life=self.params["half_life"])


class CMMWeekPanelProvider(ResNetPanelProvider):
    """Adjusted week bars with CMM's cross-sectional preprocessing."""

    def __init__(self, root, columns, params):
        super().__init__(root, columns, params)
        if self.dataset != "week" or not self.include_daily_return:
            raise ValueError("CMM requires week bars with daily returns")
        self.total_steps = self.lookback_sessions // 5
        self.feature_columns = _feature_columns(self.output_features, self.total_steps)
        self._weeks = {}

    def close(self):
        self._weeks.clear()

    def _assemble_sessions(self, history, sessions, ids):
        # Both streams end at T. The six weekly columns have a five-session stride,
        # while the last column packs the latest daily returns with stride one.
        result = np.empty((len(ids), self.total_steps, 7), dtype=np.float64)
        for step in range(self.total_steps):
            start = 5 * step
            end_date = history[start + 4]
            if end_date not in self._weeks:
                self._weeks[end_date] = _aggregate_week(sessions[start:start + 5])
            result[:, step, :6] = self._weeks[end_date][ids]
            day = sessions[step - self.total_steps]
            result[:, step, 6] = day.values[day.rows[ids], 0, 6]
        return result

    def _prepare_week_window(self, values, symbols):
        valid_anchor = np.isfinite(values[:, -1, 3]) & (values[:, -1, 3] > 0)
        values, symbols = super()._prepare_week_window(values[valid_anchor], symbols[valid_anchor])
        flat = values[:, :, :6].reshape(len(values), self.total_steps * 6)
        values[:, :, :6] = zscore_observed(flat, mad5=True).reshape(len(values), self.total_steps, 6)
        # The return branch is already standardized at each historical date.
        returns = values[:, :, 6]
        returns[~np.isfinite(returns)] = 0.0
        return values, symbols

    def _week_session(self, date):
        columns = ["open", "high", "low", "close", "vol", "amount", "pre_close"]
        frame = _read_required(self.root, date, columns)
        close = frame.close.astype("float64")
        previous = frame.pre_close.astype("float64")
        returns = close.where(close > 0) / previous.where(previous > 0) - 1.0
        frame = frame.assign(daily_return_zscore=_zscore_series(returns))
        adjustment = _read_required(self.daily_root / "adj_factor", date, ["adj_factor"])
        basic = _read_required(self.daily_root / "basic", date, ["turnover_rate_f"])
        frame = frame.merge(adjustment, on=["trade_date", "ts_code"], how="left", validate="one_to_one")
        frame = frame.merge(basic, on=["trade_date", "ts_code"], how="left", validate="one_to_one").set_index("ts_code")
        numeric = frame[["open", "high", "low", "close", "vol", "amount", "adj_factor", "turnover_rate_f"]].astype("float64")
        numeric = numeric.where(np.isfinite(numeric))
        numeric.iloc[:, :7] = numeric.iloc[:, :7].where(numeric.iloc[:, :7] > 0)
        numeric["turnover_rate_f"] = numeric.turnover_rate_f.where(numeric.turnover_rate_f >= 0)
        numeric["vwap"] = numeric["amount"] * 10.0 / numeric["vol"]  # Daily source: thousand yuan / lots.
        numeric.loc[:, self.output_features[:5]] = numeric[self.output_features[:5]].mul(numeric.adj_factor, axis=0)
        numeric["daily_return_zscore"] = frame["daily_return_zscore"]
        return numeric.index, numeric[[*self.output_features, "vol"]].to_numpy(dtype="float64")[:, None, :]


def _aggregate_week(sessions):
    """Aggregate once per week end, keyed by stable stock IDs before target-day filtering."""
    limit = min(len(day.rows) for day in sessions)
    common = np.logical_and.reduce([day.rows[:limit] >= 0 for day in sessions])
    ids = np.flatnonzero(common)
    bars = np.stack([day.values[day.rows[ids], 0] for day in sessions])
    weekly = np.full((limit, 6), np.nan, dtype=np.float64)
    weekly[ids, 0] = bars[0, :, 0]
    weekly[ids, 1] = np.fmax.reduce(bars[:, :, 1])
    weekly[ids, 2] = np.fmin.reduce(bars[:, :, 2])
    weekly[ids, 3] = bars[-1, :, 3]
    price, volume = bars[:, :, 4], bars[:, :, 7]
    total_volume = np.where(np.isfinite(price), volume, 0.0).sum(axis=0)
    weighted = np.nansum(price * volume, axis=0)
    weekly[ids, 4] = np.divide(weighted, total_volume, out=np.full(len(ids), np.nan), where=total_volume > 0)
    turnover = bars[:, :, 5]
    weekly[ids, 5] = np.where(np.isfinite(turnover).any(axis=0), np.nansum(turnover, axis=0), np.nan)
    return weekly
