"""CLIMATE-7 CPU stock selection with conditional Ridge and two allocation experts."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from yq_ml_alpha.features.climate7 import AXES, COLUMNS, NOWCAST, STYLES, Climate7Provider
from yq_ml_alpha.models.base import AlphaModel
from yq_ml_alpha.output.diagnostics import write_training_diagnostics


def _softmax(value):
    weights = np.exp(value - value.max())
    return weights / weights.sum()


def _budget(coefficients, state, temperature, clip):
    effective = state @ coefficients
    deviations = effective - np.median(effective)
    scale = 1.4826 * np.median(np.abs(deviations))
    if scale < 1e-10:
        scale = max(np.std(effective), 1e-10)
    return _softmax((deviations / scale).clip(-clip, clip) / temperature)


def _signals(day, params):
    first = day.iloc[0]
    state = np.r_[1., first[list(AXES)].to_numpy(dtype=float)]
    adjusted = state.copy()
    adjusted[[1, 2, 4, 5, 6]] *= 1 - params["market_adjustment"] * first["transition"]
    return state, adjusted, first[list(NOWCAST)].to_numpy(dtype=float)


@dataclass
class _Statistics:
    """Sufficient statistics. No N-stock by 72-column interaction table."""
    gram: np.ndarray
    right: np.ndarray

    @classmethod
    def empty(cls):
        n = len(STYLES) * (1 + len(AXES))
        return cls(np.zeros((n, n)), np.zeros(n))

    def add(self, state, gram, rhs):
        self.gram += np.kron(np.outer(state, state), gram)
        self.right += np.kron(state, rhs)

    def solve(self, base, interaction):
        ridge = np.full(len(self.right), float(interaction))
        ridge[:len(STYLES)] = base
        return np.linalg.solve(self.gram + np.diag(ridge), self.right).reshape(-1, len(STYLES))


def _experts(stats, params):
    raw, adjusted = stats
    base = params["base_penalty"]
    return (raw.solve(base, params["defensive_penalty"]),
            adjusted.solve(base, params["defensive_penalty"]),
            raw.solve(base, params["aggressive_penalty"]))


def _weights(experts, signals, params):
    raw, adjusted, tilt = signals
    base, corrected, aggressive = experts
    clip, temp = params["score_clip"], params["defensive_temperature"]
    slow = _budget(base, raw, temp, clip)
    revised = _budget(corrected, adjusted, temp, clip)
    stable = _softmax(np.log(revised) + params["factor_adjustment"] * tilt)
    fast = _budget(aggressive, raw, params["aggressive_temperature"], clip)
    fast = _softmax(np.log(fast) + params["aggressive_response"] * np.log(stable / slow))
    return stable, fast


def _observations(day, label, params):
    observed = day[label].to_numpy(dtype=float, na_value=np.nan)
    keep = np.isfinite(observed)
    x = day[list(STYLES)].to_numpy(dtype=float)[keep]
    r = observed[keep]
    rank = pd.Series(r).rank().to_numpy()
    y = 2 * rank / (len(r) + 1) - 1
    weights = np.where(rank > len(r) * (1 - params["top_fraction"]), params["top_weight"], 1.)
    weights /= weights.sum()
    return x, r, y, weights


def _spread(x, r, weights, fraction):
    size = max(1, int(np.ceil(fraction * len(r))))
    long_returns = [r[np.argpartition(x @ w, -size)[-size:]].mean() for w in weights]
    return long_returns[1] - long_returns[0]


def _share(history, half_life):
    if len(history) < 2:
        return 0.5
    decay = 0.5 ** (np.arange(len(history) - 1, -1, -1) / half_life)
    center = np.average(history, weights=decay)
    scale = np.sqrt(np.average((np.asarray(history) - center) ** 2, weights=decay))
    return float(1 / (1 + np.exp(-np.clip(center / max(scale, 1e-10), -20, 20))))


class Climate7Model(AlphaModel):
    prediction_inputs_readonly = True
    prediction_replay_safe = True
    prediction_cpu_parallel = True

    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "climate7":
            raise ValueError("CLIMATE-7 requires its Smart Beta and climate inputs")
        return Climate7Provider(config)

    def _allocate(self, day):
        stable, fast = _weights(self.experts, _signals(day, self.params), self.params)
        return (1 - self.aggressive_share) * stable + self.aggressive_share * fast

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def fit(self, train_data, valid_data, context):
        self.params = params = context.model_params
        if tuple(context.feature_columns) != COLUMNS or not context.label_lookahead_days:
            raise ValueError("CLIMATE-7 requires its ordered columns and a label maturity interval")
        stats = [_Statistics.empty(), _Statistics.empty()]
        history, pending = [], []
        available = 0
        self.loss_history = []
        # Walk forward to estimate the expert mix. A prior month's 20-day VWAP
        # label can still be unavailable on the next month end.
        for date, day in train_data.groupby("trade_date", sort=True):
            x, r, y, omega = _observations(day, context.label_column, params)
            if len(r) < 2:
                continue
            session = int(day["session"].iat[0])
            while pending and pending[0][0] <= session:
                _, signals, gram, rhs = pending.pop(0)
                for system, state in zip(stats, signals):
                    system.add(state, gram, rhs)
                available += 1
            signals = _signals(day, params)
            if available >= params["expert_warmup"]:
                budgets = _weights(_experts(stats, params), signals, params)
                spread = _spread(x, r, budgets, params["top_fraction"])
                history.append(spread)
                self.loss_history.append(dict(window_id=context.artifact_dir.name, trade_date=int(date),
                                              expert_spread=float(spread), fitted_months=available))
            pending.append((session + context.label_lookahead_days, signals[:2],
                            (x.T * omega) @ x, x.T @ (omega * y)))
        # The common training pipeline has already purged unmatured labels.
        for _, signals, gram, rhs in pending:
            for system, state in zip(stats, signals):
                system.add(state, gram, rhs)
        if available + len(pending) < 2:
            raise ValueError("CLIMATE-7 requires at least two labeled cross sections")
        self.experts = _experts(stats, params)
        self.aggressive_share = _share(history, params["expert_half_life_months"])
        valid_ic = []
        for _, day in valid_data.groupby("trade_date", sort=True):
            x, r, y, _ = _observations(day, context.label_column, params)
            score = pd.Series(x @ self._allocate(day)).rank().to_numpy()
            if len(r) > 1 and score.std() > 0 and y.std() > 0:
                valid_ic.append(float(np.corrcoef(score, y)[0, 1]))
        self.metrics = dict(
            window_id=context.artifact_dir.name, train_months=available + len(pending),
            train_without_jump=int(train_data.loc[train_data.jump_ready == 0, "trade_date"].nunique()),
            valid_months=len(valid_ic), valid_rank_ic=float(np.mean(valid_ic)) if valid_ic else None,
            expert_months=len(history), aggressive_share=self.aggressive_share,
        )
        print(f"climate7 {self.metrics}", flush=True)

    def predict(self, data, context):
        if tuple(context.feature_columns) != COLUMNS:
            raise ValueError("CLIMATE-7 feature order mismatch")
        result = np.empty(len(data), dtype="f4")
        for rows in data.groupby("trade_date", sort=False).indices.values():
            day = data.iloc[rows]
            result[rows] = day[list(STYLES)].to_numpy(dtype=float) @ self._allocate(day) + 0.5
        return pd.Series(result, index=data.index)

    def write_diagnostics(self, context):
        return write_training_diagnostics(context, loss_history=self.loss_history, model_info=self.metrics)
