"""Ridge on daily standardized return ranks, selected by equal-date RankIC."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.models.base import AlphaModel, ModelContext
from yq_ml_alpha.output import artifact_io


def _rank_z(values):
    ranks = pd.DataFrame(values).rank(method="average").to_numpy(dtype=np.float64)
    ranks = ranks - ranks.mean(axis=0)
    scale = ranks.std(axis=0)
    # Constant predictions contribute zero IC.
    return ranks / np.where(scale > 0, scale, 1.0)


def _sections(frame, context):
    for _, day in frame.groupby("trade_date", sort=False, observed=True):
        y = day[context.label_column].to_numpy(dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("Rank Ridge requires finite labels")
        if y.size < 2 or y.min() == y.max():
            continue
        x = day[context.feature_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("Rank Ridge requires finite preprocessed inputs")
        yield x, _rank_z(y)[:, 0]


class RankRidgeAlphaModel(AlphaModel):
    prediction_replay_safe = True
    prediction_inputs_readonly = True
    prediction_cpu_parallel = True

    def fit(self, train_data: pd.DataFrame, valid_data: pd.DataFrame, context: ModelContext) -> None:
        search = context.model_search
        if search["method"] != "grid" or search["scoring"] != "mean_daily_rank_ic":
            raise ValueError("Rank Ridge requires grid search by mean_daily_rank_ic")
        penalties = np.asarray(search["space"]["lambda"], dtype=np.float64)
        if penalties.ndim != 1 or not penalties.size or not np.all(np.isfinite(penalties) & (penalties > 0)):
            raise ValueError("Expected a nonempty grid of positive finite penalties")

        self.columns = list(context.feature_columns)
        width = len(self.columns)
        gram = np.zeros((width, width))
        xy = np.zeros(width)
        totals = np.zeros(width)
        rows = 0
        for x, y in _sections(train_data, context):
            gram += x.T @ x
            xy += x.T @ y
            totals += x.sum(axis=0)
            rows += len(y)
        if not rows:
            raise ValueError("No usable Rank Ridge training dates")

        # Center X for an unpenalized intercept. Each date's target already has mean zero.
        mean = totals / rows
        gram -= np.outer(totals, mean)
        eigenvalues, basis = np.linalg.eigh(gram)
        alphas = rows * penalties
        weights = basis @ ((basis.T @ xy)[:, None] / (eigenvalues[:, None] + alphas))
        intercepts = -mean @ weights
        scores = np.zeros(len(penalties))
        days = 0
        for x, y in _sections(valid_data, context):
            scores += (y @ _rank_z(x @ weights + intercepts)) / len(y)
            days += 1
        if not days:
            raise ValueError("No usable Rank Ridge validation dates")
        scores /= days
        best = int(scores.argmax())
        self.coef_ = weights[:, best].copy()
        self.intercept_ = float(intercepts[best])
        self.results = pd.DataFrame({"lambda": penalties, "alpha": alphas, "valid_rank_ic": scores,
                                     "selected": np.arange(len(scores)) == best})
        self.info = dict(train_rows=rows, valid_dates=days, n_features=width,
                         best_lambda=float(penalties[best]), best_alpha=float(alphas[best]),
                         best_score=float(scores[best]), intercept=self.intercept_)

    def predict(self, data: pd.DataFrame, context: ModelContext) -> pd.Series:
        values = data[self.columns].to_numpy(dtype=np.float64) @ self.coef_ + self.intercept_
        return pd.Series(values, index=data.index, dtype="float32")

    def write_diagnostics(self, context: ModelContext) -> list[Path]:
        if not context.diagnostics.get("enabled"):
            return []
        root = context.artifact_dir
        artifact_io.mkdir(root, parents=True, exist_ok=True)
        paths = []
        coefficients = pd.DataFrame({"factor_id": self.columns, "coefficient": self.coef_})
        for name, frame in (("coefficients", coefficients), ("search_results", self.results)):
            path = root / f"{name}.parquet"
            artifact_io.write_parquet(frame, path, index=False)
            paths.append(path)
        if context.diagnostics.get("write_model_info"):
            path = root / "model_info.json"
            artifact_io.write_text(path, json.dumps(self.info), encoding="utf-8")
            paths.append(path)
        return paths
