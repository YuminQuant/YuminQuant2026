"""Shared cross-sectional neutralization."""
from __future__ import annotations

import importlib
from contextlib import closing

import numpy as np
import pandas as pd

from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.industry_membership import read_citic_membership
from yq_ml_alpha.output import artifact_io


def industry_size_residual(target, size, industry):
    """OLS residual with industry intercepts and one common size coefficient."""
    target, size = np.asarray(target, dtype=np.float64), np.asarray(size, dtype=np.float64)
    observed = np.isfinite(target) & np.isfinite(size) & (industry >= 0)
    result = np.full(len(target), np.nan, dtype=np.float32)
    if not observed.any():
        return result
    groups = industry[observed]
    counts = np.bincount(groups)
    y, x = target[observed], size[observed]
    y = y - np.bincount(groups, weights=y)[groups] / counts[groups]
    x = x - np.bincount(groups, weights=x)[groups] / counts[groups]
    variance = x @ x
    result[observed] = y - x * ((x @ y) / variance) if variance > 0 else y
    return result


class CiticSizeNeutralizer:
    """Use point-in-time CITIC L1 intercepts and a common CNE6 SIZE coefficient."""

    def __init__(self, membership_path, barra_root):
        self.membership = read_citic_membership(membership_path)
        self.barra_root = barra_root

    def apply(self, frame, score):
        result = np.full(len(frame), np.nan, dtype=np.float32)
        if frame.empty:
            return pd.Series(result, index=score.index)
        groups = frame.groupby("trade_date", sort=False).indices
        symbols = frame["ts_code"].to_numpy(copy=False)
        scores = score.to_numpy(copy=False)

        def read_size(date):
            return read_keyed_daily(self.barra_root, int(date), ["SIZE"]).set_index("ts_code")["SIZE"]

        with closing(artifact_io.ordered_io_map(read_size, groups, root=self.barra_root)) as reads:
            for (date, rows), exposures in zip(groups.items(), reads):
                codes = symbols[rows]
                size = exposures.reindex(codes).to_numpy(dtype=np.float64, na_value=np.nan)
                industry = self.membership.indices(codes, int(date))
                result[rows] = industry_size_residual(scores[rows], size, industry)
        return pd.Series(result, index=score.index)


def apply_rust_neutralization(data: pd.DataFrame, score: pd.Series, spec: str) -> pd.Series:
    spec = str(spec or "none").strip()
    if not spec or spec.lower() == "none" or data.empty:
        return score.astype("float32")
    rust = _import_rust_neutralizer()
    trade_dates = pd.to_numeric(data["trade_date"], errors="raise").astype("int32")
    ts_codes = data["ts_code"].astype(str)
    score_values = score.astype("float64").to_numpy()
    payload = [
        float(value) if np.isfinite(value) else None
        for value in score_values
    ]
    result = rust.neutralize_daily(
        trade_dates.tolist(),
        ts_codes.tolist(),
        payload,
        spec,
        "stock",
        "daily",
        int(trade_dates.min()),
        int(trade_dates.max()),
        None,
    )
    if len(result) != len(score):
        raise ValueError(
            f"Rust neutralize_daily returned {len(result)} rows, expected {len(score)}"
        )
    values = [np.nan if value is None else float(value) for value in result]
    return pd.Series(values, index=score.index, dtype="float32")


def _import_rust_neutralizer():
    try:
        return importlib.import_module("yq_factor_engine_py")
    except ImportError as exc:
        raise ImportError(
            "Cross-sectional neutralization requires the factor_engine Rust "
            "Python extension `yq_factor_engine_py`. Build it from the repository root with:\n"
            "python -m pip install maturin\n"
            "python -m maturin develop --manifest-path "
            "factor_engine/python/yq_factor_engine_py/Cargo.toml"
        ) from exc
