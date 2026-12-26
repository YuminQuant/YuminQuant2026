"""Shared cross-sectional neutralization."""
from __future__ import annotations

import importlib
import os
import warnings
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.config import PROJECT_ROOT, _tomllib
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.industry_membership import IndustryMembership, read_citic_membership
from yq_ml_alpha.features.transforms import _zscore_series
from yq_ml_alpha.output import artifact_io


_STYLES = ("DIVIDEND_YIELD", "GROWTH", "LIQUIDITY", "MOMENTUM", "QUALITY",
           "SENTIMENT", "SIZE", "VALUE", "VOLATILITY")
_SECTORS = {
    **dict.fromkeys(("sector", "sw", "sw_l1", "shenwan", "shenwan_l1"), "sw"),
    **dict.fromkeys(("ci", "ci_l1", "citic", "citic_l1", "zhongxin", "zhongxin_l1"), "ci"),
}


def _native_function(name):
    try:
        module = importlib.import_module("yq_factor_engine_py")
        return getattr(module, name)
    except (ImportError, OSError, AttributeError):
        return None


def _optional_floats(values):
    array = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(array), array.astype(object), None).tolist()


def _python_cross_section(scores, exposures, groups, *, keep_industry_on_constant_size=False):
    values = np.asarray(scores, dtype=np.float64)
    design = np.column_stack(exposures) if exposures else np.empty((len(values), 0))
    valid = np.isfinite(values) & np.isfinite(design).all(axis=1)
    if groups is not None:
        groups = np.asarray(groups, dtype=np.intp)
        valid &= groups >= 0
    result = np.full(len(values), np.nan, dtype=np.float32)
    if not valid.any():
        return result
    y, x = values[valid], design[valid]
    if groups is not None:
        ids = groups[valid]
        counts = np.bincount(ids)[ids]
        y -= np.bincount(ids, weights=y)[ids] / counts
        for column in x.T:
            column -= np.bincount(ids, weights=column)[ids] / counts
    else:
        x = np.column_stack((np.ones(len(y)), x))
    if x.shape[1]:
        normal = x.T @ x
        if len(y) < x.shape[1] or np.linalg.eigvalsh(normal)[0] <= 1e-12:
            if keep_industry_on_constant_size:
                result[valid] = y
            return result
        y -= x @ np.linalg.solve(normal, x.T @ y)
    result[valid] = y
    return result


def _prepared_cross_section(scores, exposures, groups, *, keep_industry_on_constant_size=False):
    native = _native_function("neutralize_cross_section")
    if native is None:
        warnings.warn("Rust prepared neutralization unavailable; using Python", RuntimeWarning, stacklevel=2)
        return _python_cross_section(
            scores, exposures, groups, keep_industry_on_constant_size=keep_industry_on_constant_size,
        )
    labels = None if groups is None else np.asarray(groups, dtype=np.int32).tolist()
    return np.asarray(native(
        _optional_floats(scores), [_optional_floats(column) for column in exposures],
        labels, keep_industry_on_constant_size,
    ), dtype=np.float32)


def industry_size_residual(target, size, industry):
    """Neutralize aligned arrays in Rust without reloading exposures."""
    return _prepared_cross_section(target, [size], industry, keep_industry_on_constant_size=True)


def industry_return_percentile(frame, returns, data_root):
    """Within-date Shenwan L1 midranks on [0, 1], with missing and singleton groups omitted."""
    columns = ["ts_code", "l1_code", "in_date", "out_date"]
    try:
        _, membership = _neutralization_paths("sw")
    except FileNotFoundError:
        path = Path(data_root) / "index_data/member_sw/sw_members.parquet"
        members = artifact_io.read_projected_frame(path, columns, required=columns)
        membership = IndustryMembership(members, sorted(members.l1_code.dropna().unique()))
    native = _native_function("percentile_by_group")
    values = returns.to_numpy(dtype=np.float64, na_value=np.nan)
    symbols = frame.ts_code.to_numpy()
    result = np.full(len(frame), np.nan, dtype=np.float32)
    for date, rows in frame.groupby("trade_date", sort=False).indices.items():
        industry = membership.indices(symbols[rows], int(date))
        if native is not None:
            result[rows] = native(_optional_floats(values[rows]), industry.astype(np.int32).tolist())
        else:
            valid = (industry >= 0) & np.isfinite(values[rows])
            groups = pd.Series(values[rows][valid]).groupby(industry[valid])
            sizes = groups.transform("size").to_numpy()
            ranks = groups.rank(method="average").to_numpy()
            result[rows[valid]] = np.divide(ranks - 1, sizes - 1, out=np.full_like(ranks, np.nan), where=sizes > 1)
    return pd.Series(result, index=returns.index)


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


def _parse_spec(spec):
    sector = _SECTORS.get(spec.lower())
    if sector:
        return sector, []
    prefix, separator, terms = spec.partition(":")
    if prefix != "barra" or not separator:
        raise ValueError(f"unsupported neutralization specification {spec!r}")
    exposures = set()
    for token in map(str.strip, terms.split("+")):
        if token.lower() in _SECTORS:
            selected = _SECTORS[token.lower()]
            if sector is not None and sector != selected:
                raise ValueError("neutralization requires one industry classification")
            sector = selected
        else:
            for column in filter(None, map(str.strip, token.split(","))):
                exposures.update(_STYLES if column.lower() in {"all", "*", "__all__"} else [column])
    if not exposures and sector is None:
        raise ValueError("Barra neutralization requires exposures or an industry classification")
    return sector, sorted(exposures)


def _neutralization_paths(sector):
    explicit = os.environ.get("YQ_ENGINE_CONFIG")
    candidates = (Path(explicit),) if explicit else [folder / "config.toml" for folder in
                                                    (Path.cwd(), *Path.cwd().parents[:2], PROJECT_ROOT)]
    project = next((path for path in candidates if path.is_file()), None)
    if project is None:
        raise FileNotFoundError("no project config for neutralization")
    paths = _tomllib.loads(project.read_text(encoding="utf-8"))["paths"]
    root = Path(paths["base_data_dir"])
    barra = Path(paths.get("barra_root", root / "barra")) / "stock/daily/CNE6"
    membership = None
    if sector is not None:
        source = root / paths.get(f"stock_{sector}_classification_path",
                                  f"index_data/member_{sector}/{sector}_members.parquet")
        columns = ["ts_code", "l1_code", "in_date", "out_date"]
        table = artifact_io.read_projected_frame(source, columns, required=columns)
        membership = IndustryMembership(table, sorted(table["l1_code"].dropna().unique()))
    return barra, membership


def neutralize_stock_returns(frame, label, spec):
    """Preserve case-sensitive CNE6 names and regress raw returns before ranking."""
    sector, columns = _parse_spec(spec)
    return _apply_prepared_daily(frame, frame[label], sector, columns)


def _apply_prepared_daily(frame, score, sector, columns, *, python_only=False):
    barra, membership = _neutralization_paths(sector)
    result = np.full(len(frame), np.nan, dtype=np.float32)
    groups = frame.groupby("trade_date", sort=False).indices
    symbols = frame["ts_code"].astype(str).to_numpy()
    values = score.to_numpy(dtype=np.float64, na_value=np.nan)

    def read(date):
        if columns:
            return read_keyed_daily(barra, int(date), columns).set_index("ts_code")
        return None

    regress = _python_cross_section if python_only else _prepared_cross_section
    with closing(artifact_io.ordered_io_map(read, groups, root=barra)) as reads:
        for (date, rows), exposures in zip(groups.items(), reads):
            stocks = symbols[rows]
            aligned = [] if exposures is None else list(
                exposures.reindex(stocks)[columns].to_numpy(dtype=np.float64, na_value=np.nan).T
            )
            labels = None if membership is None else membership.indices(stocks, int(date))
            result[rows] = regress(values[rows], aligned, labels)
    return pd.Series(result, index=score.index)


def neutralized_label_frame(frame: pd.DataFrame, label: str, spec: str) -> pd.DataFrame:
    """Regress once per split via the native daily API, then scale each date's observed residuals."""
    residual = apply_rust_neutralization(frame, frame[label], spec)
    result = frame.copy(deep=False)
    result[label] = residual.groupby(frame["trade_date"], sort=False).transform(_zscore_series)
    return result


def apply_rust_neutralization(data: pd.DataFrame, score: pd.Series, spec: str) -> pd.Series:
    """Run native daily neutralization, falling back only if its interface is unavailable."""
    spec = str(spec or "none").strip()
    if not spec or spec.lower() == "none" or data.empty:
        return score.astype("float32")
    if len(data) != len(score):
        raise ValueError("neutralization data and score must have the same length")
    sector, columns = _parse_spec(spec)
    if sector == "ci":
        # Old builds could interpret a CITIC suffix as a Barra column and silently
        # return empty scores. Use the explicit prepared-groups interface for CITIC.
        return _apply_prepared_daily(data, score, sector, columns)
    native = _native_function("neutralize_daily")
    if native is None:
        warnings.warn("Rust daily neutralization unavailable; using Python", RuntimeWarning, stacklevel=2)
        return _apply_prepared_daily(data, score, sector, columns, python_only=True)
    dates = pd.to_numeric(data["trade_date"], errors="raise").astype("int32")
    result = native(
        dates.tolist(), data["ts_code"].astype(str).tolist(),
        _optional_floats(score.to_numpy(dtype=np.float64, na_value=np.nan)), spec, "stock", "daily",
        int(dates.min()), int(dates.max()), None,
    )
    if len(result) != len(score):
        raise ValueError(f"Rust neutralize_daily returned {len(result)} rows, expected {len(score)}")
    return pd.Series(result, index=score.index, dtype="float32")
