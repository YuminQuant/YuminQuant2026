from __future__ import annotations

from typing import Callable, List

import numpy as np
import pandas as pd


TransformFn = Callable[[pd.DataFrame, List[str], List[str], float], pd.DataFrame]
TRANSFORM_REGISTRY: dict[str, TransformFn] = {}


def _normalize_transform_name(name: str) -> str:
    return str(name).strip().lower()


def register_transform(*names: str) -> Callable[[TransformFn], TransformFn]:
    def decorator(func: TransformFn) -> TransformFn:
        for name in names:
            TRANSFORM_REGISTRY[_normalize_transform_name(name)] = func
        return func

    return decorator


def apply_cross_section_transform(
    frame: pd.DataFrame,
    transform_name: str,
    feature_columns: list[str],
    label_columns: list[str] | None = None,
    feature_fill_value: float = 0.0,
) -> pd.DataFrame:
    name = _normalize_transform_name(transform_name)
    transform = TRANSFORM_REGISTRY.get(name)
    if transform is None:
        supported = ", ".join(available_transforms())
        raise ValueError(f"unsupported preprocess.cross_section_transform: {transform_name}; supported: {supported}")
    return transform(frame, feature_columns, label_columns or [], feature_fill_value)


def available_transforms() -> list[str]:
    return sorted(TRANSFORM_REGISTRY)


@register_transform("zscore_clip3")
def _transform_zscore_clip3(frame, feature_columns, label_columns, feature_fill_value):
    """Date-local zscore, then clip features only; no temporal normalization."""
    output = frame.copy()
    for column in feature_columns:
        output[column] = output.groupby("trade_date", group_keys=False)[column].transform(_zscore_series).clip(-3.0, 3.0)
    for column in label_columns:
        if column in output.columns:
            output[column] = output.groupby("trade_date", group_keys=False)[column].transform(_zscore_series)
    return fill_feature_nan(output, feature_columns, feature_fill_value)


def cross_section_rank(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    output = frame.copy()
    for column in columns:
        output[column] = output.groupby("trade_date")[column].rank(pct=True)
    return output


def fill_feature_nan(frame: pd.DataFrame, columns: list[str], value: float = 0.0) -> pd.DataFrame:
    output = frame.copy()
    output[columns] = output[columns].replace([np.inf, -np.inf], np.nan).fillna(value)
    return output


def cross_section_zscore_log_rank(
    frame: pd.DataFrame,
    columns: list[str],
    fill_columns: list[str] | None = None,
    fill_value: float = 0.0,
) -> pd.DataFrame:
    output = frame.copy()
    for column in columns:
        if column not in output.columns:
            continue
        output[column] = output.groupby("trade_date", group_keys=False)[column].transform(_zscore_log_rank_series)
    if fill_columns:
        existing = [column for column in fill_columns if column in output.columns]
        output[existing] = output[existing].replace([np.inf, -np.inf], np.nan).fillna(fill_value)
    return output


def cross_section_zscore_erfinv_rank(
    frame: pd.DataFrame,
    columns: list[str],
    fill_columns: list[str] | None = None,
    fill_value: float = 0.0,
) -> pd.DataFrame:
    output = frame.copy()
    single_date = not frame.empty and frame["trade_date"].notna().all() and frame["trade_date"].nunique() == 1
    grouped = None if single_date else output.groupby("trade_date", group_keys=False)
    for column in columns:
        if column not in output.columns:
            continue
        output[column] = (
            _zscore_erfinv_rank_series(output[column]) if single_date
            else grouped[column].transform(_zscore_erfinv_rank_series)
        )
    if fill_columns:
        existing = [column for column in fill_columns if column in output.columns]
        output[existing] = output[existing].replace([np.inf, -np.inf], np.nan).fillna(fill_value)
    return output


@register_transform("", "none")
def _transform_none(
    frame: pd.DataFrame,
    feature_columns: list[str],
    label_columns: list[str],
    feature_fill_value: float,
) -> pd.DataFrame:
    return fill_feature_nan(frame, feature_columns, feature_fill_value)


@register_transform("zscore", "cs_zscore")
def _transform_zscore(
    frame: pd.DataFrame,
    feature_columns: list[str],
    label_columns: list[str],
    feature_fill_value: float,
) -> pd.DataFrame:
    output = frame.copy()
    for column in [*feature_columns, *label_columns]:
        if column not in output.columns:
            continue
        output[column] = output.groupby("trade_date", group_keys=False)[column].transform(_zscore_series)
    return fill_feature_nan(output, feature_columns, feature_fill_value)


@register_transform("zscore_log_rank", "log_rank_zscore", "cs_zscore_log_rank")
def _transform_zscore_log_rank(
    frame: pd.DataFrame,
    feature_columns: list[str],
    label_columns: list[str],
    feature_fill_value: float,
) -> pd.DataFrame:
    return cross_section_zscore_log_rank(
        frame,
        [*feature_columns, *label_columns],
        fill_columns=feature_columns,
        fill_value=feature_fill_value,
    )


@register_transform("zscore_erfinv_rank", "zscore_inverf_rank", "erfinv_rank_zscore", "rank_gauss")
def _transform_zscore_erfinv_rank(
    frame: pd.DataFrame,
    feature_columns: list[str],
    label_columns: list[str],
    feature_fill_value: float,
) -> pd.DataFrame:
    return cross_section_zscore_erfinv_rank(
        frame,
        [*feature_columns, *label_columns],
        fill_columns=feature_columns,
        fill_value=feature_fill_value,
    )


@register_transform("zscore_fill_rank_gauss")
def _transform_zscore_fill_rank_gauss(frame, feature_columns, label_columns, feature_fill_value):
    """Standardize observed features, fill before ranking, and keep missing labels."""
    output = cross_section_zscore_erfinv_rank(frame, label_columns)
    if frame.empty or not feature_columns:
        return output
    values = frame[feature_columns].replace([pd.NA, np.inf, -np.inf], np.nan).astype("float64")
    grouped = values.groupby(frame["trade_date"], sort=False)
    mean = grouped.transform("mean")
    std = grouped.transform("std", ddof=0)
    scaled = ((values - mean) / std.where(std > 0)).mask(values.notna() & std.eq(0), 0.0)
    ranks = scaled.fillna(feature_fill_value).groupby(frame["trade_date"], sort=False).rank(method="average")
    counts = frame.groupby("trade_date", sort=False)["trade_date"].transform("size")
    output[feature_columns] = _standard_normal_ppf(ranks.sub(0.5).div(counts, axis=0).to_numpy())
    return output


@register_transform("zscore_fill_rank_gauss_raw_label")
def _transform_zscore_fill_rank_gauss_raw_label(frame, feature_columns, label_columns, feature_fill_value):
    output = _transform_zscore_fill_rank_gauss(frame, feature_columns, [], feature_fill_value)
    for column in label_columns:
        if column in output:
            output[column] = output[column].replace([np.inf, -np.inf], np.nan)
    return output


def _zscore_log_rank_series(values: pd.Series) -> pd.Series:
    values = values.replace([np.inf, -np.inf], np.nan)
    ranks = values.rank(method="average", na_option="keep", ascending=True)
    transformed = np.log(ranks)
    valid = transformed.notna()
    if not valid.any():
        return transformed
    mean = transformed.loc[valid].mean()
    std = transformed.loc[valid].std(ddof=0)
    if not np.isfinite(std) or std <= 0.0:
        transformed.loc[valid] = 0.0
        return transformed
    transformed.loc[valid] = (transformed.loc[valid] - mean) / std
    return transformed


@register_transform("mad5_zscore_features")
def _transform_mad5_zscore_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
    label_columns: list[str],
    feature_fill_value: float,
) -> pd.DataFrame:
    """Winsorize/standardize inputs while preserving original return labels."""
    return _transform_mad5_zscore_rank_label(frame, feature_columns, [], feature_fill_value)


@register_transform("mad5_zscore_rank_label")
def _transform_mad5_zscore_rank_label(
    frame: pd.DataFrame,
    feature_columns: list[str],
    label_columns: list[str],
    feature_fill_value: float,
) -> pd.DataFrame:
    """MAD winsorized factors; standardized ordinal ranks for return labels."""
    output = frame.copy()
    for column in feature_columns:
        output[column] = output.groupby("trade_date", group_keys=False)[column].transform(_mad5_zscore_series)
    for column in label_columns:
        if column in output.columns:
            output[column] = output.groupby("trade_date", group_keys=False)[column].transform(
                lambda values: _zscore_series(values.replace([np.inf, -np.inf], np.nan).rank(method="average"))
            )
    return fill_feature_nan(output, feature_columns, feature_fill_value)


def _mad5_zscore_series(values: pd.Series) -> pd.Series:
    values = values.replace([np.inf, -np.inf], np.nan).astype("float64")
    median = values.median()
    mad = (values - median).abs().median()
    # With zero MAD the empirical interval collapses to the median.
    if np.isfinite(mad):
        values = values.clip(median - 5.0 * mad, median + 5.0 * mad)
    return _zscore_series(values)


def _zscore_series(values: pd.Series) -> pd.Series:
    transformed = values.replace([np.inf, -np.inf], np.nan).astype("float64")
    valid = transformed.notna()
    if not valid.any():
        return transformed
    mean = transformed.loc[valid].mean()
    std = transformed.loc[valid].std(ddof=0)
    if not np.isfinite(std) or std <= 0.0:
        transformed.loc[valid] = 0.0
        return transformed
    transformed.loc[valid] = (transformed.loc[valid] - mean) / std
    return transformed


def zscore_observed(values: np.ndarray, *, mad5: bool = False, fill_value: float = 0.0) -> np.ndarray:
    """Cross-section columns, fitting statistics only on finite observations."""
    return normalize_observed(values, mad5=mad5, fill_value=fill_value)


def normalize_observed(values: np.ndarray, *, mad5: bool, fill_value: float,
                       standardize: bool = True) -> np.ndarray:
    """Center observed cross-sectional values and optionally scale their variance."""
    finite = np.isfinite(values)
    values = np.where(finite, values, np.nan).astype(np.float64, copy=False)
    if mad5:
        present = finite.any(axis=0)
        if present.any():
            observed = values[:, present]
            median = np.nanmedian(observed, axis=0)
            mad = np.nanmedian(np.abs(observed - median), axis=0)
            values[:, present] = np.clip(observed, median - 5 * mad, median + 5 * mad)
    count = np.maximum(finite.sum(axis=0), 1)
    mean = np.where(finite, values, 0).sum(axis=0) / count
    centered = np.where(finite, values - mean, 0)
    if standardize:
        scale = np.sqrt(np.square(centered).sum(axis=0) / count)
        centered /= np.where((scale > 0) & np.isfinite(scale), scale, np.inf)
    if fill_value != 0.0:
        centered[~finite] = fill_value
    return centered.astype(np.float32)


def scale_market_window(values: np.ndarray, *, price_columns: int, eps: float) -> None:
    """Divide prices by each stock's final close and activity by its window mean."""
    values[:, :, :price_columns] /= values[:, -1:, 3:4].copy()
    activity = values[:, :, price_columns:]
    mean = activity.mean(axis=1, keepdims=True, dtype=np.float64)
    activity /= np.where(mean > eps, mean, 1.0)


def _zscore_erfinv_rank_series(values: pd.Series) -> pd.Series:
    values = values.replace([np.inf, -np.inf], np.nan)
    valid = values.notna()
    transformed = pd.Series(np.nan, index=values.index, dtype="float64")
    n = int(valid.sum())
    if n == 0:
        return transformed
    ranks = values.loc[valid].rank(method="average", ascending=True)
    percentile = (ranks.to_numpy(dtype="float64") - 0.5) / n
    transformed.loc[valid] = _standard_normal_ppf(percentile)
    mean = transformed.loc[valid].mean()
    std = transformed.loc[valid].std(ddof=0)
    if not np.isfinite(std) or std <= 0.0:
        transformed.loc[valid] = 0.0
        return transformed
    transformed.loc[valid] = (transformed.loc[valid] - mean) / std
    return transformed


def _standard_normal_ppf(probabilities: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype="float64")
    if np.any((p <= 0.0) | (p >= 1.0)):
        raise ValueError("probabilities must be strictly inside (0, 1)")

    a = np.array(
        [
            -3.969683028665376e01,
            2.209460984245205e02,
            -2.759285104469687e02,
            1.383577518672690e02,
            -3.066479806614716e01,
            2.506628277459239e00,
        ]
    )
    b = np.array(
        [
            -5.447609879822406e01,
            1.615858368580409e02,
            -1.556989798598866e02,
            6.680131188771972e01,
            -1.328068155288572e01,
        ]
    )
    c = np.array(
        [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e00,
            -2.549732539343734e00,
            4.374664141464968e00,
            2.938163982698783e00,
        ]
    )
    d = np.array(
        [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e00,
            3.754408661907416e00,
        ]
    )

    lower = 0.02425
    upper = 1.0 - lower
    output = np.empty_like(p)

    mask = p < lower
    if np.any(mask):
        q = np.sqrt(-2.0 * np.log(p[mask]))
        output[mask] = _polyval(c, q) / _polyval(np.r_[d, 1.0], q)

    mask = (p >= lower) & (p <= upper)
    if np.any(mask):
        q = p[mask] - 0.5
        r = q * q
        output[mask] = (_polyval(a, r) / _polyval(np.r_[b, 1.0], r)) * q

    mask = p > upper
    if np.any(mask):
        q = np.sqrt(-2.0 * np.log(1.0 - p[mask]))
        output[mask] = -_polyval(c, q) / _polyval(np.r_[d, 1.0], q)

    return output


def _polyval(coefficients: np.ndarray, x: np.ndarray) -> np.ndarray:
    result = np.zeros_like(x, dtype="float64")
    for coefficient in coefficients:
        result = result * x + coefficient
    return result


def dense_float32_features(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return (
        frame[columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .astype("float32")
        .to_numpy()
    )


def window_zscore(values, axes, eps):
    mean = values.mean(axis=axes, keepdims=True, dtype=np.float64)
    std = values.std(axis=axes, keepdims=True, dtype=np.float64)
    np.subtract(values, mean, out=values)
    np.divide(values, np.where(std > eps, std, 1.0), out=values)
    # Constant/near-constant series contribute no standardized signal.
    np.copyto(values, 0, where=std <= eps)
