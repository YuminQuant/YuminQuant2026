"""Daily correlation diagnostics for a family of futures minute factors."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from yq_analysis.report_source import read_parquet


HORIZONS = (1, 5, 10, 15, 30, 60)
JOIN_KEYS = ["trade_date", "trade_time", "ts_code"]
LABELS = [f"future_open_return_{horizon}m" for horizon in HORIZONS]


@dataclass
class ClusterDiagnostics:
    correlations: pd.DataFrame
    autocorrelation: pd.DataFrame
    proxies: pd.DataFrame


DIAGNOSTIC_TABLES = {
    "correlations": ["trade_date", "window", "horizon", "pairs", "ic", "cosic"],
    "autocorrelation": ["trade_date", "window", "lag", "pairs", "acf"],
    "proxies": ["trade_date", "sector", "window", "pairs", "ic_std", "cosic_rms", "ic", "cosic"],
}


def write_cluster_diagnostics(path, diagnostics: ClusterDiagnostics, metadata: dict) -> None:
    """Publish analysis data independently of the Rust backtest outputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.concat([
        getattr(diagnostics, name).assign(diagnostic=name) for name in DIAGNOSTIC_TABLES
    ], ignore_index=True)
    table = pa.Table.from_pandas(rows, preserve_index=False).replace_schema_metadata({
        b"cluster": json.dumps(metadata).encode(),
    })
    pq.write_table(table, path)


def read_cluster_diagnostics(path) -> tuple[ClusterDiagnostics, dict]:
    with path.open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        metadata = json.loads(parquet.schema_arrow.metadata[b"cluster"])
        rows = parquet.read().to_pandas()
    return ClusterDiagnostics(**{
        name: rows.loc[rows["diagnostic"].eq(name), columns]
        for name, columns in DIAGNOSTIC_TABLES.items()
    }), metadata


def mean_directed_proxies(proxies: pd.DataFrame) -> pd.DataFrame:
    """Orient both daily proxies using the same period Pearson IC sign."""
    means = proxies.groupby(["window", "sector"])[["ic", "ic_std", "cosic_rms"]].mean()
    ic = means.pop("ic")
    direction = pd.Series(np.where(ic.lt(0), -1.0, 1.0), index=ic.index).where(ic.notna())
    return means.mul(direction, axis=0)


def family_columns(path, family: str) -> dict[str, str]:
    with path.open("rb") as stream:
        names = pq.read_schema(stream).names
    pattern = re.compile(rf"{re.escape(family)}_(\d+)")
    variants = sorted((int(match[1]), name) for name in names if (match := pattern.fullmatch(name)))
    if variants:
        return {str(window): name for window, name in variants}
    if family in names:
        return {"fixed": family}
    raise ValueError(f"Factor family {family} is absent from {path}")


def _day_samples(
    factor_file, label_file, columns: list[str], pool: pd.DataFrame,
    sectors: pd.Series,
) -> pd.DataFrame:
    factors = read_parquet(factor_file, columns=JOIN_KEYS + columns)
    labels = read_parquet(label_file, columns=JOIN_KEYS + LABELS)
    for table in (factors, labels):
        table["trade_date"] = table["trade_date"].astype(int)
        table["trade_time"] = pd.to_datetime(table["trade_time"])
    selected = factors.merge(
        pool[["mapping_ts_code", "product"]], left_on="ts_code", right_on="mapping_ts_code",
        validate="many_to_one",
    )
    # Factor rows remain available for autocorrelation even with no usable return.
    samples = selected.merge(labels, on=JOIN_KEYS, how="left", validate="one_to_one")
    samples["sector"] = samples["product"].map(sectors)
    return samples.sort_values(["ts_code", "trade_time"], ignore_index=True)


def _paired_metrics(
    x: np.ndarray, y: np.ndarray, valid_y: np.ndarray,
) -> tuple[int, float, float, float, float]:
    valid = np.isfinite(x) & valid_y
    count = int(valid.sum())
    if count < 2:
        return count, np.nan, np.nan, np.nan, np.nan
    x, y = x[valid], y[valid]
    xc, yc = x - x.mean(), y - y.mean()
    sd = float(np.sqrt(np.mean(yc ** 2)))
    rms = float(np.sqrt(np.mean(y ** 2)))
    pearson_norm = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    cosine_norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    ic = float((xc @ yc) / pearson_norm) if pearson_norm else np.nan
    cosic = float((x @ y) / cosine_norm) if cosine_norm else np.nan
    return count, ic, cosic, sd, rms


def _continuous_segments(rows: pd.DataFrame) -> list[np.ndarray]:
    if rows.empty:
        return []
    breaks = rows["ts_code"].ne(rows["ts_code"].shift()) | rows["trade_time"].diff().ne(pd.Timedelta(minutes=1))
    return np.split(np.arange(len(rows)), np.flatnonzero(breaks.to_numpy())[1:])


def _daily_acf(rows: pd.DataFrame, values: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Pool within-segment lag pairs by summing their Pearson sufficient statistics."""
    moments = np.zeros((6, max_lag + 1, values.shape[1]))
    for segment in _continuous_segments(rows):
        x = values[segment]
        valid = np.isfinite(x)
        x = np.where(valid, x, 0.0)
        limit = min(max_lag + 1, len(x))
        size = 1 << (2 * len(x) - 2).bit_length()
        mask_f, x_f, square_f = np.fft.rfft([valid, x, x * x], n=size, axis=1)
        right = np.conj(mask_f)
        products = [mask_f * right, x_f * right, mask_f * x_f.conj(),
                    square_f * right, mask_f * square_f.conj(), x_f * x_f.conj()]
        local = np.fft.irfft(products, n=size, axis=1)[:, :limit]
        local[0] = np.rint(local[0])
        moments[:, :limit] += local

    n, sx, sy, sxx, syy, sxy = moments
    with np.errstate(invalid="ignore", divide="ignore"):
        xvar = sxx - sx * sx / n
        yvar = syy - sy * sy / n
        # FFT roundoff can leave a small positive residual for constant input.
        valid = (n >= 2) & (xvar > 1e-12 * sxx) & (yvar > 1e-12 * syy)
        corr = np.where(valid, (sxy - sx * sy / n) / np.sqrt(xvar * yvar), np.nan)
    return np.clip(corr[1:], -1, 1), n[1:].astype(int)


def evaluate_future_cluster(
    factor_files: list, label_root, pool_path, sectors: pd.Series,
    variants: dict[str, str], *, group: str = "all", common_sample: bool = True,
    max_lag: int = 120,
) -> ClusterDiagnostics:
    if max_lag < 1:
        raise ValueError("max_lag must be positive")
    dates = [int(path.name.removesuffix(".parquet")) for path in factor_files]
    pool_files = ([pool_path] if pool_path.name.endswith(".parquet")
                  else [pool_path / f"{year}.parquet" for year in sorted({d // 10000 for d in dates})])
    pool = pd.concat(map(read_parquet, pool_files), ignore_index=True).rename(columns={"ts_code": "product"})
    pool["trade_date"] = pool["trade_date"].astype(int)
    memberships = dict(tuple(pool.groupby("trade_date")))
    corr_rows, acf_rows, proxy_rows = [], [], []
    for path, date in zip(factor_files, dates):
        if date not in memberships:
            raise ValueError(f"Missing pool mapping on {date}")
        labels = label_root / str(date // 10000) / path.name
        samples = _day_samples(path, labels, list(variants.values()), memberships[date], sectors)
        if group == "all":
            group_rows = samples
        elif group.startswith("sector:"):
            group_rows = samples.loc[samples["sector"].eq(group.removeprefix("sector:"))]
        else:
            group_rows = samples.loc[samples["product"].eq(group)]

        group_x = group_rows[list(variants.values())].to_numpy(dtype=float)
        group_y = group_rows[LABELS].to_numpy(dtype=float)
        finite_y = np.isfinite(group_y)
        common = finite_y.all(axis=1)
        for col, window in enumerate(variants):
            for idx, horizon in enumerate(HORIZONS):
                valid_y = common if common_sample else finite_y[:, idx]
                n, ic, cosic, _, _ = _paired_metrics(group_x[:, col], group_y[:, idx], valid_y)
                corr_rows.append((date, window, horizon, n, ic, cosic))

        acf, counts = _daily_acf(group_rows, group_x, max_lag)
        for col, window in enumerate(variants):
            acf_rows.extend((date, window, lag, count, rho) for lag, (count, rho) in
                            enumerate(zip(counts[:, col], acf[:, col]), 1))

        for sector, rows in [("All", samples), *samples.groupby("sector", observed=True)]:
            y = rows[LABELS[1]].to_numpy(dtype=float)
            valid_y = np.isfinite(y)
            for window, column in variants.items():
                n, ic, cosic, sd, rms = _paired_metrics(rows[column].to_numpy(dtype=float), y, valid_y)
                proxy_rows.append((date, sector, window, n, ic * sd, cosic * rms, ic, cosic))

    return ClusterDiagnostics(
        pd.DataFrame.from_records(corr_rows, columns=DIAGNOSTIC_TABLES["correlations"]),
        pd.DataFrame.from_records(acf_rows, columns=DIAGNOSTIC_TABLES["autocorrelation"]),
        pd.DataFrame.from_records(proxy_rows, columns=DIAGNOSTIC_TABLES["proxies"]),
    )
