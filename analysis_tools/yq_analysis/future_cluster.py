"""Render one family from Rust summaries, without accessing factors or labels."""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from yq_analysis.future_io import iter_family_summaries


FAMILY_ID = re.compile(r"yq_\d{3,}")
HORIZONS = (1, 5, 10, 15, 30, 60)


def families(root, selected=None):
    return dict(sorted(
        (path.parent.name, path) for path in root.glob("yq_*/summary.parquet")
        if FAMILY_ID.fullmatch(path.parent.name) and selected in (None, path.parent.name)
    ))


def read_family(path, group="all"):
    results = {}
    reference = None
    for factor, result in iter_family_summaries(path):
        family = path.parent.name
        window = "fixed" if factor == family else factor.removeprefix(family + "_")
        if factor != family and not window.isdigit():
            raise ValueError(f"Unexpected member {factor} in {path}")
        indexed = result["summary"].set_index("ts_code")
        if group not in indexed.index or "all" not in indexed.index:
            raise ValueError(f"Missing scope {group} or all in {path}")
        period = tuple(indexed.loc["all", ["start_date", "end_date", "days"]])
        if reference is not None and period != reference:
            raise ValueError(f"Inconsistent periods in {path}")
        reference = period
        result["factor_id"] = factor
        results[window] = result
    return dict(sorted(results.items(), key=lambda pair: int(pair[0]) if pair[0].isdigit() else 0))


def half_life_label(scope):
    if pd.notna(scope["half_life"]):
        return str(int(scope["half_life"]))
    valid = np.flatnonzero(np.isfinite(scope["acf"]))
    return f">{valid[-1]+1}" if len(valid) else "NA"


def _heatmap(fig, ax, matrix: pd.DataFrame, title: str, limit: float, *, fmt: str) -> None:
    colors = plt.get_cmap("RdBu_r").copy()
    colors.set_bad("#eee")
    image = ax.imshow(matrix, aspect="auto", cmap=colors, vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_title(title, loc="left")
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    for (row, col), value in np.ndenumerate(matrix.to_numpy()):
        if np.isfinite(value):
            ax.text(col, row, format(value, fmt), ha="center", va="center", fontsize=7,
                    color="white" if abs(value) > 0.65 * limit else "black")


def _shared_limit(matrices: list[pd.DataFrame]) -> float:
    values = np.concatenate([frame.to_numpy().ravel() for frame in matrices])
    finite = values[np.isfinite(values)]
    return max(float(np.max(np.abs(finite))) if len(finite) else 0, 1e-9)


def plot_family(family, results, sectors, output, *, group="all", dpi=100):
    windows = list(results)
    first = next(iter(results.values()))
    scopes = [r["summary"].set_index("ts_code") for r in results.values()]
    selected = pd.DataFrame([s.loc[group] for s in scopes], index=windows)
    matrices = [selected[[f"{k}_{h}m" for h in HORIZONS]].astype(float).set_axis(
        [f"{h}m" for h in HORIZONS], axis=1) for k in ("ic", "cosic")]
    codes = {"All": "all"}
    codes.update({abbr: f"sector:{abbr}" for abbr in sectors.abbr.cat.categories
                  if any(f"sector:{abbr}" in s.index for s in scopes)})
    proxies = [pd.DataFrame([s[k].reindex(list(codes.values())).to_numpy() for s in scopes],
                            index=windows, columns=list(codes), dtype=float)
               for k in ("ic_std", "cosic_rms")]
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.subplots_adjust(top=0.88, bottom=0.13, left=0.08, right=0.95, hspace=0.64, wspace=0.31)
    row = selected.iloc[0]
    period = f"{pd.to_datetime(str(row.start_date)):%Y-%m-%d} to {pd.to_datetime(str(row.end_date)):%Y-%m-%d}"
    fig.suptitle(f"{family}  |  {group}  |  {period}  |  {row.days} trading days", y=0.978, fontsize=15)
    limit = _shared_limit(matrices)
    _heatmap(fig, axes[0, 0], matrices[0], "Mean daily Pearson IC", limit, fmt=".3f")
    _heatmap(fig, axes[0, 1], matrices[1], "Mean daily CosIC", limit, fmt=".3f")
    colors = dict(zip(windows, plt.get_cmap("coolwarm")(np.linspace(0, 1, len(windows)))))
    ax = axes[1, 0]
    handles = []
    for window, scope in selected.iterrows():
        acf = scope["acf"]
        line, = ax.plot(range(1, len(acf)+1), acf, color=colors[window], linewidth=1.8)
        handles.append(line)
    ax.axhline(0.5, color="0.45", linestyle="--", linewidth=0.8)
    ax.set(title="Signal autocorrelation · half-life at 0.5", xlabel="Continuous trading lag (min)",
           ylabel="Mean daily ACF")
    q = first["tail_quantile"]
    ax = axes[1, 1]
    ax.bar(windows, selected["holding_rtn"], color=list(colors.values()), width=0.65)
    ax.axhline(0, color="0.65", linewidth=0.8)
    ax.set(title=f"P{q}/P{100-q:02d} holding backtest · daily mean", ylabel="Gross return (bp/day)",
           xlabel="Lookback (bars)")
    ax.tick_params(axis="x", rotation=45)
    fig.legend(handles, [
        f"{w}  ({half_life_label(r)} / {r.holding_minutes:.1f}m)" for w, r in selected.iterrows()
    ], loc="upper center", bbox_to_anchor=(0.5, 0.952), ncol=5, fontsize=8, frameon=False,
        title="Lookback bars  (half-life / mean holding minutes)", title_fontsize=8)
    limit = _shared_limit(proxies)
    _heatmap(fig, axes[2, 0], proxies[0], "5m sector proxy · IC × y_std", limit, fmt=".2f")
    _heatmap(fig, axes[2, 1], proxies[1], "5m sector proxy · CosIC × y_RMS", limit, fmt=".2f")
    axes[0, 0].set_ylabel("Lookback (bars)")
    axes[2, 0].set_ylabel("Lookback (bars)")
    fig.text(0.5, 0.043, "IC heatmaps use common samples across six horizons. Sector proxies: mean daily bp, "
             "oriented by each sector's mean 5m Pearson IC.", ha="center", fontsize=8)
    fig.text(0.5, 0.030, f"Holding: signed 1m returns, direction set by mean product IC ({first['label_id']}).",
             ha="center", fontsize=8)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=dpi)
    finally:
        plt.close(fig)
