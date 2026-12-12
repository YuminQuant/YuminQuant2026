from __future__ import annotations

from collections.abc import Mapping
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from yq_analysis.common.plotting import save_figure

HORIZONS = (1, 5, 10, 15, 30, 60)


def _finish_axis(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="0.2", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.24)
    ax.spines[["top", "right"]].set_visible(False)


def _stack_returns(ax, x, returns: pd.DataFrame) -> None:
    long = returns["long"].to_numpy()
    short = returns["short"].to_numpy()
    ax.bar(x, long, width=0.77, color="tab:red", label="Long leg")
    same_sign = np.sign(long) == np.sign(short)
    ax.bar(x, short, bottom=np.where(same_sign, long, 0.0),
           width=0.77, color="tab:green", label="Short leg")


def _product_ticks(ax, x, index: pd.Index) -> None:
    codes = index.str.split(".", n=1, regex=False).str[0]
    ax.set_xticks(x, codes, rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
    ax.set_xlim(-0.8, len(x) - 0.2)
    ax.set_xlabel("Product")


def _plot_sector_means(ax, sector: pd.DataFrame, unit: str) -> None:
    x = np.arange(len(sector))
    _stack_returns(ax, x, sector)
    ax.scatter(x, sector["net"], marker="D", color="0.2", s=24, zorder=3, label="Net mean")
    _finish_axis(ax, "Equal-weight sector returns", f"Mean return ({unit})")
    ax.set_xticks(x, sector.index, fontsize=9, rotation=45, ha="right")


def _plot_sector_ic(ax, ic: pd.Series) -> None:
    x = np.arange(len(ic))
    ax.bar(x, ic, width=0.77, color=np.where(ic.ge(0), "tab:red", "tab:green"))
    _finish_axis(ax, "Pooled IC by sector", "Mean Pearson IC")
    ax.set_xticks(x, ic.index, fontsize=9, rotation=45, ha="right")
    for position in x[ic.isna()]:
        ax.annotate("N/A", (position, 0), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=7)


def _with_zero_start(values: pd.Series) -> pd.Series:
    first = values.first_valid_index()
    if first is None:
        return values
    anchor = pd.Series([0.0], index=[first - pd.Timedelta(days=1)], name=values.name)
    return pd.concat([anchor, values.loc[first:]])


def plot_summary(
    report: Mapping, *, title: str = "", unit: str = "bp", save: str | Path | None = None,
    dpi: int | str | None = None,
):
    """Plot sector IC and returns plus a full-width product returns panel."""
    import matplotlib.pyplot as plt

    products = report["product"]
    x = np.arange(len(products))
    fig = plt.figure(figsize=(19.0, 10.8), layout="constrained")
    grid = fig.add_gridspec(3, 2)
    fig.suptitle(title, fontsize=17, fontweight="bold")
    ic_ax = fig.add_subplot(grid[0, 0])
    mean_ax = fig.add_subplot(grid[0, 1])
    sector_ax = fig.add_subplot(grid[1, :])
    product_ax = fig.add_subplot(grid[2, :])
    _plot_sector_ic(ic_ax, report["sector_ic"]["ic"])
    legs = report["sector"][["long", "short"]]
    _plot_sector_means(mean_ax, legs.assign(net=legs.sum(axis=1, min_count=2)), unit)
    mean_ax.set_title("IC-directed 5-minute tail returns", loc="left", fontweight="bold")
    for ax, means, scope in [(sector_ax, report["sector"]["net"], "sector"),
                             (product_ax, products["net"], "product")]:
        ax.bar(means.index, means, color=np.where(means.ge(0), "tab:red", "tab:green"))
        _finish_axis(ax, f"Mean daily holding returns by {scope}", f"Mean return ({unit})")
        ax.tick_params(axis="x", rotation=45)
    _product_ticks(product_ax, x, products.index)
    fig.legend(*mean_ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    if save is not None:
        try:
            save_kwargs = {"bbox_inches": "tight"}
            if dpi is not None:
                save_kwargs["dpi"] = dpi
            save_figure(fig, save, **save_kwargs)
        finally:
            plt.close(fig)
    return fig


def plot_sector_comparison(
    cumulative: Mapping[str, pd.DataFrame], *, title: str = "", unit: str = "bp",
):
    """Plot one panel per sector with a shared legend for quantile modes."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    if not cumulative:
        raise ValueError("At least one futures result is required")
    first = next(iter(cumulative.values()))
    if first.empty or any(
        not frame.index.equals(first.index) or not frame.columns.equals(first.columns)
        for frame in cumulative.values()
    ):
        raise ValueError("Futures comparisons require matching dates and sectors")
    columns = min(4, len(first.columns))
    rows = ceil(len(first.columns) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, 3 * rows),
                             sharex=True, squeeze=False, layout="constrained")
    for ax, sector in zip(axes.flat, first.columns):
        for name, frame in cumulative.items():
            values = _with_zero_start(frame[sector])
            ax.plot(values.index, values, label=name, linewidth=1.5)
        _finish_axis(ax, str(sector))
    for ax in list(axes.flat)[len(first.columns):]:
        ax.set_axis_off()
    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
    axes[0, 0].xaxis.set_major_locator(locator)
    axes[0, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.supylabel(f"Cumulative return ({unit})")
    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncols=len(cumulative), frameon=False)
    return fig


def half_life_label(scope):
    if pd.notna(scope["half_life"]):
        return str(int(scope["half_life"]))
    valid = np.flatnonzero(np.isfinite(scope["acf"]))
    return f">{valid[-1]+1}" if len(valid) else "NA"


def _heatmap(fig, ax, matrix: pd.DataFrame, title: str, limit: float, *, fmt: str) -> None:
    import matplotlib.pyplot as plt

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
    import matplotlib.pyplot as plt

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
        save_figure(fig, output, dpi=dpi)
    finally:
        plt.close(fig)
