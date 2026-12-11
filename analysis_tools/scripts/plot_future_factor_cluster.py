"""Plot a futures factor family's signal diagnostics and existing holding backtests."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_tools"))

from yq_analysis.future_cluster import (
    HORIZONS, evaluate_future_cluster, family_columns, mean_directed_proxies,
)
from yq_analysis.future_io import load_future_backtest_result, load_future_sectors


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


def _half_life(ax, acf: pd.DataFrame, windows: list[str], colors: dict) -> dict[str, str]:
    curve = acf.groupby(["lag", "window"])["acf"].mean().unstack("window")
    half_lives = {}
    for window in windows:
        values = curve[window].dropna()
        first = values.index[values.le(0.5)]
        half_lives[window] = str(first[0]) if len(first) else (f">{values.index[-1]}" if len(values) else "NA")
        ax.plot(values.index, values, color=colors[window], linewidth=1.8)
    ax.axhline(0.5, color="0.45", linestyle="--", linewidth=0.8)
    ax.set(title="Signal autocorrelation · half-life at 0.5", xlabel="Continuous trading lag (min)", ylabel="Mean daily ACF")
    return half_lives


def _holding(
    ax, root: Path, variants: dict[str, str], group: str, dates: list[int], colors: dict,
) -> tuple[dict[str, Line2D], dict[str, float]]:
    handles, durations = {}, {}
    index = pd.to_datetime(pd.Index(dates).astype(str), format="%Y%m%d")
    for window, factor in variants.items():
        summary = load_future_backtest_result(root, factor)["summary"]
        daily = summary.loc[summary["ts_code"].eq(group)].set_index("trade_date").reindex(dates)
        durations[window] = daily["holding_minutes"].mean()
        pnl = pd.Series(daily["holding_rtn"].to_numpy(), index=index).cumsum()
        if pnl.notna().any():
            origin = pnl.first_valid_index() - pd.Timedelta(days=1)
            pnl = pd.concat([pd.Series([0.0], index=[origin]), pnl.loc[pnl.first_valid_index():]])
        handles[window], = ax.plot(pnl.index, pnl, color=colors[window], linewidth=1.8)
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(axis="x", rotation=45)
    ax.axhline(0, color="0.65", linewidth=0.8)
    ax.set(title="P95/P05 holding backtest · cumulative", ylabel="Gross return (bp)")
    return handles, durations


def plot(args: argparse.Namespace) -> None:
    files = sorted(path for path in args.factor_dir.glob("*.parquet")
                   if args.start_date <= int(path.stem) <= args.end_date)
    if not files:
        raise ValueError(f"No factor files in the requested date range under {args.factor_dir}")
    dates = [int(path.stem) for path in files]
    sectors = load_future_sectors(args.sector_doc)
    variants = family_columns(files[0], args.factor)
    diagnostics = evaluate_future_cluster(
        files, args.label_root, args.pool, sectors["abbr"], variants, group=args.group,
        common_sample=not args.native_sample, max_lag=args.max_lag,
    )
    windows = list(variants)
    horizon_labels = [f"{h}m" for h in HORIZONS]
    means = diagnostics.correlations.groupby(["window", "horizon"])[["ic", "cosic"]].mean()
    matrices = [means[k].unstack().reindex(index=windows, columns=HORIZONS).set_axis(horizon_labels, axis=1)
                for k in ("ic", "cosic")]
    sector_means = mean_directed_proxies(diagnostics.proxies)
    sector_order = ["All", *[s for s in sectors["abbr"].cat.categories
                            if s in sector_means.index.get_level_values("sector")]]
    proxies = [sector_means[k].unstack().reindex(index=windows, columns=sector_order)
               for k in ("ic_std", "cosic_rms")]
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.subplots_adjust(top=0.88, bottom=0.13, left=0.08, right=0.95, hspace=0.64, wspace=0.31)
    period = f"{pd.to_datetime(str(dates[0])):%Y-%m-%d} to {pd.to_datetime(str(dates[-1])):%Y-%m-%d}"
    sample = "per-horizon samples" if args.native_sample else "common samples across six horizons"
    fig.suptitle(f"{args.factor}  |  {args.group}  |  {period}  |  {len(dates)} trading days", y=0.978, fontsize=15)
    limit = _shared_limit(matrices)
    _heatmap(fig, axes[0, 0], matrices[0], "Mean daily Pearson IC", limit, fmt=".3f")
    _heatmap(fig, axes[0, 1], matrices[1], "Mean daily CosIC", limit, fmt=".3f")
    colors = dict(zip(windows, plt.get_cmap("coolwarm")(np.linspace(0, 1, len(windows)))))
    half_lives = _half_life(axes[1, 0], diagnostics.autocorrelation, windows, colors)
    handles, durations = _holding(axes[1, 1], args.backtest_root, variants, args.group, dates, colors)
    fig.legend(list(handles.values()), [
        f"{w}  ({half_lives[w]} / {durations[w]:.1f}m)" for w in handles
    ], loc="upper center", bbox_to_anchor=(0.5, 0.952), ncol=5, fontsize=8, frameon=False,
        title="Lookback bars  (half-life / mean holding minutes)", title_fontsize=8)
    limit = _shared_limit(proxies)
    _heatmap(fig, axes[2, 0], proxies[0], "5m sector proxy · IC × y_std", limit, fmt=".2f")
    _heatmap(fig, axes[2, 1], proxies[1], "5m sector proxy · CosIC × y_RMS", limit, fmt=".2f")
    axes[0, 0].set_ylabel("Lookback (bars)")
    axes[2, 0].set_ylabel("Lookback (bars)")
    fig.text(0.5, 0.043, f"IC heatmaps: {sample}. Sector proxies: mean daily bp, "
             "oriented by each sector's mean 5m Pearson IC.", ha="center", fontsize=8)
    fig.text(0.5, 0.030, "Holding: signed 1m returns, direction set by mean product 5m IC.",
             ha="center", fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor", required=True, help="Formula ID, e.g. yq_001")
    parser.add_argument("--start-date", type=int, required=True)
    parser.add_argument("--end-date", type=int, required=True)
    parser.add_argument("--factor-dir", type=Path, required=True, help="Directory with daily factor Parquets")
    parser.add_argument("--label-root", type=Path, required=True, help="Parent of date-partitioned label year dirs")
    parser.add_argument("--pool", type=Path, required=True, help="Mapping pool Parquet for the evaluation year")
    parser.add_argument("--backtest-root", type=Path, required=True, help="Parent of window-level summary dirs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sector-doc", type=Path, default=ROOT / "factor_engine/docs/FUTURE_SECTORS.md")
    parser.add_argument("--group", default="all", help="all, sector:<abbr>, or product with exchange suffix")
    parser.add_argument("--native-sample", action="store_true", help="Use each horizon's full valid pairs in IC heatmaps")
    parser.add_argument("--max-lag", type=int, default=120)
    parser.add_argument("--dpi", type=int, default=100)
    plot(parser.parse_args())


if __name__ == "__main__":
    main()
