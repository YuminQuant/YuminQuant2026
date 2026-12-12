"""Render one family from Rust summaries, without accessing factors or labels."""
from __future__ import annotations

import re

import matplotlib.dates as mdates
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


def period_metrics(frame, group):
    """Equal-weight daily metrics. Take the crossing of the mean curve."""
    selected = frame.loc[frame.ts_code.eq(group)]
    if selected.empty:
        raise ValueError(f"Missing scope {group}")
    acf = pd.DataFrame(np.stack(selected.acf), dtype=float).mean().to_numpy()
    crossed = np.flatnonzero(acf <= 0.5)
    # Reorient raw daily proxies on the selected period, including custom primary labels.
    proxies = frame.groupby("ts_code")[["proxy_ic_5m", "ic_std_raw", "cosic_rms_raw"]].mean()
    ic = proxies.pop("proxy_ic_5m")
    direction = pd.Series(np.where(ic < 0, -1., 1.), index=ic.index).where(ic.notna())
    proxies.columns = ["ic_std", "cosic_rms"]
    scopes = proxies.mul(direction, axis=0).to_dict("index")
    scopes[group].update(
        ic=selected[[f"ic_{h}m" for h in HORIZONS]].mean().tolist(),
        cosic=selected[[f"cosic_{h}m" for h in HORIZONS]].mean().tolist(),
        acf=[float(v) if np.isfinite(v) else None for v in acf],
        half_life=int(crossed[0]+1) if len(crossed) else None,
    )
    return {"horizons": HORIZONS, "scopes": scopes}


def read_family(path, group="all", *, start_date=None, end_date=None):
    results = {}
    reference = None
    for factor, result in iter_family_summaries(
            path, acf_scope=group, start_date=start_date, end_date=end_date):
        family = path.parent.name
        window = "fixed" if factor == family else factor.removeprefix(family + "_")
        if factor != family and not window.isdigit():
            raise ValueError(f"Unexpected member {factor} in {path}")
        frame = result["summary"]
        dates = tuple(frame.loc[frame.ts_code.eq("all"), "trade_date"].sort_values())
        if not dates or (reference is not None and dates != reference):
            raise ValueError(f"Inconsistent calendar for {factor} in {path}")
        reference = dates
        result["factor_id"] = factor
        result["cluster"] = period_metrics(frame, group)
        # Free per-minute lag arrays before reading the next member.
        result["summary"] = frame.drop(columns=["acf"])
        results[window] = result
    return dict(sorted(results.items(), key=lambda pair: int(pair[0]) if pair[0].isdigit() else 0))


def half_life_label(scope):
    if scope["half_life"] is not None:
        return str(scope["half_life"])
    valid = [i for i, v in enumerate(scope["acf"], 1) if v is not None]
    return f">{valid[-1]}" if valid else "NA"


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


def _holding(ax, results, group, dates, colors):
    handles, durations = {}, {}
    index = pd.to_datetime(pd.Index(dates).astype(str), format="%Y%m%d")
    for window, result in results.items():
        summary = result["summary"]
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
    q = next(iter(results.values()))["tail_quantile"]
    ax.set(title=f"P{q}/P{100-q:02d} holding backtest · cumulative", ylabel="Gross return (bp)")
    return handles, durations


def plot_family(family, results, sectors, output, *, group="all", dpi=100):
    windows = list(results)
    first = next(iter(results.values()))
    summary = first["summary"]
    dates = summary.loc[summary.ts_code.eq("all"), "trade_date"].sort_values().tolist()
    horizons = [f"{h}m" for h in first["cluster"]["horizons"]]
    scopes = [result["cluster"]["scopes"] for result in results.values()]
    matrices = [pd.DataFrame([s[group][k] for s in scopes], index=windows, columns=horizons,
                             dtype=float) for k in ("ic", "cosic")]
    codes = {"All": "all"}
    codes.update({abbr: f"sector:{abbr}" for abbr in sectors.abbr.cat.categories
                  if any(f"sector:{abbr}" in s for s in scopes)})
    proxies = [pd.DataFrame([[s.get(code, {}).get(k) for code in codes.values()] for s in scopes],
                            index=windows, columns=list(codes), dtype=float)
               for k in ("ic_std", "cosic_rms")]
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.subplots_adjust(top=0.88, bottom=0.13, left=0.08, right=0.95, hspace=0.64, wspace=0.31)
    period = f"{pd.to_datetime(str(dates[0])):%Y-%m-%d} to {pd.to_datetime(str(dates[-1])):%Y-%m-%d}"
    fig.suptitle(f"{family}  |  {group}  |  {period}  |  {len(dates)} trading days", y=0.978, fontsize=15)
    limit = _shared_limit(matrices)
    _heatmap(fig, axes[0, 0], matrices[0], "Mean daily Pearson IC", limit, fmt=".3f")
    _heatmap(fig, axes[0, 1], matrices[1], "Mean daily CosIC", limit, fmt=".3f")
    colors = dict(zip(windows, plt.get_cmap("coolwarm")(np.linspace(0, 1, len(windows)))))
    ax = axes[1, 0]
    half_lives = {}
    for window, scope in zip(windows, scopes):
        acf = scope[group]["acf"]
        ax.plot(range(1, len(acf)+1), acf, color=colors[window], linewidth=1.8)
        half_lives[window] = half_life_label(scope[group])
    ax.axhline(0.5, color="0.45", linestyle="--", linewidth=0.8)
    ax.set(title="Signal autocorrelation · half-life at 0.5", xlabel="Continuous trading lag (min)",
           ylabel="Mean daily ACF")
    handles, durations = _holding(axes[1, 1], results, group, dates, colors)
    fig.legend(list(handles.values()), [
        f"{w}  ({half_lives[w]} / {durations[w]:.1f}m)" for w in handles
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
