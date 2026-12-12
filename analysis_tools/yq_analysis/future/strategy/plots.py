from pathlib import Path

import pandas as pd

from yq_analysis.common.paths import strategy_plot_dir
from yq_analysis.common.plotting import save_figure


def plot_product_pnl(curves, *, columns=5, rows=4):
    """Yield one PnL figure per page, with a subplot for each product."""
    from math import ceil
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    curves = curves.copy()
    curves.index = pd.to_datetime(curves.index.astype(str), format="%Y%m%d")
    first, last = curves.index[0], curves.index[-1]
    anchor = pd.DataFrame(0.0, index=[first - pd.Timedelta(days=1)], columns=curves.columns)
    curves = pd.concat([anchor, curves])
    page_size = columns * rows
    for start in range(0, len(curves.columns), page_size):
        page = curves.columns[start:start + page_size]
        page_rows = ceil(len(page) / columns)
        fig, axes = plt.subplots(page_rows, columns, figsize=(15, 2.25 * page_rows),
                                 layout="constrained", squeeze=False, sharex=True)
        date_locator = (mdates.DayLocator() if (last - curves.index[0]).days <= 3
                        else mdates.AutoDateLocator(minticks=3, maxticks=4))
        date_axis = axes[0, 0].xaxis
        date_axis.set_major_locator(date_locator)
        date_axis.set_major_formatter(mdates.ConciseDateFormatter(date_locator, show_offset=False))
        axes[0, 0].set_xlim(curves.index[0], last)
        for index, (product, ax) in enumerate(zip(page, axes.flat)):
            values = curves[product]
            ax.plot(values.index, values, color="C0", linewidth=1.1)
            ax.axhline(0, color="0.55", linewidth=0.7)
            ax.set_title(f"{product}  {values.iloc[-1]:+,.0f}")
            ax.tick_params(labelsize=8)
            ax.tick_params(axis="x", labelbottom=index + columns >= len(page))
            ax.grid(axis="y", alpha=0.25)
        for ax in axes.flat[len(page):]:
            ax.set_visible(False)
        fig.suptitle(f"Product cumulative net PnL (CNY)  |  {first:%Y-%m-%d} to {last:%Y-%m-%d}  |  {page[0]}–{page[-1]}")
        yield fig


def save_product_pnl(curves, signal, *, output_dir=None, dpi=120, **layout):
    """Save every page and release each figure before drawing the next."""
    import matplotlib.pyplot as plt

    folder = Path(output_dir) if output_dir else strategy_plot_dir("future", signal)
    paths = []
    for page, fig in enumerate(plot_product_pnl(curves, **layout), 1):
        try:
            paths.append(save_figure(fig, folder / f"pnl_{page:02}.png", dpi=dpi))
        finally:
            plt.close(fig)
    return paths
