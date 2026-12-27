# Analysis Tools

`yq_analysis` reads factor backtests and strategy simulations, builds return/excess-return, IC, turnover and account diagnostics, and plots portfolio or strategy comparisons. It does not calculate factors or replace the backtest engine.

## Installation

Run from the repository root. Plotting requires the optional Matplotlib dependency.

```bash
python -m pip install -e "./analysis_tools[plot]"
```

## Layout

Choose an asset first, then a workflow. Public imports live in `yq_analysis.<asset>.factor` and `yq_analysis.<asset>.strategy`. The corresponding CLI files live in `analysis_tools/scripts/<asset>/` and page templates in `analysis_tools/templates/<asset>/`. Use an editable install from this checkout so the templates and repository data paths resolve together.

| Asset | CLI under `analysis_tools/scripts/` | Default output |
| --- | --- | --- |
| Stock | `stock/factor_report.py` | `data/reports/stock/factor/report.html` |
| Stock | `stock/strategy_report.py` | `data/reports/stock/strategy/<strategy_id>/report.html` and tables |
| Stock | `stock/strategy_002_report.py` | HDFS `data/reports/stock/strategy/<strategy_id>/` or explicit directory |
| Futures | `future/factor_report.py` | `data/reports/future/factor/report.html` |
| Futures | `future/factor_plot.py` | `analysis_tools/plots/future/factor/<family>.png` |
| Futures | `future/factor_windows.py` | `data/reports/future/factor/windows.html` |
| Futures | `future/strategy_report.py` | `data/reports/future/strategy/<signal>/report.html` |
| Futures | `future/strategy_intraday.py` | `data/reports/future/strategy/<signal>/intraday/<product>_<start>_<end>.html` |

Keep the Rust inputs under `data/backtest/` and `data/strategy/`. Reports and figures are untracked. Factor reports link to figures using relative paths. Single-window notebook plots live under `analysis_tools/plots/<asset>/factor/notebook/` so an exploratory chart cannot replace a report figure. Strategy charts live under `analysis_tools/plots/<asset>/strategy/<id>/`.

For another asset, add the required workflows under its own package. Use `io.py` for reading, `metrics.py` for statistics, `plots.py` for figures and `report.py` for assembling reports. Put asset-specific calendars and identifiers alongside those workflows. Keep `common` independent of all asset packages. It contains local path defaults, storage adapters, account calculations, reusable metrics and output utilities.

## Stock factor backtests

Generate results using Rust backtest first. Match the input root and factor ID to that run.

```python
from yq_analysis.stock.factor import load_result, make_report, plot_summary

result = load_result("data/backtest/stock/daily", "ret20")
returns = result["returns"]
ic = result["ic"]
ic_main = (
    ic.query("horizon == 1")
    if ic is not None and "horizon" in ic.columns
    else ic
)
report = make_report(
    returns, ic_main, result["factor_stats"], periods_per_year=240
)
print(report["portfolio_total"])
print(report["excess_total"])
print(report["ic"])
fig = plot_summary(
    returns, groups=10, ic=ic,
    barra_exposure=result.get("barra_exposure"),
    index_group_returns=result.get("index_group_returns"),
    save=True,
)
```

Use horizon=1 for the main IC report and the full IC table for decay plots, rather than treating horizons as extra dates. Match `groups` to the backtest. Optional diagnostic tables may be absent.

### Stock factor review

Run from the project root to update `data/reports/stock/factor/report.html`. The first run builds the page from the versioned template and all complete factor results. Later runs read the previous report data for incremental updates. Subsequent runs add or refresh a factor when all five Parquet results are present, and remove previously recorded factors whose directories have been deleted. Use comparable backtest settings across factors. The script reads backtest results without running the engine or deleting result files.

```powershell
python analysis_tools/scripts/stock/factor_report.py
python analysis_tools/scripts/stock/factor_report.py --dry-run
python analysis_tools/scripts/stock/factor_report.py --refresh some_factor
python analysis_tools/scripts/stock/factor_report.py --remove some_factor
python analysis_tools/scripts/stock/factor_report.py --classify-only
```

`--remove` changes the report and records a manual exclusion. Use `--refresh` to restore an excluded factor or recalculate an existing factor whose inputs were replaced before the first run. Normal refreshes remove factors tagged `deprecated` in metadata. A factor with complete results can return once that tag is removed.

Categories come from the tags on daily stock factor IDs in `data/factors/factor_metadata.parquet`. Override a category with `--category "factor_id=category"`. The report saves the override. Use `--classify-only` to refresh categories and tags without reading backtest results or redrawing curves.

Correlation is recomputed only for factor pairs whose local return files match the report version. The report indicates coverage when inputs are incomplete. Plots default to `analysis_tools/plots/stock/factor`, with original and folded curves under `original/` and `folded/`. Refreshes replace the affected plots in place. Use `--plots-root` to choose a directory for a custom report.

## Futures factor evaluation

Generate summaries with the Rust futures minute backtest first. The default trailing-five threshold mode writes to `data/backtest/future/minute_1m`. Loading, statistics and plotting can be used separately.

```python
from yq_analysis.future.factor import load_result, load_sectors, make_report, make_sector_metrics, plot_summary

sectors = load_sectors("factor_engine/docs/FUTURE_SECTORS.md")
trailing = load_result("data/backtest/future/minute_1m", "yq_001_5")
report = make_report(trailing["summary"], sectors)
print(make_sector_metrics(report, sectors))
fig = plot_summary(
    report, title="yq_001_5 | Trailing 5", save="analysis_tools/plots/future/factor/notebook/yq_001_5.png",
)
```

`future_factor.ipynb` displays metrics and saves the selected factor's plot to `analysis_tools/plots/future/factor/notebook/{factor_id}.png`.

Run this command from the project root to update the futures factor review.

```bash
python -B analysis_tools/scripts/future/factor_report.py
```

The script reads `data/backtest/future/minute_1m/yq_*/summary.parquet` and updates `data/reports/future/factor/report.html`. Rerun it after downloading or replacing summaries. It reuses existing results and regenerates missing or older plots under `analysis_tools/plots/future/factor/`. Use `--rebuild` to recalculate every report entry and regenerate every plot.

The overview ranks factors by absolute IC by default and displays All IC and CosIC. Mean daily minute coverage comes from the All rows in `factor_stats.parquet`, averaged equally across trading days. Filter by backtest configuration and category, or inspect sector and product mean returns. The report displays the single English tag from factor metadata. Refresh legacy multi-tag metadata with the current engine or use `--metadata` to select a newer file.

Returns use the IC-adjusted daily series. Annualized return is mean daily return times 240, Sharpe uses 240 annual periods, and drawdown uses a value series starting at 1 plus cumulative daily returns. Valid zero-return days count toward return coverage. Minute-value coverage comes from the factor statistics, independently of return coverage.

Selecting a factor opens its family PNG via a relative link. The window selector controls individual sector, product and distribution tables. The appendix reads membership, English names, codes and exchanges from `factor_engine/docs/FUTURE_SECTORS.md`. Maintain Chinese display names in [names_zh.json](yq_analysis/future/names_zh.json), keyed by sector abbreviation and product code. Rerun the report after editing either file. Both files participate in cache invalidation.

The overview and bar charts use `holding_rtn`, the mean daily return after product-level IC orientation. IC, CosIC and tail returns still use the 5-minute label. Each horizon is identified in the plot.

The Distribution and Coverage view shows the existing `factor_stats.parquet` metrics in tables ordered by All, sector and product. Means, standard deviations and daily quantiles are averaged equally across days. Minima, maxima and sample counts are also daily means. The mean daily median is the average of daily medians. Constant and degenerate-quartile days measure distribution shape. Changes to this file invalidate the report cache. Only period aggregates are stored.

Plotting defaults to four spawned worker processes. Use `--workers N` to match available resources. The spawn method avoids sharing Arrow and Matplotlib runtime state across a fork.

### Futures factor-family plots

The Rust minute backtest writes one pair of Parquet files per family. Both tables use `factor_id` and `ts_code` as the row key. Each row includes the first date, last date and number of represented sessions. For example, `yq_001/summary.parquet` contains `yq_001_5`, `yq_001_10` and the other requested windows. The fixed family `yq_059` uses the same schema with one ID. Use a physical ID when loading a single window. The HTML report discovers the available members from the summary and invalidates the family cache when either file changes. Older per-window files require a new Rust run.

The [plotting command](scripts/future/factor_plot.py) reads only the family summary. Use `--group all` (default), `--group sector:PrecMet` or `--group AG.SHF`. To plot a different period, rerun the Rust backtest for that interval. For HDFS inputs, use the authenticated deployment environment with `--hdfs-config`.

```bash
python -B analysis_tools/scripts/future/factor_plot.py --factor yq_001
```

The first row averages daily 1/5/10/15/30/60-minute IC and CosIC on common valid samples. Overview IC uses all valid primary-label pairs, so the five-minute values can differ. The middle row shows the mean autocorrelation curve and mean daily holding returns by window. The final row shows the sector proxies oriented by mean native five-minute IC over the backtest interval.

For each product and trading day, ACF pairs ordered minute bars within each actual contract. Intraday breaks take no time. Missing factor values retain their bar positions and only valid pairs contribute. Each product averages its valid daily correlations at each lag. Sector and All curves then give each product with a valid estimate at that lag equal weight. Period half-life is the first lag where the resulting curve reaches 0.5 or below. This calculation affects only ACF and half-life. Existing summaries retain their original curves until the backtest is rerun.

### Generate Stock and Futures Reports Directly from HDFS

On xz336, run these commands through the deployment's authenticated entrypoint to read HDFS results directly. Replace `<cluster.toml>` with the deployment configuration next to its `yq_cluster` package. The entrypoint owns authentication.

```bash
python -B analysis_tools/scripts/future/factor_report.py --hdfs-config <cluster.toml> --workers 4
python -B analysis_tools/scripts/stock/factor_report.py --hdfs-config <cluster.toml>
```

HDFS inputs share the deployment's native client limits of 50 concurrent reads and 1,000 read operations per second. Plot workers initialize their own clients and inherit authentication. Stock reports read their five result types concurrently and compute hashes and correlations directly from HDFS. Futures reports read summaries, distributions and metadata directly, using remote file size and modification time for cache fingerprints. The `--summary-root`, `--backtest-root` and `--metadata` options accept project-relative HDFS paths or absolute paths below the deployment root.

The HTML, plots and temporary plotting files are generated on xz336. Copy the HTML and corresponding `analysis_tools/plots/` directories with their relative paths intact for offline viewing. When switching from local files to HDFS, a normal refresh recalculates existing factors with complete HDFS results. Use `--classify-only` to read HDFS metadata while preserving the current backtest source. Omit `--hdfs-config` to read local inputs.

`trade_num` is the mean daily number of valid threshold triggers per contract. For each All, sector or product row, divide total daily triggers across both tails by the number of contracts with thresholds and valid pairs, then average over eligible days. Eligible contracts with zero triggers count toward the denominator. A trigger in each consecutive minute counts separately.

The metrics table opens with All, followed by sector rows with raw IC, CosIC, annualized return, Sharpe, maximum drawdown, Calmar, win rate, profit/loss ratio and valid trading days. All and sector ICs are equal-weight averages of the daily correlations computed on pooled contract-minute pairs. For tail-based returns, All combines the two All tails after orienting by mean All IC. Sector returns equally weight product tails oriented by product IC, using products with both tails available. Return metrics convert daily bp to decimal returns and use the stock metric functions with 240 trading days per year. Profit/loss ratio divides mean winning-day return by the absolute mean losing-day return. The interval files contain no daily return curves.

## Stock strategy analysis

```bash
python analysis_tools/scripts/stock/strategy_report.py --strategy-id strategy_001_top50_5d
```

The stock command writes HTML, CSV tables and summary JSON to the report directory. Use `--output-dir` to change it. To refresh a notebook as well, install `./analysis_tools[notebook]` and supply `--notebook strategy.ipynb`. The separate Strategy002 command runs in an authenticated HDFS environment and accepts a strategy ID, output directory and commit.



```python
from yq_analysis.stock.strategy import load_result, plot_summary

report, fills, config = load_result("data/strategy/stock", "strategy_001")
print(report["portfolio_total"])
print(report["diagnostics"])
fig = plot_summary(report, save=True)
```

`load_result` prefers `trades.parquet` and also reads legacy `fills.csv` or fill arrays in `holdings.parquet`. Use `yq_analysis.future.strategy.holding.futures_holding_duration(fills, minute_bars)` for closed-lot-weighted futures holding duration. Provide minute bars with `symbol` and `trade_time` for every held contract over the full backtest. The method measures completed trading minutes and excludes recesses and overnight gaps.

Match `initial_cash` to the strategy configuration. Calculate returns and reconciliation on the full account history before slicing the display interval. Use `plot_comparison` for reports with matching observation dates.

### CTA HTML Report

Run from the repository root to generate a standalone HTML report for a signal.

```powershell
python analysis_tools/scripts/future/strategy_report.py --signal mdl_100000
```

Use `from yq_analysis.future.strategy import load_cta_report, save_product_pnl` for separate portfolio and product tables and optional PNGs. Call `portfolio, products, curves = load_cta_report(signal)`, then `save_product_pnl(curves, signal)` to write one file per page.

The default output is `data/reports/future/strategy/mdl_100000/report.html`. Set `--output` to change it. The report reads single-run or annual results from `data/strategy/future/<signal>/`. Use `--root` and `--market-root` to select local result and futures minute-data directories. Open the HTML in a browser for offline viewing.

The portfolio table responds to product scope and year filters. It aggregates daily PnL, costs, fills and turnover before recalculating returns, volatility, Sharpe and drawdown. The report uses the original backtest capital, resets it for each independent year and assigns zero return to non-trading dates.

The cumulative net PnL curve follows the same filters and uses dates on which the selected products have daily settlements. The horizontal axis spaces trading dates evenly. The curve starts at zero before the first valid date and includes zero-PnL dates. Across years, it sums net PnL in monetary units. Hover to see the cumulative amount.

For an All or sector selection, a bar chart ranks product net PnL in descending order. Red, green and gray represent profits, losses and zero respectively. Hover for the product and amount. The bar chart hides for a single product and scrolls horizontally when needed.

Combine the product and date filters. Select all products, a [futures sector](../factor_engine/docs/FUTURE_SECTORS.md), or one product. Select the full interval, a single year, or an inclusive custom year range. Only dates available in the backtest appear. Portfolio and product metrics and cumulative net PnL respond to both filters. The report recomputes multi-year performance from daily records. Each product curve starts at zero on the calendar day before its first included trading day. For holding duration, each closing day uses closed-lot weights and the selected days with closes receive equal weights.

### CTA Intraday Product Review

```powershell
python -m pip install -e "./analysis_tools[intraday]"
python analysis_tools/scripts/future/strategy_intraday.py --signal mdl_100000 --product AG --start-date 20260105 --end-date 20260424
```

Select one trading day from the dropdown to align minute prices, fills, positions, raw signals and intraday net product PnL. Daily PnL starts at zero, uses actual execution costs and minute-close marks, and reconciles against `product_pnl.parquet`. Night bars follow the backtest's trading-date assignment. The horizontal axis compresses recesses.

The main-contract signal panel shows P99 and P1. For each of the previous five exchange sessions, compute the daily quantiles for that day's main contract, then average the five values for each threshold. Missing valid signals or mappings on any of those sessions leave the threshold blank. The calendar defaults to SHFE. Set `--calendar` to override it.

The default standalone output is `data/reports/future/strategy/<signal>/intraday/<product>_<start>_<end>.html`. Provide local trade-level fills, product settlements and minute bars. Predictions and main-contract mappings use local data first. Missing dates fall back to the existing `xz336` HDFS deployment. Use `--hdfs-host` to select another host, `--local-only` to disable remote reads, and `--root`, `--market-root`, `--signal-root`, `--mapping-root` or `--output` to set paths.

## Inputs and outputs

Default factor inputs live under `data/backtest/stock/daily/{factor_id}/`: returns, IC, factor statistics and optional holdings, industry, Barra and in-index returns. Strategy inputs use their `holdings.parquet`.

Reports return Python dictionaries/DataFrames. Saved plots normally live under `analysis_tools/plots/` and remain untracked; plotting options such as `dpi` control output.

## Interpretation

- Defaults use 240 annual periods and a zero risk-free rate; verify these assumptions.
- Coverage, returns and IC require valid samples. Empty tables do not imply zero returns; check dates, schema and upstream factor coverage.
- Strategy returns include execution rules and costs. Adding costs back is not a replacement for a rerun; external account cash flows are not modeled.
- Choosing the long side using full-sample statistics is retrospective analysis, not a contemporaneously available signal.

See the [Rust engine](../factor_engine/README.md) for backtest commands and the [strategy guide](../factor_engine/docs/STRATEGY_README.md) for execution semantics.
