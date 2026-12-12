# Factor Engine

This module produces stock and futures factors, return labels, Barra CNE6 exposures and derived datasets, and runs cross-sectional backtests and event-driven strategies. Raw-data downloading and Python model training are separate modules.

## Setup and entrypoints

Install Rust stable and configure the data root using the [project guide](../README.md). Run commands from the repository root. Consult `help` and the current configuration for supported options.

```bash
cargo run --release --manifest-path factor_engine/Cargo.toml -- help
cargo run --release --manifest-path factor_engine/Cargo.toml -- metadata
cargo run --release --manifest-path factor_engine/Cargo.toml -- list --asset stock --frequency daily --ids-only true
cargo run --release --manifest-path factor_engine/Cargo.toml -- plan --asset stock --frequency daily --start-date 20260420 --end-date 20260424 --factors ret20
python scripts/yq.py run --asset stock --frequency daily --start-date 20260420 --end-date 20260424 --factors ret20 --date-batch-size 120 --profile
```

Select factors with either `--factors a,b` or `--tags tag`, not both. Refresh metadata after implementation or registry changes. Model-generated factors are produced by Python inference, not trained by Rust `run`.

## Compute resources and shared inputs

See [raw cache placement](docs/RAW_CACHE_PIPELINE.md) for task-local caching,
cleanup boundaries and explicit shared preparation. Default local paths are unchanged.

Factor, Barra and label production accept `--threads N`. The default is the effective process CPU allocation, with a minimum of one. Explicit values cannot exceed the process/deployment allocation. This is a concurrency ceiling, not a promise of full CPU utilization. IO concurrency is independent of compute threads.

```bash
python scripts/yq.py run --asset stock --frequency daily --start-date 20260413 --end-date 20260424 --factors ret20 --threads 8 --date-batch-size 120 --profile
python scripts/yq.py barra-run --asset stock --frequency daily --start-date 20260413 --end-date 20260424 --threads 8 --exposure-batch-size 2 --profile
```

A deployment adapter may reserve 30 CPUs and pass `--threads 28`. Providers and pure operators share one Rayon pool. Within-stock chronology and financial event state machines remain sequential. The serial `ts/cs` methods retain their `FnMut` contract. Pure kernels can use `ts_parallel`, `ts_binary_parallel`, `cs_parallel`, `cs_binary_parallel` or `cs_by_group_parallel`. Barra uses these methods for its main time-series and standardization paths. Minute-bar `--date-batch-size` controls the date batch.

Factors and Barra share daily inputs within each date batch, merging physical reads while retaining request-specific dates and columns. Sparse requests do not inherit other requests' dates. Ordinary factors preload only dependencies reused across compute batches; single-use inputs remain lazy and single-provider runs bypass sharing. Panel-only requests share panels; row tables retain only required dates/columns, or panels are built per compute batch, avoiding equivalent full-history representations. Shared financial PIT indexes, report preferences, warmup windows and cross-batch slow states retain their existing semantics.

Parquet random reads use a per-file block buffer shared by page-header and page-body reads. Factor, label and Barra results are merged into daily files and released after each compute batch. Remote publication allows up to 50 concurrent writes and uses file locking, Snappy compression and atomic replacement while preserving untouched columns. Profile bytes, opens, range reads and cache hits count client activity.

## Shared stock minute inputs

Stock daily `run` shares decoded minute raw inputs by default when reading from HDFS. Local reads retain the low-memory path by default. Override with `--shared-minute-cache true|false`.

Only one date batch runs at a time. Regular daily factors run alongside that batch's minute raw stream, and raw-dependent factors start when their batch's raw is ready. Direct minute users share the same minute reader and keep their own windows and state order. Minute tables are released after their last consumer, without a separate capacity limit. Results are merged in the current batch and each daily file is published only once. Use `--profile` for readiness, publication and minute read counts.

## Futures minute adjustment

Futures minute factors register by formula. The standard main windows are 5, 10, 15, 30, 60, 90, 120, 180 and 360 one-minute bars. Each formula can declare a subset and derives its internal windows from the main window. For production or backtesting, `--factors yq_001` selects all registered windows for that formula and `--factors yq_001_15` selects one window. Windowed columns use `yq_NNN_n` and fixed formulas write one `yq_NNN` column. A target day may use its own bars and up to four prior trading days. Daily files are updated incrementally. To backtest older columns, use `--factor-root` with their physical column names.

Generate the factor-window report with `python analysis_tools/scripts/future/factor_windows.py --metadata <factor_metadata.rust.parquet>` using Rust factor metadata from the corresponding version. It lists legacy identifiers, internal window parameters, warmup and output columns.

Futures time-series factors use ordered trading-minute bars, including warmup data. The sequence links each bar to its preceding available bar across session boundaries, including overnight-to-day transitions, short morning recesses, lunch and trading-day boundaries. The shared continuity marker is zero on the first assembled bar and one thereafter. Each formula defines how to handle missing fields, zero variance and insufficient data. Interday price adjustment is enabled by default. Adjustments for individual intraday recesses are off by default.

```bash
python scripts/yq.py run --asset future --frequency minute_1m --start-date 20260424 --end-date 20260424 --factors yq_001
python scripts/update_incremental.py --groups future_mapping --start-date 20260423 --end-date 20260424
```

- `--future-main-source open-interest` reads `future_data/basic/mapping_oi/YYYY.parquet`. Run `derive-future-main-oi --start-date YYYYMMDD --end-date YYYYMMDD --date-batch-size 120` over a range that covers warmup. Initialize with the highest open interest on the first available date and carry that contract into the next session. On subsequent dates, use the previous session's open interest and roll only to a later maturity when its open interest reaches 1.1 times that of the incumbent. If the incumbent's open interest is unavailable, reselect from later maturities. A missing prior-session file leaves the mapping empty.
- `--future-main-source fut-mapping` is the default. It reads `future_data/basic/mapping/YYYY.parquet` first and falls back to legacy daily files for missing dates. Download mappings across the warmup period. The output `ts_code` is the actual contract selected for the target date.
- `--future-main-source all-contracts` evaluates each contract independently. Add `--future-adjust-daily false` to produce unadjusted minute factors for all contracts.

### YQ Minute Trend Factors

| Factor ID | Formula | Window |
| --- | --- | --- |
| `yq_026–027` | `(KAMA − EMA) / ATR` | 15, 30 |
| `yq_028–030` | `sign(momentum) × ER` | 5, 15, 30 |
| `yq_031–033` | `sigmoid((U − C)/ATR) − sigmoid((C − L)/ATR)` | 5, 15, 30 |
| `yq_034–036` | `exp(−abs(C − U)/ATR) − exp(−abs(C − L)/ATR)` | 5, 15, 30 |
| `yq_037–039` | `tanh(max(C − U, 0)/ATR) − tanh(max(L − C, 0)/ATR)` | 5, 15, 30 |
| `yq_040–042` | `exp(−abs(C − U)/ATR) × tanh((U_t − U_{t−n})/ATR)` | 5, 15, 30 |
| `yq_043–045` | `exp(−abs(C − L)/ATR) × tanh((L_t − L_{t−n})/ATR)` | 5, 15, 30 |
| `yq_046–048` | `(C_t − LL)/(HH − LL)` | 5, 15, 30 |
| `yq_049–050` | `ER_s × d × (1 + sign(Vol_f/Vol_s) + sign(d × ΔOI_s))` | `(f, s) = (5, 15)` or `(15, 30)` |
| `yq_051` | `M × (1 + 0.5 × M × A)` | MACD `(15, 30, 5)`, ATR `30` |

These new factors use the `pv` and `yq` tags. KAMA uses the latest `2n` closes, initializes with the mean of the first `n`, and applies `n` adaptive updates. It uses an `n`-bar ER and standard fast and slow smoothing parameters of 2 and 30. EMA uses normalized exponential weights over the latest `n` closes. See the [KAMA smoothing formula](https://ta-lib.org/functions/kama.html).

Bollinger bands use `MA ± 1.5σ`, with population standard deviation `σ`. Band width, ATR and slope lag use the corresponding `n`-bar window. `HH` and `LL` use highs and lows from `t−n` through `t−1`. A flat range gives a null. YQ minute factors with ATR in the denominator return zero when ATR is zero. ER returns zero when the price path has zero length.

For `yq_049–050`, `d = sign(C_t − C_{t−f})` and `Vol_n` is total volume over the latest `n` bars, including the current minute. The volume term is zero when `Vol_s` is zero. `ΔOI_s` sums open-interest differences over the latest `s` bars, computing each difference within the same actual contract across main-contract rolls.

`yq_051` uses `DIF = EMA_15(C) − EMA_30(C)`, `DEA = EMA_5(DIF)` and `H = DIF − DEA`. It sets `M = tanh(DIF / ATR_30)` and `A = tanh(H / ATR_30)`. All three EMAs use finite windows.

- `--future-main-only true` limits computation and output to the target day's main contracts by default. A missing mapping falls back to all contracts on that day. Set it to `false` to compute all contracts on every date.
- `--future-warmup-source main-sequence` uses each historical date's main contract to warm up the target contract. Set it to `same-contract` to use the target day's actual contract throughout. All-contract output uses each contract's own history. If a historical mapping is missing, main-sequence warmup uses the target contract on that date.
- `oi_diff` is computed within the actual contract. The first bar of the day uses that contract's last raw open-interest value from the previous trading day. The difference series is then assembled using the selected warmup source.
- Futures minute factors use finite lookbacks. EMA uses normalized exponential weights for the latest N bars, and ATR exponential smoothing uses a finite window. Factor batches share futures minute data within a date batch.
- `--future-adjust-daily` defaults to enabled and links the previous session's day close to the next session's first opening segment. `--future-adjust-night`, `--future-adjust-morning` and `--future-adjust-noon` cover the overnight-to-day transition, morning recess and lunch, respectively. Each defaults to disabled.
- Each target day starts from the earliest available bar in its declared warmup range. At an enabled boundary, multiply subsequent prices by the cumulative ratio of the prior close to the next open. Skip that boundary adjustment when either price is missing or nonpositive. Minute output replaces the columns computed on each target day.

## Backtest input reads

Local file I/O is serial; compute threads are configured independently. Remote I/O can read independent files and write independent destinations concurrently within the configured batches, with per-file write locks. The HDFS deployment allows up to 50 reads and 50 writes per process, with reads paced at 1,000 client operations per second and writes using independent slots, not a cluster-wide RPC limit. Prefetch reuses the reader and footer/schema and delivers projections in input order, preserving PIT and sequential state updates.

Manual/ML factor schema and projected data share one open, retaining ownership, keyed merges, nulls and forward-fill semantics. Multiple factor batches in one remote backtest share projected Barra tables until the run ends. Entries are invalidated by file size/mtime. Profile output includes peak live read handles and histogram upper bounds for open-latency P50/P95. These remain client-side measurements, not global NameNode/DataNode request counts.

## Derived datasets

The unified entrypoint refreshes metadata once; production selects code registries without a metadata-file gate. See [execution and storage](docs/ARTIFACT_STORAGE.md) for slicing, remote IO, Snappy and single-task behavior. Cargo commands remain available.

Supported datasets include aggregated minute bars, daily consensus wide tables and volume logsignature features.

```bash
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-bar --asset stock --source minute --bar-size 5 --start-date 20260420 --end-date 20260424
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-consensus --start-date 20260420 --end-date 20260424 --date-batch-size 20
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-logsig --asset stock --start-date 20260420 --end-date 20260424 --threads 2
```

Standard 5m factors can prefer derived bars and lazily load a daily 1m fallback; anchored, staggered and rolling definitions are not interchangeable. Consensus uses replaceable equal weighting rather than undisclosed institution weights. Logsignature uses a fixed 5m/20-day/order-10 definition with 226 features and complete windows; do not mix current float32 and older precision datasets.

### Futures liquidity pool

```bash
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-future-main-pool --start-date 20260105 --end-date 20260109
```

The dates select the output sessions. Use the 240 trading days ending on the last trading day of the preceding year, inclusive. Match each day's actual main contract from `future_data/basic/mapping` to its daily futures `vol`. Eligible products have 240 valid daily observations and average volume of at least 10,000 lots. Valid zeros contribute to the average.

Membership stays fixed in the following year. Each day uses the actual contract from the original main-contract mapping. The pool ID is `liquidity_001` and annual tables live at `data/future_data/basic/mapping_pool/liquidity_001/YYYY.parquet`. The generator writes a `README.md` beside the tables. See the [pool specification](docs/FUTURE_MAPPING_POOL_LIQUIDITY_001.md) for fields and rerun semantics.

## Labels and risk exposures

Generate dependencies needed by backtesting or neutralization first. Return labels require future prices and may be missing near the data boundary.

```bash
cargo run --release --manifest-path factor_engine/Cargo.toml -- label-metadata
cargo run --release --manifest-path factor_engine/Cargo.toml -- label-run --asset stock --frequency daily --start-date 20260420 --end-date 20260424
cargo run --release --manifest-path factor_engine/Cargo.toml -- barra-metadata
cargo run --release --manifest-path factor_engine/Cargo.toml -- barra-run --asset stock --frequency daily --start-date 20260420 --end-date 20260424 --families SIZE --profile
```

## Backtests and strategies

Cross-sectional backtests evaluate factor portfolios and IC. Strategy simulation applies account, execution and holding rules; its returns have different semantics.

```bash
cargo run --release --manifest-path factor_engine/Cargo.toml -- backtest --asset stock --frequency daily --start-date 20260401 --end-date 20260424 --factors ret20 --groups 10 --rebalance 5
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/stock/strategy_001.toml
```

Backtests support `--factor-root`, `--label`, `--universe`, `--benchmark` and `--neutralize`. Verify that required labels, constituents, indexes and exposures exist. See [strategy configuration](../strategy_config/README.md) for simulation settings.

Stock deciles (`--groups 10`) and five-group index backtests z-score finite signals within their own eligible cross-section after optional neutralization, fill missing eligible signals with zero, and then rank into groups. Only eligible constituents enter each index grouping. Filled values do not enter IC or the coverage, sample counts, and distributions in `factor_stats.parquet`. The separate long-short portfolio, index benchmark, and price-limit handling are unchanged.

With the default `--exclude-limit true --limit-side both`, groups and weights use T-day inputs. Stocks that close at either price limit on T+1 receive zero target weight. The screen preserves other weights and unused allocation earns zero until the next rebalance. Daily benchmarks zero the contribution of limit-hit stocks while retaining pre-screen normalization over valid returns. If the final signal date's T+1 filter file is unavailable, the engine skips its screen. Missing interior files cause errors. This is an ex-post backtest screen. Strategy matching uses its own execution rules.

### Futures Minute Factor Evaluation

```powershell
cargo run --release --manifest-path factor_engine/Cargo.toml -- backtest --asset future --frequency minute_1m --start-date 20260423 --end-date 20260424 --factors yq_001,yq_002
```

- The engine reads factors and labels from the configured `factor_root` and `label_root`. Override them with `--factor-root` and `--label-root`. It reads `future/minute_1m/{year}/{trade_date}.parquet` under both roots and aligns on `trade_date + trade_time + ts_code`. Each requested trading day needs both files. Provide all six `future_open_return_{1,5,10,15,30,60}m` columns. Select the primary IC and tail-return label with `--label`. The default is `future_open_return_5m`. Parquet metadata records the label column, and rerunning into the same directory replaces the summary.
- Select factors with one of `--factors`, `--tags` or `--all-factors`. Tag selection requires every supplied tag to match the futures minute registry. The historical YQ selection uses `--tags pv,yq`. Use `--factors` or `--all-factors` with an external `--factor-root`.
- The futures backtest accepts `--factor-batch-size`, `--date-batch-size`, `--threads` and `--profile`. It reads the calendar at startup and carries the five-session window across date batches. The shared CLI also accepts stock options such as `--benchmark`, `--barra`, `--neutralize` and `--detail`.
- The storage backend prefetches remote inputs concurrently. Futures evaluation consumes trading dates in order. Compute threads and HDFS I/O have separate limits.
- `--future-pool-id` defaults to `liquidity_001`. The actual main contracts in `future_data/basic/mapping_pool/<pool_id>/YYYY.parquet` filter the All, sector and product samples. A missing pool mapping stops the run and reports the affected date. `--products` accepts codes such as `RB` or `RB.SHF` and intersects them with the pool. `--future-pool-id none` selects the full market and pools minute samples across maturities within each product.
- The default `--quantile-mode trailing-5` averages daily upper and lower quantiles equally for each product and factor from T−5 through T−1. When pool filtering is enabled, historical quantiles use the ordinary main contract on each past date, allowing newly admitted products to use their pre-admission history. `--quantile-mode daily` uses valid samples from the evaluation date. The default tails are P05/P95. Use `--quantile 90` for P10/P90.
- The default output is `data/backtest/future/minute_1m/{family}/summary.parquet`. Daily quantiles write under the additional `daily/` directory. `--output-dir` overrides the parent of the factor directory. The summary includes `holding_rtn` and `holding_minutes`. Metadata records the pool ID, evaluation label, holding-return label, threshold mode and quantile.
- The same directory contains `factor_stats.parquet`. Each evaluation day pools all eligible minute factor values for `ts_code=all`, `sector:<abbreviation>` and each product. Columns are `factor_id`, `ts_code`, `start_date`, `end_date`, `days`, `constant`, `flat_iqr`, `observations`, `mean`, `std`, `min`, `p25`, `median`, `p75`, `max`, `coverage` and `inf_rate`. The shared stock statistics code uses population standard deviation (ddof=0) and linear quantile interpolation. `observations` counts finite values, `coverage` counts the share of non-null values, and `inf_rate` counts the share of positive or negative infinities. The distribution uses raw factor values regardless of label validity, threshold warmup or trading activity. It includes target dates only.
- Each product has one row per factor output for the full period. The following daily calculations feed equally weighted means. `ic` and `cosic` are Pearson IC and cosine similarity over finite minute factor-label pairs. `long_rtn` and `short_rtn` average valid label returns at or beyond the upper and lower bounds respectively, with the original sign and unit. Quantiles use linear interpolation over finite factor values. Coincident thresholds with valid pairs give zero tail returns. Without valid pairs, returns are null. `trigger_count` counts valid contract-minute triggers across both tails, summed across products for All. With valid thresholds and pairs, zero triggers are recorded as zero. Missing thresholds or valid pairs leave the count null.
- Each day the `ts_code=all` calculation derives `ic` and `cosic` directly over pooled valid minute observations. Each tail return equally weights products with a valid return for that tail on the date. Cosine similarity requires at least two valid pairs and nonzero vectors.
- Sector rows use `ts_code=sector:<abbreviation>` and calculate IC and CosIC by concatenating contracts within the sector. Their raw tail returns equally weight eligible products each day. Reports aggregate direction-adjusted product returns to get sector returns.
- `eligible_contract_count` counts contracts with thresholds and at least one valid factor-label pair that day. The output averages these counts across days for products, sectors and All.
- Trailing-five mode warms up from factor values only, reading up to five trading days before the start date. Missing a valid product quantile on any warmup date leaves that day's tail returns null. With thresholds and valid pairs, a tail with zero qualifying pairs earns zero. IC and CosIC follow the same calculation under either quantile mode.
- Holding evaluation runs independently for each actual contract and trading day. It uses the equal-weight mean of the product's daily evaluation-label IC over the full backtest to set direction. Negative mean IC maps a strict upper-bound crossing to short and a strict lower-bound crossing to long at the next bar open. Nonnegative or unavailable mean IC uses long above and short below. Interior signals, exact threshold matches and missing signals retain the current position. Repeated signals on the same side retain one position. Reversals close the old position and open the new one at the same open. Each day starts flat and exits on the final bar's open. `holding_rtn` (bp) is the daily sum of signed `future_open_return_1m` while in position. The engine computes the long-upper/short-lower baseline and reverses the sign for products with negative mean IC. It equally weights contracts within products and products within All and sectors. The full-period direction makes this an in-sample evaluation.
- `holding_minutes` divides total continuous trading minutes held by the number of completed positions for the product, sector or All on that day. Long and short positions count separately, including both legs at the same reversal open. Only intervals with consecutive bar opens one minute apart contribute, excluding overnight-to-day transitions, morning recess and lunch. Days with no positions are null. A missing return during a position leaves that contract's daily `holding_rtn` null, while elapsed trading time still counts.
- `--quantile 50` uses the median. Values strictly above and below the median enter their respective tails. Exact matches are excluded from both.
- See [futures sectors](docs/FUTURE_SECTORS.md) for product names in English and Chinese, sector membership and exchange codes.

For cross-year futures evaluation, `future-factor-families` lists each family's actual output columns. Group the backtest by family and give each task the full evaluation period. Annual label tasks write six return horizons under `data/label/future/minute_1m/`, counting trading bars and retaining price changes across recesses. The backtest publishes one `summary.parquet` and one `factor_stats.parquet` per family. Both use the unique key `factor_id, ts_code`. Each row covers one interval with `start_date`, `end_date` and `days`. No daily rows are persisted. Each `factor_id` is the physical output column, e.g. `yq_001_5` under `yq_001/` or `yq_059` under `yq_059/`. Windows that span compute batches share the same files. Rerunning a subset replaces the family files with the selected members. Use a separate output directory for partial experiments.

The engine calculates each statistic daily for All, each sector and each product, then averages valid days equally. For distribution statistics this includes daily sample counts, minima, maxima, standard deviations and quantiles. Constant and flat-IQR rates use days with observations. The summary contains the following interval statistics.

- `holding_rtn` is the mean daily signed holding return in bp. Rust computes sample Sharpe (240 days), maximum drawdown from a unit NAV plus cumulative returns, win rate and payoff ratio before dropping daily returns. Drawdown and win rate are fractions. `return_days` and `ic_days` count valid days. `trade_num` averages daily triggers per eligible contract.
- `ic` and `cosic` use the primary label's own valid pairs. `ic_{h}m` and `cosic_{h}m` use common observations valid at all six horizons.
- `proxy_ic_5m` uses all valid five-minute pairs regardless of the primary label. `ic_std_raw` and `cosic_rms_raw` multiply native five-minute IC by the population label standard deviation and CosIC by label RMS. `ic_std` and `cosic_rms` apply the sign of the scope's full-run mean `proxy_ic_5m`. For a different interval, run the backtest over that period. Training alignment requires a separate matching training-only summary.
- `acf` is a list of 120 nullable Float32 correlations ordered from lag 1 through 120. Each element averages valid daily correlations equally. A pair stays within one contract and one continuous session segment. Daily Pearson correlations pool valid pairs across segments. `half_life` is the first lag at or below 0.5, or null if no crossing is observed. Period half-life comes from the daily mean curve at each lag.

See [factor-family analysis and plotting](../analysis_tools/README.md#futures-factor-family-plots) for postprocessing.

## Outputs

```text
data/factors/{asset}/{frequency}/{year}/{date}.parquet
data/label/{asset}/{frequency}/{year}/{date}.parquet
data/barra/{asset}/daily/CNE6/{year}/{date}.parquet
data/derived/stock/bar/{bar_size}m/{year}/{date}.parquet
data/derived/stock/consensus/{date}.parquet
data/derived/stock/logsig_v/{year}/{date}.parquet
data/backtest/stock/daily/{factor_id}/
data/strategy/{asset}/{strategy_id}/
```

Here `data` denotes the configured data root. Formal factor wide tables merge by key, preserve untouched columns and replace explicit null updates. Derived and strategy outputs have their own write policies.

## Performance and data boundaries

Label production reuses the factor engine's date-batch shared inputs, bounded thread pool and buffered output tools. Each label retains its declared future window and writes target dates only; future label returns never enter factor warmup data. Each label compute batch publishes its daily-wide results, preserving other columns with Snappy and atomic publication. Local and remote backends use the same execution path.

- Threads and batch sizes tune execution; use profiling to distinguish loading, computation and writing. Batch size is not a hard memory cap.
- Financial readers enforce announcement-date visibility and reuse bounded indexes/state. Fast inputs and postprocessing retain factor-specific schedules.
- Standard entrypoints use local IO. Optional artifact backends are not universal remote filesystems; see [storage extensions](docs/ARTIFACT_STORAGE.md).

## Development guides

- [Factor interfaces and providers](docs/FACTOR_DEVELOPMENT_README.md)
- [Financial factors and PIT](docs/FINANCIAL_FACTOR_DEVELOPMENT_README.md)
- [Fund-holdings factors](docs/FUND_HOLDINGS_FACTOR_DEVELOPMENT_README.md)
- [Consensus indicators](docs/CONSENSUS_DERIVED_README.md)
- [Strategy development](docs/STRATEGY_README.md)

```bash
cargo check --manifest-path factor_engine/Cargo.toml
cargo test --manifest-path factor_engine/Cargo.toml
```

Only source/documentation changes belong in commits; keep validation artifacts untracked.

## Daily Files for Manual and ML Factors

Manual factors use `<year>/<YYYYMMDD>.parquet`. ML factors use `<YYYYMMDD>_ml.parquet` in the same directory. The shared reader routes by column ownership, and backtests and historical fills can read these files as well as older mixed files.

Use `migrate-factor-files --start-date YYYYMMDD --end-date YYYYMMDD [--dry-run]` to migrate existing columns. `remove-factor-columns` handles both daily file types. See the [factor file partition protocol](../docs/FACTOR_FILE_PARTITIONS.md).

### Minute stock strategy

`stock::strategy_001` reads the preceding session's signal and rebalances at
the configured interval (default five sessions). The sample configuration is
`strategy_config/stock/strategy_001.toml`. Net mode orders target minus actual
shares. Round-trip mode exits and reopens each batch. Whole lots, fees and the
opening equity cash reserve constrain buys. `allocation_mode = "rank_carry"`
optionally passes unused budget to lower ranks in net mode.

The default TWAP window is 09:30–09:59. At each minute open, the dated price
bands and daily `pre_close` identify the 10% or 20% limit regime. When the open
reaches either ±9% or ±18% respectively, a pending buy requests its full
remaining quantity. A pending sell accelerates only on the positive side.
Other limit regimes and unavailable reference prices use normal scheduling.
Acceleration still respects limits, volume, sellable shares, fees, lots and
available cash. All remaining quantities are due on every eligible bar after
the window. With `retry_next_day = true`, any remainder carries to the next
session; new targets replace pending orders at the next rebalance.

Minute replay runs through the close with either output detail setting.
Signals, projected minute bars, bands and previous closes use bounded
read-ahead and account events consume them in calendar order. A single account
should cover the full date range so cash and rebalance phase persist across years.

Runs save `run_config.toml`, `fills.csv`, and in net mode `rebalance.csv`.
The stock strategy report entry point is `analysis_tools/scripts/stock/strategy_report.py`.
Research configurations and outputs belong in the ignored
`research/strategy001/` directory.

Stock runs enable `[execution] force_delisting_exit = true` by default. The event
uses `delist_date` from `chn_stock_data/info/stock_basic.parquet` (the first
available exchange session on or after that date if the date is closed). That
symbol is excluded from regular orders starting that session. At
`delisting_exit_time = "15:00"` by default, all remaining shares are assumed
sold at the latest valid account mark, including at limit-down. Minute runs can
configure the cutoff as `HH:MM`. Daily runs use the close. When the cutoff has no
quote, the account's last mark supplies the price without retaining a price
history. These simulated sales use normal selling costs, credit cash, and
appear in the regular fill accounting and `lifecycle.csv`. Set
`force_delisting_exit = false` to disable the rule. An absent stock metadata file
emits a warning. A missing quote alone does not trigger an exit.

## Batch and I/O controls

Daily factors and postprocessing of daily raw use `--date-batch-size`. Daily factors that consume minute data directly or materialize raw process one target trading day at a time. Cross-day factors still load their declared lookback or advance their state. Standalone minute derivations keep their own date batches. Compute defaults to the available CPUs. Memory, merge, cache and file-count budgets are removed. Remote reads and writes each have 50 independent slots, and reads are paced at 1,000 client operations per second. Futures evaluation publishes factor summaries concurrently within each batch.
