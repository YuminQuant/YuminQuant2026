# Strategy Configuration

This directory stores TOML configurations for event-driven strategies by asset class. Code defines trading logic; configuration selects data, dates, capital, execution assumptions and strategy parameters. It does not download data or generate model signals.

## Common entrypoints

Run from the repository root after checking paths, signals and dates. Required input data must already exist.

```bash
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/stock/strategy_001.toml
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/stock/strategy_002.toml
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/future/ag_sma_20.toml
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/future/ag_sma_20.toml --detail true
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/future/mdl_100000.toml
```

Stock examples vary portfolio size, rank filters and execution assumptions; futures examples include SMA and CTA strategies. Select settings for your research question, not as recommended portfolios.

## Configuration contents

`stock::strategy_002` constructs a CSI 1000 enhanced-index portfolio from historical constituent weights, Shenwan level-1 industries and CNE6 exposures. The example equally weights ranks from models 043, 044 and 045. Risk is estimated during replay. Rebalance outputs include continuous targets, whole-lot targets and end-of-day risk diagnostics using the run's risk estimates.

Select `risk_profile` under `[strategy]`, then override its defaults with the fields in the example TOML. Express weights, turnover and annualized tracking error as decimals and style deviations as standardized exposures. With `index_bands` enabled, use fields such as `csi1000_min_weight` and `csi1000_max_weight` to set separate constituent-weight bands for CSI 1000, CSI 500 and CSI 300.

HDFS report jobs run `analysis_tools/scripts/stock/strategy_002_report.py <strategy_id> <HDFS-project-relative-output-directory> <commit>`. The script reads capital, rebalance frequency, rates and risk limits from the run's `run_config.toml`.

Stock strategies accept `[execution].min_commission` in yuan, with a default of zero. Minute order slices for strategies 001 and 002 accrue commission by rebalance cycle, stock and side. Stamp duty is assessed separately.

| Field or section | Purpose |
|---|---|
| `asset_class / strategy_class` | Asset class and implementation |
| `strategy_id` | Output identifier; use separate IDs for experiments |
| `start_date / end_date / initial_cash` | Date range and starting capital |
| `[paths]` | Input and output paths |
| `[clock]` | Daily or minute clock |
| `[execution]` | Fill prices, costs, lot size and price limits |
| `[market] / [future]` | Market scope and futures margin settings |
| `[strategy]` | Strategy-specific parameters |
| `[output]` | Output detail level |

With `fill_price = "next_open"`, ordinary `on_bar` orders fill at the next bar open. Consult the development guide for callback and order semantics. Disabling price limits is a hypothetical comparison, not a claim of executable trades.

## Futures CTA (`cta_strategy_001`)

Set `strategy_class = "future::cta_strategy_001"` to select the strategy and `[strategy].signal_id = "mdl_100000"` to select the prediction column. `strategy_id` identifies the run output. The example covers 2020-01-01 through 2026-04-24. It selects actual contracts using the daily main-contract mapping and reads minute predictions from `data/models/future/minute_1m/YYYY/YYYYMMDD.parquet`. P1 and P99 are averages of the corresponding daily quantiles over five prior sessions using each day's main contract for the product.

Signals above P99 attempt a long entry and signals below P1 attempt a short entry, at the contract's next minute open. Reversals submit a close first, then attempt a new entry with the available volume and margin. Volume sufficient only for the close leaves the account flat. An unsuccessful close leaves the prior position open. Same-side signals do not add size. Each entry requests one current `min_lots` unit and each close requests the full remaining position on that side. An opposite entry may be submitted before the close finishes. Outstanding closes retry on subsequent available bars. A close fill is capped by the actual open quantity.

The shared layer loads the futures calendar and contract specifications. The opening minimum comes first from the daily interface records in HDFS at `future_data/basic/order_limits/YYYY.parquet`, with a fallback to documented manual rules with source and effective date. `[future.min_lots_by_product]` and `[execution].lot_size` can raise the minimum. Closing minimums follow separate rules. `fut_basic.per_unit` is used for physical quantity and multiplier conversion. See [futures order size rules](../factor_engine/docs/FUTURE_ORDER_LIMITS.md).

With `[future].daily_costs` enabled, the shared layer reads the previous session's settlement snapshot. Override the root with `[paths].future_settle_root`. A missing snapshot or invalid parameters prevent trading the contract for that session. CZCE uses the per-lot same-day closing fee when available. Other missing same-day closing fees fall back to the standard fee. CFFEX charges equity-index futures by notional and treasury futures by lot. Margin is assessed separately on each side of a simultaneous long and short position.

The strategy enters its liquidation window based on the contract's trading hours, cancels pending entries and attempts to close both sides every minute. Matching uses the bar open and minute volume, and checks opening prices against daily price limits when available. Unclosed positions retain their actual contract and direction overnight. On the next trading day, the strategy prioritizes liquidation from the contract's first available bar and retries each minute until flat. Data and specifications for the held contract remain available after a main-contract roll. Overnight exits use regular closing fees. Use `--detail true` to export individual fills.

Futures `[execution]` supports `spread_ticks` and `slippage_ticks`, both defaulting to zero. `mdl_100000` applies a 0.5-tick spread and 0.1 ticks of slippage per entry or exit, totaling 0.6 ticks per side. Per-lot cost multiplies ticks by tick size and the contract multiplier. It enters the opening cash check and the daily `slippage` field. Tick size comes from `quote_unit_desc` in `fut_basic.parquet`. When tick costs are enabled, a contract with no tick size produces an error. Futures configuration rejects `slippage_bps`. Stock configuration supports bps.

## Outputs and analysis

`yq_analysis.future.strategy.load_cta_report` reads single-run or annual results for portfolio metrics, product metrics and cumulative net PnL. Product `avg_holding_minutes` matches fills FIFO by contract and side using minute bars. Within each product and closing date, weight holding minutes by closed lots, then equally weight the selected dates with closes. Exclude intraday recesses and overnight gaps from holding time.

Set `product_pnl = true` under `[output]` to write `product_pnl.parquet` with one row per futures product and trading day. Account settlements are in `holdings.parquet`. Gross PnL is realized PnL plus the change in unrealized PnL. Net PnL deducts commission and slippage. Product output also includes cumulative net PnL, fill counts, traded lots, gross two-sided notional and turnover as notional divided by opening account equity. Daily settlements use actual simulated fills and marks directly.

Independent daily stock and futures inputs share a 50-slot read pool. The HDFS backend paces reads to 1,000 operations per second. Once inputs are available, the replay thread processes account updates and matching in time order. Strategies declare inputs in `session_files` and receive named tables in `on_session_inputs`.

TOML can declare named daily Parquet inputs. Relative paths resolve from the data root and support `{year}` and `{date}`. Omit the column list to read the full table and use `optional = true` to allow missing files. The engine schedules these reads per trading day.

```toml
[session_inputs.indicators]
path = "research/indicators/{year}/{date}.parquet"
columns = "trade_date,ts_code,score"
optional = true
```

```text
data/strategy/{asset_class}/{strategy_id}/holdings.parquet
```

The root is configurable. Daily and minute strategies write account snapshots once per trading day. `--detail true` or `[output].detail = true` also writes one row per actual execution in `trades.parquet`, including trading date, time, side, quantity, price and cost. For daily bars, `fill_time` is null and `execution_phase` records the matching phase. A rerun with the same strategy ID and detail disabled removes the previous trade detail.

Use the same starting capital when analyzing results. Cash constraints, lot sizes, missing prices and execution limits can prevent selected signals from becoming positions.

- [Strategy development and execution](../factor_engine/docs/STRATEGY_README.md)
- [Reporting and plotting](../analysis_tools/README.md)
- [Engine commands](../factor_engine/README.md)
