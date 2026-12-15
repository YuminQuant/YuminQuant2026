# Data Updates

## Factor inputs

Use `scripts/update_incremental.py` for recurring updates and date-range backfills. A date range without `--groups` selects `factor_inputs`: A-share market data (daily and minute), security and industry masters, index quotes and weights, statements, earnings forecasts and express reports, dividends, main business, analyst details, and fund holdings. Add `--with-derived` to generate the stock-derived inputs after the raw steps succeed, or pass the specific derived groups shown by `--help`. This does not train models, predict, or produce factors. Use `--plan` to list the groups without calling APIs or writing data.

Select `--groups future_inputs` for futures factor inputs, or `--groups factor_inputs future_inputs` for both markets. Futures include basic information, daily/minute quotes, limits, settlement costs and main-contract mappings.

```bash
python scripts/update_incremental.py --start-date 20261201 --end-date 20261208 --plan
python scripts/update_incremental.py --start-date 20261201 --end-date 20261208 --mode incremental
python scripts/update_incremental.py --groups stock_financial stock_mainbz fund_portfolio --mode historical --start-date 20090101 --end-date 20261208
python scripts/update_incremental.py --groups stock_derived_bar stock_consensus stock_barra --start-date 20261201 --end-date 20261208
```

| Source | Incremental | Historical |
| --- | --- | --- |
| Daily/minute, dividends, analyst | Requested date range | Same API and range |
| Statements | Requested quarters plus two preceding quarters, with PIT cutoff | Quarter ends in range with PIT cutoff |
| Earnings forecast/express | Calendar announcement dates | Quarters and announcement cutoff |
| Main business | 0430/0831/1031 checkpoints | Quarter ends |
| Fund holdings | Requested quarters plus latest prior quarter, with announcement cutoff | Quarter ends and announcement cutoff |
| Masters | Current snapshot | Same snapshot, not historical reconstruction |

On a cluster, append `--hdfs-deployment /path/to/private-deployment`. The updater uses the external path configuration and credentials, stages raw downloads in isolated server scratch, and publishes to HDFS atomically. The project `config.toml` still configures Tushare; `TUSHARE_TOKEN` can supply the token without putting it on the command line. Generated inputs run through the configured engine, not Tushare.

Index quotes use `index_data/daily/{code_with_underscore}/{year}.parquet` on both backends. Refresh merges on `trade_date`, taking the new row, and publishes atomically. There is no daily-file reader or writer. `--compact-index-daily` is a standalone, no-download migration; it merges, reads back for verification, then permanently removes the legacy `YYYY/` folders. Index weights and industry-index datasets are not migrated.

This guide covers common historical downloads and incremental updates for local source data. Run commands from the repository root; forward-slash paths work in PowerShell and common Linux shells. Configure your data root, API credentials and rate limits in `config.toml` first.

## Update order

Update calendars and reference data first, daily data second, and minute data and derived bars last. Stock and futures minute downloaders use local daily data to identify eligible instruments. Derived bars require minute inputs.

```bash
python scripts/update_incremental.py --groups calendar stock_static future_static
python scripts/update_incremental.py --groups stock_daily future_daily --start-date 20260401 --end-date 20260424
python scripts/update_incremental.py --groups stock_minute future_minute --start-date 20260401 --end-date 20260424
python scripts/update_incremental.py --groups stock_derived_bar --derived-bar-sizes 5,15 --start-date 20260401 --end-date 20260424
```

The daily stock group includes prices, adjustment factors, limits, valuation data, suspensions, money flows and ST data, and builds trade filters. Derived bars invoke the Rust engine and require Cargo.

## Update groups

```bash
python scripts/update_incremental.py --start-date 20260401 --end-date 20260424
```

Examples of available groups follow. Use `--groups` to select only the groups you need.

| Group | Scope |
|---|---|
| `calendar` | Trading calendars |
| `stock_static` | A-share reference data |
| `fund_basic` | Current fund reference snapshot |
| `fund_portfolio` | Fund holdings by reporting period, including the prior quarter in incremental mode |
| `stock_daily` | Daily A-share data and trade filters |
| `stock_minute` | A-share minute data |
| `stock_derived_bar` | Aggregated bars, default 5m, 15m and 30m |
| `future_static` | Futures reference data |
| `future_daily` | Futures daily data |
| `future_minute` | Futures minute data |

Select optional fund sources and futures groups explicitly.

## Reference and classification data

```bash
python scripts/update_incremental.py --groups static
```

The static group covers calendars and stock, futures, ETF, options, index, Hong Kong and US reference data. Index updates include classifications and industry membership; Hong Kong and US updates include their calendars. Fund reference data uses the separate `fund_basic` group.

Select individual groups below, separated by spaces:

```bash
python scripts/update_incremental.py --groups stock_static future_static fund_basic
python scripts/update_incremental.py --groups etf_static option_static index_static hk_static us_static
```

Reference tables are current API snapshots; historical date arguments do not reconstruct past versions.

## Futures main contract mapping

```bash
python scripts/update_incremental.py --groups future_mapping --start-date 20260423 --end-date 20260424
```

`future_mapping` fetches `fut_mapping` by session and merges missing dates and legacy daily files into `future_data/basic/mapping/YYYY.parquet`. Include warmup dates when using `--future-main-source fut-mapping` for minute factors.

After downloading daily quotes, `future_daily` derives the open-interest mapping through the next trading day. To run it separately, use `python scripts/yq.py derive-future-main-oi --start-date 20260423 --end-date 20260424 --date-batch-size 120`. Rust replays contract rolls from the start of local history but writes only requested dates. `future_data/basic/mapping_oi/YYYY.parquet` contains `ts_code`, `trade_date`, `mapping_ts_code`, `source_trade_date` and `oi`.

Reruns replace only the requested sessions. A null contract marks a session without a mapping. The engine checks legacy daily mappings only for dates absent from the annual file.

## Futures trade parameters

```bash
python scripts/update_incremental.py --groups future_trade_param --start-date 20260924 --end-date 20260924
```

Full pages of 3,000 rows trigger another request. Output: `future_data/basic/trade_param/<exchange>/YYYY/YYYYMMDD.parquet`.

The updater normalizes CZCE `min_order_qty` into `future_data/basic/order_limits/YYYY.parquet`, retaining the original contract identifiers and source. Exact matches take precedence over legacy three-digit codes. Missing exchange history is not synthesized. Strategies use dated manual rules with provenance when the daily value is unavailable. See [order limits](../factor_engine/docs/FUTURE_ORDER_LIMITS.md). `fut_basic.per_unit` measures physical units per lot, not minimum lots per order.

Select `future_trade_param` explicitly. The start date defaults to the end date, which defaults to today in Beijing time. The four endpoints use their exchange calendars and share the `api.rate_limits.fut_trade_param` ceiling of 500 requests per minute by default. Each date is published after pagination completes, with the default response columns.

## Futures settlement parameters

```bash
python scripts/update_incremental.py --groups future_settle --start-date 20260401 --end-date 20260430
```

The start defaults to the end date, which defaults to today in Beijing. Six exchanges share `api.rate_limits.fut_settle` (480 requests/minute). Advance by the returned count until an empty page; `api.page_limits.fut_settle` defaults to 1,600.

Validated nonempty snapshots go to `future_data/basic/settle/<exchange>/YYYY/YYYYMMDD.parquet` (`paths.fut_settle_dir`). Existing snapshots are checked against daily contracts (excluding TAS) and invalid or absent cost rows are re-requested. Rows keyed by `trade_date` and `ts_code` retain settlement prices, trading and delivery fees, margin rates, `offset_today_fee` and `exchange`.

`future_settle` reads each exchange calendar and writes complete daily snapshots by exchange. Request size and rate are configurable. Fee fields retain the source units and nulls.

## Financial statements, dividends and analysts

Statement updates select quarter-end reporting periods within the requested range and query by period, rather than by each announcement date. Incremental updates also revisit the two preceding quarters. This group updates only income, balance-sheet and cash-flow statements.

```bash
python scripts/update_incremental.py --groups stock_financial --start-date 20260331 --end-date 20260331
python scripts/update_incremental.py --groups stock_dividend stock_alt --start-date 20260401 --end-date 20260424
```

The dividend group updates distributions, while the alternative-data group updates analyst reports. Their download paths differ from statements; availability depends on permissions and actual disclosures.

Main-business updates trigger on April 30, August 31 and October 31 within the range. April 30 requests the prior annual and current Q1 periods; the other checkpoints request H1 and Q3.

```bash
python scripts/update_incremental.py --groups stock_mainbz --start-date 20260430 --end-date 20260430
```

## Historical initialization

These examples initialize history from 2009 with an example cutoff. Use `--mode historical` on the same entrypoint for reporting-period backfills.

```bash
python scripts/update_incremental.py --mode historical --groups stock_financial stock_mainbz fund_basic fund_portfolio --start-date 20090101 --end-date 20260424
```

The statement script handles only income, balance-sheet and cash-flow data, not analyst reports or dividends; its cutoff restricts periods and disclosure dates. Main-business data has no announcement date, so its cutoff restricts periods only. Fund basic data is a current snapshot and ignores historical cutoffs; portfolio data uses the historical parameters.

## Common options

| Option | Meaning |
|---|---|
| `--groups` | Select groups to run in the specified order |
| `--start-date / --end-date` | `YYYYMMDD` dates whose semantics depend on the group |
| `--calendar-end-date` | Calendar cutoff, defaulting to the current Beijing year end |
| `--derived-bar-sizes` | Comma-separated bar sizes, default `5,15,30` |
| `--ts-code` | Select one index for daily prices or weights |
| `--rebuild` | Rebuild only where supported, such as dividends |

Most individually selected groups default to today's Beijing date; index weights default to the prior complete month end. Incremental statement and fund updates revisit recent reporting periods instead of filling all history. The all-groups option is not a lightweight daily update.

```bash
python scripts/update_incremental.py --help
```

See [download granularity](DOWNLOAD_GRANULARITY.md) and [fund data](fund_data.md) for additional details.


### Settlement recovery

Both local and HDFS updates include `future_settle` in `future_inputs`. For a missing contract or invalid fees/margins after refresh, use that exact contract from the previous exchange trading day only. The target partition keeps its own `trade_date`; `cost_source_date` identifies the actual cost snapshot. A carried row cannot be carried again. The prior settlement price is never copied. A subsequent sync retries provisional rows. If the prior day is also unavailable, log unresolved contracts and fail an entirely unusable snapshot. Transport errors are raised rather than treated as empty data.
