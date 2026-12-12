# Downloader request and storage patterns

Use [Data Updates](UPDATE_COMMANDS.md) to schedule downloads. The tables below distinguish API request units from on-disk partitions. Most daily endpoints return a market cross-section; minute downloaders split each session into instrument batches. Index requests use one index at a time. Reference data usually replaces a snapshot.

## A-shares and calendars

A-share raw data lives under `data/chn_stock_data/`. Downloader path settings, Rust readers, backtest/strategy readers and ML configuration must agree on this directory. Keep `base_data_dir` pointing to `data/`; derived data, factors, Barra and backtest output locations are unchanged. Rebuild Rust binaries and restart existing Python sessions after a path migration.

| Downloader | Tushare API | Request unit | Incremental rule | Storage |
| --- | --- | --- | --- | --- |
| `CalendarDownloader` | `trade_cal` | Exchange and date range | Check local `cal_date` coverage | One file per exchange: `trade_cal_*.parquet` |
| `StockBasicDownloader` | `stock_basic` | All listing statuses | Replace snapshot | `stock_basic.parquet` |
| `StockDailyPVDownloader` | `daily` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `StockAdjFactorDownloader` | `adj_factor` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `StockDailyLimitDownloader` | `stk_limit` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `StockDailyBasicDownloader` | `daily_basic` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `StockSuspendDownloader` | `suspend_d` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `StockMoneyflowDownloader` | `moneyflow` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `StDownloader` | `stock_st` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `StockMinuteDownloader` | `stk_mins` | Session, then stock batches | Skip existing dates | `chn_stock_data/minute/YYYY/YYYYMMDD.parquet` |
| `DividendDownloader` | `dividend` | Disclosure date `ann_date` | Query every calendar day | By disclosure year: `YYYY.parquet` |
| `AnalystReportDownloader` | `report_rc` | Calendar day `report_date` | Skip existing `report_date` | Annual `YYYY.parquet` |
| `IncomeDownloader` and related statements | `*_vip` / standard statement API | Report period | Revisit two preceding quarters in incremental mode | By disclosure year: `YYYY.parquet` |

## ETF

| Downloader | Tushare API | Request unit | Incremental rule | Storage |
| --- | --- | --- | --- | --- |
| `ETFBasicDownloader` | `etf_basic` | All pages | Replace snapshot | `etf_basic.parquet` |
| `ETFIndexDownloader` | `etf_index` | All pages | Replace snapshot | `etf_index.parquet` |
| `ETFDailyPVDownloader` | `fund_daily` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `ETFAdjFactorDownloader` | `fund_adj` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `ETFShareSizeDownloader` | `etf_share_size` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `ETFMinuteDownloader` | `stk_mins` | Session, then ETF batches | Skip existing dates | `etf_data/minute/YYYY/YYYYMMDD.parquet` |

## Futures

| Downloader | Tushare API | Request unit | Incremental rule | Storage |
| --- | --- | --- | --- | --- |
| `FutureBasicDownloader` | `fut_basic` | All contracts by exchange | Replace snapshot | `fut_basic.parquet` |
| `FutureDailyDownloader` | `fut_daily` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `FutureLimitDownloader` | `ft_limit` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `FutureMinuteDownloader` | `ft_mins` | Session, then contract batches | Skip existing dates | `future_data/minute/YYYY/YYYYMMDD.parquet` |
| `FutureTradeParamDownloader` | `fut_trade_param`, `fut_trade_param_cfx`, `fut_trade_param_gfe`, `fut_trade_param_dce` | Exchange and `trade_date`, paginate at 3,000 rows | Skip published dates | `future_data/basic/trade_param/<exchange>/YYYY/YYYYMMDD.parquet` |
| `FutureSettleDownloader` | `fut_settle` | Exchange and session, until empty page | Skip published dates | `future_data/basic/settle/<exchange>/YYYY/YYYYMMDD.parquet` |

## Indices

| Downloader | Tushare API | Request unit | Incremental rule | Storage |
| --- | --- | --- | --- | --- |
| `IndexBasicDownloader` | `index_basic` | All records per market | Replace snapshot | `index_basic.parquet` |
| `IndexClassifyDownloader` | `index_classify` | All records per classification source and level | Replace snapshot | File per source and level |
| `SWDailyDownloader` | `sw_daily` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `CIDailyDownloader` | `ci_daily` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `IndexDailyDownloader` | `index_daily` | Index `ts_code` and year range | Merge by `trade_date` and replace atomically | `YYYY.parquet` per index, no daily files |
| `IndexWeightDownloader` | `index_weight` | Index and month range | Skip stored past years; merge and deduplicate current year | Annual per index |
| `IndexMinuteDownloader` | `idx_mins` | Index `ts_code` and year range | Skip stored past years; merge and deduplicate current year | Annual per index |
| `SWMemberDownloader` | `index_member_all` | All pages | Replace snapshot | Single file |
| `CIMemberDownloader` | `ci_index_member` | All pages | Replace snapshot | Single file |

## Options

| Downloader | Tushare API | Request unit | Incremental rule | Storage |
| --- | --- | --- | --- | --- |
| `OptionBasicDownloader` | `opt_basic` | All pages per exchange | Replace snapshot | `opt_basic.parquet` |
| `OptionDailyDownloader` | `opt_daily` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `OptionMinuteDownloader` | `opt_mins` | Option contract | Resume from latest `trade_time` | One file per exchange and contract |

## Hong Kong stocks

| Downloader | Tushare API | Request unit | Incremental rule | Storage |
| --- | --- | --- | --- | --- |
| `HKBasicDownloader` | `hk_basic` | All listing statuses | Replace snapshot | `hk_basic.parquet` |
| `HKCalendarDownloader` | `hk_tradecal` | Year range | Replace calendar | `trade_cal_HKEX.parquet` |
| `HKDailyDownloader` | `hk_daily` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `HKAdjFactorDownloader` | `hk_adjfactor` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `HKMinuteDownloader` | `hk_mins` | Session, then stock batches | Skip existing dates | `hkg_stock_data/minute/YYYY/YYYYMMDD.parquet` |
| `HKBalanceSheetDownloader` and related statements | `hk_*` statement API | Report period and stock batches | Refresh last two years; skip older stored years | Annual `YYYY.parquet` |

## US stocks

| Downloader | Tushare API | Request unit | Incremental rule | Storage |
| --- | --- | --- | --- | --- |
| `USBasicDownloader` | `us_basic` | All pages | Replace snapshot | `us_basic.parquet` |
| `USCalendarDownloader` | `us_tradecal` | Year range | Replace calendar | `trade_cal_US.parquet` |
| `USDailyDownloader` | `us_daily` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `USAdjFactorDownloader` | `us_adjfactor` | Market per session | Skip existing `trade_date` | Annual `YYYY.parquet` |
| `USBalanceSheetDownloader` and related statements | `us_*` statement API | Report period and stock batches | Refresh last two years; skip older stored years | Annual `YYYY.parquet` |

## Update order

1. Refresh calendars and reference tables before daily quotes.
2. Fill daily gaps before downloading minutes. Stock and futures minute requests use daily quotes to select eligible instruments.
3. Most daily downloaders skip existing sessions. To pick up revisions, use a supported refresh option or rebuild the affected dates.
4. Schedule disclosures separately. Statements use reporting periods, dividends use announcement dates, and analyst reports use calendar dates.
