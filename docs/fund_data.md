# Fund Data

## Scope

The public-fund downloaders reuse the existing client, configuration, logger, throttling and schema-preserving concatenation. They do not inherit statement report-type semantics. Rust readers, factors and share-class consolidation are out of scope.

| Class | Tushare API | Partition under `data/fund_data` |
| --- | --- | --- |
| FundBasicDownloader | fund_basic | `basic/fund_basic.parquet` + fetch-date snapshots |
| FundPortfolioDownloader | fund_portfolio | `portfolio/{ann_year}.parquet` |
| FundCompanyDownloader | fund_company | `company/fund_company.parquet` + snapshots |
| FundManagerDownloader | fund_manager | `manager/{ann_year}.parquet` |
| FundBenchmarkDownloader | mkt_idx_bmk | `benchmark/mkt_idx_bmk.parquet` + snapshots |
| FundShareDownloader | fund_share | `share/{trade_date}.parquet` |
| FundNavDownloader | fund_nav | `nav/{nav_date}.parquet` |
| FundDividendDownloader | fund_div | `dividend/{ann_year}.parquet` |
| FundFactorProDownloader | fund_factor_pro | `factor_pro/{trade_date}.parquet` |

The benchmark API supplies a benchmark-index catalog, not per-fund benchmark return histories. Existing ETF downloaders remain responsible for `fund_daily/fund_adj`. The documented `fund_share` coverage is Shanghai/Shenzhen ETFs, not all OTC funds.

## Commands

These commands perform real downloads. Basic/company/benchmark are current snapshots; historical start/end arguments do not reconstruct their historical vintages.

```powershell
# Historical initialization
python scripts/init_fund_data.py --start-year 2009 --end-date 20260424
# Portfolio only
python scripts/init_fund_data.py --datasets portfolio --start-year 2009 --end-date 20260424
# Refresh a report period
python scripts/update_incremental.py --groups fund_basic fund_portfolio --start-date 20260331 --end-date 20260331
# Refresh all quarter-end periods in range
python scripts/update_incremental.py --groups fund_portfolio --start-date 20250101 --end-date 20260331
# Optional sources
python scripts/init_fund_data.py --datasets company manager benchmark share nav dividend factor_pro --start-year 2009 --end-date 20260424
python scripts/update_incremental.py --groups fund_company fund_manager fund_benchmark fund_share fund_nav fund_div fund_factor_pro --start-date 20260401 --end-date 20260424
```

The default `factor_inputs` group refreshes basic data and requests holdings by reporting period, including the latest preceding quarter. Repeat a period to pick up revisions. `--fund-ann-lookback-days` applies only to other dated sources.

History enumerates quarterly periods and applies the explicit history cutoff to both report and announcement dates. The unified updater also applies an announcement cutoff in incremental mode. For direct `sync` calls, `target_date` selects the report period; pass `end_date` separately to exclude later disclosures.

The default historical selection stays basic/portfolio. Additional dated sources query one natural day at a time and retain only the current query/partition in memory. Managers/dividends use announcement dates, share/factor data use trade dates, and NAV uses valuation dates. Incremental queries apply the configured seven-day overlap. NAV history cutoffs constrain NAV dates, not disclosure dates; PIT consumers must still check `ann_date`.

Keys: manager `(ts_code,ann_date,name,begin_date)`, NAV `(ts_code,nav_date,ann_date)`, dividend `(ts_code,ann_date,base_date,div_proc,ex_date)`, share and factor `(ts_code,trade_date)`.

The keys above preserve disclosed events and share classes. Same-query conflicting keys fail; later corrections are archived under `revisions`. Nullable event attributes remain null, with no invented disclosure dates. Annual partitions are merged per query, trading extra yearly-file IO for bounded memory and idempotence.

## Storage And Schema

```text
data/fund_data/basic/fund_basic.parquet
data/fund_data/basic/snapshots/{fetch_date}.parquet
data/fund_data/portfolio/{ann_year}.parquet
```

Portfolio uses announcement-year partitions, matching statements rather than daily files. Main and staged Parquet files use ZSTD. Existing files remain readable and switch compression on their next merge; there is no automatic full-store rewrite or numeric precision reduction.

Basic covers both markets (`E/O`) and all three statuses (`D/I/L`), including expired/delisted funds. All documented fields and the local fetch date are retained. Same-day snapshots are replaced. Current names, managers and types are not historically point-in-time, and no reliable share-class portfolio identifier is supplied.

Portfolio outputs only `ts_code`, `ann_date`, `end_date`, `symbol`, `mkv`, `amount`, `stk_mkv_ratio` and `stk_float_ratio`. No local observation timestamps are added. Zero ratios and all-null source columns remain preserved; numeric values use float64 and dates use nullable Int32 YYYYMMDD.

## Pagination And Failures

Progress uses QuantLogger for both console and `data_sync.log`: period position/completion, per-page offset/limit/rows, cumulative fetched rows per query, and explicit empty-page messages. Completion includes cutoff-retained and deduplicated incoming rows, distinct from the total stored yearly rows. Requests log before network IO and retries log attempt counts; there is no background heartbeat during a blocked request.

`api.page_limits.fund_basic` defaults to 15,000. A `None` response is an error, not an empty page.

Portfolio now requests 8000 rows per page. A live 20251231-period query on 2026-10-10 returned 8000 rows both without pagination arguments and with limit=10000; an offset=7995 overlap check confirmed continuity. This is an observed account-specific limit, not a permanent API guarantee.

Offset advances by actual returned rows and stops only on an empty frame. No-progress pages and page limits fail loudly. Every attempt is throttled; exhausted retries propagate. Live validation of basic/portfolio checks a bounded sample only, not full-history completeness. Newly added APIs have only been syntax-checked; their server-side pagination still needs validation before large downloads. Company is the documented single-response, no-parameter exception.

New page sizes are 5000 for managers/benchmarks, 2000 for shares, 8000 for technical factors, and a configurable requested 1000 for NAV/dividends. Fund interfaces are configured for 500 calls/minute with the existing safety margin; adjust for account permissions. All-null columns are preserved, missing columns fail, and nonfinite numeric values become null rather than zero.

Rate settings default to 500 calls/minute with the existing 90% safety factor (about 0.133 seconds of sleep per attempt); configure them for your account. `fund_download.retries` (3), `max_pages` (100000) and `ann_lookback_days` (7) are independently configurable.

Pages are staged by announcement year, then merged with drop_duplicates after the query completes. No extra validated intermediate files or observation-time groupby are used. ZSTD output is validated and atomically replaced under a directory lock; multi-year publication is not one transaction.

## Duplicates And PIT

Portfolio retains only stock `symbol` values ending in `.SH` or `.SZ`; fund `ts_code` is not filtered, so `.OF` funds remain eligible. Both history and incremental downloads filter before staging/merging, while pagination offsets advance by unfiltered response counts even when an entire page is excluded. Annual merges also filter legacy non-SH/SZ rows.

Portfolio uses concat + drop_duplicates across all eight source fields. Distinct same-key records remain untouched. There are no local observation times, conflict scans or revision tables. Existing files are read with an eight-column projection, so legacy helper columns are omitted on write.

Future readers must require `ann_date <= trade_date` and resolve versions rather than summing every distinct row. The main table retains locally observed records, not a guaranteed vintage archive. Local observation timestamps cannot establish vendor revision order or recover previously overwritten history.

## Validation

Existing unit tests use mocked APIs. This extension does not execute tests or live downloads for the seven new interfaces, only Python syntax compilation and configuration parsing. The explicitly requested basic/portfolio live smoke check uses an isolated temporary root; its output is moved to Recycle Bin after inspection. Production fund data is not modified.

Official references: [Company](https://tushare.pro/document/2?doc_id=118), [Manager](https://tushare.pro/document/2?doc_id=208), [Benchmark](https://tushare.pro/document/2?doc_id=462), [Share](https://tushare.pro/document/2?doc_id=207), [NAV](https://tushare.pro/document/2?doc_id=119), [Dividend](https://tushare.pro/document/2?doc_id=120), [Technical Factors](https://tushare.pro/document/2?doc_id=359).
