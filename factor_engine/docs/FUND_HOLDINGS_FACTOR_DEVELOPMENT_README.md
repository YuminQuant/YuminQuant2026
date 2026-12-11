# Fund Holdings Factors

## Data Access And Ownership

Declare `DatasetId::FundPortfolio` and consume `data.fund_portfolio_reader()`.
The source is `data/fund_data/portfolio/{ann_year}.parquet`, partitioned by
announcement year, not report-period year. No downloader changes or new
download metadata are required.

The shared index keeps raw disclosure groups identified by
`(ts_code, end_date, ann_date)`, with row offsets into immutable annual sources.
It does not remove duplicates, resolve conflicts, filter securities or select
the largest holdings. These policies belong to the factor.

## Batch Lifecycle

`FinancialBatchContext` builds one fund batch view for all selected provider
batches. `DisclosureTableCache` reuses the same annual table and annual index
while the file stamp and column set remain valid. The current batch needs only
the announcement years spanning its load dates. Old sources/indexes are evicted
when no longer needed, and freed after their last shared owner drops.

Initialisation must not discard a fund's latest visible disclosure simply
because it belongs to an old year. `bootstrap_until(as_of, callback)` streams
older files one year at a time, then visits loaded sources through `as_of`.
The callback updates factor-owned compact fund snapshots. Historical source
tables are released after each year and do not enter the persistent raw cache.
This bootstrap runs only when provider state is empty, not every batch.

Annual sources may contain future rows. Readers cap visibility by
`ann_date <= min(as_of, batch_end_date)`; factor state consumes only events
after its previous processing date and through the current trading date.
For monthly factors, consume disclosures through the selected month-end only.
Weekend disclosures take effect on the next trading day. `traction20d` applies
the visible disclosures at month-end and holds the final cross-section between
month-ends.

## Factor Development

1. Declare source columns and genuinely needed market inputs in `spec()`.
2. Define provider state containing compact fund snapshots and the current
   final cross-section or genuinely needed network/window. Implement `initial_compute_state()` and
   `compute_many_stateful()` using the existing Factor interface.
3. Apply factor-specific disclosure policies, retaining the maximum visible
   report period and then the latest visible announcement within that period.
4. Choose the calculation cadence explicitly. For `traction20d`, consume
   disclosures and run all downstream calculations at trading month-end,
   then replay final values by stock code until the next month-end.
5. Keep only the current final cross-section; release temporary monthly graphs
   after finalization. Complete daily output using the usual engine writer.

## Traction20d Rules

`traction20d` is deprecated; its historical factor-library column has been removed.
The implementation below remains as a development reference, not an active

- The object is **each fund's top ten stock holdings**, not each stock's top
  ten shareholders. Current SH/SZ-only storage gives an A-share top-ten
  approximation; funds are counted independently by `ts_code`.
- In `traction20d.rs`, exact original-field duplicates are ignored. Different
  numeric values under `(fund, stock, end_date, ann_date)` invalidate the whole
  disclosure, including conflicts outside the eventual top ten. No summation,
  arbitrary selection or fallback to an old disclosure is allowed.
- Valid securities match `^\d{6}\.(SH|SZ)$`. Finite positive `mkv` is sorted
  descending, ties by stock code, then truncated to ten. Zero ratios alone do
  not remove a holding. A late old-period report cannot overwrite a newer one.
- At each trading month-end, consume all newly visible disclosures, compute
  `AMT = mean(amount, 20, min_periods=1)` and
  `K_ij = sum_f min(H_fi / AMT_i, H_fj / AMT_j)`. Refresh all fund contributions
  using the same month-end AMT even if no new disclosure exists. Each fund produces at most 45 pairs;
  pair aggregation is sparse, symmetric and excludes self edges.
- Convert stock `amount` from thousand CNY to CNY before dividing fund `mkv`
  (CNY). Fund `amount` means share quantity and is **not** stock turnover.
  Units: [Tushare daily](https://tushare.pro/document/2?doc_id=27),
  [Tushare fund portfolio](https://tushare.pro/document/2?doc_id=121).
- Returns use adjusted close (`close * adj_factor`). Compound available daily
  returns over the last 20 sessions, `min_periods=1`; do not bridge missing
  daily prices. A rolling result with no valid daily return is null.
- At month-end, subtract the valid held-stock pool return median to get
  Alpha. `raw_i = sum_j(K_ij * Alpha_j) / count(valid distinct peers)`.
  Peers with no usable 20-day return are excluded from that day's sum and
  denominator; no available peers gives null, not zero.
- Month-end equal-weight regression controls own Alpha and SW L1 fixed effects,
  with an intercept-equivalent grouped demean. No SIZE, extra zscore
  or between-month re-neutralization is used. Replay the final residual cross-section
  until the next trading month-end.
- Initialization reconstructs the last completed trading month-end at or
  before the first target date, never an arbitrary start-date snapshot.
  `lookback.trading_days=52` conservatively covers the prior month-end plus
  its 20-return window; the calculation itself still uses 20 sessions.
  Month-end is confirmed by a next-month trading session in the full calendar,
  not by a truncated batch boundary. No known month-end means null output.
- Final values are keyed by stock code and replayed only for stocks present
  on the output date. Newly listed stocks without a cached value remain null;
  delisted stocks are not emitted. Announcement dates later than the monthly
  anchor are never consumed when reconstructing that anchor.

## FOA Rules

`foa` is deprecated and excluded from default tag selection. Its historical
factor column has been cleared; the following rules remain as a reference.

`foa` combines a half-year ownership change signal and a quarterly overweight
residual. Compute only at completed trading month-ends and hold the **final**
cross-section by stock code between anchors; do not re-neutralize every day.
`lookback.trading_days=32` covers initialization at the previous month-end.
Sparse market inputs must not reduce the daily universe output grid.

- Declare projected `FundBasic` columns `fund_type/invest_type/name`; its source
  is `data/fund_data/basic/fund_basic.parquet`, a current classification snapshot.
  Keep stock/mixed funds, **including enhanced index funds**; exclude passive
  index, ETF/feeder and QDII. Ignore current fund survival status, and count
  each fund/share-class code independently. Declare the existing eight
  `FundPortfolio` columns, `StockDailyBasic.total_mv`, and Barra
  `VOLATILITY/MOMENTUM/SIZE`. No PV anchor or industry exposure is required.
- Select the latest common visible quarterly report period, then each fund's
  latest disclosure for that period, taking the ten largest valid SH/SZ stock
  holdings by `mkv`. Half-year full holdings use the confirmed source heuristic:
  June 30 reports announced on/after August 1, December 31 reports on/after
  February 1 next year. Holding count does not determine report type.
- For report period `p`, use market caps from the last open date at/before `p`.
  `FOP_i = (H_i / sum(H)) / (MV_i / sum(MV)) - 1`; both normalized denominators
  use stocks with valid positive market caps from the legal SH/SZ universe.
  An unheld stock with a valid cap has FOP=-1. Fund `mkv` and market cap units
  cancel within their separately normalized weights.
- Half-year FOC uses the latest visible half-year period and its immediately
  preceding half-year. Only funds with valid full holdings in **both** periods
  contribute to either aggregate. `FOC=(1+FOP_now)/(1+FOP_old)-1`; missing prior
  holdings or a zero prior ownership weight gives null, not zero.
- Equal-weight OLS with intercept residualizes quarterly FOP against
  `VOLATILITY`, `MOMENTUM`, `SIZE`; **no industry neutralization**. Separately
  cross-sectionally zscore FOC and quarterly residuals, then average them.
  Both standardized components must be valid; no extra final neutralization.
- Filter nonstandard codes/BJ. Exact duplicates contribute once; matching
  original numeric fields permit `mkv` rounding differences up to 0.5, using
  their maximum deterministically. Larger differences or other numeric
  conflicts invalidate the whole fund disclosure and clear its old contribution.
  Market and holdings aggregation use stable ordering for batch reproducibility.
- State retains only eligible codes, current quarterly snapshots, two half-year
  snapshots, at most three report-end market-cap maps, and the current final
  cross-section. Historical sources bootstrap one announcement year at a time,
  then release; future announcements never enter the selected monthly anchor.

## Run And Tags

Both fund-holdings factors below are deprecated; do not include them in production.

`foa` retains `KYZQ, alternative, deprecated` (not `fundamental`).
`traction20d` retains `KYZQ, alternative, cs_network, deprecated`.
`mainbz_mom_resvol` additionally has `alternative`; its existing fundamental
tag and calculation are unchanged. Fund-holdings factors are excluded from the `fundamental` tag selection.
