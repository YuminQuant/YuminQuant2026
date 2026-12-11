# Financial Factor Development

This document defines the current point-in-time financial, main-business,
dividend, and analyst event workflow used by `factor_engine`.

## Validation Policy

Embedded Rust test modules and test-only helpers have been removed from
`factor_engine`. Use temporary checks during development when needed, then remove
their source and artifacts after verification. Compilation is not a substitute
for checking formulas, PIT visibility and batch alignment.

## Shared Query Performance

### Analyst Missing Values

All 51 registered analyst outputs are active, including the formerly deprecated
24 outputs. This does not reactivate non-analyst comparable-value components.
Missing-value policy is explicit in each factor/provider, not an engine-wide
output transform. Existing financial zero operands, dividend-zero conventions,
PIT actual/forecast priorities and CAGR-to-financial-growth fallback are retained.

For a single industry/SIZE residual, fill missing raw signals with residual zero
only for finite SIZE and an industry supported by the fit. A missing industry or
failed fit stays null. For composites, fill EACH component BEFORE combination:
HTZQ standardized residual components, CGVA's three score columns, DFZQ annual
FOM scores, rolled EP valuations and ROE residuals. Use the component's actual
industry mean where its transformations do not guarantee a zero industry mean.
Do not replace a still-missing composite with zero after combination. Existing
nonmissing-mean conventions for DFZQ fiscal-year averages remain unchanged.
Monthly outputs fill at the month-end anchor and hold the final snapshot.
Daily outputs fill daily; exclude BJ and stocks outside the date's universe.
Do not insert these fills into financial sources or PAFR/BET rolling inputs.

For numeric daily inputs consumed exclusively through `data.daily_panel(...)`,
declare `.with_panel_only()` in `requirements_for_context`. The loader builds
the panel and releases the unused row table. A mixed batch retains the row table
if any consumer uses the default request. Panel-only provider views project
requested columns before date slicing and do not expose `data.daily(...)` for
those datasets. Keep PIT sources and classification tables on their normal APIs.
Resolve each input's dates against its own factor context; final neutralization
needs SIZE only on output dates (or the relevant monthly anchors), not the whole
price warmup. Do not shorten the history required by the factor formula.

Align numeric daily sources with
`target.column_from_panel(data.daily_panel(dataset)?, column)`.
Equal date/stock axes share the source values; other grids map by date and stock
code, keeping the target presence mask and output dates. Missing source cells
remain null. Repeated live alignments share weakly cached result arrays; the
cache belongs to the batch panel, not persistent provider state. Date slices
with different axes start a new cache. Do not align these sources by row number.
The factor/label engines consume minute-derived daily row tables into panels
without retaining an unused duplicate row table.

Single-stock LTM dividend queries use a stock row index and preserve source-row summation order. Main-business fingerprints are computed once per immutable index and reused by marker queries. PIT version lookup uses binary search without changing report-type priority or same-day revision ordering. Instrument remapping moves snapshots instead of cloning their payloads; newly added instruments remain empty and removed instruments are released.

### Annual Sources And Routing

Statement annual PIT indexes live with bounded yearly sources and are reused across date batches. Batch contexts compose references and enforce an upper visibility bound; they do not append financial tables or copy report records. Queries retain explicit as-of dates and unchanged report-type/revision priorities. Source eviction releases the index when its last consumer finishes; column changes and file size/mtime changes invalidate the corresponding annual index.

Each stock uses one compact sorted row-index array rather than a tree per report period and report type. Binary searches first locate the `(end_date, report_type)` range, then select the visible disclosure version. Stable sorting preserves original row precedence on exact ties. Deduplicated date arrays release spare capacity; annual index reuse still has a bounded resident-memory cost and must be evaluated separately from batch panel/output memory.

Main-business rows reference yearly sources directly. Analyst consumers use `data.analyst_report_reader()` over shared source-row selections, borrowing strings while retaining necessary numeric/provider working buffers. These two batch views are rebuilt per date batch; their underlying annual tables are reused. Stock routing skips marker queries for unaffected stocks, but checks dividend expiry, source changes, universe reentry and historical-query clocks. Formula, global event schedule, raw replay and downstream cross-sectional semantics remain unchanged.

## Core Rule

Financial/event-style stock factors must not use `StockDailyPv` as an output
panel anchor. Each data family owns its own grid:

- PV factors use the PV panel.
- Minute and intraday factors use their own raw/minute panels.
- Financial, main-business, dividend, and analyst event factors use the stock
  universe panel built from `data/chn_stock_data/info/stock_basic.parquet`.

Never add `DataRequest::new(DatasetId::StockDailyPv, &["close"])` only to get a
daily panel. If a formula genuinely needs prices, returns, turnover, market
value, or other fast data, request the exact dataset and columns and align them
onto the stock universe panel by `(trade_date, ts_code)`.

## Output Panel

Use:

```rust
let panel = data.stock_universe_panel()?;
```

For universe-backed factors, provider context dates retain the complete daily
output/warmup grid. Explicit dependency dates only restrict input reads and
table views; they must not restrict the universe panel. A month-end factor
holding its final cross-section must still return every target trading date.
Validate this through the engine CLI and written files, not only a direct
`Factor::compute` call. Keep PV/minute factors on their own grids.

The panel is built from `stock_basic.parquet` with at least these fields:
`ts_code`, `list_status`, `list_date`, `delist_date`, `exchange`, and `market`.
The current implementation keeps A-share style codes ending in `.SH`, `.SZ`, or
`.BJ`, sorts them by `ts_code`, and marks a row present when:

```text
list_date <= trade_date && (delist_date is null || trade_date <= delist_date)
```

Records whose `ts_code` is not in `stock_basic` do not create output rows.
Legal stocks with missing financial statements, missing SIZE, missing industry,
or missing PV data remain in the output grid and produce `None` unless the
factor explicitly fills missing values.

## PIT Readers

Financial statement consumers should use `DataPool::financial_reader(...)`.
Do not build factor-specific statement maps.

Example:

```rust
let income = data.financial_reader(
    DatasetId::StockIncome,
    ReportTypePreference::income_single_quarter(),
)?;
let balance = data.financial_reader(
    DatasetId::StockBalanceSheet,
    ReportTypePreference::balance_sheet_consolidated(),
)?;
let cashflow = data.financial_reader(
    DatasetId::StockCashFlow,
    ReportTypePreference::income_single_quarter(),
)?;
```

Useful reader helpers:

- `record_for_end_date(ts_code, trade_date, end_date)`: PIT-safe row for a report period.
- `latest_quarter_end_date(ts_code, trade_date)`: latest visible quarter end.
- `ttm_sum(ts_code, trade_date, column)`: latest available four-quarter sum.
- `ttm_sum_for_end_date(ts_code, trade_date, end_date, column)`: TTM sum anchored at a report period.
- `latest_annual_value(...)`, `latest_annual_end_date(...)`, `annual_value_for_end_date(...)`, `annual_values(...)`: annual helpers.

## Report Type

Financial statement rows contain `report_type`.

| Code | Type | Usage |
| --- | --- | --- |
| 1 | Consolidated | Listed-company consolidated statement, default full-period statement. |
| 2 | Single-quarter consolidated | Single-quarter consolidated statement. |
| 3 | Adjusted single-quarter consolidated | Preferred single-quarter income row when available. |
| 4 | Adjusted consolidated | Current-year disclosure of prior-year comparable data. |
| 5 | Pre-adjustment consolidated | Original consolidated row retained after revision. |
| 6-12 | Parent/pre-adjustment variants | Use only when a factor explicitly needs parent-company data. |

Current defaults:

- Income single quarter: `ReportTypePreference::income_single_quarter() = [3, 2]`
- Consolidated balance sheet: `ReportTypePreference::balance_sheet_consolidated() = [1, 4]`
- Generic consolidated: `ReportTypePreference::consolidated() = [1, 4]`

Within the same `ts_code + end_date + report_type`, only rows with
`f_ann_date.or(ann_date) <= trade_date` are visible. Versions are sorted by
`disclosure_date` descending, then `update_flag` descending.

## Dependencies

Analyst-data factors must include the `analyst` tag, including factors consuming
derived `StockConsensus` data or raw `StockAnalystReport`. When combined with PIT
financial statements, include both `analyst` and `fundamental`. Shared providers
must tag individual outputs by their dependencies: an analyst-dependent sibling
does not make every output an analyst factor. Apply this rule to deprecated
outputs as well; it does not change their generation policy.

Factor specs should request only needed value columns. The loader automatically
adds PIT key/version columns such as `ts_code`, `ann_date`, `f_ann_date`,
`end_date`, `report_type`, and `update_flag`.

Example:

```rust
DataRequest::financial_quarters(
    DatasetId::StockIncome,
    &["revenue", "n_income_attr_p"],
    8,
)
```

Any request for financial, dividend, main-business, or analyst datasets causes
`DataPool` to build the stock universe panel from `stock_basic`. You do not need
to request `StockBasic` manually unless the formula itself uses stock-basic
fields such as `list_date`.

## Event Replay

Pure slow financial factors should use `FactorUpdatePolicy::FinancialEventSnapshot`
and `compute_financial_event_snapshot_streaming_on_panel(...)`.

There is no PV-anchor compatibility wrapper. The old API that internally read
`data.daily_panel(DatasetId::StockDailyPv)` has been removed. Callers must pass
the panel explicitly.

Template:

```rust
let panel = data.stock_universe_panel()?;
let schedule = FinancialEventSchedule::from_pit_readers(&[
    income.clone(),
    balance.clone(),
]);

let raw_series = compute_financial_event_snapshot_streaming_on_panel(
    requested_ids,
    context,
    data,
    panel,
    &mut state.final_cache,
    &schedule,
    &requested_specs,
    |ids, event_context, event_data| {
        compute_raw_on_event(ids, event_context, event_data)
    },
)?;
```

The replay cache stores final factor values, not raw financial metrics. On
event dates, compute the full event-date cross-section, including zscore,
regression, peer/network reductions, and neutralization. On non-event dates,
replay the latest final factor cross-section onto the same explicit panel.

## Slow Snapshot Cache

For stock-level slow formulas, prefer provider-state caching:
`InstrumentAlignedSnapshotCache<T>` plus `routed_financial_stock_snapshots_for_date(...)`.
This cache is aligned by `ts_code`, not by raw vector position, so changing
batch order or instrument order does not shift financial values across stocks.

Cache only stock-level slow snapshots. Do not cache daily fast variables:

- price, return, turnover, market value, present universe;
- percentile rank, zscore, regression, neutralization;
- peer/network reductions such as F-Link weighted returns;
- rolling calendar values unless the calendar boundary is part of the marker.

Template:

```rust
#[derive(Clone, Copy, Debug)]
struct SlowSnapshot {
    revenue_ttm: Option<f64>,
    equity_latest: Option<f64>,
}

#[derive(Default)]
struct MyProviderState {
    slow_cache: InstrumentAlignedSnapshotCache<SlowSnapshot>,
}

fn slow_marker(
    ts_code: &str,
    trade_date: i32,
    income: &FinancialPitReader<'_>,
    balance: &FinancialPitReader<'_>,
) -> Option<FinancialEventMarker> {
    let mut builder = FinancialEventMarkerBuilder::new();
    builder.include_reader_latest_ttm(
        FinancialStatementDataset::Income,
        income,
        ts_code,
        trade_date,
    );
    builder.include_reader_latest_annual(
        FinancialStatementDataset::BalanceSheet,
        balance,
        ts_code,
        trade_date,
    );
    builder.build()
}

fn slow_snapshot(
    ts_code: &str,
    trade_date: i32,
    income: &FinancialPitReader<'_>,
    balance: &FinancialPitReader<'_>,
) -> Option<SlowSnapshot> {
    Some(SlowSnapshot {
        revenue_ttm: income.ttm_sum(ts_code, trade_date, "revenue"),
        equity_latest: balance.latest_annual_value(
            ts_code,
            trade_date,
            "total_hldr_eqy_exc_min_int",
        ),
    })
}

let route = FinancialStockEventRoute::new(&[&income, &balance]);
let snapshots = routed_financial_stock_snapshots_for_date(
    panel,
    trade_date,
    &mut state.slow_cache,
    &route,
    |_, _ts_code, offset| !panel.is_present_offset(offset),
    |trade_date, ts_code, _| slow_marker(ts_code, trade_date, &income, &balance),
    |trade_date, ts_code, _| slow_snapshot(ts_code, trade_date, &income, &balance),
);
```

Route declaration

- Declare all statement readers in `FinancialStockEventRoute::new(&[&income, &balance, ...])`; their report-type preferences also apply to routing.
- For dividend-dependent snapshots add `.with_dividend(&dividend)`; for main-business snapshots add `.with_main_business(&mainbz)`. Keep the corresponding synthetic markers too.
- Use `.at_date(historical_date)` when closures query a historical PIT clock. A changing calendar anchor or formula/request mask also needs `.with_key(key)` and a matching marker dependency.
- With no stock event, neither `marker_fn` nor `compute_fn` runs. On source/batch changes markers are revalidated; unchanged markers keep existing snapshots. `skip_fn` still runs each call and clears excluded stocks.
- The lower-level `cached_financial_stock_snapshots_for_date` remains available for formulas whose invalidation cannot be fully declared: it always checks markers. Never use an incomplete route to skip synthetic events.

Callback roles:

- `skip_fn(trade_date, ts_code, offset)`: return `true` for non-present rows or factor-excluded stocks; this clears that stock cache entry.
- `marker_fn(...)`: declare every PIT record and synthetic event that can change the snapshot.
- `compute_fn(...)`: calculate only the stock-level slow snapshot; it runs only when the marker changes.

Marker rules:

- Use record fingerprints, not financial values: `dataset + end_date + disclosure_date + report_type + update_flag`.
- Include every statement chain that can affect the snapshot: latest quarter, YoY quarter, previous quarter, TTM chain, annual chain, etc.
- If the formula depends on non-statement events, add a synthetic marker. Dividend LTM windows are the main example.
- If a marker is missing, do not reuse an old snapshot.

## Fast Data Alignment

When a financial factor genuinely needs a fast dataset, keep the stock universe
panel as the main grid and map the fast column onto it:

```rust
let panel = data.stock_universe_panel()?;
let close = panel.column_from_table(data.daily(DatasetId::StockDailyPv)?, "close")?;
let adj_factor =
    panel.column_from_table(data.daily(DatasetId::StockAdjFactor)?, "adj_factor")?;
```

Missing fast data for legal stocks remains `None`. Cross-sectional regressions
and neutralization should use only rows where raw factor, SIZE, and industry are
all valid; rows outside that intersection stay in the output grid with `None`.

## Update Policies

Declare `FactorUpdatePolicy` explicitly in every factor wrapper/provider. Never
infer update behavior from tags.

- `Daily`: valuation, price, return, turnover, market-cap, and any factor whose signal changes every trading day.
- `FinancialEventSnapshot`: pure slow statement/event factors. Recompute the final cross-section only when financial events occur; replay final values otherwise.
- `FinancialEventStateDailyFast`: mixed slow/fast factors. Update slow state only on events, then recompute fast branches every target date.

Financial event schedules are built from provider-declared event sources.
Statement events use `f_ann_date.or(ann_date)`. Non-trading-day disclosures are
picked up on the next target trading day because the engine checks
`(last_processed_trade_date, current_trade_date]`.

### UP: Event-Driven Model Reuse

`unexpected_profitability` follows `FinancialEventStateDailyFast`:

- Stock snapshots use `InstrumentAlignedSnapshotCache`; raw UP cross-sections use
  `EventDrivenCrossSectionCache`. Final SIZE/industry neutralization remains daily.
- Current and previous-year PIT dividend sums have separate caches. Each refresh
  aggregates the five fiscal years in one scan. Dividend events, year rollover,
  backward replay and the first date of a newly loaded batch invalidate them.
- Rebuild raw UP on current/historical statement events, dividend changes, or
  changes in current/historical present and nonfinancial-industry eligibility.
- Cache each training-quarter model together with its actual ordered training
  outcomes and predictors. Refit only when these inputs differ; cache failed fits
  too. A current-quarter disclosure need not change last year's fitted model.
- Revalidate each batch's first cross-section against the newly loaded panel and
  lag-quarter market caps. Never reuse a positional vector across stock universes.
  Prune models for quarters no longer requested. No cache is persisted to disk.
- This exception applies to event-driven raw model inputs, not arbitrary daily
  regressions: daily price/SIZE-dependent results must not be frozen.

### SUE0 / SUR0: Seasonal Surprise

`sue0` and `sur0` share the DFZQ seasonal-surprise provider. They use PIT
single-quarter `n_income` and `revenue`, respectively. The current YoY difference
is standardized against the eight preceding YoY differences (current observation
excluded), using their mean drift and sample standard deviation. This requires
up to 13 consecutive quarter slots, not 12; require at least eight finite levels
and four valid historical YoY pairs. Current and prior-year levels are mandatory.
Missing quarters are not compacted or filled with zero; negative values are kept.

Only requested outputs are loaded/calculated. Instrument-aligned snapshots include
all 13 quarters and the requested-output mask in the marker. Non-event days reuse
raw snapshots; financial events and presence changes trigger checks. Final SW L1
and SIZE neutralization stays daily. There is no PV anchor or raw disk cache.
This implementation excludes earnings express and uses latest visible PIT revisions,
not a dedicated prior-year comparative field from the current report.

## Missing Values

Default behavior is conservative:

- Missing core financial fields or invalid denominators produce `None`.
- Missing optional add-back fields may be filled only when the factor spec says so.
- Missing SIZE or industry means the stock cannot participate in neutralization and should remain `None` after that step.
- Factor-specific fills must be local and documented in the factor implementation.

Financial similarity factors are a known special case: for present non-BJ
stocks, missing per-metric percentile ranks may be filled with `0` after
ranking, while all-zero vectors are excluded from cosine similarity.

## BJ Stock Rule

The stock universe panel includes `.BJ`; each factor decides whether `.BJ`
participates.

Unless explicitly stated otherwise, financial peer/network factors exclude `.BJ`
stocks from cross-sectional transforms, similarity matrices, regressions, and
final valid outputs.

## Multi-output Providers

When several financial factors share expensive setup, use a multi-output
provider. The engine groups selected factors by `compute_provider_key()` and
calls `compute_many(requested_ids, ...)` once per provider. Wrappers sharing a
provider key must use the same state type and remain requested-aware.

Example layout:

```text
factor/common/financial_similarity.rs
factor/chn_stock/daily/f_momentum_80pec.rs
factor/chn_stock/daily/link_new.rs
```

## Implementation Checklist

1. Declare exact `DataRequest`s. Do not add `StockDailyPv.close` as an anchor.
2. Use `let panel = data.stock_universe_panel()?;` for financial/event stock factors.
3. Use `data.financial_reader(...)`, `data.main_business_reader()`, `data.dividend_reader()`, or `data.analyst_report_reader()` as appropriate.
4. Put stock-level slow snapshots in provider state with `InstrumentAlignedSnapshotCache<T>`.
5. Include every PIT record chain and synthetic event in the marker.
6. Use `compute_financial_event_snapshot_streaming_on_panel(...)` for pure event replay.
7. Align fast datasets onto the stock universe panel with `panel.column_from_table(...)`.
8. Neutralize/regress on valid intersections only; preserve legal out-of-intersection stocks as `None`.
9. Temporarily verify formulas, marker invalidation, batch/order alignment, missing values, and no PV-anchor dependency; remove verification code and artifacts afterwards.

Recommended validation commands:

```powershell
cargo fmt --manifest-path factor_engine\Cargo.toml
cargo check --release --all-targets --manifest-path factor_engine\Cargo.toml
```

## Equity Duration

`equity_duration` outputs negative implied equity duration, then SW level-1 and
Barra SIZE neutralization. Tags include `XYZQ`, `fundamental` and `analyst`.
It uses the stock universe panel, excludes BJ and has no PV dependency.

- Forecast years are strictly the consensus generator's FY0/FY1/FY2, mapped to
  model periods 1/2/3. All three must be finite; no two-period fallback or FY3
  substitution. This factor does not change the generator's fiscal-year mapping
  or its use of PIT actuals when available: FY0 need not be a future calendar year.
- Monetary totals are all wan yuan: consensus `con_np_fy0/1/2`, daily basic
  `total_mv`, and `DividendReader` cash totals already use this unit. Divide PIT
  `total_hldr_eqy_exc_min_int` and four single-quarter `n_income_attr_p` totals
  by 10,000. Rebuild old mixed-unit consensus files before factor production.
- Payout is implemented LTM cash dividends / latest visible parent profit TTM.
  The LTM window includes both endpoints, following the shared dividend reader.
  No dividend records means zero. TTM profit must be positive, and all four
  quarters must exist at the latest visible income anchor; no older-anchor fill.
  Payout is not clipped to one. Negative/non-finite payout is invalid.
- Start with the latest visible parent equity and recursively retain
  `(1-k)*E_i`; current equity and each book value used as an ROE denominator
  must stay positive. Finite negative forecasts are not automatically dropped.
- Terminal residual income is constant from the third forecast year. For N=3,
  the clean-surplus identity reduces value to
  `sum(i=1..N-1, k*E_i/(1+r)^i) + E_N/[r*(1+r)^(N-1)]`.
  Tests compare this numerically with the original book-value residual-income
  formula. The identity avoids cancellation of large book values.
- Solve the resulting cubic using stationary-point partitions and
  bisection. Require exactly one positive root, repricing error <=1e-8 relative
  to market cap, and `r > 0.0001`. No arbitrary root choice or rate clipping.
  Alpha is `[V(r+0.0001)-V(r-0.0001)] / (market_cap*0.0002)`, i.e. negative
  duration. No extra zscore or winsorization is applied.
- Batch-local instrument-aligned caches store only PIT equity/profit snapshots;
  markers include the latest balance record and all four income records.
  Consensus, market cap and LTM dividends update daily. Retain only one day's
  dividend map; do not cache a stock-by-date dividend matrix or reuse future PIT
  state across batches. Missing regression inputs leave legal output rows null.

Compilation check: `cargo check --release --all-targets --manifest-path factor_engine/Cargo.toml`.

## DBZQ J and O

`eps_growth_jump` (alias `J`) and `operating_cash_inflow_surprise` (alias `O`)
are positive-direction, PIT daily factors tagged `DBZQ` and `fundamental`.
Both use stock universe panels, exclude BJ, and subtract the daily SW level-1
industry mean on valid samples. There is no SIZE dependency, Gaussian rank,
winsorization, extra zscore or analyst dependency.

- J uses `StockIncome.n_income_attr_p` single-quarter values divided by
  `StockBalanceSheet.total_share` from the same report quarter (positive shares
  required). Each historical quarter uses its own PIT-visible quarter-end share
  capital, not today's share count. This is an EPS proxy, not weighted-average
  share EPS; stock splits/bonus issues are not adjusted and disclosed `basic_eps`
  is never mixed in.
- For latest disclosed quarter q, `G_q=(EPS_q-EPS_q-4)/abs(EPS_q-4)`;
  near-zero prior EPS is invalid. Fit G_q-4..G_q-1 against 1..4 WITHOUT intercept,
  predict `5*beta`, and output `(G_q-prediction)/sample_std(training residuals)`.
  All nine report quarters q-8..q are required. Negative profits are retained.
- O uses single-quarter `StockCashFlow.c_fr_sale_sg`, not net operating cash.
  The adopted reconstruction assumption is
  `A=notes_receiv+accounts_receiv+prepayment+inventories` from the balance sheet,
  and `delta_A_q=A_q-A_q-1`. All components must be finite, with no zero fill.
- Fit `C_s=alpha+beta*C_s-1+gamma*delta_A_s+epsilon_s` for eight complete
  historical rows s=q-8..q-1, predict q, and divide the current surprise by the
  sample std of the eight training residuals. This requires ten report quarters
  q-9..q. The latest quarter is NEVER in training. Centered/scaled two-column QR
  includes an intercept; rank-deficient fits return null, with no ridge fallback.
- Both use residual sample std (ddof=1), not regression RMSE or residual degrees
  of freedom. Near-zero residual std returns null. Current flow and balance
  records must match the same report quarter and already be PIT-visible; no
  substitution of a previous quarter when the newest balance is not yet visible.
- Independent wrappers declare only their own dependencies and compute only
  their requested factor. A common helper handles event replay and formulas;
  batch-local instrument-aligned snapshots hold raw values between PIT events.
  Markers cover all income/cashflow and balance records in the respective window,
  including historical share revisions. Industry neutralization is applied daily.

Compilation check: `cargo check --release --all-targets --manifest-path factor_engine/Cargo.toml`.

## GDZQ eight-quarter time-series residuals

`gdzq_financial_ts_residual` provides nine independent outputs tagged `GDZQ`
and `fundamental`. Purified RROC is not implemented. Each stock uses the latest
eight consecutive calendar quarters (including the current quarter) with eight
valid Y/X pairs. Both series use within-window population zscore, followed by
OLS with an intercept; the newest in-sample residual is the raw factor. Constant
X or Y returns null; a perfect nonconstant linear fit returns zero.

| Factor ID | Y | X |
| --- | --- | --- |
| `oper_profit_ebit_ts_resid` | `operate_profit` | `n_income + income_tax + int_exp` |
| `oper_profit_gross_profit_ts_resid` | `operate_profit` | `revenue - oper_cost` |
| `oper_profit_cash_collection_ts_resid` | `operate_profit` | `c_fr_sale_sg / revenue` |
| `roe_surplus_reserve_ts_resid` | `4 * n_income_attr_p / average_parent_equity` | `surplus_rese` |
| `oper_margin_surplus_reserve_ts_resid` | `operate_profit / total_revenue` | `surplus_rese` |
| `total_cost_ratio_surplus_reserve_ts_resid` | `total_cogs / total_revenue` | `surplus_rese` |
| `advance_inventory_days_ts_resid` | `adv_receipts` | `90 / inventory_turnover` |
| `cash_sales_inventory_turnover_ts_resid` | `c_fr_sale_sg` | `inventory_turnover` |
| `noninterest_cur_liab_inventory_turnover_ts_resid` | `total_cur_liab - st_borr - non_cur_liab_due_1y - st_bonds_payable - st_fin_payable` | `inventory_turnover` |

- The total-cost-ratio output negates the residual; all others retain its sign.
- Income and cashflow use PIT single-quarter report types `[3,2]`; balances
  use consolidated `[1,4]`. All statements align to the latest visible income
  quarter. No TTM or cumulative flow substitution is used.
- `average_parent_equity=(equity_q+equity_q-1)/2`, where equity is
  `total_hldr_eqy_exc_min_int`. Observed nonpositive equity invalidates ROE.
- `inventory_turnover=oper_cost/((inventories_q+inventories_q-1)/2)`.
  Division requires a finite positive denominator greater than `1e-12`.
- Per user confirmation, every multi-field sum/difference treats missing or
  nonfinite operands as zero unless ALL operands are missing. This also applies
  to the two endpoint averages (still divide by two, not by valid count).
  Standalone fields are not zero-filled. Missing quarterly Y/X pairs do not
  count as valid observations. No other existing factors change their policy.
- NIBCL is an approved reconstructed approximation. Gross profit and inventory
  metrics are reconstructed as above. Advance receipts do not include contract
  liabilities. These are explicit implementations, not claims of exact source
  indicator equivalence.
- Stock-universe panel, no PV anchor, excludes BJ. All outputs receive daily
  SW L1 + Barra SIZE neutralization, with no extra winsorization or zscore.
- Shared `FinancialEventStateDailyFast` provider computes only requested outputs.
  Instrument-aligned state caches raw stock-level time-series residuals, not
  final cross-sectional residuals. Request-set changes invalidate the cache.
  Markers cover all eight flow quarters and up to nine balance quarters,
  including the prior endpoint of the oldest average. First-date refresh in each
  batch handles instrument reordering and backwards date traversal.

Compilation check: `cargo check --release --all-targets --manifest-path factor_engine/Cargo.toml`.

## SWHYZQ abnormal gross profit

`abnormal_gross_profit` has tags `SWHYZQ` and `fundamental`, positive direction:
`(GP_q-GP_q-4*(CashSales_q/CashSales_q-4))/total_assets_q`, with
`GP=revenue-oper_cost` and `CashSales=c_fr_sale_sg`. Income and cashflow use
single-quarter `[3,2]` report types; balance uses consolidated `[1,4]`.

- Raw updates on calendar May 1 (Q1), September 1 (Q2), and November 1 (Q3).
  January-April holds the previous year's Q3. Q4/annual flows never enter.
  On nontrading cutoffs the first following output date uses records visible
  by the calendar cutoff, not records first disclosed after it. No fallback
  quarter is substituted when the prescribed quarter is unavailable.
- Current and prior-year flows and current assets must be PIT-visible at the
  cutoff. Later revisions do not change that period's held raw value. A missing
  operand in GP or the final difference uses zero unless all operands are
  missing. The growth multiplier still requires both cash-sales observations,
  a strictly positive prior cash-sales denominator, and finite arithmetic;
  assets must also be finite and positive (greater than `1e-12`).
- Eight-quarter requests cover the held quarter and its prior-year comparison,
  including January-April batches. Only the two specified flow quarters and
  current balance record enter the snapshot marker.
- Uses stock-universe panel and instrument-aligned raw snapshot cache, no PV
  anchor. Excludes BJ and SW banks (`801780`), non-bank financials (`801790`),
  and legacy financial services (`801190`), accepting `.SI` suffixes.
  Exclusions apply before daily SW L1 + Barra SIZE neutralization. Missing
  industry/SIZE leaves null output. No winsorization or extra zscore.

Compilation check: `cargo check --release --all-targets --manifest-path factor_engine/Cargo.toml`.

## CICC/GDZQ profit trend and residuals

`financial_profit_trend` provides four separate daily PIT outputs:

| ID | Broker tag | Raw definition |
| --- | --- | --- |
| `opmd` | CICC | Current TTM `operate_profit/revenue` minus the previous quarter's TTM ratio |
| `lpnp` | GDZQ | Latest residual of quarterly `n_income` on quarterly `non_oper_income` and `c_paid_to_for_empl` |
| `ocfa` | GDZQ | Latest residual of quarterly `total_cogs` on same-quarter-end `fix_assets` |
| `qpt` | CICC | Growth tercile score plus within-group acceleration zscore |

- All four carry `fundamental`, use stock-universe panels (no PV anchor),
  exclude BJ, and receive daily SW L1 + Barra SIZE neutralization. No additional
  winsorization, Gaussian rank, or final zscore is applied.
- Income/cashflow use single-quarter PIT report types [3,2]; balance uses [1,4].
  The anchor is each stock's latest disclosed income quarter. Preview/express
  reports are not used. OPMD's lag is one fiscal quarter, not one trading day.
- OPMD requires five consecutive quarters to form two complete four-quarter
  TTM sums. Revenue denominators must be finite and positive. Missing quarters
  are not filled with zero.
- LPNP and OCFA require eight complete consecutive Y/X observations. Standardize
  each variable within the window (population standard deviation), regress with
  an intercept, and keep the latest IN-SAMPLE residual without residual-volatility
  scaling. LPNP is a joint two-predictor regression, not sequential residualizing.
  Reorthogonalized QR avoids forming normal equations. Missing/constant variables
  and rank-deficient designs return null; no ridge fallback.
- QPT updates daily using the latest disclosed quarter, NOT monthly and NOT
  against a globally prescribed unreported calendar quarter. Growth is
  `sum(NP_q..NP_q-3)/sum(NP_q-1..NP_q-4)-1`, using `n_income_attr_p`.
  Its denominator is signed; zero/near-zero, nonfinite or incomplete TTM data
  make Growth missing.
- Acceleration is the quadratic coefficient of eight raw single-quarter parent
  profits on time-squared, time, and intercept. It requires all eight values.
  No pre-standardization or amount-unit adjustment is applied to that regression.
  If current acceleration is unavailable, try the previous quarter's eight-value
  window; nine quarters are requested and included in the PIT marker.
- Finite Growth values are sorted into near-equal terciles (ascending, stock-code
  tie break), scored 1/2/3. Missing Growth with available acceleration is forced
  into group 2, outside the tercile sort. Actual zero growth is ranked normally.
  Standardize acceleration within each assigned group; singleton/constant groups
  contribute zero acceleration score. Missing acceleration leaves QPT null.
  Missing a new disclosure alone does not reset Growth; the prior disclosed
  quarter remains the anchor.
- Shared requested-output provider caches stock-level raw metrics, aligned by
  stock code. Financial revisions and listing-presence changes refresh snapshots
  and QPT groups. Daily SIZE/industry neutralization is not cached. Changing the
  request set clears raw cache; first-date refresh makes date/factor batches and
  reordered instruments safe.

Compilation check: `cargo check --release --all-targets --manifest-path factor_engine/Cargo.toml`.

## DFZQ Monthly Analyst Factors

All five outputs in this section are deprecated and excluded from default production.

`dfzq_analyst_monthly` provides `fom_123mean`, `rollingfyroe_resid_12mean`,
`rollingepfy_12mean`, `rollingepfy_12mean_diff3`, and `peg_diff6`.
All five use the stock universe panel, exclude BJ, compute at confirmed trading
month ends, and hold the final cross-section until the next month end. The full
trading calendar, not the last date of a batch, identifies month ends.

- FY1 is the prior calendar year before April 30 and the current calendar year
  from April 30 inclusive. Consensus FY columns are remapped by absolute year,
  using the consensus generator's separate PIT/May-1 FY0 rule. No forward fill
  of missing consensus records is introduced.
- FOM uses distinct annual analyst reports over the preceding 12 calendar months,
  at least three per forecast year. Formal PIT parent net income takes precedence;
  a disclosed but missing actual remains missing. Otherwise average the scores
  of all latest-day reports. Take the nonmissing mean across FY1..3 and sqrt(1+x).
  Neither earnings forecasts nor express announcements are used.
- NP and market value are both in ten-thousand yuan; divide actual financial NP
  by 10000. Consensus ROE and `dv_ttm` are percentages, divided by 100 for models.
  ROE TTM uses parent NP TTM divided by average positive parent equity at q/q-4.
  ROE change compares this value with q-4; asset growth uses the same report period.
  RET60 uses 61 adjusted closing prices' endpoint positions (60 trading intervals).
- ROE's eight controls are ln(MV), 1/pb, ROE TTM, asset YoY, ROE YoY change,
  dividend yield, adjusted RET60, and min(ROE,0), with SW L1 fixed effects.
  Complete-case OLS removes redundant control directions without adding ridge.
- Rolling weights are (1-m/12,m/12). Missing nonzero-weight inputs invalidate
  that roll; a zero-weight missing input is ignored. Average the valid FY1/FY2
  rolls. Three/six-month differences compare raw historical month ends with
  their own PIT annual mappings, not today's forecasts or neutralized outputs.
- PEG uses decimal sqrt(FY2 NP/abs(actual FY0 NP))-1. Zero denominators and invalid
  square roots are null; negative PE/growth are retained. The final PEG difference
  is negated. An available formal FY1 actual replaces its consensus prediction.
- Final processing: linearly interpolated quartiles, 1.5-IQR clipping, SW L1/SIZE
  neutralization, missing-raw zero-residual fill only for supported exposures,
  then cross-sectional zscore. Failed fits or missing exposures remain null.
- Requests are output-specific. Consensus/basic/SIZE use only possible month-end
  dates (day >=22); raw return prices are requested only for ROE. Numeric working
  arrays hold selected month ends, output rows only target dates, and held state
  is keyed by stock code. FOM indexes only its required report-date window; the
  existing loader's annual source cache is still shared, not replaced here.

Embedded tests and fixtures for these outputs, FOM, analyst coverage and FOA have
been removed. Archived factor implementations and their deprecated tags remain.

## CICC C_CAFR and Analyst Revision Windows

`c_cafr` uses analyst report details, not the derived consensus table. It carries
`CICC` and `analyst` tags and does not require financial statement PIT inputs.
Compute at confirmed trading month ends, neutralize with SW L1 + Barra SIZE,
then hold the FINAL cross-section daily until the next month end. No winsorization,
missing-value fill or extra zscore is applied. Exclude BJ and invalid stock codes;
use the stock universe panel, without a PV anchor.

- Match institution (`org_name`), stock and absolute annual forecast year equal
  to the month-end calendar year. Deduplicate stock/date/org/author/title/year,
  retaining the last finite source value, and average distinct same-day forecasts
  before comparing with the strictly previous valid dated forecast.
- New revisions must be in `(anchor - 6 calendar months, anchor]`; the previous
  forecast must be in `(anchor - 12 calendar months, anchor]`. The recent-event
  window and the pairing window are separate. Retain negative predictions and
  zero revisions; use the profit AMOUNT difference, without clipping or scaling.
- Revision weights are `0.5^(calendar age / 90) * N_org`, where `N_org` counts
  deduplicated reports over the last 12 calendar months across legal non-BJ stocks,
  regardless of forecast year or valid predicted profit. Count multi-year rows of
  the same report once. Divide the weighted mean by the UNWEIGHTED population
  standard deviation of revisions; require at least two events and positive std.
- Multiply by `max(0, 1 - age_latest_nonzero_revision / 180)`. Zero revisions
  participate in the mean/std but do not refresh this penalty clock.
- Build one compact report-count/revision index per batch from projected shared
  annual source rows. Month-end queries bound all report dates to their own anchor;
  later reports must not affect an earlier cross-section. State holds only final
  stock-code-keyed values and dates; do not retain full report sources in state.

`pafr` and `pafr_zscore` remain deprecated. Their new revision window is still
`(T - 90 calendar days, T]`, but the previous forecast may now be anywhere in
`(T - 12 calendar months, T]`. All other definitions remain unchanged. Price
lookback is 270 trading sessions for PAFR and 522 for its 252-session historical
zscore, ensuring between-report excess returns cover the wider pairing window.
The benchmark cache is evicted using the pairing boundary, not the recent-event
boundary. Neither change automatically regenerates historical factor files.

Compilation check: `cargo check --release --all-targets --manifest-path factor_engine/Cargo.toml`.
