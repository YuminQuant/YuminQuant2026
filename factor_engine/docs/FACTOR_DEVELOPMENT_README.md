# Factor Development README

This guide is for adding Rust factors to YuminQuant. The main rule is: one formal factor per `.rs` file, precise data dependencies, factor formulas in factor files, and reusable data/math helpers in `common` or `operators`.

## 1. Ordinary Daily Factor

Create a stock daily factor file:

```text
factor_engine/src/factor/chn_stock/daily/my_factor.rs
```

Minimal shape:

```rust
use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::pool::DataPool;
use crate::factor::Factor;
use crate::operators::time_series::ts_mean::ts_mean;
use crate::Result;

pub struct MyFactor;

pub fn create() -> Box<dyn Factor> {
    Box::new(MyFactor)
}

impl Factor for MyFactor {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: "my_factor".to_string(),
            name: "My Factor".to_string(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: 1,
            tags: ["research", "daily"].into_iter().map(str::to_string).collect(),
            description: "20-day mean close demo factor.".to_string(),
            dependencies: vec![DataRequest::new(DatasetId::StockDailyPv, &["close"])],
            lookback: Lookback { trading_days: 19 },
            aliases: Vec::new(),
            intraday_raw_dependencies: Vec::new(),
        }
    }

    fn compute(&self, _context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let close = panel.column("close")?;
        let factor = close.ts(|values| ts_mean(values, 20, 1))?;
        Ok(factor.to_factor_series(self.spec()))
    }
}
```

`build.rs` discovers factor files automatically. After adding or editing `spec()`, run:

```powershell
cargo run --release --manifest-path factor_engine\Cargo.toml -- metadata
cargo run --release --manifest-path factor_engine\Cargo.toml -- plan --asset stock --frequency daily --start-date 20260424 --end-date 20260424 --factors my_factor
cargo run --release --manifest-path factor_engine\Cargo.toml -- run --asset stock --frequency daily --start-date 20260424 --end-date 20260424 --factors my_factor --profile
```

## 2. Data Dependencies

Every input column must be declared in `FactorSpec.dependencies`. The engine merges dependencies per factor batch and reads only needed files and columns.

Common datasets:

```text
DatasetId::StockDailyPv           open, high, low, close, pre_close, vol, amount
DatasetId::StockDailyBasic        pe, pe_ttm, pb, total_mv, circ_mv, turnover_rate_f
DatasetId::StockAdjFactor         adj_factor
DatasetId::StockDailyLimit        up_limit, down_limit
DatasetId::StockSwClassification  l1_code, l2_code, l3_code
DatasetId::StockCiClassification  l1_code, l2_code, l3_code
DataRequest::index_daily(...)     index close/pre_close etc.
```

### 2.Sparse Date Loading

By default, `DataRequest::new(...)` reads the factor's own dense `context.load_dates`. For event-driven factors or factors that need month-end, week-end, fixed-checkpoint, or any custom sample dates, compute those dates inside `requirements_for_context(context)` and pass them directly to `DataRequest::explicit_dates(...)`.

Recommended pattern:

```rust
impl Factor for MyFactor {
    fn requirements_for_context(&self, context: &FactorContext) -> Vec<DataRequest> {
        let dates = my_custom_dates(context);
        vec![DataRequest::explicit_dates(
            DatasetId::StockDailyPv,
            &["close"],
            dates,
        )]
    }
}
```

For ROIC-WACC-style factors, the provider computes `target_dates + recent week-end dates` and passes that vector to `explicit_dates`. If a future factor needs month ends, quarter ends, or other event dates, do not add a new constructor; just change the local date generator.

Notes:

- `explicit_dates` sorts and deduplicates dates. If the factor must output daily rows, include `context.target_dates` in the vector.
- Requests for the same dataset are merged by columns and date union at the physical IO layer.
- At compute time, each provider receives a request-scoped `DataPool` view; dates requested by other providers do not appear in this provider's `DailyPanel` or daily raw table.
- `FactorSpec.lookback.trading_days` still builds the factor-local context window; it no longer means every dependency must be read over the whole window.
- The default `requirements_for_context()` resolves ordinary dependencies into explicit dates for that factor, so another factor's long lookback does not pollute this factor's read window.

When adding a new dataset, update in this order:

1. Add `DatasetId` or a parameterized `DataRequest`.
2. Add path rules in `DataCatalog`.
3. Add loader support in `MarketDataLoader`.
4. Add `DataPool` panel caching if it is a daily fact table.
5. Add path/read tests.

## 3. DailyPanel Expressions

`DailyPanel` is the aligned `date x instrument` view used by daily factors.

```rust
let panel = data.daily_panel(DatasetId::StockDailyPv)?;
let close = panel.column("close")?;
let open = panel.column("open")?;

let ret_1d = close.zip_binary(&open, |c, o| {
    if o > 0.0 { Some(c / o - 1.0) } else { None }
})?;
let ranked = ret_1d.cs(|values| cs_pctrank(values, true))?;
```

When another daily table shares `trade_date + ts_code` but has no cached panel:

```rust
let adj = panel.column_from_table(data.daily(DatasetId::StockAdjFactor)?, "adj_factor")?;
let adj_close = panel.column("close")?.zip_binary(&adj, |close, factor| Some(close * factor))?;
```

## 4. Minute Raw + Daily Postprocess

Minute-derived daily factors should use a two-layer design: a thin formal factor wrapper plus a reusable common helper.

```text
formal factor .rs
  -> common helper
  -> raw_spec()
  -> minute_compute_many()
  -> raw cache
  -> compute() daily postprocess
```

Raw cache path:

```text
data/factors/_cache/intraday_daily/chn_stock/{year}/{trade_date}.parquet
```

### 4.Real Example: flash_crash_prob_v

The formal factor file for `flash_crash_prob_v` is intentionally thin; it only declares identity and formula kind:

```rust
use crate::factor::common::xyzq_vshape_structure::XyzqVshapeFactorKind;

crate::define_xyzq_vshape_structure_factor!(
    StockDailyFlashCrashProbV,
    "flash_crash_prob_v",
    "flashCrashProbV",
    "flashCrashProbV",
    XyzqVshapeFactorKind::FlashCrashProbV
);
```

The heavy logic lives in `factor/common/xyzq_vshape_structure.rs`. This pattern is preferred when a family of factors shares one minute scan and intermediate statistics.

### 4.Raw IDs And Raw Spec

First define the daily raw columns to be materialized:

```rust
pub const MINV_RAW_ID: &str = "daily_minv";
pub const NEGV_MEAN_RAW_ID: &str = "daily_negv_mean";
```

Then declare which minute columns the raw provider needs, and whether it needs cross-day input:

```rust
const RAW_WINDOW_DAYS: usize = 1;

pub fn raw_spec(raw_id: &str) -> IntradayDailyRawSpec {
    stock_minute_raw_spec(raw_id, RAW_VERSION, &["close", "vol"], RAW_WINDOW_DAYS)
}
```

`window_days = 1` means the raw formula only needs the current day's minute file. Increase it, or use a stateful provider, only when the formula truly needs cross-day continuity.

### 4.Formal Factors Declare Raw Dependencies

Formal factors declare required daily raw columns through `FactorSpec.intraday_raw_dependencies`. `flash_crash_prob_v` consumes `daily_minv` and `daily_negv_mean`:

```rust
let intraday_raw_dependencies = match def.kind {
    XyzqVshapeFactorKind::FlashCrashProbV => vec![
        IntradayDailyRawRequest::new(MINV_RAW_ID, SHARED_RAW_LOOKBACK),
        IntradayDailyRawRequest::new(NEGV_MEAN_RAW_ID, SHARED_RAW_LOOKBACK),
    ],
    _ => vec![],
};
```

`SHARED_RAW_LOOKBACK` controls how many days of materialized raw the final `compute()` needs. It is not the same thing as how many minute files the raw formula reads.

### 4.Materializing Multiple Raw Columns

If several raw columns share one minute scan, implement `minute_compute_many()` rather than repeating minute IO per raw.

In the formal factor's `impl Factor`, tell the engine three things explicitly:

```rust
impl Factor for StockDailyNegvMean {
    fn spec(&self) -> FactorSpec {
        xyzq_vshape_structure::factor_spec(DEF)
    }

    // 1. Declare the raw columns this family can produce.
    // 1. Which raw columns this family can materialize.
    fn intraday_raw_specs(&self) -> Vec<IntradayDailyRawSpec> {
        xyzq_vshape_structure::raw_specs()
    }

    // 2. Raw columns with the same provider key are scheduled together.
    // 2. Raw columns with the same provider key are scheduled together.
    fn intraday_raw_provider_key(&self, _raw_id: &str) -> String {
        "xyzq_vshape_structure_provider".to_string()
    }

    // 3. Read minute data once and return multiple raw series.
    // 3. Read minute data once and return multiple raw series.
    fn minute_compute_many(
        &self,
        raw_ids: &[String],
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<IntradayDailyRawSeries>> {
        xyzq_vshape_structure::minute_compute_many(raw_ids, context, data)
    }

    fn compute(&self, _context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        xyzq_vshape_structure::compute_factor(DEF, data)
    }
}
```

The key method is `intraday_raw_provider_key()`. Raw columns with the same provider key are materialized in one provider batch. If keys differ, the engine may schedule them separately even if the formula could share one minute scan.

Use `minute_compute()` for a single independent raw. Use `minute_compute_many()` when a family of raw columns shares intermediate results. For example, the V-shape provider computes `negv_mean`, `negv_max`, `negvwgt_mean`, `negvwgt_max`, and `daily_minv` in one pass.

The common helper then implements the actual multi-raw materialization:

```rust
pub fn minute_compute_many(
    raw_ids: &[String],
    context: &FactorContext,
    data: &DataPool,
) -> Result<Vec<IntradayDailyRawSeries>> {
    let requested = raw_ids
        .iter()
        .map(String::as_str)
        .filter(|raw_id| all_raw_ids().contains(raw_id))
        .collect::<BTreeSet<_>>();

    let mut values = all_raw_ids()
        .iter()
        .map(|raw_id| (*raw_id, Vec::<FactorValue>::new()))
        .collect::<BTreeMap<_, _>>();

    for trade_date in &context.target_dates {
        let Some(table) = data.minute(DatasetId::StockMinute1m, *trade_date) else {
            continue;
        };
        // 1. group by ts_code
        // 2. sort by trade_time
        // 3. compute all sibling raw from the same minute points
        // 4. push only requested raw columns
    }

    Ok(output_requested_series(values, requested))
}
```

In production code, `push_requested()` writes only selected raw columns. One provider can serve a family of factors without materializing unused sibling raw:

```rust
fn push_requested(
    values: &mut BTreeMap<&'static str, Vec<FactorValue>>,
    requested: &BTreeSet<&str>,
    raw_id: &'static str,
    key: &FactorRowKey,
    value: Option<f64>,
) {
    if requested.contains(raw_id) {
        values.entry(raw_id).or_default().push(FactorValue {
            key: key.clone(),
            value,
        });
    }
}
```

### 4.5 Requested raw and deprecated factors

Rules for requested raw columns

- The scheduler passes only active factor raw requirements into a provider. Deprecated factors are excluded from broad selections such as `--all-factors` and `--tags`.
- The `raw_ids` argument is the exact raw set requested for this materialization. Multi-raw providers must compute from this set, not from every sibling raw in the family.
- Shared setup is allowed, for example minute returns, 5-minute bars, or a 20-day state matrix. Concrete metric branches must still be guarded by `requested.contains(raw_id)` or `requested.contains_any([...])`.
- Raw columns used only by deprecated factors should not be computed, written to `_cache/intraday_daily`, or consumed by final `compute()`. If an active factor reuses the same raw id, that raw remains active.
- Prefer `RequestedRawIds` for new multi-raw providers so requested filtering has one consistent shape.

Typical pattern:

```rust
let known = all_raw_ids();
let requested = RequestedRawIds::new(raw_ids, &known);
if requested.is_empty() {
    return Ok(Vec::new());
}

let need_tail = requested.contains_any(&[VAR95_RAW_ID, CVAR95_RAW_ID]);
if need_tail {
    // compute only the requested tail metrics
}
```

You can run the whole sibling family in one batch:

```powershell
cargo run --release --manifest-path factor_engine\Cargo.toml -- run --asset stock --frequency daily --start-date 20260424 --end-date 20260424 --factors negv_mean,negv_max,negvwgt_mean,negvwgt_max,flash_crash_prob_v --profile --refresh-minute-cache
```

### 4.Daily Compute Consumes Raw

The final factor compute should consume daily raw panels, not minute files:

```rust
fn compute_flash_crash_prob_v(data: &DataPool) -> Result<PanelColumn> {
    let panel = data.intraday_daily_raw_panel(MINV_RAW_ID)?;
    let minv = panel.column(MINV_RAW_ID)?;
    let negv_mean = panel.column(NEGV_MEAN_RAW_ID)?;

    let mean_prior_minv = minv.ts(|values| ts_mean(values, 21, 1))?;
    let lambda = mean_prior_minv.map_values(|value| clean(value).and_then(|v| {
        if v > f64::EPSILON { Some(1.0 / v) } else { None }
    }));

    let threshold = negv_mean.cs(|values| {
        let mut valid = values.iter().filter_map(|value| clean(*value)).collect::<Vec<_>>();
        let q75 = quantile_linear(&mut valid, 0.75);
        vec![q75; values.len()]
    })?;

    let flash_raw = lambda.zip_binary(&threshold, |lambda, threshold| {
        Some((-lambda * threshold).exp())
    })?;
    let smoothed = flash_raw.ts(|values| ts_mean(values, 20, 1))?;
    let ranked = smoothed.cs(|values| cs_pctrank(values, true))?;
    neutralize_size_sector(&ranked, panel, data)
}
```

Production code should handle `None`, non-finite values, and zero denominators carefully; the snippet above focuses on data flow.

### 4.Minute Factor Checklist

- Use `window_days = 1` for same-day minute raw.
- Use `minute_compute_many()` and a shared provider key when sibling raw columns share one scan.
- Guard each concrete sibling raw metric with `RequestedRawIds`; deprecated-only raw should not be computed.
- Prefer additive daily raw for cross-day formulas; use stateful providers only when additive raw is not suitable.
- Rerun with `--refresh-minute-cache` after raw formula, raw id, or raw version changes.
- If historical raw names no longer match exact semantics, document the semantic change in tests or comments.

## 5. Cross-Day Stateful Raw

Use a stateful provider when the formula needs cross-day continuity but should not persist large minute-level intermediate columns. Typical examples:

- A five-session, five-minute salience factor keeps the latest five sessions of aggregated five-minute returns and salience in state.
- A five-minute additive liquidity raw keeps only the previous session's final five-minute Amihud value to compute the next session's first `ΔAmihud`.

Stateful provider rules:

- Keep only the state needed for the next session.
- Load minute data for one session and release it when that session finishes.
- Use warmup dates before the first target solely to initialize state.
- Keep changed raw versions or IDs separate from older caches.

## 6. Postprocess And Neutralization

Postprocess should be explicit in the factor formula. Common choices:

```text
ts_mean(raw, window, min_periods)
cs_zscore
cs_pctrank
SIZE + SW level-1 sector neutralization
20d return + SIZE + SW level-1 sector neutralization
```

Note: backtest CLI `sector` means Shenwan level-1 sector. In factor code, state clearly whether Shenwan or CITIC classification is used.

## 7. Deprecated Tags And Column Removal

For historical repairs, `run/plan --factors id1,id2 --include-deprecated` explicitly allows the named deprecated factors. This option requires explicit IDs and is incompatible with `--tags`. It leaves metadata tags and backtest selection rules intact.

Do not delete old factor source files just to retire them. Add the `deprecated` tag so broad selections skip them.

Remove historical columns from factor parquet or external alpha roots:

```powershell
python scripts\remove_factor_columns.py --start-date 20110101 --end-date 20260424 --columns WQAlpha007,WQAlpha021 --dry-run
python scripts\remove_factor_columns.py --start-date 20110101 --end-date 20260424 --columns WQAlpha007,WQAlpha021

python scripts\remove_factor_columns.py --factor-root data\models --start-date 20110101 --end-date 20260424 --columns ml_alpha_lstm --dry-run
python scripts\remove_factor_columns.py --factor-root data\models --start-date 20110101 --end-date 20260424 --columns ml_alpha_lstm
```

HDFS removal is separate from local cleanup. The deployment supplies authentication,
`YQ_HDFS_CONFIG`, artifact mounts and an artifact-backend registration callable.
An explicit mounted absolute root and columns are required; there is no local fallback.

```bash
python -B scripts/remove_factor_columns.py \
  --backend hdfs --hdfs-bootstrap deployment.module:register_backend \
  --factor-root /mounted/project/data/factors/stock/daily \
  --start-date 20110101 --end-date 20260424 --columns factor_a,factor_b \
  --workers 50 --io-requests-per-second 1000 --batch-rows 1024 --dry-run
```

The backend must provide distributed locks and same-filesystem atomic overwrite.
Only retained columns are read, in bounded batches. Closed Snappy temp files are
validated before replacement; old files are never deleted first. Both manual and ML
partitions are inspected. Limits are 50 concurrent files and 1000 filesystem calls/s,
not guaranteed throughput or a network-packet limit. Unaffected files are not rewritten.
Each file commits independently, so an interrupted run can be resumed safely.

## 8. Validation Checklist

Embedded Rust tests have been removed. Use temporary formula/alignment checks
during development and clean them up afterwards; compilation and small-scope
manual validation remain part of the workflow.

```powershell
cargo fmt --manifest-path factor_engine\Cargo.toml
cargo check --release --all-targets --manifest-path factor_engine\Cargo.toml
cargo run --release --manifest-path factor_engine\Cargo.toml -- metadata
cargo run --release --manifest-path factor_engine\Cargo.toml -- run --asset stock --frequency daily --start-date 20260424 --end-date 20260424 --factors your_factor --profile
```

Common issues:

- `missing required column ts_code` usually indicates a schema or input path mismatch.
- Refresh stale metadata with `metadata` after adding or renaming a factor.
- For all-null output, check lookback, input dates, sector classification and PIT data availability.
- Refresh cached raw values with `--refresh-minute-cache` after changing a raw formula.
- A label without future inputs may skip the target date. Factors generally still write null values.
