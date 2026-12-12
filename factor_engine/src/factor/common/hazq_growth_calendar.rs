use std::any::Any;
use std::collections::{BTreeMap, HashMap};

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::{DataPool, Table};
use crate::error::{err, Result};
use crate::factor::{Factor, FactorUpdatePolicy};
use crate::operators::{cs_neutralize_regression, cs_winsorize_quantile, cs_zscore};

use super::financial::{add_months, previous_quarter_end_date};
use super::hazq_monthly_inputs::{positive, Columns, Flow, Market};
use super::stock_daily_ops::is_bj_stock;
use super::{ClassificationLevel, ClassificationMap, DailyPanel};

const NP: &str = "n_income_attr_p";
const OP: &str = "operate_profit";
const YEARS: i32 = 3;
const HOLD_LOOKBACK: usize = 32;
type Column = Vec<Option<f64>>;
type Legs = [Option<f64>; 4];

#[derive(Clone, Copy, PartialEq)]
pub enum GrowthCalendar {
    Fixed,
    Rolling,
}

impl GrowthCalendar {
    fn id(self) -> &'static str {
        match self {
            Self::Fixed => "growth_cal_lhn",
            Self::Rolling => "growth_cal_roll",
        }
    }
}

impl Factor for GrowthCalendar {
    fn spec(&self) -> FactorSpec {
        use DatasetId::*;
        let rolling = *self == Self::Rolling;
        // Income partitions are relative to the target start, not the first warmup date.
        let mut dependencies = vec![
            DataRequest::financial_quarters(StockIncome, &[NP, OP], if rolling { 32 } else { 20 }),
            DataRequest::financial_quarters(
                StockEarningsExpress,
                &["end_date", "update_flag", "n_income", OP],
                4,
            ),
            DataRequest::financial_quarters(
                StockEarningsForecast,
                &[
                    "end_date",
                    "update_flag",
                    "net_profit_min",
                    "net_profit_max",
                ],
                4,
            ),
            DataRequest::new(StockDailyBasic, &["total_mv"]).with_panel_only(),
            DataRequest::new(StockSwClassification, &["l1_code"]),
        ];
        if rolling {
            dependencies.push(DataRequest::new(StockDailyPv, &["open", "close"]).with_panel_only());
            dependencies.push(DataRequest::new(StockAdjFactor, &["adj_factor"]).with_panel_only());
        }
        let rule = if rolling {
            "Select the best positive top-decile return increment vs neutral over the last three matching calendar months (one per prior year). Adjusted first open to last close, equal weight. Ties or incomplete history: neutral."
        } else {
            "High base in January and June; low base in February, September and November; neutral otherwise."
        };
        let description = format!(
            "Month-end PIT, held daily. Quarterly parent and operating profit YoY (absolute base); \
             formal over express (n_income proxy) over two-sided forecast midpoint for parent. \
             Strip low base from growth using formal YTD YoY and TTM level vs preceding three fiscal years (min two). \
             SW L1 and log market cap, 1/99 winsorization before regression. Exclude BJ. Next holding month: {rule}"
        );
        FactorSpec {
            id: self.id().into(),
            aliases: vec![self.id().to_ascii_uppercase()],
            name: if rolling {
                "Rolling Growth Calendar"
            } else {
                "Fixed Growth Calendar"
            }
            .into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: [
                "HAZQ",
                "fundamental",
                "growth",
                "calendar",
                "monthly_update",
                "pit",
                "neutralize",
                "sector",
                "size",
                "daily",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            description,
            dependencies,
            intraday_raw_dependencies: vec![],
            lookback: Lookback {
                trading_days: HOLD_LOOKBACK + if rolling { YEARS as usize * 255 } else { 0 },
            },
        }
    }

    fn requirements_for_context(&self, context: &FactorContext) -> Vec<DataRequest> {
        let mut ends = Vec::new();
        let mut prices = Vec::new();
        for w in context.load_dates.windows(2) {
            if w[0] / 100 != w[1] / 100 {
                ends.push(w[0]);
                prices.extend_from_slice(w);
            }
        }
        // Only the full trading calendar can confirm a batch's last date as month-end.
        ends.extend(context.load_dates.last().copied());
        prices.extend(context.load_dates.last().copied());
        self.spec()
            .dependencies
            .into_iter()
            .map(|r| match r.dataset {
                DatasetId::StockDailyBasic => r.with_explicit_dates(ends.clone()),
                DatasetId::StockDailyPv | DatasetId::StockAdjFactor => {
                    r.with_explicit_dates(prices.clone())
                }
                _ => r,
            })
            .collect()
    }
    fn compute_provider_key(&self) -> String {
        "stock|daily|hazq_growth_calendar".into()
    }
    fn update_policy(&self) -> FactorUpdatePolicy {
        FactorUpdatePolicy::FinancialEventStateDailyFast
    }
    fn initial_compute_state(&self, _: &[String]) -> Box<dyn Any + Send> {
        Box::<State>::default()
    }
    fn warmup_with_state(&self, state: &(dyn Any + Send), start: i32) -> Option<usize> {
        state
            .downcast_ref::<State>()?
            .can_continue(start)
            .then_some(HOLD_LOOKBACK)
    }
    fn compute(&self, ctx: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        compute(&[*self], ctx, data, &mut State::default())?
            .pop()
            .ok_or_else(|| err("missing growth calendar output"))
    }
    fn compute_many(
        &self,
        ids: &[String],
        ctx: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<FactorSeries>> {
        self.compute_many_stateful(ids, ctx, data, &mut State::default())
    }
    fn compute_many_stateful(
        &self,
        ids: &[String],
        ctx: &FactorContext,
        data: &DataPool,
        state: &mut (dyn Any + Send),
    ) -> Result<Vec<FactorSeries>> {
        let outputs: Vec<_> = ids
            .iter()
            .filter_map(|id| {
                [Self::Fixed, Self::Rolling]
                    .into_iter()
                    .find(|o| o.id() == id)
            })
            .collect();
        compute(
            &outputs,
            ctx,
            data,
            state
                .downcast_mut()
                .ok_or_else(|| err("growth calendar state mismatch"))?,
        )
    }
}

#[derive(Clone, Copy)]
struct Release {
    date: i32,
    end: i32,
    express: bool,
    revision: i64,
    values: [Option<f64>; 2],
}

type Releases<'a> = HashMap<&'a str, Vec<Release>>;

fn index_releases<'a>(out: &mut Releases<'a>, table: &'a Table, express: bool) -> Result<()> {
    let codes = table.required_utf8("ts_code")?;
    let dates = table.required_i32_date_cast("ann_date")?;
    let periods = table.required_i32_date_cast("end_date")?;
    let revisions = table.required_i64_cast("update_flag")?;
    let (a, b) = if express {
        ("n_income", OP)
    } else {
        ("net_profit_min", "net_profit_max")
    };
    let a = table.required_f64_cast(a)?;
    let b = table.required_f64_cast(b)?;
    for i in 0..table.len {
        let (Some(code), Some(date), Some(end)) = (codes[i].as_deref(), dates[i], periods[i])
        else {
            continue;
        };
        if is_bj_stock(code) || date <= 0 || previous_quarter_end_date(end).is_none() {
            continue;
        }
        let values = if express {
            [a[i], b[i]].map(|v| v.filter(|x| x.is_finite()))
        } else {
            let mid = a[i]
                .zip(b[i])
                .filter(|(lo, hi)| lo <= hi)
                .map(|(lo, hi)| (lo + hi) * 0.5 * 10_000.0)
                .filter(|v| v.is_finite());
            [mid, None]
        };
        out.entry(code).or_default().push(Release {
            date,
            end,
            express,
            revision: revisions[i].unwrap_or(0),
            values,
        });
    }
    Ok(())
}

fn growth(current: f64, prior: f64) -> Option<f64> {
    let change = (current - prior) / positive(prior.abs())?;
    change.is_finite().then_some(change)
}

fn fiscal_quarter(date: i32) -> i32 {
    date / 10000 * 10000 + [331, 630, 930, 1231][((date / 100 % 100 - 1) / 3) as usize]
}

// A preliminary number is cumulative. Subtract only the preceding YTD already
// visible at publication, never a subsequent restatement or the prior year Q4.
fn quarterly_growth(
    flow: &Flow<'_>,
    code: &str,
    date: i32,
    formal: i32,
    releases: &[Release],
    leg: usize,
) -> Option<f64> {
    let field = [NP, OP][leg];
    let mut end = formal;
    let mut current = flow.quarter(code, date, formal, field);
    let has_formal = current.is_some();
    let mut best = None;
    for row in releases.iter().rev() {
        if row.end < formal || row.end > fiscal_quarter(date) || (row.end == formal && has_formal) {
            continue;
        }
        let key = (row.end, row.express, row.date, row.revision);
        if best.is_some_and(|old| old >= key) {
            continue;
        }
        let Some(mut value) = row.values[leg] else {
            continue;
        };
        if row.end % 10000 != 331 {
            let Some(prev) = flow
                .cumulative
                .record_for_end_date(code, row.date, previous_quarter_end_date(row.end)?)
                .and_then(|r| r.column(field))
            else {
                continue;
            };
            value -= prev;
        }
        if value.is_finite() {
            best = Some(key);
            current = Some(value);
            end = row.end;
        }
    }
    growth(current?, flow.quarter(code, date, end - 10000, field)?)
}

fn formal_base(flow: &Flow<'_>, code: &str, date: i32, q: i32) -> Option<[f64; 2]> {
    let ytd = |end| {
        flow.cumulative
            .record_for_end_date(code, date, end)?
            .column(NP)
            .filter(|x| x.is_finite())
    };
    let gy = growth(ytd(q)?, ytd(q - 10000)?)?;
    let ttm = flow.ttm(code, date, q, NP)?;
    let (sum, count) = (1..=3)
        .filter_map(|i| ytd((q / 10000 - i) * 10000 + 1231))
        .fold((0., 0), |(sum, n), v| (sum + v, n + 1));
    if count < 2 {
        return None;
    }
    let mean = sum / f64::from(count);
    let lv = (ttm - mean) / positive(ttm.abs() + mean.abs())?;
    Some([-gy, -lv])
}

struct Inputs<'a> {
    flow: Flow<'a>,
    releases: Releases<'a>,
    mv: Columns<'a>,
    sw: ClassificationMap,
    market: Option<Market<'a>>,
}

impl<'a> Inputs<'a> {
    fn new(data: &'a DataPool, rolling: bool) -> Result<Self> {
        let mut releases = Releases::new();
        index_releases(
            &mut releases,
            data.daily(DatasetId::StockEarningsExpress)?,
            true,
        )?;
        index_releases(
            &mut releases,
            data.daily(DatasetId::StockEarningsForecast)?,
            false,
        )?;
        for rows in releases.values_mut() {
            rows.sort_by_key(|r| r.date);
        }
        Ok(Self {
            flow: Flow::new(data, DatasetId::StockIncome)?,
            releases,
            mv: Columns::new(data, DatasetId::StockDailyBasic, ["total_mv"])?,
            sw: ClassificationMap::from_table(
                data.daily(DatasetId::StockSwClassification)?,
                ClassificationLevel::Sector,
            )?,
            market: rolling.then(|| Market::new(data, false)).transpose()?,
        })
    }

    fn legs(&self, code: &str, date: i32, cache: &mut CachedLegs) -> Legs {
        let rows = self
            .releases
            .get(code)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let visible = rows.partition_point(|r| r.date <= date);
        let marker = (
            self.flow
                .cumulative
                .last_disclosure_on_or_before(code, date),
            self.flow.single.last_disclosure_on_or_before(code, date),
            visible,
            fiscal_quarter(date),
        );
        if cache.marker != marker {
            cache.marker = marker;
            cache.values = [None; 4];
            if let Some(q) = self.flow.cumulative.latest_quarter_end_date(code, date) {
                for leg in 0..2 {
                    cache.values[leg] =
                        quarterly_growth(&self.flow, code, date, q, &rows[..visible], leg);
                }
                if let Some([gy, lv]) = formal_base(&self.flow, code, date, q) {
                    cache.values[2] = Some(gy);
                    cache.values[3] = Some(lv);
                }
            }
        }
        cache.values
    }

    fn scores(&self, panel: &DailyPanel, day: usize, cache: &mut [CachedLegs]) -> [Column; 3] {
        let date = panel.dates()[day];
        let codes = panel.instruments();
        let n = codes.len();
        let groups = self.sw.groups_for(date, codes);
        let mut size = vec![None; n];
        let mut raw: [Column; 4] = std::array::from_fn(|_| vec![None; n]);
        for (i, code) in codes.iter().enumerate() {
            if !panel.is_present_offset(day * n + i) || is_bj_stock(code) || groups[i].is_none() {
                continue;
            }
            let Some(mv) = self.mv.get(date, code, "total_mv").and_then(positive) else {
                continue;
            };
            size[i] = Some(mv.ln());
            for (col, value) in raw.iter_mut().zip(self.legs(code, date, &mut cache[i])) {
                col[i] = value;
            }
        }
        scores(raw, &size, &groups)
    }
}

#[derive(Default)]
struct CachedLegs {
    marker: (Option<i32>, Option<i32>, usize, i32),
    values: Legs,
}

fn prepare(col: &[Option<f64>]) -> Column {
    cs_zscore(&cs_winsorize_quantile(col, 0.01, 0.99))
}

fn combine(a: &Column, b: &Column, weight: f64) -> Column {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| Some(x? + weight * y?))
        .collect()
}

const NEUTRAL: usize = 0;
const HIGH: usize = 1;
const LOW: usize = 2;

fn scores(raw: [Column; 4], size: &Column, groups: &[Option<String>]) -> [Column; 3] {
    let size = prepare(size);
    let neutralize =
        |x: &Column| cs_neutralize_regression(&prepare(x), &[&size], Some(groups), None);
    let [np, op, gy, lv] = raw.map(|x| cs_zscore(&neutralize(&x)));
    // The next regression standardizes its inputs, so equal sums and means coincide.
    let growth = neutralize(&combine(&np, &op, 1.));
    let base = neutralize(&combine(&gy, &lv, 1.));
    let neutral = cs_neutralize_regression(
        &prepare(&growth),
        &[&size, &prepare(&base)],
        Some(groups),
        None,
    );
    let z = cs_zscore(&neutral);
    let b = cs_zscore(&base);
    let high = neutralize(&combine(&z, &b, -1.));
    let low = neutralize(&combine(&z, &b, 1.));
    [neutral, high, low]
}

fn fixed(month: i32) -> usize {
    match month % 100 {
        1 | 6 => HIGH,
        2 | 9 | 11 => LOW,
        _ => NEUTRAL,
    }
}

fn top_decile(codes: &[String], scores: &Column) -> Vec<String> {
    let mut valid: Vec<_> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| Some((i, v.filter(|x| x.is_finite())?)))
        .collect();
    valid.sort_unstable_by(|(i, x), (j, y)| y.total_cmp(x).then_with(|| codes[*i].cmp(&codes[*j])));
    let count = valid.len().div_ceil(10);
    valid
        .into_iter()
        .take(count)
        .map(|(i, _)| codes[i].clone())
        .collect()
}

fn mean_return(market: &Market<'_>, codes: &[String], entry: i32, end: i32) -> Option<f64> {
    let (sum, count) = market
        .labels(codes, entry, end)
        .into_iter()
        .flatten()
        .fold((0., 0), |(sum, n), r| (sum + r, n + 1));
    (count > 0).then(|| sum / f64::from(count))
}

#[derive(Default)]
struct State {
    anchor: Option<i32>,
    held: HashMap<String, [Option<f64>; 2]>,
    pending: [Vec<String>; 3],
    history: BTreeMap<i32, [f64; 3]>,
}

impl State {
    fn can_continue(&self, date: i32) -> bool {
        self.anchor
            .is_some_and(|last| date > last && date / 100 <= add_months(last, 1) / 100)
    }

    // Looking up the three exact prior years is equivalent to freezing the
    // calendar in January. No realized return of the holding year can enter.
    fn rolling(&self, month: i32) -> usize {
        let (mut h, mut l) = (0., 0.);
        for y in 1..=YEARS {
            let Some(r) = self.history.get(&(month - 100 * y)) else {
                return NEUTRAL;
            };
            h += r[HIGH] - r[NEUTRAL];
            l += r[LOW] - r[NEUTRAL];
        }
        if h > 0. && h > l {
            HIGH
        } else if l > 0. && l > h {
            LOW
        } else {
            NEUTRAL
        }
    }

    fn update(
        &mut self,
        inputs: &Inputs<'_>,
        panel: &DailyPanel,
        day: usize,
        cache: &mut [CachedLegs],
        calendar: &crate::calendar::TradingCalendar,
    ) {
        let date = panel.dates()[day];
        let month = add_months(date, 1) / 100;
        let signals = inputs.scores(panel, day, cache);
        let codes = panel.instruments();
        if let Some(market) = &inputs.market {
            if let Some(prev) = self
                .anchor
                .filter(|&p| add_months(p, 1) / 100 == date / 100)
            {
                if let Some(entry) = calendar.open_date_after(prev, 1).filter(|&e| e <= date) {
                    let returns = self
                        .pending
                        .each_ref()
                        .map(|c| mean_return(market, c, entry, date));
                    if let [Some(n), Some(h), Some(l)] = returns {
                        self.history.insert(date / 100, [n, h, l]);
                    }
                }
            }
            self.history.retain(|&m, _| m >= month - 100 * YEARS);
            self.pending = signals.each_ref().map(|s| top_decile(codes, s));
        }
        let chosen = [fixed(month), self.rolling(month)];
        self.held.clear();
        for (i, code) in codes.iter().enumerate() {
            let values = chosen.map(|j| signals[j][i].filter(|x| x.is_finite()));
            if values.iter().any(Option::is_some) {
                self.held.insert(code.clone(), values);
            }
        }
        self.anchor = Some(date);
    }
}

fn compute(
    outputs: &[GrowthCalendar],
    ctx: &FactorContext,
    data: &DataPool,
    state: &mut State,
) -> Result<Vec<FactorSeries>> {
    let calendar = data.trading_calendar()?;
    let panel = data.stock_universe_panel()?;
    let targets = panel.slice_dates(&ctx.target_dates);
    let rolling = outputs.contains(&GrowthCalendar::Rolling);
    if !state.can_continue(ctx.start_date) {
        *state = State::default();
    }
    let mut values = vec![vec![None; targets.shape_len()]; outputs.len()];
    let first = targets
        .dates()
        .iter()
        .find_map(|&d| calendar.month_end_on_or_before(d));
    let mut anchors = panel
        .dates()
        .iter()
        .enumerate()
        .filter(|&(_, &date)| {
            let Some(first) = first else { return false };
            let lower = if rolling {
                first / 100 - 100 * YEARS
            } else {
                first / 100
            };
            date / 100 >= lower
                && date <= ctx.end_date
                && state.anchor.is_none_or(|prev| date > prev)
                && calendar.month_end_on_or_before(date) == Some(date)
        })
        .map(|(i, _)| i)
        .collect::<Vec<_>>()
        .into_iter()
        .peekable();
    let inputs = anchors
        .peek()
        .is_some()
        .then(|| Inputs::new(data, rolling))
        .transpose()?;
    let mut cache: Vec<_> = (0..panel.instruments().len())
        .map(|_| CachedLegs::default())
        .collect();
    let codes = targets.instruments();
    let mut held = Vec::new();
    let mut held_anchor = None;
    for (day, &date) in targets.dates().iter().enumerate() {
        while let Some(idx) = anchors.next_if(|&i| panel.dates()[i] <= date) {
            state.update(
                inputs.as_ref().expect("month-end inputs"),
                panel,
                idx,
                &mut cache,
                calendar,
            );
        }
        if state.anchor.is_none() || state.anchor != calendar.month_end_on_or_before(date) {
            continue;
        }
        if held_anchor != state.anchor {
            held = codes
                .iter()
                .map(|c| state.held.get(c).copied().unwrap_or_default())
                .collect();
            held_anchor = state.anchor;
        }
        for (i, stock) in held.iter().enumerate() {
            let offset = day * codes.len() + i;
            if targets.is_present_offset(offset) {
                for (column, &out) in values.iter_mut().zip(outputs) {
                    column[offset] = stock[out as usize];
                }
            }
        }
    }
    values
        .into_iter()
        .zip(outputs)
        .map(|(v, o)| Ok(targets.column_from_values(v)?.to_factor_series(o.spec())))
        .collect()
}
