use std::collections::HashMap;

use rayon::prelude::*;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorRowKey, FactorSeries, FactorSpec,
    FactorValue, Frequency, IntradayDailyRawRequest, IntradayDailyRawSeries, IntradayDailyRawSpec,
    Lookback,
};
use crate::data::{ColumnData, DataPool, Table};
use crate::derive::bar::minute_index;
use crate::error::{err, Result};
use crate::factor::common::stock_daily_ops::{is_bj_stock, neutralize_size_sector};
use crate::factor::common::stock_minute_raw_spec;
use crate::factor::Factor;
use crate::operators::ts_median;

const RAW: &str = "fzzq_deja_vu_repeat_ratio";
const VERSION: &str = "0.1.0";
const MINUTES: usize = 240;
const MIN_HALF: usize = 80;
const QUANTILE: f64 = 0.18;
const WINDOW: usize = 5;

struct DejaVu;

pub fn create() -> Box<dyn Factor> {
    Box::new(DejaVu)
}

fn raw_spec() -> IntradayDailyRawSpec {
    stock_minute_raw_spec(RAW, VERSION, &["amount", "vol", "high", "low"], 1)
}

impl Factor for DejaVu {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: "deja_vu".into(),
            name: "Intraday Price-Volume Path Recurrence".into(),
            aliases: vec![],
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: VERSION.into(),
            tags: ["FZZQ", "price_volume", "intraday", "neutralize", "sector", "size", "daily"]
                .into_iter().map(str::to_owned).collect(),
            description: "Share of similar minute pairs in diagonal runs of length >=3. Within-stock daily 18th percentile distance of standardized log VWAP returns and log volume; minimum lag 3. Five-day median (min 4), SW L1 and Barra SIZE residual. Lower is preferred; excludes BJ.".into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![IntradayDailyRawRequest::new(RAW, WINDOW - 1)],
            lookback: Lookback { trading_days: WINDOW - 1 },
        }
    }

    fn intraday_raw_specs(&self) -> Vec<IntradayDailyRawSpec> {
        vec![raw_spec()]
    }

    fn minute_compute(
        &self,
        id: &str,
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Option<IntradayDailyRawSeries>> {
        if id != RAW {
            return Ok(None);
        }
        let mut values = Vec::new();
        for &date in &context.target_dates {
            if let Some(table) = data.minute(DatasetId::StockMinute1m, date) {
                values.extend(day_values(table, date)?);
            }
        }
        Ok(Some(IntradayDailyRawSeries {
            spec: raw_spec(),
            values,
        }))
    }

    fn compute(&self, _: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.intraday_daily_raw_panel(RAW)?;
        let smooth = panel
            .column(RAW)?
            .ts(|values| ts_median(values, WINDOW, 4))?;
        Ok(neutralize_size_sector(&smooth, panel, data)?.to_factor_series(self.spec()))
    }
}

struct Prices<'a> {
    amount: &'a ColumnData,
    vol: &'a ColumnData,
    high: &'a ColumnData,
    low: &'a ColumnData,
}

fn day_values(table: &Table, date: i32) -> Result<Vec<FactorValue>> {
    let column = |key: &str| {
        table
            .columns
            .get(key)
            .ok_or_else(|| err(format!("missing minute column {key}")))
    };
    let prices = Prices {
        amount: column("amount")?,
        vol: column("vol")?,
        high: column("high")?,
        low: column("low")?,
    };
    let codes = table.required_utf8("ts_code")?;
    let times = table.required_utf8("trade_time")?;
    let mut slots = HashMap::new();
    let mut groups = HashMap::<&str, Box<[usize; MINUTES]>>::new();
    for (row, (code, time)) in codes.iter().zip(times).enumerate() {
        let (Some(code), Some(time)) = (code.as_deref(), time.as_deref()) else {
            continue;
        };
        let Some(slot) = *slots.entry(time).or_insert_with(|| minute_index(time)) else {
            continue;
        };
        let rows = groups
            .entry(code)
            .or_insert_with(|| Box::new([usize::MAX; MINUTES]));
        // A repeated slot stays invalid even when further duplicates follow.
        rows[slot] = if rows[slot] == usize::MAX {
            row
        } else {
            usize::MAX - 1
        };
    }
    let mut stocks: Vec<_> = groups
        .into_iter()
        .filter(|(s, _)| !is_bj_stock(s))
        .collect();
    stocks.sort_unstable_by_key(|s| s.0);
    Ok(stocks
        .par_iter()
        .map_init(Vec::new, |scratch, (code, rows)| {
            let value = if rows.iter().all(|&i| i < table.len) {
                let mut states = [None; MINUTES];
                for start in [0, 120] {
                    let range = start + 5..start + 115;
                    if !prices.half(&rows[range.clone()], &mut states[range.clone()]) {
                        states[range].fill(None);
                    }
                }
                recurrence(&states, scratch)
            } else {
                None
            };
            FactorValue {
                key: FactorRowKey::Daily {
                    trade_date: date,
                    ts_code: (*code).to_owned(),
                },
                value,
            }
        })
        .collect())
}

type State = [f64; 2];

impl Prices<'_> {
    fn half(&self, rows: &[usize], states: &mut [Option<State>]) -> bool {
        let mut previous: Option<f64> = None;
        for (&i, state) in rows.iter().zip(states) {
            let (Some(v), Some(a)) = (self.vol.numeric_at(i), self.amount.numeric_at(i)) else {
                previous = None;
                continue;
            };
            if (v == 0.) != (a == 0.) || v < 0. || a < 0. {
                return false;
            }
            if v == 0. || !v.is_finite() || !a.is_finite() {
                previous = None;
                continue;
            }
            let p = a / v;
            let (Some(low), Some(high)) = (self.low.numeric_at(i), self.high.numeric_at(i)) else {
                return false;
            };
            // The paper leaves "clearly outside" unspecified. Allow two A-share ticks.
            if !low.is_finite() || !high.is_finite() || p < low - 0.02 || p > high + 0.02 {
                return false;
            }
            if let Some(last) = previous {
                *state = Some([(p / last).ln(), v.ln()]);
            }
            previous = Some(p);
        }
        true
    }
}

fn moments(states: &[Option<State>], min: usize) -> Option<(State, State)> {
    let mut mean = [0.; 2];
    let mut m2 = [0.; 2];
    let mut n = 0;
    for x in states.iter().flatten() {
        n += 1;
        for k in 0..2 {
            let d = x[k] - mean[k];
            mean[k] += d / n as f64;
            m2[k] += d * (x[k] - mean[k]);
        }
    }
    if n < min || !m2.iter().all(|v| *v > 0. && v.is_finite()) {
        return None;
    }
    Some((mean, m2.map(|v| ((n - 1) as f64 / v).sqrt())))
}

fn recurrence(states: &[Option<State>; MINUTES], scratch: &mut Vec<f64>) -> Option<f64> {
    // With a sample quantile, any qualifying half has at least one similar pair.
    if !states
        .chunks_exact(120)
        .any(|half| moments(half, MIN_HALF).is_some())
    {
        return None;
    }
    let (mean, scale) = moments(states, MIN_HALF)?;
    let z = states.map(|s| s.map(|[r, v]| [(r - mean[0]) * scale[0], (v - mean[1]) * scale[1]]));
    // Select on squared distances; the order and threshold ties are unchanged.
    scratch.clear();
    for (i, a) in z[..MINUTES - 3].iter().enumerate() {
        if let Some(x) = a {
            scratch.extend(z[i + 3..].iter().flatten().map(|y| distance(*x, *y)));
        }
    }
    let rank = ((scratch.len() - 1) as f64 * QUANTILE).floor() as usize;
    let limit = *scratch.select_nth_unstable_by(rank, f64::total_cmp).1;
    let mut similar = 0;
    let mut repeated = 0;
    // Each lag is one diagonal. Missing slots (including lunch margins) break runs.
    for lag in 3..MINUTES {
        let mut run = 0;
        for (&a, &b) in z.iter().zip(&z[lag..]) {
            if matches!((a,b),(Some(x),Some(y)) if distance(x,y)<=limit) {
                similar += 1;
                run += 1;
                repeated += match run {
                    3 => 3,
                    4.. => 1,
                    _ => 0,
                };
            } else {
                run = 0
            }
        }
    }
    (similar > 0).then(|| repeated as f64 / similar as f64)
}

fn distance(x: State, y: State) -> f64 {
    (x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2)
}
