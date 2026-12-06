use std::any::Any;
use std::collections::HashMap;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::{DataPool, Table};
use crate::error::{err, Result};
use crate::factor::common::financial::{calendar_day_number, previous_quarter_end_date};
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::{
    ClassificationLevel, ClassificationMap, FinancialPitReader, ReportTypePreference,
};
use crate::factor::{Factor, FactorUpdatePolicy};
use crate::operators::cs_neutralize_regression;

const PROFIT: &str = "n_income_attr_p";
const WINDOW_QUARTERS: usize = 8;
const WAN: f64 = 10_000.0;

const ID: &str = "feq";

struct ForecastQuality;

pub fn create() -> Box<dyn Factor> {
    Box::new(ForecastQuality)
}

#[derive(Default)]
struct Snapshot {
    anchor: Option<i32>,
    values: HashMap<String, f64>,
}

impl Factor for ForecastQuality {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: ID.into(),
 aliases: vec!["FEQ".into()],
 name: "Earnings Forecast Disclosure Quality".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: [
                "SWHY",
                "fundamental",
                "financial",
                "pit",
                "monthly_update",
                "neutralize",
                "daily",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            description: "Month-end FEQ selects the latest valid forecast quarter within eight completed quarters. Use the last finite two-sided forecast before first formal disclosure; convert wan yuan to yuan and subtract prior cumulative profit as visible on forecast publication. Average symmetric relative width and midpoint error, neutralize on post-period announcement dummy, SW L1 and Barra SIZE, and negate. Exclude BJ; no imputation; hold the final month-end residual daily.".into(),
            dependencies: vec![
                DataRequest::financial_quarters(DatasetId::StockIncome, &[PROFIT], WINDOW_QUARTERS + 2),
                DataRequest::financial_quarters(DatasetId::StockEarningsForecast, &["end_date", "update_flag", "net_profit_min", "net_profit_max"], WINDOW_QUARTERS + 1),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![],
            lookback: Lookback { trading_days: 32 },
        }
    }

    fn requirements_for_context(&self, context: &FactorContext) -> Vec<DataRequest> {
        let dates: Vec<_> = context
            .load_dates
            .windows(2)
            .filter(|pair| pair[0] / 100 != pair[1] / 100)
            .map(|pair| pair[0])
            .chain(context.load_dates.last().copied())
            .collect();
        self.spec()
            .dependencies
            .into_iter()
            .map(|request| {
                if request.dataset == DatasetId::StockBarraDaily {
                    request.with_explicit_dates(dates.clone())
                } else {
                    request
                }
            })
            .collect()
    }

    fn update_policy(&self) -> FactorUpdatePolicy {
        FactorUpdatePolicy::FinancialEventStateDailyFast
    }

    fn initial_compute_state(&self, _: &[String]) -> Box<dyn Any + Send> {
        Box::<Snapshot>::default()
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.compute_on_panel(context, data, &mut Snapshot::default())
    }

    fn compute_many_stateful(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
        state: &mut (dyn Any + Send),
    ) -> Result<Vec<FactorSeries>> {
        if !ids.iter().any(|id| id == ID) {
            return Ok(vec![]);
        }
        let state = state
            .downcast_mut::<Snapshot>()
            .ok_or_else(|| err("FEQ state mismatch"))?;
        Ok(vec![self.compute_on_panel(context, data, state)?])
    }
}

impl ForecastQuality {
    fn compute_on_panel(
        &self,
        context: &FactorContext,
        data: &DataPool,
        state: &mut Snapshot,
    ) -> Result<FactorSeries> {
        let universe = data.stock_universe_panel()?;
        let targets = universe.slice_dates(&context.target_dates);
        let calendar = data.trading_calendar()?;
        let anchors = targets
            .dates()
            .iter()
            .map(|&date| calendar.month_end_on_or_before(date))
            .collect::<Vec<_>>();
        let mut pending: Vec<_> = anchors
            .iter()
            .flatten()
            .copied()
            .filter(|anchor| Some(*anchor) != state.anchor)
            .collect();
        pending.dedup();
        let anchor_panel = universe.slice_dates(&pending);
        let inputs = if pending.is_empty() {
            None
        } else {
            Some((
                data.financial_reader(
                    DatasetId::StockIncome,
                    ReportTypePreference::consolidated(),
                )?,
                index_forecasts(data.daily(DatasetId::StockEarningsForecast)?)?,
                anchor_panel
                    .column_from_panel(data.daily_panel(DatasetId::StockBarraDaily)?, "SIZE")?,
                ClassificationMap::from_table(
                    data.daily(DatasetId::StockSwClassification)?,
                    ClassificationLevel::Sector,
                )?,
            ))
        };
        let codes = targets.instruments();
        let width = codes.len();
        let mut values = vec![None; targets.shape_len()];
        for (index, anchor) in anchors.into_iter().enumerate() {
            let Some(anchor) = anchor else { continue };
            if state.anchor != Some(anchor) {
                let (income, forecasts, size, industry) = inputs
                    .as_ref()
                    .ok_or_else(|| err("FEQ month-end inputs missing"))?;
                let day = anchor_panel
                    .dates()
                    .binary_search(&anchor)
                    .map_err(|_| err(format!("FEQ requires month-end warmup for {anchor}")))?;
                let codes = anchor_panel.instruments();
                let start = day * codes.len();
                let valid = codes
                    .iter()
                    .enumerate()
                    .map(|(i, code)| {
                        if !anchor_panel.is_present_offset(start + i) || is_bj_stock(code) {
                            return None;
                        }
                        forecast_legs(income, forecasts, code, anchor)
                    })
                    .collect::<Vec<_>>();
                let groups = industry.groups_for(anchor, codes);
                let size = &size.values()[start..start + codes.len()];
                let residuals = fit(&valid, size, &groups);
                *state = Snapshot {
                    anchor: Some(anchor),
                    values: codes
                        .iter()
                        .zip(residuals)
                        .filter_map(|(code, value)| {
                            Some((code.clone(), value.filter(|v| v.is_finite())?))
                        })
                        .collect(),
                };
            }
            for (i, code) in codes.iter().enumerate() {
                let offset = index * width + i;
                if targets.is_present_offset(offset) {
                    values[offset] = state.values.get(code).copied();
                }
            }
        }
        Ok(targets
            .column_from_values(values)?
            .to_factor_series(self.spec()))
    }
}

type Legs = (f64, f64, f64);

fn fit(legs: &[Option<Legs>], size: &[Option<f64>], groups: &[Option<String>]) -> Vec<Option<f64>> {
    let raw: Vec<_> = legs
        .iter()
        .map(|v| v.map(|(width, bias, _)| -(width + bias) * 0.5))
        .collect();
    let timing: Vec<_> = legs
        .iter()
        .map(|v| v.map(|(_, _, timing)| timing))
        .collect();
    // A timing dummy constant within each industry is already absorbed by industry effects.
    let mut first_by_industry = HashMap::new();
    let timing_identified =
        timing
            .iter()
            .zip(size)
            .zip(groups)
            .any(
                |((timing, size), group)| match (timing, size, group.as_deref()) {
                    (Some(timing), Some(size), Some(group))
                        if size.is_finite() && !group.is_empty() =>
                    {
                        *first_by_industry.entry(group).or_insert(*timing) != *timing
                    }
                    _ => false,
                },
            );
    if timing_identified {
        cs_neutralize_regression(&raw, &[size, &timing], Some(groups), None)
    } else {
        cs_neutralize_regression(&raw, &[size], Some(groups), None)
    }
}

#[derive(Clone, Copy)]
struct Forecast {
    published: i32,
    revision: i64,
    low: Option<f64>,
    high: Option<f64>,
}

type Forecasts<'a> = HashMap<(&'a str, i32), Vec<Forecast>>;

fn index_forecasts(table: &Table) -> Result<Forecasts<'_>> {
    let codes = table.required_utf8("ts_code")?;
    let periods = table.required_i32_date_cast("end_date")?;
    let dates = table.required_i32_date_cast("ann_date")?;
    let revisions = table.required_i64_cast("update_flag")?;
    let lows = table.required_f64_cast("net_profit_min")?;
    let highs = table.required_f64_cast("net_profit_max")?;
    let mut index = Forecasts::new();
    for i in 0..table.len {
        let (Some(code), Some(end), Some(published)) = (codes[i].as_deref(), periods[i], dates[i])
        else {
            continue;
        };
        if is_bj_stock(code) || calendar_day_number(published).is_none() {
            continue;
        }
        index.entry((code, end)).or_default().push(Forecast {
            published,
            revision: revisions[i].unwrap_or(0),
            low: lows[i],
            high: highs[i],
        });
    }
    for rows in index.values_mut() {
        rows.sort_by_key(|row| (row.published, row.revision));
    }
    Ok(index)
}

fn forecast_legs(
    income: &FinancialPitReader<'_>,
    forecasts: &Forecasts<'_>,
    code: &str,
    date: i32,
) -> Option<Legs> {
    let mut end = completed_quarter(date);
    for _ in 0..WINDOW_QUARTERS {
        if let Some(rows) = forecasts.get(&(code, end)) {
            if let Some(value) = score_forecast(income, rows, code, date, end) {
                return Some(value);
            }
        }
        end = previous_quarter_end_date(end)?;
    }
    None
}

fn completed_quarter(date: i32) -> i32 {
    let year = date / 10_000;
    [1231, 930, 630, 331]
        .into_iter()
        .map(|md| year * 10_000 + md)
        .find(|&end| end <= date)
        .unwrap_or((year - 1) * 10_000 + 1231)
}

fn last_before(rows: &[Forecast], first_actual: i32) -> Option<Forecast> {
    let i = rows
        .partition_point(|row| row.published < first_actual)
        .checked_sub(1)?;
    rows.get(i).copied()
}

fn score_forecast(
    income: &FinancialPitReader<'_>,
    rows: &[Forecast],
    code: &str,
    date: i32,
    end: i32,
) -> Option<Legs> {
    let row = last_before(rows, income.first_disclosure_for_end_date(code, date, end)?)?;
    let (low, high) = (row.low? * WAN, row.high? * WAN);
    if !low.is_finite() || !high.is_finite() || low > high {
        return None;
    }
    let (forecast_base, actual_base) = if end % 10_000 == 331 {
        (0.0, 0.0)
    } else {
        let previous = previous_quarter_end_date(end)?;
        (
            income
                .record_for_end_date(code, row.published, previous)?
                .column(PROFIT)?,
            income
                .record_for_end_date(code, date, previous)?
                .column(PROFIT)?,
        )
    };
    let actual = income
        .record_for_end_date(code, date, end)?
        .column(PROFIT)?
        - actual_base;
    let (low, high) = (low - forecast_base, high - forecast_base);
    let width = symmetric_error(low, high)?;
    let bias = symmetric_error(actual, 0.5 * low + 0.5 * high)?;
    Some((width, bias, if row.published > end { 1.0 } else { 0.0 }))
}

fn symmetric_error(a: f64, b: f64) -> Option<f64> {
    let scale = (a.abs() + b.abs()) * 0.5;
    (scale.is_finite() && scale > 0.0).then(|| (a - b).abs() / scale)
}
