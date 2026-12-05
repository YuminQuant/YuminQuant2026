use std::any::Any;
use std::collections::{HashMap, HashSet};

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::{DataPool, SourceRowsReader, Table};
use crate::error::{err, Result};
use crate::factor::common::financial::{add_days, calendar_day_number};
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::{
    ClassificationLevel, ClassificationMap, DailyPanel, FinancialPitReader, PanelColumn,
    ReportTypePreference,
};
use crate::factor::{Factor, FactorUpdatePolicy};
use crate::operators::cs_neutralize_regression;

const LOOKBACK_DAYS: i32 = 90;
type DatesByStock<'a> = HashMap<&'a str, Vec<i32>>;
const PRELIMINARY: [DatasetId; 2] = [
    DatasetId::StockEarningsExpress,
    DatasetId::StockEarningsForecast,
];

#[derive(Clone, Copy)]
pub enum Output {
    Mean,
    Min,
}

impl Output {
    const ALL: [Self; 2] = [Self::Mean, Self::Min];

    fn id(self) -> &'static str {
        match self {
            Self::Mean => "analyst_report_lag_mean",
            Self::Min => "analyst_report_lag_min",
        }
    }

    fn idx(self) -> usize {
        self as usize
    }
}

pub struct AnalystReportLag(pub Output);

impl Factor for AnalystReportLag {
    fn spec(&self) -> FactorSpec {
        let mut dependencies = vec![
            DataRequest::new(
                DatasetId::StockAnalystReport,
                &["report_date", "org_name", "author_name", "report_title"],
            ),
            DataRequest::financial_quarters(DatasetId::StockIncome, &[], 8),
            DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
            DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
        ];
        dependencies.extend(PRELIMINARY.map(|dataset| DataRequest::new(dataset, &["ann_date"])));
        let (name, statistic) = match self.0 {
            Output::Mean => ("Mean Analyst Report Lag", "arithmetic mean"),
            Output::Min => ("Minimum Analyst Report Lag", "minimum"),
        };
        FactorSpec {
            id: self.0.id().into(),
            aliases: vec![self.0.id().to_ascii_uppercase()],
            name: name.into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["HAZQ", "analyst", "fundamental", "pit", "earnings_announcement", "monthly_update", "daily", "neutralize", "barra", "size", "sector", "deprecated"]
                .into_iter().map(str::to_owned).collect(),
            description: format!("HAZQ report publication timing. At each trading month-end use unique analyst reports in (anchor minus 90 calendar days, anchor], keyed by stock/date/organization/author/title across fiscal-year rows. For each report measure calendar days since the latest date on or before report_date among consolidated regular income PIT disclosures (f_ann_date with ann_date fallback), earnings express, and profit forecast publication dates. Use report_date, not the sometimes backfilled ingestion time. Raw is minus the square root of the {statistic} matched lag. No matched reports, missing SIZE or missing SW L1 remain null. Excludes BJ; neutralize on SW L1 and Barra SIZE at month-end, then hold the final cross-section daily."),
            dependencies,
            intraday_raw_dependencies: vec![],
            lookback: Lookback { trading_days: 32 },
        }
    }

    fn requirements_for_context(&self, context: &FactorContext) -> Vec<DataRequest> {
        let candidates: Vec<_> = context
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
                    request.with_explicit_dates(candidates.clone())
                } else {
                    request
                }
            })
            .collect()
    }

    fn compute_provider_key(&self) -> String {
        "hazq_analyst_report_lag".into()
    }

    fn update_policy(&self) -> FactorUpdatePolicy {
        FactorUpdatePolicy::FinancialEventStateDailyFast
    }

    fn initial_compute_state(&self, _: &[String]) -> Box<dyn Any + Send> {
        Box::<State>::default()
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.compute_many(&[self.0.id().into()], context, data)?
            .pop()
            .ok_or_else(|| err("missing analyst report lag output"))
    }

    fn compute_many(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<FactorSeries>> {
        compute(ids, context, data, &mut State::default())
    }

    fn compute_many_stateful(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
        state: &mut (dyn Any + Send),
    ) -> Result<Vec<FactorSeries>> {
        let state = state
            .downcast_mut::<State>()
            .ok_or_else(|| err("analyst report lag state mismatch"))?;
        compute(ids, context, data, state)
    }
}

#[derive(Default)]
struct Snapshot {
    anchor: Option<i32>,
    values: HashMap<String, f64>,
}

type State = [Snapshot; 2];

struct MonthlyInputs<'a> {
    reports: DatesByStock<'a>,
    formal: FinancialPitReader<'a>,
    preliminary: DatesByStock<'a>,
    size: PanelColumn,
    industry: ClassificationMap,
}

impl<'a> MonthlyInputs<'a> {
    fn new(data: &'a DataPool, anchors: &DailyPanel, first: i32, last: i32) -> Result<Self> {
        let mut preliminary = DatesByStock::new();
        for dataset in PRELIMINARY {
            add_announcement_dates(data.daily(dataset)?, &mut preliminary)?;
        }
        for dates in preliminary.values_mut() {
            dates.sort_unstable();
            dates.dedup();
        }
        Ok(Self {
            reports: report_dates(
                data.analyst_report_reader()?,
                add_days(first, -LOOKBACK_DAYS),
                last,
            )?,
            formal: data
                .financial_reader(DatasetId::StockIncome, ReportTypePreference::consolidated())?,
            preliminary,
            size: anchors
                .column_from_panel(data.daily_panel(DatasetId::StockBarraDaily)?, "SIZE")?,
            industry: ClassificationMap::from_table(
                data.daily(DatasetId::StockSwClassification)?,
                ClassificationLevel::Sector,
            )?,
        })
    }

    fn lag_days(&self, code: &str, published: i32) -> Option<i32> {
        let preliminary = self
            .preliminary
            .get(code)
            .and_then(|dates| last_date_on_or_before(dates, published));
        let latest = preliminary.max(self.formal.last_disclosure_on_or_before(code, published))?;
        Some(calendar_day_number(published)? - calendar_day_number(latest)?)
    }
}

fn report_dates<'a>(table: SourceRowsReader<'a>, lower: i32, end: i32) -> Result<DatesByStock<'a>> {
    let codes = table.required_utf8("ts_code")?;
    let dates = table.required_i32_date_cast("report_date")?;
    let orgs = table.required_utf8("org_name")?;
    let authors = table.required_utf8("author_name")?;
    let titles = table.required_utf8("report_title")?;
    let mut seen = HashSet::new();
    let mut reports = DatesByStock::new();
    for (i, date) in dates.into_iter().enumerate() {
        let (Some(code), Some(date)) = (codes[i].as_deref(), date) else {
            continue;
        };
        if date <= lower || date > end || is_bj_stock(code) || calendar_day_number(date).is_none() {
            continue;
        }
        let key = (
            code,
            date,
            orgs[i].as_deref(),
            authors[i].as_deref(),
            titles[i].as_deref(),
        );
        if seen.insert(key) {
            reports.entry(code).or_default().push(date);
        }
    }
    for dates in reports.values_mut() {
        dates.sort_unstable();
    }
    Ok(reports)
}

fn add_announcement_dates<'a>(table: &'a Table, events: &mut DatesByStock<'a>) -> Result<()> {
    let codes = table.required_utf8("ts_code")?;
    let dates = table.required_i32_date_cast("ann_date")?;
    for (code, date) in codes.iter().zip(dates) {
        if let (Some(code), Some(date)) = (code.as_deref(), date) {
            if !is_bj_stock(code) && calendar_day_number(date).is_some() {
                events.entry(code).or_default().push(date);
            }
        }
    }
    Ok(())
}

fn last_date_on_or_before(dates: &[i32], date: i32) -> Option<i32> {
    let i = dates.partition_point(|&d| d <= date).checked_sub(1)?;
    dates.get(i).copied()
}

fn compute(
    ids: &[String],
    context: &FactorContext,
    data: &DataPool,
    state: &mut State,
) -> Result<Vec<FactorSeries>> {
    let outputs: Vec<_> = Output::ALL
        .into_iter()
        .filter(|output| ids.iter().any(|id| id == output.id()))
        .collect();
    if outputs.is_empty() {
        return Ok(vec![]);
    }
    let universe = data.stock_universe_panel()?;
    let targets = universe.slice_dates(&context.target_dates);
    let calendar = data.trading_calendar()?;
    let day_anchors: Vec<_> = targets
        .dates()
        .iter()
        .map(|&date| calendar.month_end_on_or_before(date))
        .collect();
    let mut pending_anchors: Vec<_> = day_anchors
        .iter()
        .flatten()
        .copied()
        .filter(|&anchor| {
            outputs
                .iter()
                .any(|o| state[o.idx()].anchor.is_none_or(|d| d < anchor))
        })
        .collect();
    pending_anchors.dedup();
    let anchor_panel = universe.slice_dates(&pending_anchors);
    let inputs = pending_anchors
        .first()
        .zip(pending_anchors.last())
        .map(|(&first, &last)| MonthlyInputs::new(data, &anchor_panel, first, last))
        .transpose()?;
    let mut values = vec![vec![None; targets.shape_len()]; outputs.len()];
    let width = targets.instruments().len();
    for (day, anchor) in day_anchors.into_iter().enumerate() {
        let Some(anchor) = anchor else { continue };
        let pending: Vec<_> = outputs
            .iter()
            .copied()
            .filter(|&o| state[o.idx()].anchor != Some(anchor))
            .collect();
        if !pending.is_empty() {
            let i = anchor_panel.dates().binary_search(&anchor).map_err(|_| {
                err(format!(
                    "analyst report lag requires month-end warmup data for {anchor}"
                ))
            })?;
            fit_month_end(
                anchor,
                i,
                &anchor_panel,
                inputs.as_ref().expect("month-end inputs"),
                &pending,
                state,
            );
        }
        for (&output, values) in outputs.iter().zip(&mut values) {
            let snapshot = &state[output.idx()];
            for (i, code) in targets.instruments().iter().enumerate() {
                let offset = day * width + i;
                if targets.is_present_offset(offset) {
                    values[offset] = snapshot.values.get(code).copied();
                }
            }
        }
    }
    outputs
        .into_iter()
        .zip(values)
        .map(|(output, values)| {
            Ok(targets
                .column_from_values(values)?
                .to_factor_series(AnalystReportLag(output).spec()))
        })
        .collect()
}

fn fit_month_end(
    anchor: i32,
    day: usize,
    panel: &DailyPanel,
    inputs: &MonthlyInputs<'_>,
    outputs: &[Output],
    state: &mut State,
) {
    let codes = panel.instruments();
    let start = day * codes.len();
    let size = &inputs.size.values()[start..start + codes.len()];
    let groups = inputs.industry.groups_for(anchor, codes);
    let lower = add_days(anchor, -LOOKBACK_DAYS);
    let mut raw = vec![vec![None; codes.len()]; outputs.len()];
    for (i, code) in codes.iter().enumerate() {
        if !panel.is_present_offset(start + i) || is_bj_stock(code) {
            continue;
        }
        let Some(dates) = inputs.reports.get(code.as_str()) else {
            continue;
        };
        let begin = dates.partition_point(|&date| date <= lower);
        let end = dates.partition_point(|&date| date <= anchor);
        let (mut n, mut sum, mut min) = (0_u32, 0.0, f64::INFINITY);
        let mut previous = (0, None);
        for &published in &dates[begin..end] {
            if published != previous.0 {
                previous = (published, inputs.lag_days(code, published));
            }
            if let Some(lag) = previous.1 {
                let lag = f64::from(lag);
                n += 1;
                sum += lag;
                min = min.min(lag);
            }
        }
        if n > 0 {
            for (&output, values) in outputs.iter().zip(&mut raw) {
                let value = match output {
                    Output::Mean => sum / f64::from(n),
                    Output::Min => min,
                };
                values[i] = Some(-value.sqrt());
            }
        }
    }
    for (&output, raw) in outputs.iter().zip(raw) {
        let neutral = cs_neutralize_regression(&raw, &[size], Some(&groups), None);
        state[output.idx()] = Snapshot {
            anchor: Some(anchor),
            values: codes
                .iter()
                .zip(neutral)
                .filter_map(|(code, value)| {
                    value.filter(|v| v.is_finite()).map(|v| (code.clone(), v))
                })
                .collect(),
        };
    }
}
