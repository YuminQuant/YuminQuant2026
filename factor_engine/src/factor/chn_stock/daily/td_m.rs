use std::any::Any;
use std::collections::{BTreeMap, HashMap};

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::{DataPool, Table};
use crate::error::{err, Result};
use crate::factor::common::financial::{add_days, add_months, previous_quarter_end_date};
use crate::factor::common::hazq_comparable_value::lifecycle_stage;
use crate::factor::common::{
    ClassificationLevel, ClassificationMap, DividendReader, FinancialPitReader,
    ReportTypePreference,
};
use crate::factor::{Factor, FactorUpdatePolicy};
use crate::operators::cross_sectional::cs_neutralize_regression::solve_linear_system;
use crate::operators::{cs_neutralize_regression, cs_zscore};

const ID: &str = "td_m";
const PROFIT: &str = "n_income_attr_p";
const EQUITY: &str = "total_hldr_eqy_exc_min_int";
const RETAINED: &str = "undistr_porfit";
const CASHFLOW: [&str; 3] = [
    "n_cashflow_act",
    "n_cashflow_inv_act",
    "n_cash_flows_fnc_act",
];
const QUARTERS: usize = 16;
type Features = [f64; 3];

struct TdM;

pub fn create() -> Box<dyn Factor> {
    Box::new(TdM)
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
enum DomainKey {
    All,
    Stage(usize),
    Industry(String),
}

#[derive(Default)]
struct State {
    anchor: Option<i32>,
    previous_fits: BTreeMap<DomainKey, Features>,
    held: HashMap<String, f64>,
}

impl Factor for TdM {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: ID.into(),
            aliases: vec!["TD_M".into(), "TD/M".into()],
            name: "Theoretical Dividend to Market Value".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["HAZQ", "fundamental", "financial", "valuation", "dividend", "pit", "monthly_update", "neutralize", "daily"]
                .into_iter().map(str::to_owned).collect(),
            description: "HAZQ profit distribution model. Month-end PIT OLS fits quarterly cash dividends from changes in undistributed profit, quarterly ROE and leverage, pooled, by Dickinson TTM cash-flow stage and by CITIC L1 industry. Uses implemented dividends only and formal reports. Each theoretical dividend yield is independently z-scored and missing components are zero-filled before equal-weight averaging. Final CITIC L1 and Barra SIZE neutralization; hold until the next month-end. Main-board stocks only; historical ST screen starts in 2016.".into(),
            dependencies: vec![
                DataRequest::financial_quarters(DatasetId::StockIncome, &[PROFIT], QUARTERS),
                DataRequest::financial_quarters(DatasetId::StockBalanceSheet, &[RETAINED, EQUITY, "total_assets", "total_liab"], QUARTERS),
                DataRequest::financial_quarters(DatasetId::StockCashFlow, &CASHFLOW, QUARTERS),
                DataRequest::financial_quarters(DatasetId::StockDividend, &["end_date", "cash_div_tax", "base_share", "div_proc", "ann_date", "ex_date"], 8),
                DataRequest::new(DatasetId::StockBasic, &["market", "list_date"]),
                DataRequest::new(DatasetId::StockDailySt, &[]),
                DataRequest::new(DatasetId::StockDailyBasic, &["total_mv", "pb"]).with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockCiClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![],
            // Latest and preceding month-end, plus the ST exclusion window.
            lookback: Lookback { trading_days: 75 },
        }
    }

    fn requirements_for_context(&self, context: &FactorContext) -> Vec<DataRequest> {
        let dates = &context.load_dates;
        let anchors: Vec<_> = dates
            .windows(2)
            .filter(|pair| pair[0] / 100 != pair[1] / 100)
            .map(|pair| pair[0])
            .chain(dates.last().copied())
            .collect();
        self.spec()
            .dependencies
            .into_iter()
            .map(|request| match request.dataset {
                DatasetId::StockDailyBasic | DatasetId::StockBarraDaily => {
                    request.with_explicit_dates(anchors.clone())
                }
                DatasetId::StockDailySt => {
                    // Between consecutive month-ends, only dates more than 30 days before
                    // the next candidate can be skipped. Use the calendar at compute time.
                    let st_dates = dates
                        .iter()
                        .copied()
                        .filter(|date| {
                            *date >= 20160101
                                && anchors
                                    .get(anchors.partition_point(|d| d < date))
                                    .is_some_and(|&anchor| *date >= add_days(anchor, -30))
                        })
                        .collect();
                    request.with_explicit_dates(st_dates)
                }
                _ => request,
            })
            .collect()
    }

    fn update_policy(&self) -> FactorUpdatePolicy {
        FactorUpdatePolicy::FinancialEventStateDailyFast
    }

    fn initial_compute_state(&self, _: &[String]) -> Box<dyn Any + Send> {
        Box::<State>::default()
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.run(context, data, &mut State::default())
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
        Ok(vec![self.run(
            context,
            data,
            state
                .downcast_mut()
                .ok_or_else(|| err("td_m state mismatch"))?,
        )?])
    }
}

struct FinancialInputs<'a> {
    balance: FinancialPitReader<'a>,
    quarterly: FinancialPitReader<'a>,
    cumulative: FinancialPitReader<'a>,
    cashflow: FinancialPitReader<'a>,
    dividends: DividendReader<'a>,
}

impl TdM {
    fn run(
        &self,
        context: &FactorContext,
        data: &DataPool,
        state: &mut State,
    ) -> Result<FactorSeries> {
        let universe = data.stock_universe_panel()?;
        let calendar = data.trading_calendar()?;
        let targets = universe.slice_dates(&context.target_dates);
        let Some(&last_target) = targets.dates().last() else {
            return Ok(targets
                .column_from_values(vec![])?
                .to_factor_series(self.spec()));
        };
        let dates: Vec<_> = universe
            .dates()
            .iter()
            .copied()
            .filter(|&date| {
                date <= last_target
                    && state.anchor.is_none_or(|a| date > a)
                    && calendar.month_end_on_or_before(date) == Some(date)
            })
            .collect();
        let anchors = universe.slice_dates(&dates);
        let mut output = vec![None; targets.shape_len()];
        let mut anchors_iter = dates.iter().copied().enumerate().peekable();
        let inputs = if dates.is_empty() {
            None
        } else {
            let daily = data.daily_panel(DatasetId::StockDailyBasic)?;
            Some((
                anchors.column_from_panel(daily, "total_mv")?,
                anchors.column_from_panel(daily, "pb")?,
                anchors.column_from_panel(data.daily_panel(DatasetId::StockBarraDaily)?, "SIZE")?,
                ClassificationMap::from_table(
                    data.daily(DatasetId::StockCiClassification)?,
                    ClassificationLevel::Sector,
                )?,
                listing_dates(data.daily(DatasetId::StockBasic)?)?,
                recent_st_dates(data.daily(DatasetId::StockDailySt)?)?,
                FinancialInputs {
                    balance: data.financial_reader(
                        DatasetId::StockBalanceSheet,
                        ReportTypePreference::balance_sheet_consolidated(),
                    )?,
                    quarterly: data.financial_reader(
                        DatasetId::StockIncome,
                        ReportTypePreference::income_single_quarter(),
                    )?,
                    cumulative: data.financial_reader(
                        DatasetId::StockIncome,
                        ReportTypePreference::consolidated(),
                    )?,
                    cashflow: data.financial_reader(
                        DatasetId::StockCashFlow,
                        ReportTypePreference::consolidated(),
                    )?,
                    dividends: data.dividend_reader()?,
                },
            ))
        };
        for (day, &date) in targets.dates().iter().enumerate() {
            while let Some(&(idx, anchor)) = anchors_iter.peek().filter(|(_, a)| *a <= date) {
                anchors_iter.next();
                let (mv, pb, size, sectors, listings, st, financial) =
                    inputs.as_ref().expect("anchor inputs");
                let codes = anchors.instruments();
                let n = codes.len();
                let lo = idx * n;
                let groups = sectors.groups_for(anchor, codes);
                let dates = MonthEnd::new(anchor);
                let eligible = |i: usize, code: &str| {
                    anchors.is_present_offset(lo + i)
                        && !was_recently_st(
                            st.get(code).map(Vec::as_slice).unwrap_or_default(),
                            &dates,
                        )
                };
                let rows = codes
                    .iter()
                    .enumerate()
                    .map(|(i, code)| {
                        let listed = *listings.get(code.as_str())?;
                        eligible(i, code).then(|| {
                            stock_row(
                                code,
                                &dates,
                                listed,
                                mv.values()[lo + i],
                                pb.values()[lo + i],
                                groups[i].as_deref(),
                                financial,
                            )
                        })
                    })
                    .collect::<Vec<_>>();
                let raw = composite(rows, state);
                let values = cs_neutralize_regression(
                    &raw,
                    &[&size.values()[lo..lo + n]],
                    Some(&groups),
                    None,
                );
                state.held = codes
                    .iter()
                    .zip(values)
                    .filter_map(|(code, value)| Some((code.clone(), finite(value)?)))
                    .collect();
                state.anchor = Some(anchor);
            }
            if state.anchor.is_some() && state.anchor == calendar.month_end_on_or_before(date) {
                let n = targets.instruments().len();
                for (i, code) in targets.instruments().iter().enumerate() {
                    let k = day * n + i;
                    if targets.is_present_offset(k) {
                        output[k] = state.held.get(code).copied();
                    }
                }
            }
        }
        Ok(targets
            .column_from_values(output)?
            .to_factor_series(self.spec()))
    }
}

fn listing_dates(table: &Table) -> Result<HashMap<&str, i32>> {
    let codes = table.required_utf8("ts_code")?;
    let markets = table.required_utf8("market")?;
    let dates = table.required_i32_date_cast("list_date")?;
    Ok(codes
        .iter()
        .zip(markets)
        .zip(dates)
        .filter_map(|((code, market), date)| {
            let code = code.as_deref()?;
            (matches!(market.as_deref(), Some("主板" | "中小板"))
                && (code.ends_with(".SH") || code.ends_with(".SZ")))
            .then_some((code, date?))
        })
        .collect())
}

fn recent_st_dates(table: &Table) -> Result<HashMap<&str, Vec<i32>>> {
    let mut result = HashMap::<_, Vec<_>>::new();
    let codes = table.required_utf8("ts_code")?;
    let dates = table.required_i32_date_cast("trade_date")?;
    for (code, date) in codes.iter().zip(dates) {
        if let (Some(code), Some(date)) = (code.as_deref(), date) {
            result.entry(code).or_default().push(date);
        }
    }
    for dates in result.values_mut() {
        dates.sort_unstable();
    }
    Ok(result)
}

struct MonthEnd {
    date: i32,
    st_since: i32,
    train_listed_before: i32,
    predict_listed_before: i32,
    cash_since: i32,
    dividend_history_since: i32,
}

impl MonthEnd {
    fn new(date: i32) -> Self {
        Self {
            date,
            st_since: add_days(date, -30),
            train_listed_before: add_months(date, -6),
            predict_listed_before: add_months(date, -4),
            cash_since: add_months(date, -12),
            dividend_history_since: add_months(date, -24),
        }
    }
}

fn was_recently_st(dates: &[i32], anchor: &MonthEnd) -> bool {
    let end = dates.partition_point(|&date| date <= anchor.date);
    end > 0 && dates[end - 1] >= anchor.st_since
}

struct StockRow<'a> {
    stage: Option<usize>,
    industry: Option<&'a str>,
    train: Option<(Features, f64)>,
    log_quarterly_cash: Option<f64>,
    predict: Option<Features>,
    log_market: Option<f64>,
}

fn stock_row<'a>(
    code: &str,
    dates: &MonthEnd,
    listed: i32,
    mv: Option<f64>,
    pb: Option<f64>,
    industry: Option<&'a str>,
    input: &FinancialInputs<'_>,
) -> StockRow<'a> {
    let anchor = dates.date;
    let mut train = None;
    let mut log_quarterly_cash = None;
    if listed < dates.train_listed_before {
        let mut reports = BTreeMap::<i32, (f64, i32)>::new();
        let mut recent = 0.0;
        for (end, ex, amount) in
            input
                .dividends
                .implemented_cash_by_report(code, dates.dividend_history_since, anchor)
        {
            let value = reports.entry(end).or_default();
            value.0 += amount;
            value.1 = value.1.max(ex);
            if ex >= dates.cash_since {
                recent += amount;
            }
        }
        log_quarterly_cash = positive(Some(recent / 4.0)).map(f64::ln);
        train = reports
            .iter()
            .rev()
            .find(|(_, (_, ex))| *ex >= dates.cash_since)
            .and_then(|(&end, &(amount, _))| {
                let prev_end = reports.range(..end).next_back().map(|(&end, _)| end);
                let (base, quarters) = training_window(end, prev_end)?;
                let (diff, _, roe, leverage) = inputs_at(code, anchor, end, base, input)?;
                Some((
                    [positive(Some(diff / quarters))?.ln(), roe, leverage],
                    positive(Some(amount / quarters))?.ln(),
                ))
            });
    }
    let log_market = if listed < dates.predict_listed_before
        && finite(pb).is_some_and(|v| (0.01..=100.0).contains(&v))
    {
        positive(mv).map(f64::ln)
    } else {
        None
    };
    let predict = log_market.and_then(|_| {
        let end = input.balance.latest_quarter_end_date(code, anchor)?;
        let previous = previous_quarter_end_date(end)?;
        let (mut diff, profit, roe, leverage) = inputs_at(code, anchor, end, previous, input)?;
        if diff < 0.0 && profit > 0.0 {
            diff = profit;
        }
        Some([positive(Some(diff))?.ln(), roe, leverage])
    });
    let stage = if train.is_some() || predict.is_some() || log_quarterly_cash.is_some() {
        cashflow_stage(code, anchor, &input.cashflow)
    } else {
        None
    };
    StockRow {
        stage,
        industry,
        train,
        log_quarterly_cash,
        predict,
        log_market,
    }
}

fn cashflow_stage(code: &str, anchor: i32, reader: &FinancialPitReader<'_>) -> Option<usize> {
    let end = reader.latest_quarter_end_date(code, anchor)?;
    let current = reader.record_for_end_date(code, anchor, end)?;
    let [cfo, cfi, cff] = if end % 10_000 == 1231 {
        CASHFLOW.map(|col| finite(current.column(col)))
    } else {
        let annual =
            reader.record_for_end_date(code, anchor, (end / 10_000 - 1) * 10_000 + 1231)?;
        let same_yoy = reader.record_for_end_date(code, anchor, end - 10_000)?;
        CASHFLOW.map(|col| {
            // Cash flow reports contain cumulative YTD amounts, not single-quarter values.
            finite(Some(
                finite(current.column(col))? + finite(annual.column(col))?
                    - finite(same_yoy.column(col))?,
            ))
        })
    };
    Some(lifecycle_stage(cfo, cfi, cff)?.idx())
}

fn training_window(end: i32, prev: Option<i32>) -> Option<(i32, f64)> {
    let prev = prev
        .unwrap_or((end / 10_000 - 1) * 10_000 + 1231)
        .max(end - 10_000);
    let serial = |date| -> Option<i32> {
        let quarter = match date % 10_000 {
            331 => 1,
            630 => 2,
            930 => 3,
            1231 => 4,
            _ => return None,
        };
        Some(date / 10_000 * 4 + quarter)
    };
    let quarters = serial(end)? - serial(prev)?;
    (quarters > 0).then_some((prev, f64::from(quarters)))
}

fn inputs_at(
    code: &str,
    anchor: i32,
    end: i32,
    retained_base: i32,
    input: &FinancialInputs<'_>,
) -> Option<(f64, f64, f64, f64)> {
    let record = input.balance.record_for_end_date(code, anchor, end)?;
    let base = input
        .balance
        .record_for_end_date(code, anchor, retained_base)?;
    let eq = positive(record.column(EQUITY))?;
    let prev_eq = positive(
        input
            .balance
            .record_for_end_date(code, anchor, previous_quarter_end_date(end)?)?
            .column(EQUITY),
    )?;
    let profit = input
        .quarterly
        .record_for_end_date(code, anchor, end)
        .and_then(|r| finite(r.column(PROFIT)))
        .or_else(|| {
            let value = |q| {
                finite(
                    input
                        .cumulative
                        .record_for_end_date(code, anchor, q)?
                        .column(PROFIT),
                )
            };
            let now = value(end)?;
            if end % 10_000 == 331 {
                Some(now)
            } else {
                finite(Some(now - value(previous_quarter_end_date(end)?)?))
            }
        })?;
    let roe = finite(Some(profit / (0.5 * (eq + prev_eq))))?;
    let leverage = finite(record.column("total_liab"))? / positive(record.column("total_assets"))?;
    let diff = finite(Some(
        finite(record.column(RETAINED))? - finite(base.column(RETAINED))?,
    ))?;
    (roe < 1.0 && (0.0..=1.0).contains(&leverage)).then_some((diff, profit, roe, leverage))
}

#[derive(Default)]
struct Domain {
    train: Vec<(Features, f64)>,
    calibration: Vec<f64>,
    predict: Vec<(usize, Features, f64)>,
}

impl Domain {
    fn push(&mut self, index: usize, row: &StockRow<'_>) {
        self.train.extend(row.train);
        self.calibration.extend(row.log_quarterly_cash);
        if let (Some(x), Some(log_market)) = (row.predict, row.log_market) {
            self.predict.push((index, x, log_market));
        }
    }
}

fn composite(rows: Vec<Option<StockRow<'_>>>, state: &mut State) -> Vec<Option<f64>> {
    let mut domains = BTreeMap::<DomainKey, Domain>::new();
    for (i, row) in rows.iter().enumerate() {
        let Some(row) = row else { continue };
        domains.entry(DomainKey::All).or_default().push(i, row);
        if let Some(stage) = row.stage {
            domains
                .entry(DomainKey::Stage(stage))
                .or_default()
                .push(i, row);
        }
        if let Some(industry) = row.industry {
            domains
                .entry(DomainKey::Industry(industry.to_owned()))
                .or_default()
                .push(i, row);
        }
    }
    let mut legs: [Vec<Option<f64>>; 3] = std::array::from_fn(|_| vec![None; rows.len()]);
    let mut fits = BTreeMap::new();
    for (key, domain) in domains {
        let fitted = fit(&domain.train);
        if let Some(beta) = fitted.or_else(|| state.previous_fits.get(&key).copied()) {
            let leg = match key {
                DomainKey::All => &mut legs[0],
                DomainKey::Stage(_) => &mut legs[1],
                DomainKey::Industry(_) => &mut legs[2],
            };
            predict(&domain, beta, leg);
        }
        if let Some(beta) = fitted {
            fits.insert(key, beta);
        }
    }
    state.previous_fits = fits;
    if legs.iter().all(|leg| leg.iter().all(Option::is_none)) {
        return vec![None; rows.len()];
    }
    let [all, stage, industry] = legs.map(|leg| cs_zscore(&leg));
    rows.into_iter()
        .enumerate()
        .map(|(i, row)| {
            row?.log_market?;
            Some(
                (all[i].unwrap_or(0.0) + stage[i].unwrap_or(0.0) + industry[i].unwrap_or(0.0))
                    / 3.0,
            )
        })
        .collect()
}

fn fit(rows: &[(Features, f64)]) -> Option<Features> {
    if rows.len() < 5 {
        return None;
    }
    let (mean, scale) = feature_stats(rows.iter().map(|&(x, _)| x))?;
    let (y_mean, y_scale) = moments(rows.iter().map(|&(_, y)| y))?;
    let mut gram = vec![vec![0.0; 3]; 3];
    let mut rhs = vec![0.0; 3];
    for &(x, y) in rows {
        let z: Features = std::array::from_fn(|i| (x[i] - mean[i]) / scale[i]);
        let zy = (y - y_mean) / y_scale;
        for i in 0..3 {
            rhs[i] += z[i] * zy;
            for j in 0..3 {
                gram[i][j] += z[i] * z[j];
            }
        }
    }
    solve_linear_system(gram, rhs)?.try_into().ok()
}

fn predict(domain: &Domain, beta: Features, out: &mut [Option<f64>]) {
    let Some((mean, scale)) = feature_stats(domain.predict.iter().map(|&(_, x, _)| x)) else {
        return;
    };
    let Some((cash_mean, cash_scale)) = moments(domain.calibration.iter().copied()) else {
        return;
    };
    for &(idx, x, log_market) in &domain.predict {
        let z: f64 = (0..3).map(|j| beta[j] * (x[j] - mean[j]) / scale[j]).sum();
        // Both actual cash payouts and total market capitalization are in ten thousand yuan.
        out[idx] = finite(Some((cash_mean + z * cash_scale - log_market).exp()));
    }
}

fn feature_stats(rows: impl Iterator<Item = Features> + Clone) -> Option<(Features, Features)> {
    let (ma, sa) = moments(rows.clone().map(|x| x[0]))?;
    let (mb, sb) = moments(rows.clone().map(|x| x[1]))?;
    let (mc, sc) = moments(rows.map(|x| x[2]))?;
    Some(([ma, mb, mc], [sa, sb, sc]))
}

fn moments(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    let (mut n, mut mean, mut m2) = (0, 0.0, 0.0);
    for x in values {
        n += 1;
        let diff = x - mean;
        mean += diff / f64::from(n);
        m2 += diff * (x - mean);
    }
    let std = (m2 / f64::from(n)).sqrt();
    (n > 1 && std.is_finite() && std > 1e-12).then_some((mean, std))
}

fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite())
}

fn positive(value: Option<f64>) -> Option<f64> {
    finite(value).filter(|v| *v > 0.0)
}
