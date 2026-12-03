use std::any::Any;
use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::{Result, err};
use crate::factor::common::financial::previous_quarter_end_date;
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::vector::clean;
use crate::factor::common::{
    ClassificationLevel, ClassificationMap, FinancialPitReader, ReportTypePreference,
};
use crate::factor::{Factor, FactorUpdatePolicy};
use crate::operators::cross_sectional::cs_neutralize_regression::solve_linear_system;
use crate::operators::{cs_neutralize_regression, cs_pctrank};

const ID: &str = "val";
const PROFIT: &str = "n_income_attr_p";
const EQUITY: &str = "total_hldr_eqy_exc_min_int";
const WINDOWS: [usize; 3] = [12, 36, 60];
const HISTORY: usize = 60;
// Financial files are planned from the target range, independently of daily warmup.
const FINANCIAL_QUARTERS: usize = 28;
type Features = [f64; 4];
type Coefficients = HashMap<String, Features>;

struct Val;

pub fn create() -> Box<dyn Factor> {
    Box::new(Val)
}

#[derive(Default)]
struct State {
    history: VecDeque<Coefficients>,
    anchor: Option<i32>,
    held: HashMap<String, f64>,
}

impl Factor for Val {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: ID.into(),
            aliases: vec!["VAL".into()],
            name: "PB Decomposition Value".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["HAZQ", "fundamental", "financial", "valuation", "pit", "monthly_update", "neutralize", "daily"]
                .into_iter().map(str::to_string).collect(),
            description: "Formal-report PIT approximation. At each month-end fit positive-profit CITIC L1 OLS: log market equity on log parent book equity, log single-quarter parent net income and liabilities/assets, with intercept. Use strictly prior 12/36/60 observed calendar month-end slots; require all coefficient observations for each horizon and all three ranks. Equal-weight descending pricing-bias rank and mean ascending long-run value/book ranks. Neutralize final composite on CITIC L1 and Barra SIZE, then hold by stock code. No forecast, express, imputation, or BJ.".into(),
            dependencies: vec![
                DataRequest::financial_quarters(DatasetId::StockIncome, &[PROFIT], FINANCIAL_QUARTERS),
                DataRequest::financial_quarters(DatasetId::StockBalanceSheet, &[EQUITY, "total_assets", "total_liab"], FINANCIAL_QUARTERS),
                DataRequest::new(DatasetId::StockDailyBasic, &["total_mv"]).with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockCiClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![],
            // Five years of A-share sessions plus a buffer to reach the first month-end.
            lookback: Lookback { trading_days: 1320 },
        }
    }

    fn requirements_for_context(&self, context: &FactorContext) -> Vec<DataRequest> {
        let mut dates: Vec<_> = context
            .load_dates
            .windows(2)
            .filter(|pair| pair[0] / 100 != pair[1] / 100)
            .map(|pair| pair[0])
            .collect();
        // The full trading calendar confirms whether the final candidate is a month-end.
        dates.extend(context.load_dates.last().copied());
        self.spec()
            .dependencies
            .into_iter()
            .map(|request| {
                if matches!(
                    request.dataset,
                    DatasetId::StockDailyBasic | DatasetId::StockBarraDaily
                ) {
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
        Ok(vec![
            self.run(
                context,
                data,
                state
                    .downcast_mut()
                    .ok_or_else(|| err("val state mismatch"))?,
            )?,
        ])
    }
}

impl Val {
    fn run(
        &self,
        context: &FactorContext,
        data: &DataPool,
        state: &mut State,
    ) -> Result<FactorSeries> {
        let universe = data.stock_universe_panel()?;
        let calendar = data.trading_calendar()?;
        let targets = universe.slice_dates(&context.target_dates);
        let mut output = vec![None; targets.shape_len()];
        let dates: Vec<_> = universe
            .dates()
            .iter()
            .copied()
            .filter(|&d| {
                state.anchor.is_none_or(|a| d > a) && calendar.month_end_on_or_before(d) == Some(d)
            })
            .collect();
        let anchors = universe.slice_dates(&dates);
        let mv =
            anchors.column_from_panel(data.daily_panel(DatasetId::StockDailyBasic)?, "total_mv")?;
        let size =
            anchors.column_from_panel(data.daily_panel(DatasetId::StockBarraDaily)?, "SIZE")?;
        let sectors = ClassificationMap::from_table(
            data.daily(DatasetId::StockCiClassification)?,
            ClassificationLevel::Sector,
        )?;
        let single = data.financial_reader(
            DatasetId::StockIncome,
            ReportTypePreference::income_single_quarter(),
        )?;
        let cumulative =
            data.financial_reader(DatasetId::StockIncome, ReportTypePreference::consolidated())?;
        let balance = data.financial_reader(
            DatasetId::StockBalanceSheet,
            ReportTypePreference::balance_sheet_consolidated(),
        )?;
        let codes = anchors.instruments();
        let n = codes.len();
        let mut next = 0;
        for (day, &date) in targets.dates().iter().enumerate() {
            let expected = calendar.month_end_on_or_before(date);
            while let Some(&anchor) = dates.get(next).filter(|&&a| a <= date) {
                let offset = next * n;
                let groups = sectors.groups_for(anchor, codes);
                let mut rows = vec![None; n];
                let mut industries = BTreeMap::<&str, Vec<usize>>::new();
                for (i, code) in codes.iter().enumerate() {
                    if !anchors.is_present_offset(offset + i) || is_bj_stock(code) {
                        continue;
                    }
                    if let Some(g) = groups[i].as_deref() {
                        rows[i] = features(
                            code,
                            anchor,
                            mv.values()[offset + i],
                            &single,
                            &cumulative,
                            &balance,
                        );
                        if rows[i].is_some() {
                            industries.entry(g).or_default().push(i);
                        }
                    }
                }
                let mut coefficients = HashMap::new();
                let mut bias = vec![None; n];
                let mut potential: [Vec<Option<f64>>; 3] = std::array::from_fn(|_| vec![None; n]);
                for (industry, indices) in industries {
                    let Some(beta) = fit(&rows, &indices) else {
                        continue;
                    };
                    if expected == Some(anchor) {
                        let past =
                            WINDOWS.map(|window| historical_beta(&state.history, industry, window));
                        for i in indices {
                            let (x, y) = rows[i].expect("valid fit row");
                            bias[i] = clean(Some(y - dot(beta, x)));
                            for (leg, historical) in potential.iter_mut().zip(past) {
                                leg[i] = historical.and_then(|a| clean(Some(dot(a, x) - x[1])));
                            }
                        }
                    }
                    coefficients.insert(industry.to_owned(), beta);
                }
                if expected == Some(anchor) {
                    let bias = cs_pctrank(&bias, false);
                    let [p1, p3, p5] = potential.map(|values| cs_pctrank(&values, true));
                    let raw: Vec<_> = (0..n)
                        .map(|i| Some(0.5 * (bias[i]? + (p1[i]? + p3[i]? + p5[i]?) / 3.0)))
                        .collect();
                    let neutral = cs_neutralize_regression(
                        &raw,
                        &[&size.values()[offset..offset + n]],
                        Some(&groups),
                        None,
                    );
                    state.held = codes
                        .iter()
                        .zip(neutral)
                        .filter_map(|(code, v)| Some((code.clone(), clean(v)?)))
                        .collect();
                }
                // Append only after scoring: the current month's coefficients are never historical.
                state.history.push_back(coefficients);
                if state.history.len() > HISTORY {
                    state.history.pop_front();
                }
                state.anchor = Some(anchor);
                next += 1;
            }
            if state.anchor.is_some() && state.anchor == expected {
                let width = targets.instruments().len();
                for (i, code) in targets.instruments().iter().enumerate() {
                    let k = day * width + i;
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

fn features(
    code: &str,
    date: i32,
    mv: Option<f64>,
    single: &FinancialPitReader<'_>,
    cumulative: &FinancialPitReader<'_>,
    balance: &FinancialPitReader<'_>,
) -> Option<(Features, f64)> {
    let market = clean(mv)?.ln() + 10_000.0_f64.ln();
    let end = single
        .latest_quarter_end_date(code, date)
        .max(cumulative.latest_quarter_end_date(code, date))?;
    let profit = single
        .record_for_end_date(code, date, end)
        .and_then(|r| clean(r.column(PROFIT)))
        .or_else(|| {
            let value = |q| {
                clean(
                    cumulative
                        .record_for_end_date(code, date, q)?
                        .column(PROFIT),
                )
            };
            if end % 10_000 == 331 {
                value(end)
            } else {
                clean(Some(value(end)? - value(previous_quarter_end_date(end)?)?))
            }
        })?;
    let end = balance.latest_quarter_end_date(code, date)?;
    let record = balance.record_for_end_date(code, date, end)?;
    let book = clean(record.column(EQUITY))?.ln();
    let assets = clean(record.column("total_assets")).filter(|&v| v > 0.0)?;
    let leverage = clean(record.column("total_liab"))? / assets;
    let x = [1.0, book, profit.ln(), leverage];
    (market.is_finite() && x.iter().all(|x| x.is_finite())).then_some((x, market))
}

fn historical_beta(history: &VecDeque<Coefficients>, industry: &str, n: usize) -> Option<Features> {
    if history.len() < n {
        return None;
    }
    let mut sum = [0.0; 4];
    for month in history.iter().rev().take(n) {
        for (s, b) in sum.iter_mut().zip(month.get(industry)?) {
            *s += b;
        }
    }
    Some(sum.map(|v| v / n as f64))
}

fn dot(beta: Features, x: Features) -> f64 {
    beta.into_iter().zip(x).map(|(b, x)| b * x).sum()
}

fn fit(rows: &[Option<(Features, f64)>], indices: &[usize]) -> Option<Features> {
    if indices.len() < 5 {
        return None;
    }
    let pairs = || indices.iter().filter_map(|&i| rows[i]);
    let n = indices.len() as f64;
    let mut mean = [0.0; 4];
    for (x, _) in pairs() {
        for j in 1..4 {
            mean[j] += x[j] / n;
        }
    }
    let mut scale = [1.0, 0.0, 0.0, 0.0];
    for (x, _) in pairs() {
        for j in 1..4 {
            scale[j] += (x[j] - mean[j]).powi(2) / n;
        }
    }
    for v in &mut scale[1..] {
        *v = v.sqrt();
        if *v <= 1e-12 {
            return None;
        }
    }
    let mut gram = vec![vec![0.0; 4]; 4];
    let mut rhs = vec![0.0; 4];
    for (x, y) in pairs() {
        let z: Features = std::array::from_fn(|j| (x[j] - mean[j]) / scale[j]);
        for j in 0..4 {
            rhs[j] += z[j] * y;
            for k in 0..4 {
                gram[j][k] += z[j] * z[k];
            }
        }
    }
    // Store coefficients in their original units so monthly fits are comparable.
    let mut beta: Features = solve_linear_system(gram, rhs)?.try_into().ok()?;
    for j in 1..4 {
        beta[j] /= scale[j];
        beta[0] -= beta[j] * mean[j];
    }
    beta.iter().all(|v| v.is_finite()).then_some(beta)
}
