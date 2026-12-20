use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use nalgebra::{DMatrix, DVector, SymmetricEigen};

use crate::artifact_io;
use crate::calendar::TradingCalendar;
use crate::data::{parquet_io::read_parquet, Table};
use crate::error::{err, Result};

const WINDOW: usize = 252;
const STYLES: [&str; 9] = [
    "SIZE",
    "VALUE",
    "GROWTH",
    "MOMENTUM",
    "VOLATILITY",
    "LIQUIDITY",
    "QUALITY",
    "SENTIMENT",
    "DIVIDEND_YIELD",
];
pub const SIZE: usize = 1;
pub(super) const STYLE_END: usize = 1 + STYLES.len();
const INDUSTRY_START: usize = STYLE_END;

pub(super) fn daily_path(root: &Path, directory: &str, date: i32) -> PathBuf {
    root.join(directory)
        .join((date / 10000).to_string())
        .join(format!("{date}.parquet"))
}

pub(super) fn read(path: &Path, names: &[&str]) -> Result<Table> {
    let columns = names
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    read_parquet(path, Some(&columns))
}

fn decay() -> f64 {
    0.5_f64.powf(1.0 / 60.0)
}

struct IndustryHistory {
    records: BTreeMap<String, Vec<(i32, i32, usize)>>,
    count: usize,
}

impl IndustryHistory {
    fn load(root: &Path) -> Result<Self> {
        let path = root.join("index_data/member_sw/sw_members.parquet");
        let table = read(&path, &["ts_code", "l1_code", "in_date", "out_date"])?;
        let symbols = table.required_utf8("ts_code")?;
        let industries = table.required_utf8("l1_code")?;
        let starts = table.required_i32_date_cast("in_date")?;
        let ends = table.required_i32_date_cast("out_date")?;
        let labels: BTreeSet<_> = industries.iter().flatten().cloned().collect();
        let labels: BTreeMap<_, _> = labels
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, i + 1))
            .collect();
        let mut records: BTreeMap<String, Vec<_>> = BTreeMap::new();
        for i in 0..table.len {
            if let (Some(symbol), Some(industry), Some(start)) =
                (&symbols[i], &industries[i], starts[i])
            {
                records.entry(symbol.clone()).or_default().push((
                    start,
                    ends[i].unwrap_or(i32::MAX),
                    labels[industry],
                ));
            }
        }
        for entries in records.values_mut() {
            entries.sort_unstable();
        }
        Ok(Self {
            records,
            count: labels.len() + 1,
        })
    }

    fn industry(&self, symbol: &str, date: i32) -> usize {
        self.records
            .get(symbol)
            .and_then(|entries| {
                entries
                    .iter()
                    .rev()
                    .find(|(start, end, _)| *start <= date && date <= *end)
            })
            .map_or(0, |record| record.2)
    }
}

pub(super) struct Exposure {
    pub values: Vec<f64>,
    pub industry: usize,
    pub eligible: bool,
}

struct Day {
    date: i32,
    adjusted_close: BTreeMap<String, f64>,
    cap: BTreeMap<String, f64>,
    exposures: BTreeMap<String, Exposure>,
}

impl Day {
    fn load(root: &Path, industries: &IndustryHistory, date: i32) -> Result<Self> {
        let load = |directory, columns: &[&str]| read(&daily_path(root, directory, date), columns);
        let pv = || load("chn_stock_data/daily/pv", &["ts_code", "close"]);
        let adj = || {
            load(
                "chn_stock_data/daily/adj_factor",
                &["ts_code", "adj_factor"],
            )
        };
        let basic = || load("chn_stock_data/daily/basic", &["ts_code", "circ_mv"]);
        let styles = || {
            let mut names = vec!["ts_code"];
            names.extend(STYLES);
            load("barra/stock/daily/CNE6", &names)
        };
        let ((pv, adj), (basic, styles)) =
            rayon::join(|| rayon::join(pv, adj), || rayon::join(basic, styles));
        let mut adjusted_close = positive_column(&pv?, "close")?;
        let adjustments = positive_column(&adj?, "adj_factor")?;
        adjusted_close.retain(|symbol, close| {
            adjustments.get(symbol).is_some_and(|factor| {
                *close *= factor;
                close.is_finite() && *close > 0.0
            })
        });
        let cap = positive_column(&basic?, "circ_mv")?;
        let styles = styles?;
        let columns = STYLES
            .map(|name| styles.required_f64_cast(name))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let mut exposures = BTreeMap::new();
        for (row, symbol) in styles.required_utf8("ts_code")?.iter().enumerate() {
            let Some(symbol) = symbol else { continue };
            let industry = industries.industry(symbol, date);
            let mut exposure = make_exposure(industry, industries.count);
            exposure.eligible = industry != 0;
            for (j, column) in columns.iter().enumerate() {
                if let Some(value) = column[row].filter(|value| value.is_finite()) {
                    exposure.values[1 + j] = value;
                } else {
                    exposure.eligible = false;
                }
            }
            exposures.insert(symbol.clone(), exposure);
        }
        Ok(Self {
            date,
            adjusted_close,
            cap,
            exposures,
        })
    }
}

fn positive_column(table: &Table, column: &str) -> Result<BTreeMap<String, f64>> {
    let values = table.required_f64_cast(column)?;
    Ok(table
        .required_utf8("ts_code")?
        .iter()
        .zip(values)
        .filter_map(|(symbol, value)| {
            let value = value.filter(|v| v.is_finite() && *v > 0.0)?;
            Some((symbol.clone()?, value))
        })
        .collect())
}

fn make_exposure(industry: usize, count: usize) -> Exposure {
    // The first industry is the reference category for the regression intercept.
    let mut values = vec![0.0; INDUSTRY_START + count - 1];
    values[0] = 1.0;
    if industry > 0 {
        values[INDUSTRY_START + industry - 1] = 1.0;
    }
    Exposure {
        values,
        industry,
        eligible: false,
    }
}

#[derive(Default)]
struct Residual {
    second_moment: f64,
    mass: f64,
    count: usize,
    last_session: usize,
}

pub(super) struct RiskModel {
    root: PathBuf,
    calendar: TradingCalendar,
    industries: IndustryHistory,
    previous: Option<Day>,
    factor_returns: VecDeque<DVector<f64>>,
    residuals: BTreeMap<String, Residual>,
    session: usize,
}

impl RiskModel {
    pub fn new(root: &Path, calendar: TradingCalendar) -> Result<Self> {
        Ok(Self {
            root: root.to_owned(),
            calendar,
            industries: IndustryHistory::load(root)?,
            previous: None,
            factor_returns: VecDeque::new(),
            residuals: BTreeMap::new(),
            session: 0,
        })
    }

    pub fn advance(&mut self, end: i32) -> Result<()> {
        let start = self.previous.as_ref().map_or_else(
            || self.calendar.warmup_start(end, WINDOW),
            |day| day.date + 1,
        );
        for date in self.calendar.open_dates_between(start, end) {
            let day = Day::load(&self.root, &self.industries, date)?;
            if let Some(previous) = self.previous.take() {
                self.update(&previous, &day)?;
            }
            self.previous = Some(day);
        }
        if self.factor_returns.len() != WINDOW {
            return Err(err(format!(
                "strategy002 needs {WINDOW} settled risk observations at {end}"
            )));
        }
        Ok(())
    }

    fn update(&mut self, previous: &Day, day: &Day) -> Result<()> {
        let dimension = INDUSTRY_START + self.industries.count - 1;
        let sample = previous
            .exposures
            .iter()
            .filter_map(|(symbol, exposure)| {
                if !exposure.eligible || symbol.ends_with(".BJ") {
                    return None;
                }
                let ret =
                    day.adjusted_close.get(symbol)? / previous.adjusted_close.get(symbol)? - 1.0;
                let weight = previous.cap.get(symbol)?.sqrt().sqrt();
                ret.is_finite().then_some((symbol, exposure, ret, weight))
            })
            .collect::<Vec<_>>();
        if sample.len() <= dimension {
            return Err(err(format!(
                "strategy002 insufficient risk regression sample on {}",
                day.date
            )));
        }
        let design = DMatrix::from_fn(sample.len(), dimension, |i, j| {
            sample[i].1.values[j] * sample[i].3
        });
        let returns = DVector::from_iterator(sample.len(), sample.iter().map(|row| row.2 * row.3));
        let transpose = design.transpose();
        let mut gram = &transpose * &design;
        // Empty historical industries and correlated styles can make the system singular.
        let ridge = gram.trace() / dimension as f64 * 1e-8;
        gram += DMatrix::identity(dimension, dimension) * ridge;
        let coefficients = gram
            .cholesky()
            .ok_or_else(|| err("strategy002 invalid risk regression matrix"))?
            .solve(&(transpose * returns));
        self.session += 1;
        let errors = design * &coefficients;
        for (i, (symbol, _, ret, weight)) in sample.into_iter().enumerate() {
            let residual = ret - errors[i] / weight;
            let state = self.residuals.entry(symbol.clone()).or_default();
            let lag = decay().powf((self.session - state.last_session) as f64);
            state.second_moment = state.second_moment * lag + residual * residual;
            state.mass = state.mass * lag + 1.0;
            state.count += 1;
            state.last_session = self.session;
        }
        if self.factor_returns.len() == WINDOW {
            self.factor_returns.pop_front();
        }
        self.factor_returns.push_back(coefficients);
        Ok(())
    }

    pub fn covariance_root(&self) -> DMatrix<f64> {
        let dimension = INDUSTRY_START + self.industries.count - 1;
        let mut mass = 0.0;
        let mut mean = DVector::zeros(dimension);
        let mut covariance = DMatrix::zeros(dimension, dimension);
        for (lag, returns) in self.factor_returns.iter().rev().enumerate() {
            let weight = decay().powi(lag as i32);
            mass += weight;
            mean += returns * weight;
            covariance += (returns * returns.transpose()) * weight;
        }
        mean /= mass;
        covariance = covariance / mass - &mean * mean.transpose();
        let eigen = SymmetricEigen::new(covariance);
        eigen.eigenvectors * DMatrix::from_diagonal(&eigen.eigenvalues.map(|v| v.max(0.0).sqrt()))
    }

    pub fn exposures(&self) -> &BTreeMap<String, Exposure> {
        &self.previous.as_ref().expect("risk advanced").exposures
    }

    pub fn fallback_exposure(&self, symbol: &str) -> Exposure {
        let date = self.previous.as_ref().expect("risk advanced").date;
        make_exposure(
            self.industries.industry(symbol, date),
            self.industries.count,
        )
    }

    pub fn variance(&self, symbol: &str, fallback: f64) -> f64 {
        self.residuals
            .get(symbol)
            .filter(|r| r.count >= 20 && self.session - r.last_session <= 60)
            .map_or(fallback, |r| (r.second_moment / r.mass).max(1e-8))
    }

    pub fn fallback_variances(&self) -> Vec<f64> {
        let mut values = vec![Vec::new(); self.industries.count];
        let mut all = Vec::new();
        for (symbol, exposure) in self.exposures() {
            let variance = self.variance(symbol, f64::NAN);
            if variance.is_finite() {
                all.push(variance);
                values[exposure.industry].push(variance);
            }
        }
        let fallback = median(&mut all).unwrap_or(0.0016);
        values
            .iter_mut()
            .map(|group| median(group).unwrap_or(fallback))
            .collect()
    }
}

fn median(values: &mut [f64]) -> Option<f64> {
    values.sort_unstable_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}

pub(super) struct Benchmark {
    snapshots: BTreeMap<i32, BTreeMap<String, f64>>,
    latest: Option<(i32, i32, BTreeMap<String, f64>)>,
}

impl Benchmark {
    pub fn load(root: &Path, first: i32, last: i32) -> Result<Self> {
        Self::load_index(root, first, last, "000852_SH")
    }

    pub fn load_index(root: &Path, first: i32, last: i32, index: &str) -> Result<Self> {
        let directory = root.join("index_data/monthly_weight").join(index);
        let mut snapshots = BTreeMap::<i32, BTreeMap<String, f64>>::new();
        for year in (first / 10000 - 1)..=last / 10000 {
            for month in 1..=12 {
                let path = directory
                    .join(year.to_string())
                    .join(format!("{year}{month:02}.parquet"));
                if !artifact_io::exists(&path)? {
                    continue;
                }
                let table = read(&path, &["con_code", "trade_date", "weight"])?;
                let symbols = table.required_utf8("con_code")?;
                let dates = table.required_i32_date_cast("trade_date")?;
                let weights = table.required_f64_cast("weight")?;
                for i in 0..table.len {
                    if let (Some(symbol), Some(date), Some(weight)) =
                        (&symbols[i], dates[i], weights[i])
                    {
                        if weight.is_finite() && weight > 0.0 {
                            snapshots
                                .entry(date)
                                .or_default()
                                .insert(symbol.clone(), weight);
                        }
                    }
                }
            }
        }
        Ok(Self {
            snapshots,
            latest: None,
        })
    }

    pub fn available_at(&self, date: i32) -> bool {
        self.snapshots.range(..=date).next_back().is_some()
    }

    pub fn members_at(&self, date: i32) -> Result<&BTreeMap<String, f64>> {
        self.snapshots
            .range(..=date)
            .next_back()
            .map(|(_, members)| members)
            .ok_or_else(|| err(format!("strategy002 missing index constituents at {date}")))
    }

    pub fn weights(
        &mut self,
        root: &Path,
        calendar: &TradingCalendar,
        date: i32,
    ) -> Result<&BTreeMap<String, f64>> {
        let (&snapshot, weights) = self
            .snapshots
            .range(..=date)
            .next_back()
            .ok_or_else(|| err(format!("strategy002 missing benchmark weights at {date}")))?;
        if self
            .latest
            .as_ref()
            .is_none_or(|(used, _, _)| *used != snapshot)
        {
            self.latest = Some((snapshot, snapshot, weights.clone()));
        }
        let (_, last, weights) = self.latest.as_mut().expect("snapshot loaded");
        if *last < date {
            let prices = |d| -> Result<BTreeMap<String, f64>> {
                let pv = read(
                    &daily_path(root, "chn_stock_data/daily/pv", d),
                    &["ts_code", "close"],
                )?;
                let adj = read(
                    &daily_path(root, "chn_stock_data/daily/adj_factor", d),
                    &["ts_code", "adj_factor"],
                )?;
                let mut close = positive_column(&pv, "close")?;
                let adj = positive_column(&adj, "adj_factor")?;
                close.retain(|s, p| {
                    adj.get(s).is_some_and(|a| {
                        *p *= a;
                        true
                    })
                });
                Ok(close)
            };
            let mut previous = prices(*last)?;
            for day in calendar.open_dates_between(*last + 1, date) {
                let current = prices(day)?;
                for (symbol, weight) in weights.iter_mut() {
                    if let Some(p) = current.get(symbol) {
                        if let Some(old) = previous.insert(symbol.clone(), *p) {
                            *weight *= p / old;
                        }
                    }
                }
            }
            *last = date;
        }
        let total: f64 = weights.values().sum();
        for weight in weights.values_mut() {
            *weight /= total;
        }
        Ok(weights)
    }
}
