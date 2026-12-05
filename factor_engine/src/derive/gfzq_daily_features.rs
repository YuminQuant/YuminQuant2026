use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::Path;

use arrow_schema::DataType;

use crate::data::{parquet_io::read_parquet_with_null_types, Table};
use crate::error::{err, Result};

pub(super) const LOOKBACK: usize = 21;
pub(super) const NAMES: [&str; 21] = [
    "daily_open_relative",
    "daily_high_relative",
    "daily_low_relative",
    "daily_close_relative",
    "daily_vwap_relative",
    "daily_log_volume",
    "daily_return_1d",
    "daily_return_5d",
    "daily_return_10d",
    "daily_return_20d",
    "daily_volatility_5d",
    "daily_volatility_10d",
    "daily_volatility_20d",
    "daily_overnight_return",
    "daily_intraday_return",
    "daily_high_low_range",
    "daily_close_range_position",
    "daily_volume_relative_5d",
    "daily_volume_relative_20d",
    "daily_amount_relative_5d",
    "daily_amount_relative_20d",
];

pub(super) type Features = [f32; NAMES.len()];

#[derive(Clone, Copy)]
pub(super) struct Bar {
    price: [f64; 5],
    volume: f64,
    amount: f64,
}

fn read_daily(root: &Path, date: i32, fields: &[&str]) -> Result<Table> {
    let path = super::gfzq_intraday::output_path(root, date);
    let columns = ["trade_date", "ts_code"]
        .into_iter()
        .chain(fields.iter().copied())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let types = fields
        .iter()
        .map(|&name| (name.to_owned(), DataType::Float64))
        .collect();
    let table = read_parquet_with_null_types(&path, &columns, &types)?;
    let dates = table.required_i32_date_cast("trade_date")?;
    let codes = table.required_utf8("ts_code")?;
    let mut seen = BTreeSet::new();
    if dates.iter().any(|day| *day != Some(date))
        || codes
            .iter()
            .any(|code| !code.as_deref().is_some_and(|code| seen.insert(code)))
    {
        return Err(err(format!("invalid daily stock keys: {}", path.display())));
    }
    Ok(table)
}

pub(super) fn read_bars(root: &Path, date: i32) -> Result<Vec<(String, Bar)>> {
    const FIELDS: [&str; 6] = ["open", "high", "low", "close", "vol", "amount"];
    let prices = read_daily(&root.join("pv"), date, &FIELDS)?;
    let adjustments = read_daily(&root.join("adj_factor"), date, &["adj_factor"])?;
    let adj: HashMap<_, _> = adjustments
        .required_utf8("ts_code")?
        .iter()
        .zip(adjustments.required_f64_cast("adj_factor")?)
        .filter_map(|(code, value)| Some((code.as_deref()?, value?)))
        .collect();
    let fields = FIELDS
        .map(|name| prices.required_f64_cast(name))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let mut bars: Vec<_> = prices
        .required_utf8("ts_code")?
        .iter()
        .enumerate()
        .filter_map(|(row, code)| {
            let code = code.as_deref()?;
            let adj = *adj.get(code)?;
            if !adj.is_finite() || adj <= 0.0 {
                return None;
            }
            let ohlc = std::array::from_fn::<_, 4, _>(|i| fields[i][row].unwrap_or(f64::NAN) * adj);
            let volume = fields[4][row]?;
            let amount = fields[5][row]?;
            if !ohlc.iter().all(|value| value.is_finite() && *value > 0.0)
                || ![volume, amount]
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0)
            {
                return None;
            }
            let [open, high, low, close] = ohlc;
            let vwap = divide(amount * 10.0, volume) * adj;
            Some((
                code.to_owned(),
                Bar {
                    price: [open, high, low, close, vwap],
                    volume,
                    amount,
                },
            ))
        })
        .collect();
    bars.sort_unstable_by(|left, right| left.0.cmp(&right.0));
    Ok(bars)
}

fn divide(value: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        value / denominator
    } else {
        f64::NAN
    }
}

fn mean(values: impl Iterator<Item = f64>, count: usize) -> f64 {
    values.sum::<f64>() / count as f64
}

fn volatility(returns: &[f64]) -> f64 {
    let center = mean(returns.iter().copied(), returns.len());
    mean(
        returns.iter().map(|value| (value - center).powi(2)),
        returns.len(),
    )
    .sqrt()
}

fn raw_features(history: &VecDeque<Bar>) -> [f64; NAMES.len()] {
    let day = LOOKBACK - 1;
    let current = &history[day];
    let [open, high, low, close, vwap] = current.price;
    let prev_close = history[day - 1].price[3];
    let close_mean = mean(history.iter().take(day).map(|bar| bar.price[3]), day);
    let lag_return = |lag| close / history[day - lag].price[3] - 1.0;
    let returns: [f64; LOOKBACK - 1] =
        std::array::from_fn(|i| history[i + 1].price[3] / history[i].price[3] - 1.0);
    let volume_mean = |lag| {
        mean(
            history
                .iter()
                .skip(day - lag)
                .take(lag)
                .map(|bar| bar.volume),
            lag,
        )
    };
    let amount_mean = |lag| {
        mean(
            history
                .iter()
                .skip(day - lag)
                .take(lag)
                .map(|bar| bar.amount),
            lag,
        )
    };
    [
        open / close_mean,
        high / close_mean,
        low / close_mean,
        close / close_mean,
        vwap / close_mean,
        current.volume.ln_1p(),
        lag_return(1),
        lag_return(5),
        lag_return(10),
        lag_return(20),
        volatility(&returns[15..]),
        volatility(&returns[10..]),
        volatility(&returns),
        open / prev_close - 1.0,
        close / open - 1.0,
        high / low - 1.0,
        divide(close - low, high - low),
        divide(current.volume, volume_mean(5)),
        divide(current.volume, volume_mean(20)),
        divide(current.amount, amount_mean(5)),
        divide(current.amount, amount_mean(20)),
    ]
}

fn median(values: &mut [f64]) -> f64 {
    let middle = values.len() / 2;
    let even = values.len() % 2 == 0;
    let (lower, upper, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
    if even {
        (lower.iter().copied().reduce(f64::max).unwrap() + *upper) / 2.0
    } else {
        *upper
    }
}

fn standardize(rows: &mut [(String, [f64; NAMES.len()])]) {
    let mut sample = Vec::with_capacity(rows.len());
    for col in 0..NAMES.len() {
        sample.clear();
        sample.extend(
            rows.iter()
                .map(|(_, row)| row[col])
                .filter(|x| x.is_finite()),
        );
        if sample.is_empty() {
            for (_, row) in rows.iter_mut() {
                row[col] = 0.0;
            }
            continue;
        }
        let center = median(&mut sample);
        for value in &mut sample {
            *value = (*value - center).abs();
        }
        let radius = 5.0 * median(&mut sample);
        if radius == 0.0 {
            for (_, row) in rows.iter_mut() {
                row[col] = 0.0;
            }
            continue;
        }
        let count = sample.len();
        let center = mean(
            rows.iter_mut().filter_map(|(_, row)| {
                let value = &mut row[col];
                value.is_finite().then(|| {
                    *value = value.clamp(center - radius, center + radius);
                    *value
                })
            }),
            count,
        );
        let scale = mean(
            rows.iter()
                .map(|(_, row)| row[col])
                .filter(|x| x.is_finite())
                .map(|value| (value - center).powi(2)),
            count,
        )
        .sqrt();
        for (_, row) in rows.iter_mut() {
            let value = row[col];
            row[col] = if value.is_finite() && scale.is_finite() && scale > 0.0 {
                (value - center) / scale
            } else {
                0.0
            };
        }
    }
}

#[derive(Default)]
pub(super) struct RollingDaily {
    histories: HashMap<String, (usize, VecDeque<Bar>)>,
}

impl RollingDaily {
    pub(super) fn push(
        &mut self,
        position: usize,
        bars: Vec<(String, Bar)>,
        emit: bool,
    ) -> Vec<(String, Features)> {
        let mut rows = Vec::new();
        for (code, bar) in bars {
            let (last, history) = self
                .histories
                .entry(code.clone())
                .or_insert_with(|| (position, VecDeque::with_capacity(LOOKBACK)));
            if *last + 1 != position {
                history.clear();
            }
            if history.len() == LOOKBACK {
                history.pop_front();
            }
            history.push_back(bar);
            *last = position;
            if emit && history.len() == LOOKBACK {
                rows.push((code, raw_features(history)));
            }
        }
        standardize(&mut rows);
        rows.into_iter()
            .map(|(code, row)| (code, row.map(|value| value as f32)))
            .collect()
    }
}
