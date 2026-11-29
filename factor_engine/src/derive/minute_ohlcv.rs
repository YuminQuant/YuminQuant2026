//! Shared adjusted five-minute OHLCV with log1p volume.
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::core::DatasetId;
use crate::data::parquet_io::read_parquet;
use crate::data::{MarketDataLoader, Table};
use crate::derive::storage::derived_stock_bar_path;
use crate::error::{err, Result};

pub(super) const BARS_PER_DAY: usize = 48;
const BAR_SIZE: usize = 5;
pub(super) type Bar = [f64; 5];
pub(super) type MinuteDay = BTreeMap<String, [Bar; BARS_PER_DAY]>;

pub(super) fn adjustment_factors(
    loader: &MarketDataLoader,
    date: i32,
) -> Result<HashMap<String, f64>> {
    let table =
        loader.load_daily_by_dates(DatasetId::StockAdjFactor, &["adj_factor".into()], &[date])?;
    if table.len == 0 {
        return Err(err(format!("missing adjustment data on {date}")));
    }
    let mut factors = HashMap::new();
    for (code, factor) in table
        .required_utf8("ts_code")?
        .iter()
        .zip(table.required_f64_cast("adj_factor")?)
    {
        if let (Some(code), Some(factor)) = (code, factor) {
            if factors.insert(code.clone(), factor).is_some() {
                return Err(err(format!("duplicate adjustment for {code} on {date}")));
            }
        }
    }
    Ok(factors)
}

pub(super) struct Bars<'a> {
    dates: Vec<Option<i32>>,
    codes: &'a [Option<String>],
    values: [Vec<Option<f64>>; 5],
}

impl<'a> Bars<'a> {
    pub(super) fn new(table: &'a Table, volume: &str) -> Result<Self> {
        Ok(Self {
            dates: table.required_i32_date_cast("trade_date")?,
            codes: table.required_utf8("ts_code")?,
            values: ["open", "high", "low", "close", volume]
                .into_iter()
                .map(|name| table.required_f64_cast(name))
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| err("invalid OHLCV width"))?,
        })
    }

    pub(super) fn code(&self, index: usize, date: i32) -> Result<&str> {
        if self.dates[index] != Some(date) {
            return Err(err(format!("invalid source trading date on {date}")));
        }
        self.codes[index]
            .as_deref()
            .filter(|code| !code.is_empty())
            .ok_or_else(|| err(format!("empty stock code on {date}")))
    }

    pub(super) fn bar(&self, index: usize, factor: Option<&f64>) -> Option<Bar> {
        let factor = *factor.filter(|value| value.is_finite() && **value > 0.0)?;
        let mut bar = std::array::from_fn(|column| self.values[column][index].unwrap_or(f64::NAN));
        for price in &mut bar[..4] {
            *price *= factor;
        }
        if bar[..4]
            .iter()
            .any(|price| !price.is_finite() || *price <= 0.0)
            || !bar[4].is_finite()
            || bar[4] < 0.0
        {
            return None;
        }
        bar[4] = bar[4].ln_1p();
        Some(bar)
    }
}

pub(super) fn read_minute(
    root: &Path,
    date: i32,
    factors: &HashMap<String, f64>,
) -> Result<MinuteDay> {
    let columns = [
        "trade_date",
        "ts_code",
        "bar_index",
        "minute_count",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    .map(str::to_owned);
    let table = read_parquet(
        &derived_stock_bar_path(root, BAR_SIZE, date),
        Some(&columns),
    )?;
    let bars = Bars::new(&table, "volume")?;
    let indexes = table.required_i32_date_cast("bar_index")?;
    let counts = table.required_i32_date_cast("minute_count")?;
    let mut sessions = BTreeMap::new();
    for row in 0..table.len {
        let code = bars.code(row, date)?;
        let slot = indexes[row]
            .and_then(|index| usize::try_from(index).ok())
            .filter(|&index| index < BARS_PER_DAY)
            .ok_or_else(|| err(format!("invalid five-minute bar index on {date}")))?;
        let session = sessions.entry(code).or_insert([None; BARS_PER_DAY]);
        let bar = if counts[row] == Some(BAR_SIZE as i32) {
            bars.bar(row, factors.get(code))
        } else {
            None
        };
        if session[slot]
            .replace(bar.unwrap_or([f64::NAN; 5]))
            .is_some()
        {
            return Err(err(format!("duplicate minute slot for {code} on {date}")));
        }
    }
    Ok(sessions
        .into_iter()
        .filter_map(|(code, session)| {
            let points = session.map(|bar| bar.unwrap_or([f64::NAN; 5]));
            points
                .iter()
                .flatten()
                .all(|value| value.is_finite())
                .then(|| (code.to_owned(), points))
        })
        .collect())
}
