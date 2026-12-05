pub const MINUTE_FEATURES: [&str; 55] = [
    "open_close_return",
    "open_vwap_return",
    "vwap_close_return",
    "high_open_return",
    "low_open_return",
    "high_low_range",
    "close_range_position",
    "max_drawdown",
    "realized_variance",
    "up_variance",
    "down_variance",
    "bipower_variation",
    "jump_variance_share",
    "return_skew",
    "return_excess_kurtosis",
    "positive_minute_share",
    "flat_minute_share",
    "log_volume",
    "log_amount",
    "active_minute_share",
    "top10_volume_share",
    "top10_amount_share",
    "volume_entropy",
    "amount_entropy",
    "volume_hhi",
    "return_volume_corr",
    "return_amount_corr",
    "abs_return_volume_corr",
    "abs_return_amount_corr",
    "amount_weighted_return",
    "amount_weighted_abs_return",
    "up_volume_share",
    "down_volume_share",
    "am_first_return",
    "am_first_volatility",
    "am_first_volume_share",
    "am_first_amount_share",
    "am_last_return",
    "am_last_volatility",
    "am_last_volume_share",
    "am_last_amount_share",
    "pm_first_return",
    "pm_first_volatility",
    "pm_first_volume_share",
    "pm_first_amount_share",
    "pm_last_return",
    "pm_last_volatility",
    "pm_last_volume_share",
    "pm_last_amount_share",
    "return_lag1_corr",
    "return_flip_share",
    "max_minute_return",
    "min_minute_return",
    "rv5_rv1_ratio",
    "below_running_high_share",
];

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::artifact_io::{self, StoragePathExt};
use crate::calendar::TradingCalendar;
use crate::config::EngineConfig;
use crate::core::DatasetId;
use crate::data::parquet_io::read_parquet;
use crate::data::read_ahead::{read_filtered_inputs, visit_filtered_inputs, write_files};
use crate::data::{ColumnData, DataCatalog, Table};
use crate::derive::bar::minute_index;
use crate::derive::gfzq_daily_features as daily;
use crate::derive::storage::write_derived_parquet;
use crate::error::{err, Result};
use crate::progress::ProgressBar;

const MINUTES: usize = 240;
const HALF: usize = MINUTES / 2;
const SEGMENT: usize = MINUTES / 4;
const LEGACY_ROOT: &str = "derived/stock/gfzq_intraday_daily/v1";
pub const ROOT: &str = "derived/stock/gfzq_intraday_daily/v2";

#[derive(Clone, Copy)]
struct Minute {
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
    amount: f64,
}

type Features = [Option<f32>; MINUTE_FEATURES.len()];
type StockRows = Vec<(String, Features)>;

pub struct Request {
    pub start_date: i32,
    pub end_date: i32,
    pub date_batch_size: usize,
    pub overwrite: bool,
}

fn ratio(x: f64, y: f64) -> f64 {
    if y > 0.0 {
        x / y
    } else {
        f64::NAN
    }
}

fn close_return(close: f64, open: f64) -> f64 {
    ratio(close, open) - 1.0
}

#[derive(Default)]
struct Correlation {
    count: f64,
    mean_x: f64,
    mean_y: f64,
    x2: f64,
    y2: f64,
    xy: f64,
}

impl Correlation {
    fn add(&mut self, x: f64, y: f64) {
        self.count += 1.0;
        let dx = x - self.mean_x;
        let dy = y - self.mean_y;
        self.mean_x += dx / self.count;
        self.mean_y += dy / self.count;
        self.x2 += dx * (x - self.mean_x);
        self.y2 += dy * (y - self.mean_y);
        self.xy += dx * (y - self.mean_y);
    }

    fn value(&self) -> f64 {
        ratio(self.xy, (self.x2 * self.y2).sqrt())
    }
}

fn concentration(total: f64, values: &mut [f64; MINUTES]) -> [f64; 3] {
    if total <= 0.0 {
        return [f64::NAN; 3];
    }
    let mut entropy = 0.0;
    let mut hhi = 0.0;
    for &value in values.iter().filter(|&&x| x > 0.0) {
        let p = value / total;
        entropy -= p * p.ln();
        hhi += p * p;
    }
    let split = MINUTES - 10;
    values.select_nth_unstable_by(split, f64::total_cmp);
    [values[split..].iter().sum::<f64>() / total, entropy, hhi]
}

fn features(bars: &[(usize, Minute)]) -> Features {
    let mut r = [0.0; MINUTES];
    let mut volume = [0.0; MINUTES];
    let mut amount = [0.0; MINUTES];
    let mut segment_var = [0.0; 4];
    let mut segment_vol = [0.0; 4];
    let mut segment_amt = [0.0; 4];
    let mut segment_open = [f64::NAN; 4];
    let mut segment_close = [f64::NAN; 4];
    let mut corr: [Correlation; 5] = std::array::from_fn(|_| Correlation::default());
    let mut peak = bars[0].1.open;
    let mut drawdown: f64 = 0.0;
    let mut high = bars[0].1.high;
    let mut low = bars[0].1.low;
    let mut up_var = 0.0;
    let mut down_var = 0.0;
    let mut bipower = 0.0;
    let mut variance_5m = 0.0;
    let mut anchor_5m = bars[0].1.open;
    let mut adjacent = 0;
    let (mut weighted, mut weighted_abs) = (0.0, 0.0);
    let (mut positive, mut flat, mut active, mut below) = (0, 0, 0, 0);
    let (mut up_volume, mut down_volume) = (0.0, 0.0);
    let (mut flips, mut signed_pairs) = (0, 0);
    let mut largest = f64::NEG_INFINITY;
    let mut smallest = f64::INFINITY;

    for (i, &(slot, bar)) in bars.iter().enumerate() {
        let first = i == 0 || slot / HALF != bars[i - 1].0 / HALF;
        let previous = if first { bar.open } else { bars[i - 1].1.close };
        let ret = close_return(bar.close, previous);
        let square = ret * ret;
        let segment = slot / SEGMENT;
        if !segment_open[segment].is_finite() {
            segment_open[segment] = bar.open;
        }
        segment_close[segment] = bar.close;
        if first {
            anchor_5m = bar.open;
        }
        r[i] = ret;
        volume[i] = bar.volume;
        amount[i] = bar.amount;
        segment_var[segment] += square;
        segment_vol[segment] += bar.volume;
        segment_amt[segment] += bar.amount;
        high = high.max(bar.high);
        low = low.min(bar.low);
        if bar.close < peak {
            below += 1;
            drawdown = drawdown.max(1.0 - bar.close / peak);
        }
        peak = peak.max(bar.close);
        active += u32::from(bar.volume > 0.0);
        flat += u32::from(ret == 0.0);
        if ret > 0.0 {
            positive += 1;
            up_var += square;
            up_volume += bar.volume;
        } else if ret < 0.0 {
            down_var += square;
            down_volume += bar.volume;
        }
        let log_vol = bar.volume.ln_1p();
        let log_amount = bar.amount.ln_1p();
        corr[0].add(ret, log_vol);
        corr[1].add(ret, log_amount);
        corr[2].add(ret.abs(), log_vol);
        corr[3].add(ret.abs(), log_amount);
        weighted += bar.amount * ret;
        weighted_abs += bar.amount * ret.abs();
        largest = largest.max(ret);
        smallest = smallest.min(ret);
        if !first {
            adjacent += 1;
            let lag = r[i - 1];
            bipower += (ret * lag).abs();
            corr[4].add(ret, lag);
            if ret != 0.0 && lag != 0.0 {
                signed_pairs += 1;
                flips += u32::from(ret.is_sign_positive() != lag.is_sign_positive());
            }
        }
        if bars
            .get(i + 1)
            .is_none_or(|(next, _)| *next / 5 != slot / 5)
        {
            variance_5m += close_return(bar.close, anchor_5m).powi(2);
            anchor_5m = bar.close;
        }
    }

    let total_vol = segment_vol.iter().sum::<f64>();
    let total_amt = segment_amt.iter().sum::<f64>();
    let vwap = ratio(total_amt, total_vol); // Minute data uses yuan and shares.
    let open = bars[0].1.open;
    let close = bars.last().expect("observed bars").1.close;
    let n = bars.len() as f64;
    let mean = r.iter().sum::<f64>() / n;
    let (mut second, mut third, mut fourth) = (0.0, 0.0, 0.0);
    for &x in &r[..bars.len()] {
        let d = x - mean;
        let sq = d * d;
        second += sq;
        third += sq * d;
        fourth += sq * sq;
    }
    let stdev = (second / n).sqrt();
    let rv = up_var + down_var;
    let bpv = std::f64::consts::FRAC_PI_2 * ratio(n, f64::from(adjacent)) * bipower;
    let [top_vol, vol_entropy, vol_hhi] = concentration(total_vol, &mut volume);
    let [top_amt, amt_entropy, _] = concentration(total_amt, &mut amount);
    let mut values = [f64::NAN; MINUTE_FEATURES.len()];
    values[..33].copy_from_slice(&[
        close_return(close, open),
        close_return(vwap, open),
        close_return(close, vwap),
        close_return(high, open),
        close_return(low, open),
        close_return(high, low),
        ratio(close - low, high - low),
        drawdown,
        rv,
        up_var,
        down_var,
        bpv,
        ratio((rv - bpv).max(0.0), rv),
        ratio(third / n, stdev.powi(3)),
        ratio(fourth / n, stdev.powi(4)) - 3.0,
        f64::from(positive) / n,
        f64::from(flat) / n,
        total_vol.ln_1p(),
        total_amt.ln_1p(),
        f64::from(active) / n,
        top_vol,
        top_amt,
        vol_entropy,
        amt_entropy,
        vol_hhi,
        corr[0].value(),
        corr[1].value(),
        corr[2].value(),
        corr[3].value(),
        ratio(weighted, total_amt),
        ratio(weighted_abs, total_amt),
        ratio(up_volume, total_vol),
        ratio(down_volume, total_vol),
    ]);
    for i in 0..4 {
        if !segment_open[i].is_finite() {
            continue;
        }
        let offset = 33 + i * 4;
        values[offset..offset + 4].copy_from_slice(&[
            close_return(segment_close[i], segment_open[i]),
            segment_var[i].sqrt(),
            ratio(segment_vol[i], total_vol),
            ratio(segment_amt[i], total_amt),
        ]);
    }
    values[49..].copy_from_slice(&[
        corr[4].value(),
        ratio(f64::from(flips), f64::from(signed_pairs)),
        largest,
        smallest,
        ratio(variance_5m, rv),
        f64::from(below) / n,
    ]);
    values.map(|value| {
        let value = value as f32;
        value.is_finite().then_some(value)
    })
}

fn derive_day(path: &Path) -> Result<StockRows> {
    let columns = [
        "ts_code",
        "trade_time",
        "open",
        "high",
        "low",
        "close",
        "vol",
        "amount",
    ]
    .map(str::to_owned);
    let table = read_parquet(path, Some(&columns))?;
    let codes = table.required_utf8("ts_code")?;
    let times = table.required_utf8("trade_time")?;
    let data = columns[2..]
        .iter()
        .map(|name| table.required_f64_cast(name))
        .collect::<Result<Vec<_>>>()?;
    let mut stocks = HashMap::<&str, Box<[Option<Minute>; MINUTES]>>::new();
    for row in 0..table.len {
        let (Some(code), Some(slot)) = (
            codes[row].as_deref(),
            times[row].as_deref().and_then(minute_index),
        ) else {
            continue;
        };
        let [Some(open), Some(high), Some(low), Some(close), Some(volume), Some(amount)] =
            std::array::from_fn(|i| data[i][row])
        else {
            continue;
        };
        if ![open, high, low, close]
            .iter()
            .all(|p| p.is_finite() && *p > 0.0)
            || ![volume, amount].iter().all(|x| x.is_finite() && *x >= 0.0)
        {
            continue;
        }
        let stock = stocks
            .entry(code)
            .or_insert_with(|| Box::new([None; MINUTES]));
        stock[slot] = Some(Minute {
            open,
            high,
            low,
            close,
            volume,
            amount,
        });
    }
    let mut rows: StockRows = stocks
        .into_iter()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(code, stock)| {
            let bars = stock
                .iter()
                .enumerate()
                .filter_map(|(slot, bar)| Some((slot, (*bar)?)))
                .collect::<Vec<_>>();
            (code.to_owned(), features(&bars))
        })
        .collect();
    rows.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(rows)
}

pub(super) fn output_path(root: &Path, date: i32) -> PathBuf {
    root.join((date / 10000).to_string())
        .join(format!("{date}.parquet"))
}

fn read_minute_features(path: &Path, date: i32) -> Result<StockRows> {
    let columns = ["trade_date", "ts_code"]
        .into_iter()
        .chain(MINUTE_FEATURES)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let table = read_parquet(path, Some(&columns))?;
    let codes = table.required_utf8("ts_code")?;
    if table
        .required_i32_date_cast("trade_date")?
        .iter()
        .any(|day| *day != Some(date))
        || codes.iter().any(Option::is_none)
        || codes.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(err(format!(
            "invalid legacy GFZQ stock keys: {}",
            path.display()
        )));
    }
    let fields = MINUTE_FEATURES
        .iter()
        .map(|&name| match table.columns.get(name) {
            Some(ColumnData::F32(values)) => Ok(values),
            _ => Err(err(format!(
                "invalid legacy GFZQ column {name}: {}",
                path.display()
            ))),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(codes
        .iter()
        .enumerate()
        .map(|(i, code)| {
            (
                code.as_ref().unwrap().clone(),
                std::array::from_fn(|j| fields[j][i]),
            )
        })
        .collect())
}

fn write_day(
    path: &Path,
    date: i32,
    minute_rows: StockRows,
    daily_rows: Vec<(String, daily::Features)>,
    overwrite: bool,
) -> Result<usize> {
    let _lock = artifact_io::lock(path)?;
    if !overwrite && path.storage_exists() {
        return Ok(0);
    }
    let mut rows = BTreeMap::new();
    for (code, row) in minute_rows {
        rows.entry(code).or_insert((None, None)).0 = Some(row);
    }
    for (code, row) in daily_rows {
        rows.entry(code).or_insert((None, None)).1 = Some(row);
    }
    let count = rows.len();
    let mut columns = BTreeMap::from([
        (
            "trade_date".to_owned(),
            ColumnData::I32(vec![Some(date); count]),
        ),
        (
            "ts_code".to_owned(),
            ColumnData::Utf8(rows.keys().cloned().map(Some).collect()),
        ),
        (
            "has_intraday".to_owned(),
            ColumnData::Bool(rows.values().map(|row| Some(row.0.is_some())).collect()),
        ),
        (
            "has_daily".to_owned(),
            ColumnData::Bool(rows.values().map(|row| Some(row.1.is_some())).collect()),
        ),
    ]);
    for (i, name) in MINUTE_FEATURES.iter().enumerate() {
        columns.insert(
            name.to_string(),
            ColumnData::F32(
                rows.values()
                    .map(|(row, _)| row.as_ref().and_then(|row| row[i]))
                    .collect(),
            ),
        );
    }
    for (i, name) in daily::NAMES.iter().enumerate() {
        columns.insert(
            name.to_string(),
            ColumnData::F32(
                rows.values()
                    .map(|(_, row)| row.as_ref().map(|row| row[i]))
                    .collect(),
            ),
        );
    }
    write_derived_parquet(path, &Table::new(columns)?)?;
    Ok(count)
}

enum MinuteSource {
    Legacy(PathBuf),
    Raw(PathBuf),
}

impl MinuteSource {
    fn read(&self, date: i32) -> Result<StockRows> {
        match self {
            Self::Legacy(path) => read_minute_features(path, date),
            Self::Raw(path) => derive_day(path),
        }
    }
}

pub fn derive(config: &EngineConfig, request: &Request) -> Result<()> {
    if request.start_date > request.end_date || request.date_batch_size == 0 {
        return Err(err("invalid multimodal date interval or date-batch-size"));
    }
    let root = &config.data_root;
    let output = root.join(ROOT);
    let legacy = root.join(LEGACY_ROOT);
    let daily_root = root.join("chn_stock_data/daily");
    let calendar = TradingCalendar::load(root, &config.stock_calendar_exchange)?;
    let dates = calendar.open_dates_between(request.start_date, request.end_date);
    let Some(first) = dates.first().copied() else {
        return Ok(());
    };
    let warmup =
        calendar.open_dates_between(calendar.warmup_start(first, daily::LOOKBACK - 1), first);
    if warmup.len() < daily::LOOKBACK {
        return Err(err(
            "GFZQ daily features require 20 trading days before the first target",
        ));
    }
    let history = calendar.open_dates_between(warmup[0], *dates.last().unwrap());
    let catalog = DataCatalog::new(root.clone());
    let progress = ProgressBar::new("derive-gfzq-intraday-daily", dates.len(), true);
    let mut plans = BTreeMap::new();
    let mut required = vec![false; history.len()];
    for batch in dates.chunks(request.date_batch_size) {
        let planned = read_filtered_inputs(root, batch, |&date| {
            let destination = output_path(&output, date);
            if !request.overwrite && destination.storage_exists() {
                return Ok(None);
            }
            let cached = output_path(&legacy, date);
            let input = if !request.overwrite && cached.storage_exists() {
                MinuteSource::Legacy(cached)
            } else {
                MinuteSource::Raw(
                    catalog
                        .minute_file(DatasetId::StockMinute1m, date)
                        .ok_or_else(|| err(format!("missing one-minute bars for {date}")))?,
                )
            };
            Ok(Some((date, input, destination)))
        })?;
        for (date, input, destination) in planned.into_iter().flatten() {
            let index = history.binary_search(&date).unwrap();
            required[index + 1 - daily::LOOKBACK..=index].fill(true);
            plans.insert(date, (input, destination));
        }
    }
    for _ in 0..dates.len() - plans.len() {
        progress.tick("skipped existing".to_owned());
    }
    let history = history
        .into_iter()
        .enumerate()
        .filter(|(i, _)| required[*i])
        .collect::<Vec<_>>();
    let mut rolling = daily::RollingDaily::default();
    for batch in history.chunks(request.date_batch_size) {
        let mut inputs = Vec::new();
        visit_filtered_inputs(
            root,
            batch,
            |&(position, date)| Ok((position, date, daily::read_bars(&daily_root, date)?)),
            |(position, date, bars)| {
                let plan = plans.remove(&date);
                let daily_rows = rolling.push(position, bars, plan.is_some());
                if let Some((input, destination)) = plan {
                    inputs.push((date, input, destination, daily_rows));
                }
                Ok(())
            },
        )?;
        let mut writes = Vec::new();
        visit_filtered_inputs(
            root,
            &inputs,
            |(date, input, _, _)| input.read(*date),
            |result| {
                writes.push(result);
                Ok(())
            },
        )?;
        let writes = inputs.into_iter().zip(writes).collect();
        for (date, count) in write_files(
            root,
            writes,
            |((date, _, path, daily_rows), minute_rows)| {
                Ok((
                    date,
                    write_day(&path, date, minute_rows, daily_rows, request.overwrite)?,
                ))
            },
        )? {
            progress.tick(format!("date={date} rows={count}"));
        }
    }
    progress.finish();
    Ok(())
}
