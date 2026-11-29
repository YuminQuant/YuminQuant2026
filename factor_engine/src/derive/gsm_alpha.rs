//! Fixed-projection GSM from the common five-minute and daily OHLCV stores.
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::artifact_io::{self, StoragePathExt};
use crate::calendar::TradingCalendar;
use crate::config::EngineConfig;
use crate::core::DatasetId;
use crate::data::parquet_io::read_parquet;
use crate::data::read_ahead::{read_filtered_inputs, visit_filtered_inputs, write_files};
use crate::data::{ColumnData, DataCatalog, MarketDataLoader, Table};
use crate::derive::storage::{derived_stock_bar_path, write_derived_parquet};
use crate::error::{err, Result};
use crate::path_logsignature::PathLogSignature;
use crate::progress::ProgressBar;

const BAR_SIZE: usize = 5;
const BARS_PER_DAY: usize = 240 / BAR_SIZE;
const LOOKBACK: [usize; 2] = [20, 60];
const ROOTS: [&str; 2] = ["gsm_alpha_5m", "gsm_alpha_daily"];
const ORDER: usize = 5;
const PAIRS: [(usize, usize); 10] = [
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 2),
    (1, 3),
    (1, 4),
    (2, 3),
    (2, 4),
    (3, 4),
];
const VERSION: i32 = 1;
const MINUTE_STEP: f64 = 1.0 / (LOOKBACK[0] * BARS_PER_DAY - 1) as f64;
type Bar = [f64; 5];
type MinuteDay = BTreeMap<String, [Bar; BARS_PER_DAY]>;
type Daily = BTreeMap<String, Bar>;

#[derive(Clone, Copy)]
pub enum Variant {
    Minute,
    Daily,
    All,
}

impl std::str::FromStr for Variant {
    type Err = Box<dyn std::error::Error + Send + Sync>;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "5m" => Ok(Self::Minute),
            "daily" => Ok(Self::Daily),
            "all" => Ok(Self::All),
            _ => Err(err("--variant must be one of all, 5m, daily")),
        }
    }
}

pub struct GsmAlphaRequest {
    pub start_date: i32,
    pub end_date: i32,
    pub variant: Variant,
    pub date_batch_size: usize,
    pub threads: usize,
    pub overwrite: bool,
}

fn output_path(root: &Path, branch: usize, date: i32) -> PathBuf {
    root.join("derived/stock")
        .join(ROOTS[branch])
        .join((date / 10000).to_string())
        .join(format!("{date}.parquet"))
}

fn adjustment_factors(loader: &MarketDataLoader, date: i32) -> Result<HashMap<String, f64>> {
    let table =
        loader.load_daily_by_dates(DatasetId::StockAdjFactor, &["adj_factor".into()], &[date])?;
    if table.len == 0 {
        return Err(err(format!("missing GSM adjustment data on {date}")));
    }
    let mut factors = HashMap::new();
    for (code, factor) in table
        .required_utf8("ts_code")?
        .iter()
        .zip(table.required_f64_cast("adj_factor")?)
    {
        if let (Some(code), Some(factor)) = (code, factor) {
            if factors.insert(code.clone(), factor).is_some() {
                return Err(err(format!(
                    "duplicate GSM adjustment for {code} on {date}"
                )));
            }
        }
    }
    Ok(factors)
}

struct Bars<'a> {
    dates: Vec<Option<i32>>,
    codes: &'a [Option<String>],
    values: [Vec<Option<f64>>; 5],
}

impl<'a> Bars<'a> {
    fn new(table: &'a Table, volume: &str) -> Result<Self> {
        Ok(Self {
            dates: table.required_i32_date_cast("trade_date")?,
            codes: table.required_utf8("ts_code")?,
            values: ["open", "high", "low", "close", volume]
                .into_iter()
                .map(|name| table.required_f64_cast(name))
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| err("invalid GSM OHLCV width"))?,
        })
    }

    fn code(&self, index: usize, date: i32) -> Result<&str> {
        if self.dates[index] != Some(date) {
            return Err(err(format!("invalid GSM source trading date on {date}")));
        }
        self.codes[index]
            .as_deref()
            .filter(|code| !code.is_empty())
            .ok_or_else(|| err(format!("empty GSM stock code on {date}")))
    }

    fn bar(&self, index: usize, factor: Option<&f64>) -> Option<Bar> {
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

fn read_minute(root: &Path, date: i32, factors: &HashMap<String, f64>) -> Result<MinuteDay> {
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
            .ok_or_else(|| err(format!("invalid five-minute GSM bar index on {date}")))?;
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
            return Err(err(format!(
                "duplicate GSM minute slot for {code} on {date}"
            )));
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

fn read_daily(
    loader: &MarketDataLoader,
    date: i32,
    factors: &HashMap<String, f64>,
) -> Result<Daily> {
    let columns = ["open", "high", "low", "close", "vol"].map(str::to_owned);
    let table = loader.load_daily_by_dates(DatasetId::StockDailyPv, &columns, &[date])?;
    if table.len == 0 {
        return Err(err(format!("missing GSM daily input on {date}")));
    }
    let bars = Bars::new(&table, "vol")?;
    let mut daily = BTreeMap::new();
    for row in 0..table.len {
        let code = bars.code(row, date)?;
        if daily
            .insert(code.to_owned(), bars.bar(row, factors.get(code)))
            .is_some()
        {
            return Err(err(format!("duplicate GSM daily row for {code} on {date}")));
        }
    }
    Ok(daily
        .into_iter()
        .filter_map(|(code, bar)| Some((code, bar?)))
        .collect())
}

#[derive(Clone, Default)]
struct Moments {
    count: usize,
    mean: Bar,
    m2: Bar,
}

impl Moments {
    fn push(&mut self, point: Bar) {
        self.count += 1;
        for (i, value) in point.into_iter().enumerate() {
            let delta = value - self.mean[i];
            self.mean[i] += delta / self.count as f64;
            self.m2[i] += delta * (value - self.mean[i]);
        }
    }

    fn merge(&mut self, other: &Self) {
        let n = (self.count + other.count) as f64;
        for i in 0..5 {
            let delta = other.mean[i] - self.mean[i];
            self.mean[i] += delta * other.count as f64 / n;
            self.m2[i] += other.m2[i] + delta * delta * self.count as f64 * other.count as f64 / n;
        }
        self.count += other.count;
    }

    fn inverse_std(&self) -> Bar {
        self.m2.map(|m2| {
            if m2 > 0.0 {
                (m2 / self.count as f64).sqrt().recip()
            } else {
                0.0
            }
        })
    }
}

fn pair_delta(left: Bar, right: Bar, i: usize, j: usize, step: f64) -> [f64; 3] {
    [step, right[i] - left[i], right[j] - left[j]]
}

struct MinuteSignature {
    first: Bar,
    last: Bar,
    moments: Moments,
    signatures: Vec<Vec<f64>>,
}

fn minute_session(
    engine: &PathLogSignature,
    points: &[Bar; BARS_PER_DAY],
) -> Result<MinuteSignature> {
    let mut moments = Moments::default();
    for &point in points {
        moments.push(point);
    }
    let mut signatures = Vec::with_capacity(PAIRS.len());
    let mut increments = Vec::with_capacity(3 * (BARS_PER_DAY - 1));
    for (i, j) in PAIRS {
        increments.clear();
        for pair in points.windows(2) {
            increments.extend(pair_delta(pair[0], pair[1], i, j, MINUTE_STEP));
        }
        signatures.push(engine.signature(&increments)?);
    }
    Ok(MinuteSignature {
        first: points[0],
        last: points[BARS_PER_DAY - 1],
        moments,
        signatures,
    })
}

fn minute_features(engine: &PathLogSignature, days: &[&MinuteSignature]) -> Vec<f32> {
    let mut moments = days[0].moments.clone();
    for day in &days[1..] {
        moments.merge(&day.moments);
    }
    let scales = moments.inverse_std();
    let mut output = Vec::with_capacity(PAIRS.len() * engine.log_width());
    let mut raw = vec![0.0; days[0].signatures[0].len()];
    let mut segment = raw.clone();
    for (index, (i, j)) in PAIRS.into_iter().enumerate() {
        raw.copy_from_slice(&days[0].signatures[index]);
        for pair in days.windows(2) {
            engine.set_segment_signature(
                &pair_delta(pair[0].last, pair[1].first, i, j, MINUTE_STEP),
                &mut segment,
            );
            engine.concatenate_in_place(&mut raw, &segment);
            engine.concatenate_in_place(&mut raw, &pair[1].signatures[index]);
        }
        // Dividing a positive price series by its last close cancels in its window z-score.
        // Centering affects the origin segment only; increment scaling commutes with Chen products.
        engine.scale_signature_axes(&mut raw, &[1.0, scales[i], scales[j]]);
        engine.set_segment_signature(
            &[
                0.0,
                (days[0].first[i] - moments.mean[i]) * scales[i],
                (days[0].first[j] - moments.mean[j]) * scales[j],
            ],
            &mut segment,
        );
        engine.concatenate_in_place(&mut segment, &raw);
        output.extend(
            engine
                .project(&segment)
                .into_iter()
                .map(|value| value as f32),
        );
    }
    output
}

fn daily_features(engine: &PathLogSignature, mut points: Vec<Bar>) -> Result<Vec<f32>> {
    let mut moments = Moments::default();
    for &point in &points {
        moments.push(point);
    }
    let scales = moments.inverse_std();
    for point in &mut points {
        for i in 0..5 {
            point[i] = (point[i] - moments.mean[i]) * scales[i];
        }
    }
    let step = 1.0 / (points.len() - 1) as f64;
    let mut output = Vec::with_capacity(PAIRS.len() * engine.log_width());
    let mut increments = Vec::with_capacity(points.len() * 3);
    for (i, j) in PAIRS {
        increments.clear();
        increments.extend([0.0, points[0][i], points[0][j]]);
        for pair in points.windows(2) {
            increments.extend(pair_delta(pair[0], pair[1], i, j, step));
        }
        output.extend(
            engine
                .project(&engine.signature(&increments)?)
                .into_iter()
                .map(|value| value as f32),
        );
    }
    Ok(output)
}

fn complete_codes<T>(history: &VecDeque<BTreeMap<String, T>>) -> Vec<String> {
    history[0]
        .keys()
        .filter(|code| history.iter().all(|day| day.contains_key(*code)))
        .cloned()
        .collect()
}

fn features_table(
    date: i32,
    codes: Vec<String>,
    rows: Vec<Vec<f32>>,
    width: usize,
) -> Result<Table> {
    let count = codes.len();
    if rows.len() != count
        || rows
            .iter()
            .any(|row| row.len() != width || row.iter().any(|value| !value.is_finite()))
    {
        return Err(err(format!(
            "invalid GSM feature values or layout on {date}"
        )));
    }
    let mut columns = BTreeMap::from([
        (
            "trade_date".into(),
            ColumnData::I32(vec![Some(date); count]),
        ),
        (
            "ts_code".into(),
            ColumnData::Utf8(codes.into_iter().map(Some).collect()),
        ),
        (
            "definition_version".into(),
            ColumnData::I32(vec![Some(VERSION); count]),
        ),
    ]);
    for index in 0..width {
        columns.insert(
            format!("gsm_{:04}", index + 1),
            ColumnData::F32(rows.iter().map(|row| Some(row[index])).collect()),
        );
    }
    Table::new(columns)
}

fn push_day<T>(history: &mut VecDeque<T>, value: T, length: usize) {
    if history.len() == length {
        history.pop_front();
    }
    history.push_back(value);
}

pub fn derive(config: &EngineConfig, request: &GsmAlphaRequest) -> Result<()> {
    if request.start_date > request.end_date || request.date_batch_size == 0 || request.threads == 0
    {
        return Err(err("invalid GSM dates, batch size or thread count"));
    }
    let root = &config.data_root;
    let pool = crate::resources::thread_pool(Some(request.threads))?;
    crate::data::read_ahead::configure_threads(request.threads);
    let enabled = match request.variant {
        Variant::Minute => [true, false],
        Variant::Daily => [false, true],
        Variant::All => [true, true],
    };
    let calendar = TradingCalendar::load(root, &config.stock_calendar_exchange)?;
    let targets = calendar.open_dates_between(request.start_date, request.end_date);
    let Some(&first) = targets.first() else {
        return Ok(());
    };
    let lookback = if enabled[1] { LOOKBACK[1] } else { LOOKBACK[0] };
    let dates =
        calendar.open_dates_between(calendar.warmup_start(first, lookback - 1), request.end_date);
    let pending = read_filtered_inputs(root, &dates, |&date| {
        Ok(std::array::from_fn::<_, 2, _>(|branch| {
            date >= first
                && enabled[branch]
                && (request.overwrite || !output_path(root, branch, date).storage_exists())
        }))
    })?;
    let mut active = vec![[false; 2]; dates.len()];
    for (index, outputs) in pending.iter().enumerate() {
        for (branch, &needed) in outputs.iter().enumerate() {
            if needed {
                if index + 1 < LOOKBACK[branch] {
                    return Err(err(format!("insufficient GSM warm-up on {}", dates[index])));
                }
                for flags in &mut active[index + 1 - LOOKBACK[branch]..=index] {
                    flags[branch] = true;
                }
            }
        }
    }
    let loader = MarketDataLoader::new(DataCatalog::new(root.clone()));
    let engine = PathLogSignature::new(3, ORDER)?;
    let width = PAIRS.len() * engine.log_width();
    let indices = (0..dates.len()).collect::<Vec<_>>();
    let progress = ProgressBar::new("derive-gsm-alpha", targets.len(), true);
    let mut minute = VecDeque::new();
    let mut daily = VecDeque::new();
    for batch in indices.chunks(request.date_batch_size) {
        visit_filtered_inputs(
            root,
            batch,
            |&index| {
                let date = dates[index];
                let factors = if active[index].contains(&true) {
                    adjustment_factors(&loader, date)?
                } else {
                    HashMap::new()
                };
                let min = if active[index][0] {
                    read_minute(root, date, &factors)?
                } else {
                    MinuteDay::new()
                };
                let eod = if active[index][1] {
                    read_daily(&loader, date, &factors)?
                } else {
                    Daily::new()
                };
                Ok((index, min, eod))
            },
            |(index, min, eod)| {
                let date = dates[index];
                let min = pool.install(|| {
                    min.into_par_iter()
                        .map(|(code, points)| Ok((code, minute_session(&engine, &points)?)))
                        .collect::<Result<BTreeMap<_, _>>>()
                })?;
                push_day(&mut minute, min, LOOKBACK[0]);
                push_day(&mut daily, eod, LOOKBACK[1]);
                if date < first {
                    return Ok(());
                }
                let mut outputs = Vec::new();
                if pending[index][0] {
                    let codes = complete_codes(&minute);
                    let rows = pool.install(|| {
                        codes
                            .par_iter()
                            .map(|code| {
                                minute_features(
                                    &engine,
                                    &minute.iter().map(|day| &day[code]).collect::<Vec<_>>(),
                                )
                            })
                            .collect::<Vec<_>>()
                    });
                    outputs.push((
                        output_path(root, 0, date),
                        features_table(date, codes, rows, width)?,
                    ));
                }
                if pending[index][1] {
                    let codes = complete_codes(&daily);
                    let rows = pool.install(|| {
                        codes
                            .par_iter()
                            .map(|code| {
                                daily_features(&engine, daily.iter().map(|day| day[code]).collect())
                            })
                            .collect::<Result<Vec<_>>>()
                    })?;
                    outputs.push((
                        output_path(root, 1, date),
                        features_table(date, codes, rows, width)?,
                    ));
                }
                let written = write_files(root, outputs, |(path, table)| {
                    let _lock = artifact_io::lock(&path)?;
                    if !request.overwrite && path.storage_exists() {
                        return Ok(None);
                    }
                    write_derived_parquet(&path, &table)?;
                    Ok(Some(table.len))
                })?;
                let rows = written.into_iter().flatten().collect::<Vec<_>>();
                progress.tick(format!("date={date} output_rows={rows:?}"));
                Ok(())
            },
        )?;
    }
    progress.finish();
    Ok(())
}
