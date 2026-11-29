//! Whole-minute turnover bars and multiwindow Logsig features.
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;

use crate::artifact_io::{self, StoragePathExt};
use crate::calendar::TradingCalendar;
use crate::config::EngineConfig;
use crate::core::DatasetId;
use crate::data::parquet_io::{read_parquet, write_parquet_batch};
use crate::data::read_ahead::{
    configure_threads, read_filtered_inputs, visit_filtered_inputs, write_files,
};
use crate::data::{ColumnData, DataCatalog, MarketDataLoader, Table};
use crate::derive::bar::minute_index;
use crate::derive::minute_ohlcv::adjustment_factors;
use crate::derive::storage::write_derived_parquet;
use crate::error::{err, Result};
use crate::path_logsignature::PathLogSignature;
use crate::progress::ProgressBar;

const MINUTES: usize = 240;
const BAR_COUNT: usize = 48;
const WINDOWS: [usize; 3] = [10, 20, 40];
const HISTORY: usize = WINDOWS[WINDOWS.len() - 1];
const BLOCK_DAYS: usize = 5;
const BAR_VERSION: i32 = 2;
const FEATURE_VERSION: i32 = 3;
const BAR_ROOT: &str = "amount_bar_ohlcva/v2";
const FEATURE_ROOT: &str = "amount_bar_multiwindow/v3";
const FIELDS: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];
const PAIRS: [(usize, usize); 15] = [
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 3),
    (2, 4),
    (2, 5),
    (3, 4),
    (3, 5),
    (4, 5),
];
type Point = [f64; 6];

#[derive(Clone, Copy)]
struct AmountBar {
    end_minute: usize,
    values: Point,
}

pub struct AmountBarRequest {
    pub start_date: i32,
    pub end_date: i32,
    pub date_batch_size: usize,
    pub threads: usize,
    pub overwrite: bool,
    pub bars_only: bool,
}

fn daily_path(root: &Path, kind: &str, date: i32) -> PathBuf {
    root.join("derived/stock")
        .join(kind)
        .join((date / 10000).to_string())
        .join(format!("{date}.parquet"))
}

fn input_bars(minutes: &[Point; MINUTES], cumulative: &[f64], count: usize) -> Vec<AmountBar> {
    let mut bars = Vec::with_capacity(count);
    let total = cumulative[MINUTES];
    let mut start = 0;
    for i in 1..=count {
        let end = if i == count {
            MINUTES
        } else {
            let lower = start + 1;
            let upper = MINUTES - (count - i);
            let target = (total / count as f64) * i as f64;
            let hi = lower + cumulative[lower..upper + 1].partition_point(|&x| x < target);
            if hi == lower || hi > upper {
                hi.min(upper)
            } else if target - cumulative[hi - 1] <= cumulative[hi] - target {
                hi - 1
            } else {
                hi
            }
        };
        let mut values = minutes[start];
        for row in &minutes[start + 1..end] {
            values[1] = values[1].max(row[1]);
            values[2] = values[2].min(row[2]);
            values[3] = row[3];
            values[4] += row[4];
            values[5] += row[5];
        }
        bars.push(AmountBar {
            end_minute: end - 1,
            values,
        });
        start = end;
    }
    bars
}

fn read_minutes(catalog: &DataCatalog, date: i32) -> Result<BTreeMap<String, Vec<AmountBar>>> {
    let path = catalog
        .minute_file(DatasetId::StockMinute1m, date)
        .ok_or_else(|| err(format!("missing 1m amount bar input on {date}")))?;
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
    let table = read_parquet(&path, Some(&columns))?;
    let codes = table.required_utf8("ts_code")?;
    let times = table.required_utf8("trade_time")?;
    let fields = columns[2..]
        .iter()
        .map(|name| table.required_f64_cast(name))
        .collect::<Result<Vec<_>>>()?;
    let mut by_stock = BTreeMap::new();
    for (row, (code, time)) in codes.iter().zip(times).enumerate() {
        let (Some(code), Some(minute)) = (code.as_deref(), time.as_deref().and_then(minute_index))
        else {
            continue;
        };
        let values: Point = std::array::from_fn(|i| fields[i][row].unwrap_or(f64::NAN));
        let session = by_stock
            .entry(code)
            .or_insert_with(|| Box::new([None; MINUTES]));
        if session[minute].replace(values).is_some() {
            return Err(err(format!(
                "duplicate minute for {code}/{date} at slot {minute}"
            )));
        }
    }
    Ok(by_stock
        .into_iter()
        .filter_map(|(code, rows)| {
            let minutes = rows.map(|row| row.unwrap_or([f64::NAN; 6]));
            if minutes.iter().any(|row| {
                row[..4].iter().any(|x| !x.is_finite() || *x <= 0.0)
                    || row[4..].iter().any(|x| !x.is_finite() || *x < 0.0)
            }) {
                return None;
            }
            let mut cumulative = [0.0; MINUTES + 1];
            for (i, row) in minutes.iter().enumerate() {
                cumulative[i + 1] = cumulative[i] + row[5];
            }
            (cumulative[MINUTES].is_finite() && cumulative[MINUTES] > 0.0).then(|| {
                (
                    code.to_owned(),
                    input_bars(&minutes, &cumulative, BAR_COUNT),
                )
            })
        })
        .collect())
}

fn bar_table(date: i32, stocks: &BTreeMap<String, Vec<AmountBar>>) -> Result<Table> {
    let count = stocks.len() * BAR_COUNT;
    let mut symbols = Vec::with_capacity(count);
    let mut index = Vec::with_capacity(count);
    let mut last = Vec::with_capacity(count);
    let mut columns: [Vec<Option<f64>>; 6] = std::array::from_fn(|_| Vec::with_capacity(count));
    for (code, bars) in stocks {
        for (i, bar) in bars.iter().enumerate() {
            symbols.push(Some(code.clone()));
            index.push(Some(i as i32));
            last.push(Some(bar.end_minute as i32));
            for (column, value) in columns.iter_mut().zip(bar.values) {
                column.push(Some(value));
            }
        }
    }
    let mut output = BTreeMap::from([
        (
            "trade_date".into(),
            ColumnData::I32(vec![Some(date); count]),
        ),
        ("ts_code".into(), ColumnData::Utf8(symbols)),
        (
            "bar_count".into(),
            ColumnData::I32(vec![Some(BAR_COUNT as i32); count]),
        ),
        ("bar_index".into(), ColumnData::I32(index)),
        ("end_minute_index".into(), ColumnData::I32(last)),
        (
            "definition_version".into(),
            ColumnData::I32(vec![Some(BAR_VERSION); count]),
        ),
    ]);
    output.extend(
        FIELDS
            .into_iter()
            .zip(columns)
            .map(|(name, values)| (name.into(), ColumnData::F64(values))),
    );
    Table::new(output)
}

fn read_bars(path: &Path, date: i32) -> Result<BTreeMap<String, Vec<AmountBar>>> {
    let columns = [
        "trade_date",
        "ts_code",
        "bar_count",
        "bar_index",
        "end_minute_index",
        "definition_version",
    ]
    .into_iter()
    .chain(FIELDS)
    .map(str::to_owned)
    .collect::<Vec<_>>();
    let table = read_parquet(path, Some(&columns))?;
    let dates = table.required_i32_date_cast("trade_date")?;
    let codes = table.required_utf8("ts_code")?;
    let counts = table.required_i32_date_cast("bar_count")?;
    let indices = table.required_i32_date_cast("bar_index")?;
    let ends = table.required_i32_date_cast("end_minute_index")?;
    let versions = table.required_i32_date_cast("definition_version")?;
    let fields = FIELDS
        .into_iter()
        .map(|field| table.required_f64_cast(field))
        .collect::<Result<Vec<_>>>()?;
    let mut stocks = BTreeMap::new();
    for i in 0..table.len {
        let invalid = || {
            err(format!(
                "invalid saved amount bar on {date}, row {i}: {}",
                path.display()
            ))
        };
        let code = codes[i]
            .as_deref()
            .filter(|code| !code.is_empty())
            .ok_or_else(invalid)?;
        let bars = stocks
            .entry(code.to_owned())
            .or_insert_with(|| Vec::<AmountBar>::with_capacity(BAR_COUNT));
        let end_minute = ends[i]
            .and_then(|minute| usize::try_from(minute).ok())
            .filter(|&minute| {
                minute < MINUTES && bars.last().is_none_or(|last| last.end_minute < minute)
            })
            .ok_or_else(invalid)?;
        if dates[i] != Some(date)
            || versions[i] != Some(BAR_VERSION)
            || counts[i] != Some(BAR_COUNT as i32)
            || indices[i] != Some(bars.len() as i32)
            || bars.len() >= BAR_COUNT
        {
            return Err(invalid());
        }
        let values: Point = std::array::from_fn(|axis| fields[axis][i].unwrap_or(f64::NAN));
        if values[..4].iter().any(|x| !x.is_finite() || *x <= 0.0)
            || values[4..].iter().any(|x| !x.is_finite() || *x < 0.0)
        {
            return Err(invalid());
        }
        bars.push(AmountBar { end_minute, values });
    }
    if stocks
        .values()
        .any(|bars| bars.len() != BAR_COUNT || bars[BAR_COUNT - 1].end_minute != MINUTES - 1)
    {
        return Err(err(format!(
            "incomplete saved amount bar sessions: {}",
            path.display()
        )));
    }
    Ok(stocks)
}

#[derive(Clone, Default)]
struct Moments {
    n: usize,
    mean: Point,
    m2: Point,
}

impl Moments {
    fn add(&mut self, values: Point) {
        self.n += 1;
        for (i, value) in values.into_iter().enumerate() {
            let delta = value - self.mean[i];
            self.mean[i] += delta / self.n as f64;
            self.m2[i] += delta * (value - self.mean[i]);
        }
    }

    fn merge(&mut self, other: &Self) {
        let count = (self.n + other.n) as f64;
        for i in 0..self.mean.len() {
            let delta = other.mean[i] - self.mean[i];
            self.mean[i] += delta * other.n as f64 / count;
            self.m2[i] += other.m2[i] + delta.powi(2) * self.n as f64 * other.n as f64 / count;
        }
        self.n += other.n;
    }
}

#[derive(Clone)]
struct PathSpan {
    first: Point,
    last: Point,
    moments: Moments,
    signatures: Vec<f64>,
}

impl PathSpan {
    fn new(bars: &[AmountBar], adj: f64, engine: &PathLogSignature) -> Result<Self> {
        let points = bars
            .iter()
            .map(|bar| {
                std::array::from_fn(|i| {
                    if i < 4 {
                        bar.values[i] * adj
                    } else {
                        bar.values[i].ln_1p()
                    }
                })
            })
            .collect::<Vec<_>>();
        let mut moments = Moments::default();
        for &point in &points {
            moments.add(point);
        }
        let mut signatures = Vec::new();
        let mut increments = Vec::with_capacity((points.len() - 1) * 3);
        for (i, j) in PAIRS {
            increments.clear();
            for pair in points.windows(2) {
                increments.extend(delta(pair[0], pair[1], i, j));
            }
            signatures.extend(engine.signature(&increments)?);
        }
        if signatures.iter().any(|x| !x.is_finite()) {
            return Err(err("nonfinite amount bar path signature"));
        }
        Ok(Self {
            first: points[0],
            last: points[points.len() - 1],
            moments,
            signatures,
        })
    }

    fn prepend(&mut self, older: &PathSpan, engine: &PathLogSignature, scratch: &mut Scratch) {
        let width = self.signatures.len() / PAIRS.len();
        for (k, (i, j)) in PAIRS.into_iter().enumerate() {
            let slot = k * width..(k + 1) * width;
            scratch
                .prefix
                .copy_from_slice(&older.signatures[slot.clone()]);
            engine.set_segment_signature(&delta(older.last, self.first, i, j), &mut scratch.bridge);
            engine.concatenate_in_place(&mut scratch.prefix, &scratch.bridge);
            engine.concatenate_in_place(&mut scratch.prefix, &self.signatures[slot.clone()]);
            self.signatures[slot].copy_from_slice(&scratch.prefix);
        }
        self.moments.merge(&older.moments);
        self.first = older.first;
    }

    fn features(&self, engine: &PathLogSignature, scratch: &mut Scratch, output: &mut Vec<f32>) {
        let count = self.moments.n as f64;
        let scales = self.moments.m2.map(|v| {
            if v > 0.0 {
                (v / count).sqrt().recip()
            } else {
                0.0
            }
        });
        let time_scale = (count - 1.0).recip();
        for ((i, j), signature) in PAIRS
            .into_iter()
            .zip(self.signatures.chunks_exact(scratch.prefix.len()))
        {
            scratch.prefix.copy_from_slice(signature);
            engine.scale_signature_axes(&mut scratch.prefix, &[time_scale, scales[i], scales[j]]);
            engine.set_segment_signature(
                &[
                    0.0,
                    (self.first[i] - self.moments.mean[i]) * scales[i],
                    (self.first[j] - self.moments.mean[j]) * scales[j],
                ],
                &mut scratch.bridge,
            );
            engine.concatenate_in_place(&mut scratch.bridge, &scratch.prefix);
            output.extend(
                engine
                    .project(&scratch.bridge)
                    .into_iter()
                    .map(|value| value as f32),
            );
        }
    }
}

fn delta(first: Point, last: Point, i: usize, j: usize) -> [f64; 3] {
    [1.0, last[i] - first[i], last[j] - first[j]]
}

struct Scratch {
    prefix: Vec<f64>,
    bridge: Vec<f64>,
}

impl Scratch {
    fn new(span: &PathSpan) -> Self {
        let len = span.signatures.len() / PAIRS.len();
        Self {
            prefix: vec![0.0; len],
            bridge: vec![0.0; len],
        }
    }
}

type PreparedDay = BTreeMap<String, PathSpan>;

fn features_for_stock(
    engine: &PathLogSignature,
    days: &[&PathSpan],
    blocks: &BTreeMap<usize, PreparedDay>,
    end: usize,
    code: &str,
) -> Vec<f32> {
    let mut span = days[0].clone();
    let mut scratch = Scratch::new(days[0]);
    let mut output = Vec::with_capacity(WINDOWS.len() * PAIRS.len() * engine.log_width());
    let mut used = 1;
    for window in WINDOWS {
        while used < window {
            if window - used >= BLOCK_DAYS {
                if let Some(block) = blocks.get(&(end - used)).and_then(|day| day.get(code)) {
                    span.prepend(block, engine, &mut scratch);
                    used += BLOCK_DAYS;
                    continue;
                }
            }
            span.prepend(days[used], engine, &mut scratch);
            used += 1;
        }
        span.features(engine, &mut scratch, &mut output);
    }
    output
}

fn completed_block(engine: &PathLogSignature, history: &VecDeque<PreparedDay>) -> PreparedDay {
    history
        .back()
        .unwrap()
        .par_iter()
        .filter_map(|(code, _)| {
            let days = history
                .iter()
                .rev()
                .take(BLOCK_DAYS)
                .map(|day| day.get(code))
                .collect::<Option<Vec<_>>>()?;
            let mut span = days[0].clone();
            let mut scratch = Scratch::new(days[0]);
            for day in &days[1..] {
                span.prepend(day, engine, &mut scratch);
            }
            Some((code.clone(), span))
        })
        .collect()
}

fn feature_batch(
    date: i32,
    codes: Vec<&str>,
    rows: Vec<Vec<f32>>,
    width: usize,
) -> Result<RecordBatch> {
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![date; codes.len()])),
        Arc::new(StringArray::from(codes)),
        Arc::new(Int32Array::from(vec![FEATURE_VERSION; rows.len()])),
    ];
    let mut fields = vec![
        Field::new("trade_date", DataType::Int32, false),
        Field::new("ts_code", DataType::Utf8, false),
        Field::new("definition_version", DataType::Int32, false),
    ];
    let mut values = Vec::with_capacity(rows.len() * width);
    for (idx, row) in rows.into_iter().enumerate() {
        if row.len() != width || row.iter().any(|x| !x.is_finite()) {
            return Err(err(format!(
                "invalid amount bar features on {date} row {idx}"
            )));
        }
        values.extend(row);
    }
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    fields.push(Field::new(
        format!("logsig_{BAR_COUNT}"),
        DataType::FixedSizeList(item.clone(), width as i32),
        false,
    ));
    columns.push(Arc::new(FixedSizeListArray::try_new(
        item,
        width as i32,
        Arc::new(Float32Array::from(values)),
        None,
    )?));
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

pub fn derive(config: &EngineConfig, request: &AmountBarRequest) -> Result<()> {
    if request.start_date > request.end_date || request.date_batch_size == 0 || request.threads == 0
    {
        return Err(err("invalid amount bar dates, batch size or thread count"));
    }
    let root = &config.data_root;
    let calendar = TradingCalendar::load(root, &config.stock_calendar_exchange)?;
    let targets = calendar.open_dates_between(request.start_date, request.end_date);
    let Some(&first) = targets.first() else {
        return Ok(());
    };
    let start = if request.bars_only {
        first
    } else {
        calendar.warmup_start(first, HISTORY - 1)
    };
    let dates = calendar.open_dates_between(start, request.end_date);
    let history_offset = calendar.open_dates_between(i32::MIN, start - 1).len();
    let pending = read_filtered_inputs(root, &dates, |&date| {
        let bars_exist = (date < first || !request.overwrite)
            && daily_path(root, BAR_ROOT, date).storage_exists();
        let bar = date >= first && (request.overwrite || !bars_exist);
        let feature = date >= first
            && !request.bars_only
            && (request.overwrite || !daily_path(root, FEATURE_ROOT, date).storage_exists());
        Ok((bar, feature, bars_exist))
    })?;
    let mut needed = vec![false; dates.len()];
    for (i, &(_, feature, _)) in pending.iter().enumerate() {
        if feature {
            if i + 1 < HISTORY {
                return Err(err(format!(
                    "insufficient amount bar warm-up on {}",
                    dates[i]
                )));
            }
            needed[i + 1 - HISTORY..=i].fill(true);
        }
    }
    let catalog = DataCatalog::new(root.clone());
    let loader = MarketDataLoader::new(catalog.clone());
    let kernel = PathLogSignature::new(3, 5)?;
    let pool = crate::resources::thread_pool(Some(request.threads))?;
    configure_threads(request.threads);
    let progress = ProgressBar::new("derive-amount-bar-multiwindow", targets.len(), true);
    let mut history = VecDeque::new();
    let mut blocks = BTreeMap::new();
    let indices = (0..dates.len()).collect::<Vec<_>>();
    for batch in indices.chunks(request.date_batch_size) {
        visit_filtered_inputs(
            root,
            batch,
            |&i| {
                let date = dates[i];
                let (write_bars, _, bars_exist) = pending[i];
                let raw = if needed[i] && bars_exist && !write_bars {
                    read_bars(&daily_path(root, BAR_ROOT, date), date)?
                } else if write_bars || needed[i] {
                    read_minutes(&catalog, date)?
                } else {
                    BTreeMap::new()
                };
                let adj = if needed[i] {
                    adjustment_factors(&loader, date)?
                } else {
                    Default::default()
                };
                Ok((i, raw, adj))
            },
            |(i, raw, adj)| {
                let date = dates[i];
                let (write_bars, write_features, _) = pending[i];
                let session = history_offset + i;
                if !request.bars_only {
                    let daily = pool.install(|| {
                        raw.par_iter()
                            .filter_map(|(code, bars)| {
                                let factor =
                                    *adj.get(code).filter(|&&x| x.is_finite() && x > 0.0)?;
                                Some(
                                    PathSpan::new(bars, factor, &kernel)
                                        .map(|span| (code.clone(), span)),
                                )
                            })
                            .collect::<Result<PreparedDay>>()
                    })?;
                    if history.len() == HISTORY {
                        history.pop_front();
                    }
                    history.push_back(daily);
                    if (session + 1) % BLOCK_DAYS == 0 && history.len() >= BLOCK_DAYS {
                        blocks.insert(session, pool.install(|| completed_block(&kernel, &history)));
                    }
                    blocks.retain(|&end, _| end + HISTORY > session);
                }
                if date < first {
                    return Ok(());
                }
                let bars = write_bars.then(|| bar_table(date, &raw)).transpose()?;
                let features = if write_features {
                    let candidates = history
                        .back()
                        .unwrap()
                        .keys()
                        .map(String::as_str)
                        .collect::<Vec<_>>();
                    let rows = pool.install(|| {
                        candidates
                            .par_iter()
                            .filter_map(|&code| {
                                let days = history
                                    .iter()
                                    .rev()
                                    .map(|day| day.get(code))
                                    .collect::<Option<Vec<_>>>()?;
                                Some((
                                    code,
                                    features_for_stock(&kernel, &days, &blocks, session, code),
                                ))
                            })
                            .collect::<Vec<_>>()
                    });
                    let (codes, values) = rows.into_iter().unzip();
                    Some(feature_batch(
                        date,
                        codes,
                        values,
                        WINDOWS.len() * PAIRS.len() * kernel.log_width(),
                    )?)
                } else {
                    None
                };
                enum Output {
                    Bars(Table),
                    Features(RecordBatch),
                }
                let outputs = [
                    (BAR_ROOT, bars.map(Output::Bars)),
                    (FEATURE_ROOT, features.map(Output::Features)),
                ]
                .into_iter()
                .filter_map(|(kind, value)| value.map(|data| (daily_path(root, kind, date), data)))
                .collect();
                let written = write_files(root, outputs, |(path, data)| {
                    let _lock = artifact_io::lock(&path)?;
                    if !request.overwrite && path.storage_exists() {
                        return Ok(0);
                    }
                    match data {
                        Output::Bars(table) => {
                            write_derived_parquet(&path, &table)?;
                            Ok(table.len)
                        }
                        Output::Features(batch) => {
                            let props = WriterProperties::builder()
                                .set_compression(Compression::SNAPPY)
                                .build();
                            write_parquet_batch(&path, &batch, props)?;
                            Ok(batch.num_rows())
                        }
                    }
                })?;
                let errors = write_bars.then(|| {
                    let (mut sum, mut max) = (0.0, 0.0_f64);
                    for bars in raw.values() {
                        let target =
                            bars.iter().map(|bar| bar.values[5]).sum::<f64>() / BAR_COUNT as f64;
                        for bar in bars {
                            let deviation = (bar.values[5] / target - 1.0).abs();
                            sum += deviation;
                            max = max.max(deviation);
                        }
                    }
                    (sum / (raw.len() * BAR_COUNT).max(1) as f64, max)
                });
                progress.tick(format!(
                    "date={date} output_rows={written:?} amount_relative_error_mean_max={errors:?}"
                ));
                Ok(())
            },
        )?;
    }
    progress.finish();
    Ok(())
}
