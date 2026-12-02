//! Daily candlestick shape and technical indicator states.
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;

use crate::artifact_io;
use crate::calendar::TradingCalendar;
use crate::config::EngineConfig;
use crate::data::parquet_io::read_parquet_with_null_types;
use crate::data::read_ahead::{configure_threads, read_filtered_inputs, write_files};
use crate::data::{ColumnData, Table};
use crate::derive::storage::{check_derived_manifest, write_derived_daily_batch};
use crate::error::{err, Result};
use crate::progress::ProgressBar;

const VERSION: &str = "lstm_graph_states_v1";
const HISTORY: usize = 60;
const SCALES: usize = 20;
const SHAPE: [&str; 5] = [
    "direction",
    "body_dominant",
    "upper_gt_body",
    "lower_gt_body",
    "shadow_direction",
];
const TECHNICAL: [&str; 16] = [
    "close_gt_ma5",
    "close_gt_ma10",
    "close_gt_ma20",
    "ma5_gt_ma10",
    "ma5_gt_ma20",
    "ma10_gt_ma20",
    "dif_positive",
    "dea_positive",
    "dif_gt_dea",
    "rsi_le30",
    "rsi_ge70",
    "volume_gt_ma5",
    "volume_gt_ma20",
    "volume_ma5_gt_ma20",
    "is_limit_up",
    "is_limit_down",
];
const WIDTH: usize = SCALES * SHAPE.len() + TECHNICAL.len();
type Features = [i32; WIDTH];

pub struct LstmGraphRequest {
    pub start_date: i32,
    pub end_date: i32,
    pub date_batch_size: usize,
    pub threads: Option<usize>,
}

#[derive(Clone, Copy)]
struct Bar {
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
}

struct DayStock {
    symbol: String,
    bar: Bar,
    limits: Option<[bool; 2]>,
}

#[derive(Default)]
struct StockHistory {
    bars: VecDeque<Bar>,
    last_session: Option<usize>,
    limits: Option<[bool; 2]>,
}

impl StockHistory {
    fn push(&mut self, session: usize, bar: Bar, limits: Option<[bool; 2]>) {
        if self.last_session != session.checked_sub(1) {
            self.bars.clear();
        }
        if self.bars.len() == HISTORY {
            self.bars.pop_front();
        }
        self.bars.push_back(bar);
        self.last_session = Some(session);
        self.limits = limits;
    }

    fn features(&self, session: usize) -> Option<Features> {
        if self.last_session != Some(session) || self.bars.len() != HISTORY {
            return None;
        }
        let [limit_up, limit_down] = self.limits?;
        let close = self.bars.back()?.close;
        let mut states = [0; WIDTH];
        let mut high = f64::NEG_INFINITY;
        let mut low = f64::INFINITY;
        let mut close_sum = 0.0;
        let mut volume_sum = 0.0;
        let mut ma = [0.0; 3];
        let mut volume_ma5 = 0.0;
        // All twenty rolling bars share the same end. Extend extrema once.
        for (index, bar) in self.bars.iter().rev().take(SCALES).enumerate() {
            high = high.max(bar.high);
            low = low.min(bar.low);
            let offset = index * SHAPE.len();
            states[offset..offset + SHAPE.len()]
                .copy_from_slice(&candle_state(bar.open, high, low, close));
            close_sum += bar.close;
            volume_sum += bar.volume;
            match index + 1 {
                5 => {
                    ma[0] = close_sum / 5.0;
                    volume_ma5 = volume_sum / 5.0;
                }
                10 => ma[1] = close_sum / 10.0,
                20 => ma[2] = close_sum / 20.0,
                _ => {}
            }
        }
        let volume_ma20 = volume_sum / 20.0;
        let first = self.bars.front()?.close;
        let mut fast = first;
        let mut slow = first;
        let mut dea = 0.0;
        let mut previous = first;
        let mut gain = 0.0;
        let mut loss = 0.0;
        for (i, bar) in self.bars.iter().enumerate().skip(1) {
            fast += (2.0 / 13.0) * (bar.close - fast);
            slow += (2.0 / 27.0) * (bar.close - slow);
            dea += (2.0 / 10.0) * ((fast - slow) - dea);
            if i >= HISTORY - 14 {
                let change = bar.close / previous - 1.0;
                gain += change.max(0.0);
                loss += (-change).max(0.0);
            }
            previous = bar.close;
        }
        let dif = fast - slow;
        let rsi = if gain + loss > 0.0 {
            100.0 * gain / (gain + loss)
        } else {
            50.0
        };
        let volume = self.bars.back()?.volume;
        states[SCALES * SHAPE.len()..].copy_from_slice(&[
            i32::from(close > ma[0]),
            i32::from(close > ma[1]),
            i32::from(close > ma[2]),
            i32::from(ma[0] > ma[1]),
            i32::from(ma[0] > ma[2]),
            i32::from(ma[1] > ma[2]),
            i32::from(dif > 0.0),
            i32::from(dea > 0.0),
            i32::from(dif > dea),
            i32::from(rsi <= 30.0),
            i32::from(rsi >= 70.0),
            i32::from(volume > volume_ma5),
            i32::from(volume > volume_ma20),
            i32::from(volume_ma5 > volume_ma20),
            i32::from(limit_up),
            i32::from(limit_down),
        ]);
        Some(states)
    }
}

fn direction(left: f64, right: f64) -> i32 {
    i32::from(left > right) - i32::from(left < right)
}

fn candle_state(open: f64, high: f64, low: f64, close: f64) -> [i32; 5] {
    if high == low {
        return [0; 5];
    }
    let body = (close - open).abs();
    let upper = high - open.max(close);
    let lower = open.min(close) - low;
    [
        direction(close, open),
        i32::from(body >= (high - low) * 0.5),
        i32::from(upper > body),
        i32::from(lower > body),
        direction(upper, lower),
    ]
}

fn daily_path(root: &Path, date: i32) -> PathBuf {
    root.join((date / 10000).to_string())
        .join(format!("{date}.parquet"))
}

fn read_daily(root: &Path, date: i32, columns: &[(&str, DataType)]) -> Result<Table> {
    let projected = ["trade_date", "ts_code"]
        .into_iter()
        .chain(columns.iter().map(|(name, _)| *name))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let null_types = columns
        .iter()
        .map(|(name, dtype)| (name.to_string(), dtype.clone()))
        .collect();
    read_parquet_with_null_types(&daily_path(root, date), &projected, &null_types)
}

fn row_index(table: &Table, date: i32) -> Result<HashMap<&str, usize>> {
    let dates = table.required_i32_date_cast("trade_date")?;
    let symbols = table.required_utf8("ts_code")?;
    let mut rows = HashMap::with_capacity(table.len);
    for (i, code) in symbols.iter().enumerate() {
        let code = code
            .as_deref()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| err(format!("empty LSTM graph source symbol on {date}")))?;
        if dates[i] != Some(date) || rows.insert(code, i).is_some() {
            return Err(err(format!(
                "invalid LSTM graph source key for {code} on {date}"
            )));
        }
    }
    Ok(rows)
}

fn limit_flags(table: &Table, column: &str) -> Result<Vec<Option<bool>>> {
    if let Some(ColumnData::Bool(flags)) = table.columns.get(column) {
        return Ok(flags.clone());
    }
    Ok(table
        .required_f64_cast(column)?
        .into_iter()
        .map(|value| match value {
            Some(0.0) => Some(false),
            Some(1.0) => Some(true),
            _ => None,
        })
        .collect())
}

fn read_day(root: &Path, date: i32, target: bool) -> Result<Vec<DayStock>> {
    let pv_names = ["open", "high", "low", "close", "vol"];
    let daily = read_daily(
        &root.join("pv"),
        date,
        &pv_names.map(|name| (name, DataType::Float64)),
    )?;
    let adjustment = read_daily(
        &root.join("adj_factor"),
        date,
        &[("adj_factor", DataType::Float64)],
    )?;
    let stock_rows = row_index(&daily, date)?;
    let adjustment_rows = row_index(&adjustment, date)?;
    let factors = adjustment.required_f64_cast("adj_factor")?;
    let values = pv_names
        .iter()
        .map(|name| daily.required_f64_cast(name))
        .collect::<Result<Vec<_>>>()?;
    let filters = target
        .then(|| {
            read_daily(
                &root.join("trade_filter"),
                date,
                &[
                    ("is_limit_up", DataType::Boolean),
                    ("is_limit_down", DataType::Boolean),
                ],
            )
        })
        .transpose()?;
    let filter_rows = filters
        .as_ref()
        .map(|table| row_index(table, date))
        .transpose()?;
    let flags = filters
        .as_ref()
        .map(|table| -> Result<_> {
            Ok((
                limit_flags(table, "is_limit_up")?,
                limit_flags(table, "is_limit_down")?,
            ))
        })
        .transpose()?;
    let stocks = stock_rows
        .into_iter()
        .filter_map(|(symbol, i)| {
            let factor = factors[*adjustment_rows.get(symbol)?]?;
            let bar = Bar {
                open: values[0][i]? * factor,
                high: values[1][i]? * factor,
                low: values[2][i]? * factor,
                close: values[3][i]? * factor,
                volume: values[4][i]?,
            };
            if !factor.is_finite()
                || factor <= 0.0
                || !bar.volume.is_finite()
                || bar.volume < 0.0
                || ![bar.open, bar.high, bar.low, bar.close]
                    .iter()
                    .all(|p| p.is_finite() && *p > 0.0)
                || bar.high < bar.open.max(bar.close)
                || bar.low > bar.open.min(bar.close)
            {
                return None;
            }
            let limits = filter_rows.as_ref().and_then(|rows| {
                let j = *rows.get(symbol)?;
                let (up, down) = flags.as_ref()?;
                Some([up[j]?, down[j]?])
            });
            Some(DayStock {
                symbol: symbol.to_owned(),
                bar,
                limits,
            })
        })
        .collect();
    Ok(stocks)
}

fn output_schema() -> Schema {
    let mut fields = vec![
        Field::new("trade_date", DataType::Int32, false),
        Field::new("ts_code", DataType::Utf8, false),
    ];
    for days in 1..=SCALES {
        fields.extend(
            SHAPE
                .iter()
                .map(|name| Field::new(format!("k{days:02}_{name}"), DataType::Int32, false)),
        );
    }
    fields.extend(
        TECHNICAL
            .iter()
            .map(|name| Field::new(*name, DataType::Int32, false)),
    );
    Schema::new(fields)
}

fn output_batch(schema: &Arc<Schema>, date: i32, rows: &[(&str, Features)]) -> Result<RecordBatch> {
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![date; rows.len()])),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|(symbol, _)| *symbol),
        )),
    ];
    for i in 0..WIDTH {
        arrays.push(Arc::new(Int32Array::from_iter_values(
            rows.iter().map(|(_, features)| features[i]),
        )));
    }
    Ok(RecordBatch::try_new(Arc::clone(schema), arrays)?)
}

pub fn derive(config: &EngineConfig, request: &LstmGraphRequest) -> Result<()> {
    if request.start_date > request.end_date || request.date_batch_size == 0 {
        return Err(err("invalid LSTM graph date range or date-batch-size"));
    }
    let calendar = TradingCalendar::load(&config.data_root, &config.stock_calendar_exchange)?;
    let targets = calendar.open_dates_between(request.start_date, request.end_date);
    let first = *targets
        .first()
        .ok_or_else(|| err("no LSTM graph target trading dates"))?;
    let first_input = calendar.warmup_start(first, HISTORY - 1);
    let days = calendar.open_dates_between(first_input, request.end_date);
    if days.len() - targets.len() != HISTORY - 1 {
        return Err(err(format!(
            "LSTM graph first target {first} requires {} prior trading sessions",
            HISTORY - 1
        )));
    }
    let source = config.data_root.join("chn_stock_data/daily");
    let root = config.data_root.join("derived/stock/lstm_graph");
    let schema = Arc::new(output_schema());
    let columns = schema
        .fields()
        .iter()
        .skip(2)
        .map(|field| field.name())
        .collect::<Vec<_>>();
    let expected = serde_json::json!({
        "version": VERSION, "raw_history": HISTORY, "candle_scales": SCALES, "columns": columns,
    })
    .to_string();
    artifact_io::create_dir_all(&root)?;
    let manifest = root.join("manifest.json");
    {
        let _lock = artifact_io::lock(&manifest)?;
        if !check_derived_manifest(&manifest, &expected)? {
            artifact_io::write(&manifest, &expected)?;
        }
    }
    let threads = crate::resources::compute_threads(request.threads)?;
    let pool = crate::resources::thread_pool(Some(threads))?;
    configure_threads(threads);
    let progress = ProgressBar::new("derive-lstm-graph", targets.len(), true);
    let started = Instant::now();
    let mut histories = HashMap::<String, StockHistory>::new();
    let mut session = 0;
    for batch in days.chunks(request.date_batch_size) {
        let loading = Instant::now();
        let inputs = read_filtered_inputs(&source, batch, |date| {
            read_day(&source, *date, *date >= first)
        })?;
        progress.update(format!(
            "first={} last={} load_s={:.2}",
            batch[0],
            batch[batch.len() - 1],
            loading.elapsed().as_secs_f64()
        ));
        let mut outputs = Vec::new();
        for (&date, stocks) in batch.iter().zip(inputs) {
            for stock in stocks {
                histories
                    .entry(stock.symbol)
                    .or_default()
                    .push(session, stock.bar, stock.limits);
            }
            if date >= first {
                let mut rows = pool.install(|| {
                    histories
                        .par_iter()
                        .filter_map(|(symbol, history)| {
                            Some((symbol.as_str(), history.features(session)?))
                        })
                        .collect::<Vec<_>>()
                });
                rows.sort_unstable_by_key(|(symbol, _)| *symbol);
                outputs.push((date, output_batch(&schema, date, &rows)?));
            }
            session += 1;
        }
        let outcomes = write_files(&root, outputs, |(date, batch)| {
            write_derived_daily_batch(&root, date, &batch)?;
            Ok((date, batch.num_rows()))
        })?;
        for (date, count) in outcomes {
            progress.tick(format!(
                "date={date} rows={count} elapsed_s={:.2}",
                started.elapsed().as_secs_f64()
            ));
        }
    }
    progress.finish();
    Ok(())
}
