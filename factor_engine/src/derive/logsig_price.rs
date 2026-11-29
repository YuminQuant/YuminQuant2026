//! Three price Logsig paths from the same complete, adjusted five-minute bars.
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;

use rayon::prelude::*;

use crate::artifact_io::StoragePathExt;
use crate::calendar::TradingCalendar;
use crate::config::EngineConfig;
use crate::core::DatasetId;
use crate::data::parquet_io::read_parquet;
use crate::data::{DataCatalog, MarketDataLoader};
use crate::derive::logsig::{feature_table, BAR_SIZE, LOOKBACK, ORDER};
use crate::derive::storage::{derived_stock_bar_path, write_derived_parquet};
use crate::error::{err, Result};
use crate::path_logsignature::PathLogSignature;
use crate::progress::ProgressBar;

const SLOTS: usize = 240 / BAR_SIZE;
const PATHS: [&str; 3] = ["logsig_c", "logsig_oc", "logsig_hl"];
type Prices = [f64; 4];

pub struct PriceLogsigRequest {
    pub start_date: i32,
    pub end_date: i32,
    pub date_batch_size: usize,
    pub threads: usize,
    pub overwrite: bool,
}

fn read_day(
    root: &Path,
    loader: &MarketDataLoader,
    date: i32,
) -> Result<BTreeMap<String, [Prices; SLOTS]>> {
    let columns = [
        "trade_date",
        "ts_code",
        "bar_index",
        "minute_count",
        "open",
        "high",
        "low",
        "close",
    ]
    .map(str::to_owned);
    let bar = read_parquet(
        &derived_stock_bar_path(root, BAR_SIZE, date),
        Some(&columns),
    )?;
    let adj =
        loader.load_daily_by_dates(DatasetId::StockAdjFactor, &["adj_factor".into()], &[date])?;
    if adj.len == 0 {
        return Err(err(format!("missing price Logsig adjustments on {date}")));
    }
    let mut factors = HashMap::new();
    for (code, factor) in adj
        .required_utf8("ts_code")?
        .iter()
        .zip(adj.required_f64_cast("adj_factor")?)
    {
        if let Some(code) = code {
            if factors.insert(code.as_str(), factor).is_some() {
                return Err(err(format!("duplicate adjustment for {code} on {date}")));
            }
        }
    }
    let codes = bar.required_utf8("ts_code")?;
    let dates = bar.required_i32_date_cast("trade_date")?;
    let slots = bar.required_i32_date_cast("bar_index")?;
    let counts = bar.required_i32_date_cast("minute_count")?;
    let open = bar.required_f64_cast("open")?;
    let high = bar.required_f64_cast("high")?;
    let low = bar.required_f64_cast("low")?;
    let close = bar.required_f64_cast("close")?;
    let mut days = BTreeMap::new();
    for i in 0..bar.len {
        if dates[i] != Some(date) {
            return Err(err(format!("invalid five-minute trading date for {date}")));
        }
        let code = codes[i]
            .as_deref()
            .filter(|code| !code.is_empty())
            .ok_or_else(|| err("missing five-minute stock code"))?;
        let slot = slots[i]
            .and_then(|slot| usize::try_from(slot).ok())
            .filter(|&slot| slot < SLOTS)
            .ok_or_else(|| err(format!("invalid five-minute bar index on {date}")))?;
        let bars = days.entry(code).or_insert([None; SLOTS]);
        if bars[slot].is_some() {
            return Err(err(format!(
                "duplicate five-minute bar for {code} on {date}"
            )));
        }
        // A present but invalid bar occupies its slot and invalidates the day's path.
        let mut prices = [f64::NAN; 4];
        if let (Some(Some(factor)), Some(o), Some(h), Some(l), Some(c)) =
            (factors.get(code), open[i], high[i], low[i], close[i])
        {
            if counts[i] == Some(BAR_SIZE as i32) && factor.is_finite() && *factor > 0.0 {
                prices = [o * factor, h * factor, l * factor, c * factor];
            }
        }
        bars[slot] = Some(prices);
    }
    Ok(days
        .into_iter()
        .filter_map(|(code, bars)| {
            let prices = bars.map(|bar| bar.unwrap_or([f64::NAN; 4]));
            prices
                .iter()
                .flatten()
                .all(|value| value.is_finite() && *value > 0.0)
                .then(|| (code.to_owned(), prices))
        })
        .collect())
}

// For C, the lead coordinate advances before the lag coordinate.
fn append_delta(path: usize, left: Prices, right: Prices, increments: &mut Vec<f64>) {
    let [open, high, low, close] = std::array::from_fn(|column| right[column] - left[column]);
    match path {
        0 => increments.extend([close, 0.0, 0.0, close]),
        1 => increments.extend([open, close]),
        _ => increments.extend([high, low]),
    }
}

struct DaySignature {
    first: Prices,
    last: Prices,
    paths: [Vec<f64>; 3],
}

fn day_signature(engine: &PathLogSignature, bars: &[Prices; SLOTS]) -> Result<DaySignature> {
    let mut paths = std::array::from_fn(|_| Vec::new());
    let mut increments = Vec::with_capacity(SLOTS * 4);
    for (path, signature) in paths.iter_mut().enumerate() {
        increments.clear();
        for pair in bars.windows(2) {
            append_delta(path, pair[0], pair[1], &mut increments);
        }
        *signature = engine.signature(&increments)?;
    }
    Ok(DaySignature {
        first: bars[0],
        last: bars[SLOTS - 1],
        paths,
    })
}

fn window_features(
    engine: &PathLogSignature,
    days: &[&DaySignature],
    path: usize,
) -> Result<Vec<f32>> {
    let mut signature = days[0].paths[path].clone();
    let mut increments = Vec::with_capacity(4);
    for pair in days.windows(2) {
        increments.clear();
        append_delta(path, pair[0].last, pair[1].first, &mut increments);
        let bridge = engine.signature(&increments)?;
        signature = engine.concatenate(&signature, &bridge);
        signature = engine.concatenate(&signature, &pair[1].paths[path]);
    }
    engine.normalize_signature(&mut signature, days[days.len() - 1].last[3]);
    Ok(engine
        .project(&signature)
        .into_iter()
        .map(|value| value as f32)
        .collect())
}

pub fn derive(config: &EngineConfig, request: &PriceLogsigRequest) -> Result<()> {
    if request.start_date > request.end_date || request.date_batch_size == 0 || request.threads == 0
    {
        return Err(err(
            "invalid price Logsig dates, batch size or thread count",
        ));
    }
    let root = &config.data_root;
    let calendar = TradingCalendar::load(root, &config.stock_calendar_exchange)?;
    let targets = calendar.open_dates_between(request.start_date, request.end_date);
    let Some(&first) = targets.first() else {
        return Ok(());
    };
    let dates =
        calendar.open_dates_between(calendar.warmup_start(first, LOOKBACK - 1), request.end_date);
    let loader = MarketDataLoader::new(DataCatalog::new(root.clone()));
    let pool = crate::resources::thread_pool(Some(request.threads))?;
    let engine = PathLogSignature::new(2, ORDER)?;
    let mut history = VecDeque::<BTreeMap<String, DaySignature>>::new();
    let progress = ProgressBar::new("derive-logsig-price", targets.len(), true);
    for batch in dates.chunks(request.date_batch_size) {
        crate::data::read_ahead::visit_filtered_inputs(
            root,
            batch,
            |&date| Ok((date, read_day(root, &loader, date)?)),
            |(date, bars)| {
                if history.len() == LOOKBACK {
                    history.pop_front();
                }
                let day = pool.install(|| {
                    bars.into_par_iter()
                        .map(|(code, prices)| Ok((code, day_signature(&engine, &prices)?)))
                        .collect::<Result<BTreeMap<_, _>>>()
                })?;
                history.push_back(day);
                if date < first {
                    return Ok(());
                }
                if history.len() != LOOKBACK {
                    return Err(err(format!(
                        "price Logsig needs {LOOKBACK} sessions on {date}"
                    )));
                }
                let codes: Vec<_> = history[0]
                    .keys()
                    .filter(|code| history.iter().all(|day| day.contains_key(*code)))
                    .cloned()
                    .collect();
                let pending: Vec<_> = PATHS
                    .iter()
                    .enumerate()
                    .filter_map(|(branch, name)| {
                        let path = root
                            .join("derived/stock")
                            .join(name)
                            .join((date / 10000).to_string())
                            .join(format!("{date}.parquet"));
                        (request.overwrite || !path.storage_exists()).then_some((branch, path))
                    })
                    .collect();
                for (branch, path) in pending {
                    let rows = pool.install(|| {
                        codes
                            .par_iter()
                            .map(|code| {
                                let days = history.iter().map(|day| &day[code]).collect::<Vec<_>>();
                                window_features(&engine, &days, branch)
                            })
                            .collect::<Result<Vec<_>>>()
                    })?;
                    let table =
                        feature_table(date, codes.clone(), rows.into_iter().flatten().collect())?;
                    let _guard = crate::artifact_io::lock(&path)?;
                    if request.overwrite || !path.storage_exists() {
                        write_derived_parquet(&path, &table)?;
                    }
                }
                progress.tick(format!("date={date} rows={}", codes.len()));
                Ok(())
            },
        )?;
    }
    progress.finish();
    Ok(())
}
