//! Selected price and volume Logsig paths on one trading-date schedule.
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::artifact_io::StoragePathExt;
use crate::calendar::TradingCalendar;
use crate::config::EngineConfig;
use crate::core::DatasetId;
use crate::data::parquet_io::read_parquet;
use crate::data::{DataCatalog, MarketDataLoader};
use crate::derive::logsig::{
    derived_logsig_path, feature_table, load_volume_day, VolumeWindow, BAR_SIZE, LOOKBACK, ORDER,
};
use crate::derive::storage::{derived_stock_bar_path, write_derived_parquet};
use crate::error::{err, Result};
use crate::path_logsignature::PathLogSignature;
use crate::progress::ProgressBar;

const SLOTS: usize = 240 / BAR_SIZE;
const PATHS: [&str; 3] = ["logsig_c", "logsig_oc", "logsig_hl"];
const VOLUME: usize = PATHS.len();
type Prices = [f64; 4];

#[derive(Clone, Copy)]
pub enum LogsigVariant {
    Close = 0,
    OpenClose = 1,
    HighLow = 2,
    Volume = 3,
    All,
}

impl std::str::FromStr for LogsigVariant {
    type Err = Box<dyn std::error::Error + Send + Sync>;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "all" => Ok(Self::All),
            "v" => Ok(Self::Volume),
            "c" => Ok(Self::Close),
            "oc" => Ok(Self::OpenClose),
            "hl" => Ok(Self::HighLow),
            _ => Err(err("--variant must be one of all, v, c, oc, hl")),
        }
    }
}

pub struct PriceLogsigRequest {
    pub start_date: i32,
    pub end_date: i32,
    pub date_batch_size: usize,
    pub threads: usize,
    pub overwrite: bool,
    pub variant: LogsigVariant,
}

fn branch_path(root: &Path, date: i32, branch: usize) -> PathBuf {
    if branch == VOLUME {
        return derived_logsig_path(root, date);
    }
    root.join("derived/stock")
        .join(PATHS[branch])
        .join((date / 10000).to_string())
        .join(format!("{date}.parquet"))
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

fn day_signature(
    engine: &PathLogSignature,
    bars: &[Prices; SLOTS],
    active: &[bool],
) -> Result<DaySignature> {
    let mut paths = std::array::from_fn(|_| Vec::new());
    let mut increments = Vec::with_capacity(SLOTS * 4);
    for (path, signature) in paths.iter_mut().enumerate() {
        if !active[path] {
            continue;
        }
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

fn required_inputs(pending: &[[bool; 4]]) -> Vec<[bool; 4]> {
    let mut active = vec![[false; 4]; pending.len()];
    for (index, outputs) in pending.iter().enumerate() {
        for (branch, needed) in outputs.iter().copied().enumerate() {
            if needed {
                for date in &mut active[(index + 1).saturating_sub(LOOKBACK)..=index] {
                    date[branch] = true;
                }
            }
        }
    }
    active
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
    let indices = (0..dates.len()).collect::<Vec<_>>();
    let pending = crate::data::read_ahead::read_filtered_inputs(root, &indices, |&index| {
        let date = dates[index];
        Ok(std::array::from_fn(|branch| {
            date >= first
                && (matches!(request.variant, LogsigVariant::All)
                    || request.variant as usize == branch)
                && (request.overwrite || !branch_path(root, date, branch).storage_exists())
        }))
    })?;
    let inputs = required_inputs(&pending);
    let loader = MarketDataLoader::new(DataCatalog::new(root.clone()));
    let pool = crate::resources::thread_pool(Some(request.threads))?;
    let engine = if inputs.iter().any(|active| active[..VOLUME].contains(&true)) {
        Some(PathLogSignature::new(2, ORDER)?)
    } else {
        None
    };
    let mut history = VecDeque::<BTreeMap<String, DaySignature>>::new();
    let mut volume = VolumeWindow::default();
    let progress = ProgressBar::new("derive-logsig-price", targets.len(), true);
    for batch in indices.chunks(request.date_batch_size) {
        crate::data::read_ahead::visit_filtered_inputs(
            root,
            batch,
            |&index| {
                let date = dates[index];
                let active = inputs[index];
                let prices = if active[..VOLUME].contains(&true) {
                    read_day(root, &loader, date)?
                } else {
                    BTreeMap::new()
                };
                let volumes = if active[VOLUME] {
                    load_volume_day(&loader, date)?
                } else {
                    None
                };
                Ok((index, prices, volumes))
            },
            |(index, bars, volumes)| {
                let date = dates[index];
                if inputs[index][VOLUME] && volumes.is_none() {
                    eprintln!("derive-logsig-price variant=v missing raw minute date={date}");
                }
                volume.push(volumes.unwrap_or_default());
                if history.len() == LOOKBACK {
                    history.pop_front();
                }
                let day = if let Some(engine) = engine.as_ref().filter(|_| !bars.is_empty()) {
                    pool.install(|| {
                        bars.into_par_iter()
                            .map(|(code, prices)| {
                                Ok((code, day_signature(engine, &prices, &inputs[index])?))
                            })
                            .collect::<Result<BTreeMap<_, _>>>()
                    })?
                } else {
                    BTreeMap::new()
                };
                history.push_back(day);
                if date < first {
                    return Ok(());
                }
                let outputs = pending[index];
                let price_pending = outputs[..VOLUME].contains(&true);
                if price_pending && history.len() != LOOKBACK {
                    return Err(err(format!(
                        "price Logsig needs {LOOKBACK} sessions on {date}"
                    )));
                }
                let codes: Vec<_> = if price_pending {
                    history[0]
                        .keys()
                        .filter(|code| history.iter().all(|day| day.contains_key(*code)))
                        .cloned()
                        .collect()
                } else {
                    Vec::new()
                };
                let mut written = 0;
                for (branch, needed) in outputs.into_iter().enumerate() {
                    if !needed {
                        continue;
                    }
                    let path = branch_path(root, date, branch);
                    let _guard = crate::artifact_io::lock(&path)?;
                    if request.overwrite || !path.storage_exists() {
                        let table = if branch == VOLUME {
                            volume.features(date, &pool)?
                        } else {
                            let engine = engine.as_ref().expect("selected price Logsig branch");
                            let rows = pool.install(|| {
                                codes
                                    .par_iter()
                                    .map(|code| {
                                        let days = history
                                            .iter()
                                            .map(|day| &day[code])
                                            .collect::<Vec<_>>();
                                        window_features(engine, &days, branch)
                                    })
                                    .collect::<Result<Vec<_>>>()
                            })?;
                            feature_table(
                                date,
                                codes.clone(),
                                rows.into_iter().flatten().collect(),
                            )?
                        };
                        write_derived_parquet(&path, &table)?;
                        written += 1;
                    }
                }
                progress.tick(format!("date={date} files_written={written}"));
                Ok(())
            },
        )?;
    }
    progress.finish();
    Ok(())
}
