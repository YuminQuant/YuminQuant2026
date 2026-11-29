//! Rolling Changjiang chip statistics from one-minute traded prices.
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::artifact_io::{self, StoragePathExt};
use crate::calendar::TradingCalendar;
use crate::config::EngineConfig;
use crate::core::DatasetId;
use crate::data::parquet_io::read_parquet;
use crate::data::read_ahead::{
    configure_threads, read_filtered_inputs, visit_filtered_inputs, write_files,
};
use crate::data::{ColumnData, DataCatalog, MarketDataLoader};
use crate::derive::bar::minute_index;
use crate::derive::minute_ohlcv::adjustment_factors;
use crate::derive::storage::write_derived_parquet;
use crate::error::{err, Result};
use crate::progress::ProgressBar;

const WINDOW: usize = 20;
const VERSION: i32 = 1;
const GROUPS: [&str; 3] = ["all", "profit", "loss"];
const MEASURES: [&str; 2] = ["volume", "volume_per_active_minute"];
const STATISTICS: [&str; 5] = ["mean", "std", "skew", "kurt", "entropy"];
const WIDTH: usize = MEASURES.len() * GROUPS.len() * STATISTICS.len();
type Features = [Option<f32>; WIDTH];
type Rows = Vec<(String, Features)>;

pub struct ChipDistRequest {
    pub start_date: i32,
    pub end_date: i32,
    pub date_batch_size: usize,
    pub threads: usize,
    pub overwrite: bool,
}

struct DayStock {
    close: f64,
    survival: f64,
    // Adjusted price bits, volume, and average volume per active minute at that price.
    buckets: Vec<(u64, [f64; 2])>,
}

type Day = HashMap<String, DayStock>;

fn feature_names() -> impl Iterator<Item = String> {
    MEASURES.into_iter().flat_map(|measure| {
        GROUPS.into_iter().flat_map(move |group| {
            STATISTICS
                .into_iter()
                .map(move |stat| format!("{measure}_{group}_{stat}"))
        })
    })
}

fn day_path(root: &Path, date: i32) -> PathBuf {
    root.join((date / 10000).to_string())
        .join(format!("{date}.parquet"))
}

fn read_day(loader: &MarketDataLoader, catalog: &DataCatalog, date: i32) -> Result<Day> {
    let close_table =
        loader.load_daily_by_dates(DatasetId::StockDailyPv, &["close".into()], &[date])?;
    let turnover_table = loader.load_daily_by_dates(
        DatasetId::StockDailyBasic,
        &["turnover_rate_f".into()],
        &[date],
    )?;
    let adjustment = adjustment_factors(loader, date)?;
    if close_table.len == 0 || turnover_table.len == 0 {
        return Err(err(format!("missing daily close or turnover on {date}")));
    }
    let closes = close_table
        .required_utf8("ts_code")?
        .iter()
        .zip(close_table.required_f64_cast("close")?)
        .filter_map(|(code, close)| Some((code.as_deref()?, close?)))
        .collect::<HashMap<_, _>>();
    let turnover = turnover_table
        .required_utf8("ts_code")?
        .iter()
        .zip(turnover_table.required_f64_cast("turnover_rate_f")?)
        .filter_map(|(code, rate)| Some((code.as_deref()?, rate?)))
        .collect::<HashMap<_, _>>();
    let path = catalog
        .minute_file(DatasetId::StockMinute1m, date)
        .ok_or_else(|| {
            err(format!(
                "missing one-minute chip distribution input on {date}"
            ))
        })?;
    let columns = ["ts_code", "trade_time", "vol", "amount"].map(str::to_owned);
    let table = read_parquet(&path, Some(&columns))?;
    let codes = table.required_utf8("ts_code")?;
    let timestamps = table.required_utf8("trade_time")?;
    let volume = table.required_f64_cast("vol")?;
    let amount = table.required_f64_cast("amount")?;
    let mut stocks = HashMap::<&str, HashMap<i64, (f64, u32)>>::new();
    for index in 0..table.len {
        let (Some(code), Some(time), Some(vol), Some(amount)) = (
            codes[index].as_deref(),
            timestamps[index].as_deref(),
            volume[index],
            amount[index],
        ) else {
            continue;
        };
        if minute_index(time).is_none()
            || !vol.is_finite()
            || vol <= 0.0
            || !amount.is_finite()
            || amount <= 0.0
        {
            continue;
        }
        // The minute source uses CNY and shares, unlike the daily PV source.
        let tick = (amount / vol * 100.0).round() as i64;
        if tick <= 0 {
            continue;
        }
        let (total, minutes) = stocks.entry(code).or_default().entry(tick).or_default();
        *total += vol;
        *minutes += 1;
    }
    Ok(stocks
        .into_iter()
        .filter_map(|(code, raw)| {
            let adj = *adjustment.get(code)?;
            let close = closes.get(code)? * adj;
            let rate = *turnover.get(code)?;
            if !adj.is_finite()
                || adj <= 0.0
                || !close.is_finite()
                || close <= 0.0
                || !rate.is_finite()
                || rate < 0.0
            {
                return None;
            }
            let mut buckets = raw
                .into_iter()
                .map(|(tick, (vol, minutes))| {
                    let price = (tick as f64 / 100.0) * adj;
                    (price.to_bits(), [vol, vol / f64::from(minutes)])
                })
                .collect::<Vec<_>>();
            buckets.sort_unstable_by_key(|(price, _)| *price);
            Some((
                code.to_owned(),
                DayStock {
                    close,
                    survival: (-rate / 100.0).exp(),
                    buckets,
                },
            ))
        })
        .collect())
}

fn distribution_stats(prices: &[(f64, [f64; 2])], measure: usize) -> [Option<f32>; 5] {
    let sum: f64 = prices.iter().map(|(_, weights)| weights[measure]).sum();
    if sum <= 0.0 {
        return [None; 5];
    }
    let mean = prices
        .iter()
        .map(|(price, weights)| price * weights[measure])
        .sum::<f64>()
        / sum;
    let (mut m2, mut m3, mut m4, mut entropy) = (0.0, 0.0, 0.0, 0.0);
    for (price, weights) in prices {
        let probability = weights[measure] / sum;
        if probability > 0.0 {
            let delta = price - mean;
            let square = delta * delta;
            m2 += probability * square;
            m3 += probability * square * delta;
            m4 += probability * square * square;
            entropy -= probability * probability.ln();
        }
    }
    let std = m2.sqrt();
    let (skew, kurt) = if std > f64::EPSILON {
        (m3 / (m2 * std), m4 / (m2 * m2) - 3.0)
    } else {
        (0.0, 0.0)
    };
    [mean, std, skew, kurt, entropy].map(|value| Some(value as f32))
}

#[derive(Default)]
struct Scratch {
    masses: HashMap<u64, [f64; 2]>,
    prices: Vec<(f64, [f64; 2])>,
}

fn features_for_stock(
    history: &VecDeque<Day>,
    code: &str,
    target: &DayStock,
    scratch: &mut Scratch,
) -> Option<Features> {
    scratch.masses.clear();
    scratch.prices.clear();
    let mut survival = 1.0;
    for day in history.iter().rev() {
        let stock = day.get(code)?;
        for &(price, weights) in &stock.buckets {
            let accumulated = scratch.masses.entry(price).or_default();
            for measure in 0..MEASURES.len() {
                accumulated[measure] += survival * weights[measure];
            }
        }
        survival *= stock.survival;
    }
    scratch.prices.extend(
        scratch
            .masses
            .iter()
            .map(|(&price, &weights)| (f64::from_bits(price) / target.close, weights)),
    );
    scratch.prices.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let prices = &scratch.prices;
    let profit_end = prices.partition_point(|(price, _)| *price < 1.0);
    let loss_start = prices.partition_point(|(price, _)| *price <= 1.0);
    let domains = [
        prices.as_slice(),
        &prices[..profit_end],
        &prices[loss_start..],
    ];
    let mut output = [None; WIDTH];
    for (measure, block) in output
        .chunks_exact_mut(GROUPS.len() * STATISTICS.len())
        .enumerate()
    {
        for (domain, stats) in domains.iter().zip(block.chunks_exact_mut(STATISTICS.len())) {
            stats.copy_from_slice(&distribution_stats(domain, measure));
        }
    }
    Some(output)
}

fn write_day(root: &Path, date: i32, rows: Rows, overwrite: bool) -> Result<usize> {
    let path = day_path(root, date);
    let _lock = artifact_io::lock(&path)?;
    if !overwrite && path.storage_exists() {
        return Ok(rows.len());
    }
    let count = rows.len();
    let mut columns = BTreeMap::from([
        (
            "trade_date".into(),
            ColumnData::I32(vec![Some(date); count]),
        ),
        (
            "ts_code".into(),
            ColumnData::Utf8(rows.iter().map(|(code, _)| Some(code.clone())).collect()),
        ),
        (
            "definition_version".into(),
            ColumnData::I32(vec![Some(VERSION); count]),
        ),
    ]);
    for (index, name) in feature_names().enumerate() {
        columns.insert(
            name,
            ColumnData::F32(rows.iter().map(|(_, row)| row[index]).collect()),
        );
    }
    write_derived_parquet(&path, &crate::data::Table::new(columns)?)?;
    Ok(count)
}

pub fn derive(config: &EngineConfig, request: &ChipDistRequest) -> Result<()> {
    if request.start_date > request.end_date || request.date_batch_size == 0 || request.threads == 0
    {
        return Err(err(
            "invalid chip distribution date interval, date batch size or thread count",
        ));
    }
    let root = &config.data_root;
    let output = root.join("derived/stock/chip_dist_tcn/v1");
    let calendar = TradingCalendar::load(root, &config.stock_calendar_exchange)?;
    let targets = calendar.open_dates_between(request.start_date, request.end_date);
    let Some(&first) = targets.first() else {
        return Ok(());
    };
    let dates =
        calendar.open_dates_between(calendar.warmup_start(first, WINDOW - 1), request.end_date);
    let catalog = DataCatalog::new(root.clone());
    let loader = MarketDataLoader::new(DataCatalog::new(root.clone()));
    let pool = crate::resources::thread_pool(Some(request.threads))?;
    configure_threads(request.threads);
    let progress = ProgressBar::new("derive-chip-dist-tcn", targets.len(), true);
    let planned = read_filtered_inputs(root, &targets, |&date| {
        Ok((request.overwrite || !day_path(&output, date).storage_exists()).then_some(date))
    })?;
    let mut plan = vec![(false, false); dates.len()];
    for target in planned {
        let Some(date) = target else {
            progress.tick("skipped existing".to_owned());
            continue;
        };
        let index = dates
            .binary_search(&date)
            .expect("target is in the trading calendar");
        let start = index.checked_sub(WINDOW - 1).ok_or_else(|| {
            err(format!(
                "chip distribution requires {WINDOW} trading dates through {date}"
            ))
        })?;
        plan[index].1 = true;
        for item in &mut plan[start..=index] {
            item.0 = true;
        }
    }
    let mut history = VecDeque::with_capacity(WINDOW);
    let mut last_index = None;
    let warmup = dates.partition_point(|&date| date < first);
    let batches = plan[..warmup]
        .chunks(request.date_batch_size)
        .chain(plan[warmup..].chunks(request.date_batch_size));
    let mut offset = 0;
    for batch in batches {
        let inputs = batch
            .iter()
            .enumerate()
            .filter_map(|(index, &(read, emit))| read.then_some((offset + index, emit)))
            .collect::<Vec<_>>();
        let mut writes = Vec::new();
        visit_filtered_inputs(
            root,
            &inputs,
            |&(index, emit)| Ok((index, emit, read_day(&loader, &catalog, dates[index])?)),
            |(index, emit, day)| {
                if last_index != index.checked_sub(1) {
                    history.clear();
                }
                last_index = Some(index);
                if history.len() == WINDOW {
                    history.pop_front();
                }
                history.push_back(day);
                if emit {
                    let target = history.back().expect("target session was loaded");
                    let stocks = target.iter().collect::<Vec<_>>();
                    let mut rows = pool.install(|| {
                        stocks
                            .par_iter()
                            .map_init(Scratch::default, |scratch, &(code, stock)| {
                                features_for_stock(&history, code, stock, scratch)
                                    .map(|row| (code.clone(), row))
                            })
                            .flatten()
                            .collect::<Rows>()
                    });
                    rows.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                    writes.push((dates[index], rows));
                }
                Ok(())
            },
        )?;
        for (date, count) in write_files(root, writes, |(date, rows)| {
            Ok((date, write_day(&output, date, rows, request.overwrite)?))
        })? {
            progress.tick(format!("date={date} rows={count}"));
        }
        offset += batch.len();
    }
    progress.finish();
    Ok(())
}
