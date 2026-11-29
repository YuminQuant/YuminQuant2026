//! Day-level OHLCV paths and moments for exact rolling scale adjustment.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::artifact_io::{self, StoragePathExt};
use crate::calendar::TradingCalendar;
use crate::config::EngineConfig;
use crate::data::read_ahead::{configure_threads, read_filtered_inputs, visit_filtered_inputs};
use crate::data::{ColumnData, DataCatalog, MarketDataLoader, Table};
use crate::derive::minute_ohlcv::{adjustment_factors, read_minute, Bar, BARS_PER_DAY};
use crate::derive::storage::write_derived_parquet;
use crate::error::{err, Result};
use crate::path_logsignature::PathLogSignature;
use crate::progress::ProgressBar;

const VERSION: i32 = 1;
const MOMENTS: [&str; 4] = ["price_mean", "price_std", "volume_mean", "volume_std"];

pub struct MinuteLogsigRequest {
    pub start_date: i32,
    pub end_date: i32,
    pub date_batch_size: usize,
    pub threads: usize,
    pub overwrite: bool,
}

fn day_path(root: &Path, date: i32) -> PathBuf {
    root.join("derived/stock/minute_ohlcv_logsig")
        .join((date / 10000).to_string())
        .join(format!("{date}.parquet"))
}

fn day_features(
    kernel: &PathLogSignature,
    bars: &[Bar; BARS_PER_DAY],
) -> Result<(Vec<f32>, [f64; 4])> {
    let n = BARS_PER_DAY as f64;
    let price_mean = bars.iter().flat_map(|bar| &bar[..4]).sum::<f64>() / (4.0 * n);
    let volume_mean = bars.iter().map(|bar| bar[4]).sum::<f64>() / n;
    let price_std = (bars
        .iter()
        .flat_map(|bar| &bar[..4])
        .map(|price| (price - price_mean).powi(2))
        .sum::<f64>()
        / (4.0 * n))
        .sqrt();
    let volume_std = (bars
        .iter()
        .map(|bar| (bar[4] - volume_mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    let scale = [price_std, price_std, price_std, price_std, volume_std].map(|std| {
        if std > 0.0 {
            std.recip()
        } else {
            0.0
        }
    });
    let mut increments = Vec::with_capacity((BARS_PER_DAY - 1) * 5);
    for pair in bars.windows(2) {
        increments.extend(
            scale
                .iter()
                .enumerate()
                .map(|(axis, scale)| (pair[1][axis] - pair[0][axis]) * scale),
        );
    }
    let coefficients = kernel
        .project(&kernel.signature(&increments)?)
        .into_iter()
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(err("nonfinite minute OHLCV Logsig"));
    }
    Ok((
        coefficients,
        [price_mean, price_std, volume_mean, volume_std],
    ))
}

pub fn derive(config: &EngineConfig, request: &MinuteLogsigRequest) -> Result<()> {
    if request.start_date > request.end_date || request.date_batch_size == 0 || request.threads == 0
    {
        return Err(err(
            "invalid minute OHLCV Logsig dates, batch size or thread count",
        ));
    }
    let root = &config.data_root;
    let calendar = TradingCalendar::load(root, &config.stock_calendar_exchange)?;
    let dates = calendar.open_dates_between(request.start_date, request.end_date);
    let kernel = PathLogSignature::new(5, 5)?;
    let loader = MarketDataLoader::new(DataCatalog::new(root.clone()));
    let pool = crate::resources::thread_pool(Some(request.threads))?;
    configure_threads(request.threads);
    let progress = ProgressBar::new("derive-minute-logsig", dates.len(), true);
    for batch in dates.chunks(request.date_batch_size) {
        let pending = read_filtered_inputs(root, batch, |&date| {
            Ok((request.overwrite || !day_path(root, date).storage_exists()).then_some(date))
        })?;
        for _ in pending.iter().filter(|item| item.is_none()) {
            progress.tick("skipped existing".to_owned());
        }
        let pending = pending.into_iter().flatten().collect::<Vec<_>>();
        visit_filtered_inputs(
            root,
            &pending,
            |&date| {
                let factors = adjustment_factors(&loader, date)?;
                Ok((date, read_minute(root, date, &factors)?))
            },
            |(date, bars)| {
                let stocks = bars.into_iter().collect::<Vec<_>>();
                let rows = pool.install(|| {
                    stocks
                        .par_iter()
                        .map(|(_, bars)| day_features(&kernel, bars))
                        .collect::<Result<Vec<_>>>()
                })?;
                let count = rows.len();
                let mut columns = BTreeMap::from([
                    (
                        "trade_date".into(),
                        ColumnData::I32(vec![Some(date); count]),
                    ),
                    (
                        "ts_code".into(),
                        ColumnData::Utf8(stocks.into_iter().map(|(code, _)| Some(code)).collect()),
                    ),
                    (
                        "definition_version".into(),
                        ColumnData::I32(vec![Some(VERSION); count]),
                    ),
                ]);
                for index in 0..kernel.log_width() {
                    columns.insert(
                        format!("logsig_{:04}", index + 1),
                        ColumnData::F32(rows.iter().map(|row| Some(row.0[index])).collect()),
                    );
                }
                for (index, name) in MOMENTS.iter().enumerate() {
                    columns.insert(
                        (*name).into(),
                        ColumnData::F64(rows.iter().map(|row| Some(row.1[index])).collect()),
                    );
                }
                let path = day_path(root, date);
                let _lock = artifact_io::lock(&path)?;
                if request.overwrite || !path.storage_exists() {
                    write_derived_parquet(&path, &Table::new(columns)?)?;
                }
                progress.tick(format!("date={date} rows={count}"));
                Ok(())
            },
        )?;
    }
    progress.finish();
    Ok(())
}
