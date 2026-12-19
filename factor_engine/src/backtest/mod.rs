pub mod cross_section;
pub mod data;
mod future_diagnostics;
pub mod future_minute;
pub mod ic;
pub mod metrics;
pub mod preprocess;
pub mod request;
pub mod schedule;
pub mod storage;
pub mod time_series;

use std::path::PathBuf;

use crate::backtest::cross_section::{
    ensure_backtest_inputs, finalize_cross_section_backtest, init_cross_section_states,
    update_cross_section_backtest_states,
};
use crate::backtest::data::{
    load_backtest_input_batch_cached, prepare_backtest_data_plan, BacktestReadCache, FactorFillState,
};
use crate::backtest::request::BacktestRunRequest;
use crate::backtest::request::DEFAULT_BACKTEST_THREADS;
use crate::backtest::schedule::rebalance_dates;
use crate::backtest::storage::write_backtest_outputs;
use crate::config::EngineConfig;
use crate::error::{err, Result};
use crate::progress::ProgressBar;

#[derive(Clone, Debug)]
pub struct BacktestEngine {
    config: EngineConfig,
}

#[derive(Clone, Debug)]
pub struct BacktestRunReport {
    pub factor_count: usize,
    pub selected_factor_ids: Vec<String>,
    pub output_dir: PathBuf,
    pub output_files: Vec<PathBuf>,
    pub rebalance_count: usize,
}

impl BacktestEngine {
    pub fn new(config: EngineConfig) -> Self {
        Self { config }
    }

    pub fn from_request(request: &BacktestRunRequest) -> Result<Self> {
        Ok(Self::new(EngineConfig::discover(
            request.config_path.clone(),
        )?))
    }

    pub fn run(&self, request: &BacktestRunRequest) -> Result<BacktestRunReport> {
        ensure_backtest_inputs(request)?;
        let thread_pool = build_thread_pool(request.threads)?;
        crate::data::read_ahead::configure_threads(thread_pool.as_ref().expect("backtest compute pool").current_num_threads());
        let prepare_started = std::time::Instant::now();
        let plan = prepare_backtest_data_plan(&self.config, request)?;
        let prepare_ms = prepare_started.elapsed().as_millis();
        let (mut input_ms, mut compute_ms, mut output_ms) = (0u128, 0u128, 0u128);
        let mut overlap_ms = 0u128;
        let selected_factor_ids = plan
            .factor_metadata
            .iter()
            .map(|row| row.factor_id.clone())
            .collect::<Vec<_>>();
        let rebalance_dates = rebalance_dates(&plan.target_dates, &request.rebalance);
        let factor_batches =
            factor_batch_ranges(plan.factor_metadata.len(), request.factor_batch_size);
        let date_batches = date_batch_ranges(plan.target_dates.len(), request.date_batch_size);
        let progress = ProgressBar::new("backtest", plan.factor_metadata.len(), true);
        let output_dir = request
            .output_dir
            .clone()
            .unwrap_or_else(|| default_output_dir(&self.config, request));
        let mut output_files = Vec::new();
        let mut input_cache = BacktestReadCache::new(
            crate::artifact_io::backend(&self.config.barra_root).is_some(), factor_batches.len() > 1);
        for (batch_idx, range) in factor_batches.iter().enumerate() {
            let batch_factors = plan.factor_metadata[range.clone()].to_vec();
            let factor_columns = batch_factors
                .iter()
                .map(|row| row.output_column.clone())
                .collect::<Vec<_>>();
            let mut factor_fill_state =
                FactorFillState::new(&factor_columns, plan.instruments.len());
            let mut states = init_cross_section_states(&batch_factors);
            let before = input_ms + compute_ms;
            let mut load = |range: &std::ops::Range<usize>| {
                let started = std::time::Instant::now();
                let input = load_backtest_input_batch_cached(
                    &self.config, request, &plan, &batch_factors, &plan.target_dates[range.clone()],
                    &mut factor_fill_state, &mut input_cache,
                );
                input_ms += started.elapsed().as_millis();
                input
            };
            let mut compute = |input: data::BacktestInput| {
                let started = std::time::Instant::now();
                let result = update_cross_section_backtest_states(
                    request, &input, &rebalance_dates, &mut states, thread_pool.as_ref(),
                );
                compute_ms += started.elapsed().as_millis();
                result
            };
            let remote = crate::artifact_io::backend(
                request.factor_root.as_deref().unwrap_or(&self.config.factor_root),
            ).is_some() && crate::artifact_io::backend(&self.config.barra_root).is_some();
            let started = std::time::Instant::now();
            let mut ranges = date_batches.iter();
            if let Some(first) = ranges.next() {
                let mut current = load(first)?;
                for range in ranges {
                    if remote {
                        // One successor only. The loader owns forward-fill state;
                        // only the ordered consumer mutates portfolio state.
                        current = std::thread::scope(|scope| -> Result<_> {
                            let pending = scope.spawn(|| load(range));
                            compute(current)?;
                            pending.join().map_err(|_| err("backtest prefetch worker panicked"))?
                        })?;
                    } else {
                        compute(current)?;
                        current = load(range)?;
                    }
                }
                compute(current)?;
            }
            overlap_ms += (input_ms + compute_ms - before).saturating_sub(started.elapsed().as_millis());
            let started = std::time::Instant::now();
            let output = finalize_cross_section_backtest(
                states,
                &batch_factors,
                &progress,
                batch_idx + 1,
                factor_batches.len(),
                plan.target_dates.len(),
                rebalance_dates.len(),
                request.groups,
            )?;
            compute_ms += started.elapsed().as_millis();
            let started = std::time::Instant::now();
            output_files.extend(write_backtest_outputs(
                &output_dir,
                &output.returns,
                &output.index_group_returns,
                &output.daily_ic,
                &output.factor_stats,
                &output.holdings,
                &output.industry_weights,
                &output.barra_exposure,
            )?);
            output_ms += started.elapsed().as_millis();
        }
        progress.finish();
        if std::env::args().any(|arg| arg == "--profile") {
            eprintln!("backtest_io prepare_ms={prepare_ms} input_ms={input_ms} compute_ms={compute_ms} output_ms={output_ms} overlap_ms={overlap_ms} {}", input_cache.profile());
        }
        Ok(BacktestRunReport {
            factor_count: selected_factor_ids.len(),
            selected_factor_ids,
            output_dir,
            output_files,
            rebalance_count: rebalance_dates.len(),
        })
    }
}

fn factor_batch_ranges(
    factor_count: usize,
    factor_batch_size: usize,
) -> Vec<std::ops::Range<usize>> {
    if factor_count == 0 {
        return Vec::new();
    }
    let batch_size = factor_batch_size.max(1);
    (0..factor_count)
        .step_by(batch_size)
        .map(|start| start..(start + batch_size).min(factor_count))
        .collect()
}

fn date_batch_ranges(date_count: usize, date_batch_size: usize) -> Vec<std::ops::Range<usize>> {
    if date_count == 0 {
        return Vec::new();
    }
    let batch_size = date_batch_size.max(1);
    (0..date_count)
        .step_by(batch_size)
        .map(|start| start..(start + batch_size).min(date_count))
        .collect()
}

fn build_thread_pool(threads: Option<usize>) -> Result<Option<rayon::ThreadPool>> {
    let threads = threads.unwrap_or(DEFAULT_BACKTEST_THREADS);
    if threads == 0 {
        return Err(err("--threads must be greater than 0"));
    }
    Ok(Some(crate::resources::thread_pool(Some(threads))?))
}

fn default_output_dir(config: &EngineConfig, request: &BacktestRunRequest) -> PathBuf {
    config
        .data_root
        .join("backtest")
        .join(request.asset_class.as_str())
        .join(request.frequency.as_str())
}
