use std::collections::HashMap;
use std::path::PathBuf;

use yq_factor_engine::backtest::request::{
    BacktestDetail, BacktestDetailSector, BacktestRunRequest, FactorFill, LimitSide,
    NeutralizeSpec, RebalanceRule, DEFAULT_BACKTEST_LABEL, DEFAULT_BACKTEST_THREADS,
    DEFAULT_BENCHMARK, DEFAULT_DATE_BATCH_SIZE as DEFAULT_BACKTEST_DATE_BATCH_SIZE,
    DEFAULT_EXCLUDE_LIMIT, DEFAULT_EXCLUDE_ST,
    DEFAULT_FACTOR_BATCH_SIZE as DEFAULT_BACKTEST_FACTOR_BATCH_SIZE, DEFAULT_GROUPS,
    DEFAULT_UNIVERSE,
};
use yq_factor_engine::barra::engine::DEFAULT_BARRA_MODEL;
use yq_factor_engine::config::EngineConfig;
use yq_factor_engine::core::{AssetClass, Frequency};
use yq_factor_engine::derive::request::{
    BarSource, DeriveLogsigRequest, DEFAULT_DERIVE_DATE_BATCH_SIZE,
};
use yq_factor_engine::derive::DEFAULT_CONSENSUS_DATE_BATCH_SIZE;
use yq_factor_engine::engine::{
    DEFAULT_DATE_BATCH_SIZE, DEFAULT_FACTOR_BATCH_SIZE, DEFAULT_RUN_DATE_BATCH_SIZE,
};
use yq_factor_engine::factor::future::minute_input::{
    FutureMainSource, FutureMinuteOptions, FutureWarmupSource,
};
use yq_factor_engine::strategy::request::StrategyRunRequest;
use yq_factor_engine::{
    AnalystConsensusRequest, BacktestEngine, BacktestRunReport, BarraEngine, BarraRunRequest,
    DeriveBarRequest, DeriveEngine, Engine, LabelEngine, LabelRunRequest, Result, RunRequest,
    StrategyEngine, StrategyRunReport,
};

const DEFAULT_LABEL_BATCH_SIZE: usize = 5;

fn main() {
    let result = run_cli();
    if std::env::args().any(|arg| arg == "--profile") {
        eprintln!("{}", yq_factor_engine::artifact_io::profile());
    }
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run_cli() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.is_empty() || args[0] == "help" || args[0] == "--help" {
        print_help();
        return Ok(());
    }

    match args[0].as_str() {
        "remove-factor-columns" => {
            let flags = parse_flags(&args[1..])?;
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            let start = flags.get("start-date").ok_or_else(||yq_factor_engine::error::err("missing --start-date"))?.parse::<i32>()?;
            let end = flags.get("end-date").ok_or_else(||yq_factor_engine::error::err("missing --end-date"))?.parse::<i32>()?;
            if start > end { return Err(yq_factor_engine::error::err("start-date exceeds end-date")); }
            let columns = parse_csv_values(flags.get("columns").ok_or_else(||yq_factor_engine::error::err("missing --columns"))?);
            if columns.is_empty() { return Err(yq_factor_engine::error::err("empty --columns")); }
            let root = flags.get("factor-root").map(PathBuf::from).unwrap_or_else(||config.factor_root.join("stock/daily"));
            let storage = yq_factor_engine::storage::FactorStorage::new(config.factor_root);
            let mut changed = 0;
            for year in start/10_000..=end/10_000 {
                let directory = root.join(year.to_string());
                if !yq_factor_engine::artifact_io::exists(&directory)? { continue; }
                for entry in yq_factor_engine::artifact_io::read_dir(directory)? {
                    let path = entry?.path();
                    if path.extension().and_then(|v|v.to_str()) != Some("parquet") { continue; }
                    let Some(date) = yq_factor_engine::data::factor_files::factor_file_date(&path) else { continue; };
                    if (start..=end).contains(&date) && storage.remove_columns(&path,&columns)? { changed += 1; }
                }
            }
            println!("updated files: {changed}");
        }
        "migrate-factor-files" => {
            let flags = parse_flags(&args[1..])?;
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            let start = parse_yyyymmdd(flags.get("start-date").ok_or_else(||yq_factor_engine::error::err("missing --start-date"))?, "start-date")?;
            let end = parse_yyyymmdd(flags.get("end-date").ok_or_else(||yq_factor_engine::error::err("missing --end-date"))?, "end-date")?;
            if start > end { return Err(yq_factor_engine::error::err("start-date exceeds end-date")); }
            let root = flags.get("factor-root").map(PathBuf::from).unwrap_or_else(||config.factor_root.join("stock/daily"));
            let files = yq_factor_engine::data::factor_files::FactorFiles::new(&root)?;
            let dry_run = flag_enabled(&flags, "dry-run");
            let mut changed = 0;
            for year in start/10_000..=end/10_000 {
                let directory = root.join(year.to_string());
                if !yq_factor_engine::artifact_io::exists(&directory)? { continue; }
                for entry in yq_factor_engine::artifact_io::read_dir(directory)? {
                    let path = entry?.path();
                    if path.file_stem().and_then(|v|v.to_str()).is_some_and(|v| v.ends_with("_ml")) { continue; }
                    let Some(date) = yq_factor_engine::data::factor_files::factor_file_date(&path) else { continue; };
                    if !(start..=end).contains(&date) { continue; }
                    let moved = files.migrate(&path, dry_run)?;
                    if !moved.is_empty() {
                        changed += 1;
                        println!("{} date={date} columns={}", if dry_run {"would migrate"} else {"migrated"}, moved.join(","));
                    }
                }
            }
            println!("migration dates: {changed}; dry_run={dry_run}");
        }
        "calendar-dates" => {
            let flags = parse_flags(&args[1..])?;
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            let exchange = flags.get("exchange").map(String::as_str).unwrap_or("SSE");
            let calendar = yq_factor_engine::calendar::TradingCalendar::load(&config.data_root, exchange)?;
            let start = flags.get("start-date").ok_or_else(||yq_factor_engine::error::err("missing --start-date"))?.parse::<i32>()?;
            let end = flags.get("end-date").ok_or_else(||yq_factor_engine::error::err("missing --end-date"))?.parse::<i32>()?;
            println!("{:?}", calendar.open_dates_between(start,end));
        }
        "future-factor-families" => {
            let mut families = std::collections::BTreeMap::<String, Vec<String>>::new();
            for spec in yq_factor_engine::engine::available_specs().into_iter().filter(|spec| {
                spec.asset_class == AssetClass::Future && spec.frequency == Frequency::Minute1
            }) {
                let family = spec
                    .id
                    .rsplit_once('_')
                    .filter(|(base, suffix)| {
                        suffix.parse::<usize>().is_ok() && spec.aliases.iter().any(|alias| alias == base)
                    })
                    .map_or(spec.id.as_str(), |(base, _)| base);
                families
                    .entry(family.to_owned())
                    .or_default()
                    .push(spec.output_column());
            }
            for columns in families.values_mut() {
                columns.sort();
                columns.dedup();
            }
            println!("{}", serde_json::to_string(&families)?);
        }
        "metadata" => {
            let flags = parse_flags(&args[1..])?;
            let engine = engine_from_flags(&flags)?;
            let count = engine.write_metadata()?;
            println!("metadata complete");
            println!("factors: {count}");
        }
        "list" => {
            let flags = parse_flags(&args[1..])?;
            let engine = engine_from_flags(&flags)?;
            let asset_filter = flags
                .get("asset")
                .and_then(|value| AssetClass::parse(value));
            let frequency_filter = flags
                .get("frequency")
                .and_then(|value| Frequency::parse(value));
            let ids_only = flags
                .get("ids-only")
                .map(|value| value == "true" || value == "1")
                .unwrap_or(false);
            let tags_filter = flags.get("tags").map(|value| parse_csv_values(value));
            for row in engine.read_metadata()? {
                if asset_filter.is_some_and(|asset| row.asset_class != asset.as_str()) {
                    continue;
                }
                if frequency_filter.is_some_and(|frequency| row.frequency != frequency.as_str()) {
                    continue;
                }
                if !matches_tag_filter(&row.tags, &tags_filter) {
                    continue;
                }
                if ids_only {
                    println!("{}", row.factor_id);
                } else {
                    println!(
                        "{} | asset={} | frequency={} | version={} | tags={}",
                        row.factor_id,
                        row.asset_class,
                        row.frequency,
                        row.version,
                        row.tags.join(",")
                    );
                }
            }
        }
        "label-metadata" => {
            let flags = parse_flags(&args[1..])?;
            let engine = label_engine_from_flags(&flags)?;
            let count = engine.write_metadata()?;
            println!("label metadata complete");
            println!("labels: {count}");
        }
        "label-list" => {
            let flags = parse_flags(&args[1..])?;
            let engine = label_engine_from_flags(&flags)?;
            let asset_filter = flags
                .get("asset")
                .and_then(|value| AssetClass::parse(value));
            let frequency_filter = flags
                .get("frequency")
                .and_then(|value| Frequency::parse(value));
            let ids_only = flags
                .get("ids-only")
                .map(|value| value == "true" || value == "1")
                .unwrap_or(false);
            let tags_filter = flags.get("tags").map(|value| parse_csv_values(value));
            for row in engine.read_metadata()? {
                if asset_filter.is_some_and(|asset| row.asset_class != asset.as_str()) {
                    continue;
                }
                if frequency_filter.is_some_and(|frequency| row.frequency != frequency.as_str()) {
                    continue;
                }
                if !matches_tag_filter(&row.tags, &tags_filter) {
                    continue;
                }
                if ids_only {
                    println!("{}", row.label_id);
                } else {
                    println!(
                        "{} | asset={} | frequency={} | version={} | tags={}",
                        row.label_id,
                        row.asset_class,
                        row.frequency,
                        row.version,
                        row.tags.join(",")
                    );
                }
            }
        }
        "barra-metadata" => {
            let flags = parse_flags(&args[1..])?;
            let engine = barra_engine_from_flags(&flags)?;
            let count = engine.write_metadata()?;
            println!("barra metadata complete");
            println!("exposures: {count}");
        }
        "barra-list" => {
            let flags = parse_flags(&args[1..])?;
            let engine = barra_engine_from_flags(&flags)?;
            let asset_filter = flags
                .get("asset")
                .and_then(|value| AssetClass::parse(value));
            let frequency_filter = flags
                .get("frequency")
                .and_then(|value| Frequency::parse(value));
            let model_filter = flags
                .get("model")
                .cloned()
                .unwrap_or_else(|| DEFAULT_BARRA_MODEL.to_string());
            if !model_filter.eq_ignore_ascii_case(DEFAULT_BARRA_MODEL) {
                return Err(yq_factor_engine::error::err(format!(
                    "--model currently only supports {}",
                    DEFAULT_BARRA_MODEL
                )));
            }
            let ids_only = flags
                .get("ids-only")
                .map(|value| value == "true" || value == "1")
                .unwrap_or(false);
            let tags_filter = flags.get("tags").map(|value| parse_csv_values(value));
            for row in engine.read_metadata()? {
                if !row.model.eq_ignore_ascii_case(&model_filter) {
                    continue;
                }
                if asset_filter.is_some_and(|asset| row.asset_class != asset.as_str()) {
                    continue;
                }
                if frequency_filter.is_some_and(|frequency| row.frequency != frequency.as_str()) {
                    continue;
                }
                if !matches_tag_filter(&row.tags, &tags_filter) {
                    continue;
                }
                if ids_only {
                    println!("{}", row.exposure_id);
                } else {
                    println!(
                        "{} | model={} | asset={} | frequency={} | version={} | tags={}",
                        row.exposure_id,
                        row.model,
                        row.asset_class,
                        row.frequency,
                        row.version,
                        row.tags.join(",")
                    );
                }
            }
        }
        "plan" => {
            let request = parse_run_request(&args[1..], true)?;
            let engine = Engine::from_request(&request)?;
            let report = engine.plan(&request)?;
            print_report("plan", &report);
        }
        "run" | "raw-run" | "raw-metadata" => {
            let request = parse_run_request(&args[1..], false)?;
            let engine = Engine::from_request(&request)?;
            let flags = parse_flags(&args[1..])?;
            if flag_enabled(&flags, "owned-target-dates") && args[0] != "raw-run" {
                return Err(yq_factor_engine::error::err("--owned-target-dates requires raw-run"));
            }
            if flag_enabled(&flags, "prepared-raw-only") && args[0] != "run" {
                return Err(yq_factor_engine::error::err("--prepared-raw-only requires run"));
            }
            if args[0] == "raw-metadata" {
                println!("raw metadata: {}", engine.write_raw_metadata(&request)?);
                return Ok(());
            }
            let report = if args[0] == "raw-run" {
                if flag_enabled(&flags, "owned-target-dates") { engine.prepare_owned_raw(&request)? }
                else { engine.prepare_raw(&request)? }
            } else if flag_enabled(&flags, "prepared-raw-only") {
                engine.run_with_prepared_raw(&request)?
            } else { engine.run(&request)? };
            print_report("run", &report);
        }
        "label-plan" => {
            let request = parse_label_run_request(&args[1..], true)?;
            let engine = LabelEngine::from_request(&request)?;
            let report = engine.plan(&request)?;
            print_label_report("label-plan", &report);
        }
        "label-run" => {
            let request = parse_label_run_request(&args[1..], false)?;
            let engine = LabelEngine::from_request(&request)?;
            let report = engine.run(&request)?;
            print_label_report("label-run", &report);
        }
        "barra-plan" => {
            let request = parse_barra_run_request(&args[1..], true)?;
            let engine = BarraEngine::from_request(&request)?;
            let report = engine.plan(&request)?;
            print_barra_report("barra-plan", &report);
        }
        "barra-run" => {
            let request = parse_barra_run_request(&args[1..], false)?;
            let engine = BarraEngine::from_request(&request)?;
            let report = engine.run(&request)?;
            print_barra_report("barra-run", &report);
        }
        "backtest" => {
            let flags = parse_flags(&args[1..])?;
            if flags.get("asset").and_then(|value| AssetClass::parse(value)) == Some(AssetClass::Future)
                && flags.get("frequency").and_then(|value| Frequency::parse(value)) == Some(Frequency::Minute1)
            {
                run_future_minute_backtest(&flags)?;
            } else {
                let request = parse_backtest_run_request(&flags)?;
                let engine = BacktestEngine::from_request(&request)?;
                let report = engine.run(&request)?;
                print_backtest_report(&report);
            }
        }
        "strategy-run" => {
            let request = parse_strategy_run_request(&args[1..])?;
            let engine = StrategyEngine::from_request(&request)?;
            let report = engine.run(&request)?;
            print_strategy_report(&report);
        }
        "derive-hist-concepts" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "config", "date-batch-size", "threads"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-hist-concepts flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-hist-concepts requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            yq_factor_engine::derive::hist_concepts::derive_hist_concepts(
                &config, &yq_factor_engine::derive::hist_concepts::HistConceptRequest {
                    start_date: date("start-date")?, end_date: date("end-date")?,
                    date_batch_size: flags.get("date-batch-size").map(|v| v.parse::<usize>()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                    threads: flags.get("threads").map(|value| value.parse()).transpose()?,
                },
            )?;
        }
        "derive-lstm-graph" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "config", "date-batch-size", "threads"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-lstm-graph flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-lstm-graph requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            yq_factor_engine::derive::lstm_graph::derive(
                &config, &yq_factor_engine::derive::lstm_graph::LstmGraphRequest {
                    start_date: date("start-date")?, end_date: date("end-date")?,
                    date_batch_size: flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                    threads: flags.get("threads").map(|v| v.parse()).transpose()?,
                },
            )?;
        }
        "derive-fundamental-lfq" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "config", "date-batch-size", "threads"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-fundamental-lfq flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-fundamental-lfq requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            yq_factor_engine::derive::fundamental_lfq::derive_fundamental_lfq(
                &config, &yq_factor_engine::derive::fundamental_lfq::FundamentalLfqRequest {
                    start_date: date("start-date")?, end_date: date("end-date")?,
                    date_batch_size: flags.get("date-batch-size").map(|value| value.parse::<usize>()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                    threads: flags.get("threads").map(|value| value.parse()).transpose()?,
                },
            )?;
        }
        "derive-analyst-gat-inputs" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "config", "date-batch-size", "threads"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-analyst-gat-inputs flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-analyst-gat-inputs requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            yq_factor_engine::derive::analyst_gat_inputs::derive_analyst_gat_inputs(
                &config, &yq_factor_engine::derive::analyst_gat_inputs::AnalystGatInputsRequest {
                    start_date: date("start-date")?, end_date: date("end-date")?,
                    date_batch_size: flags.get("date-batch-size").map(|value| value.parse::<usize>()).transpose()?.unwrap_or(20),
                    threads: flags.get("threads").map(|value| value.parse()).transpose()?,
                },
            )?;
        }
        "derive-stock-events" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "config", "date-batch-size", "threads"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-stock-events flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-stock-events requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            yq_factor_engine::derive::stock_events::derive_stock_events(
                &config, &yq_factor_engine::derive::stock_events::StockEventsRequest {
                    start_date: date("start-date")?, end_date: date("end-date")?,
                    date_batch_size: flags.get("date-batch-size").map(|value| value.parse::<usize>()).transpose()?.unwrap_or(20),
                    threads: flags.get("threads").map(|value| value.parse()).transpose()?,
                },
            )?;
        }
        "derive-analyst-coverage" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "config", "date-batch-size", "window-months", "threads"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-analyst-coverage flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-analyst-coverage requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            yq_factor_engine::derive::analyst_coverage::derive_analyst_coverage(
                &config, &yq_factor_engine::derive::analyst_coverage::AnalystCoverageRequest {
                    start_date: date("start-date")?, end_date: date("end-date")?,
                    date_batch_size: flags.get("date-batch-size").map(|v| v.parse::<usize>()).transpose()?.unwrap_or(20),
                    window_months: flags.get("window-months").map(|v| v.parse::<i32>()).transpose()?.unwrap_or(6),
                    threads: flags.get("threads").map(|value| value.parse()).transpose()?,
                },
            )?;
        }
        "derive-stock-relations" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "config", "date-batch-size", "threads"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-stock-relations flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-stock-relations requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            yq_factor_engine::derive::stock_relations::derive_stock_relations(
                &config, &yq_factor_engine::derive::stock_relations::StockRelationsRequest {
                    start_date: date("start-date")?, end_date: date("end-date")?,
                    date_batch_size: flags.get("date-batch-size").map(|v| v.parse::<usize>()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                    threads: flags.get("threads").map(|value| value.parse()).transpose()?,
                },
            )?;
        }
        command @ ("derive-chip-age" | "derive-siglip-chip-age") => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "config", "date-batch-size"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-chip-age flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-chip-age requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            let batch_size = flags.get("date-batch-size").map(|v| v.parse::<usize>()).transpose()?.unwrap_or(20);
            let derive = if command == "derive-siglip-chip-age" {
                yq_factor_engine::derive::chip_age::derive_siglip_chip_age
            } else {
                yq_factor_engine::derive::chip_age::derive_chip_age
            };
            derive(&config, date("start-date")?, date("end-date")?, batch_size)?;
        }
        "derive-gfzq-intraday-daily" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "date-batch-size", "overwrite", "config", "project-config"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-gfzq-intraday-daily flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-gfzq-intraday-daily requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("project-config").or_else(|| flags.get("config")).map(PathBuf::from))?;
            yq_factor_engine::derive::gfzq_intraday::derive(&config, &yq_factor_engine::derive::gfzq_intraday::Request {
                start_date: date("start-date")?,
                end_date: date("end-date")?,
                date_batch_size: flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                overwrite: flag_bool(&flags, "overwrite", false),
            })?;
        }
        "derive-market-difficulty" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "date-batch-size", "config", "project-config"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-market-difficulty flag: --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-market-difficulty requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("project-config").or_else(|| flags.get("config")).map(PathBuf::from))?;
            yq_factor_engine::derive::market_difficulty::derive(&config, &yq_factor_engine::derive::market_difficulty::MarketDifficultyRequest {
                start_date: date("start-date")?,
                end_date: date("end-date")?,
                date_batch_size: flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
            })?;
        }
        "derive-chip-dist-tcn" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "date-batch-size", "threads", "overwrite", "config", "project-config"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-chip-dist-tcn flag --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-chip-dist-tcn requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("project-config").or_else(|| flags.get("config")).map(PathBuf::from))?;
            yq_factor_engine::derive::chip_dist::derive(&config, &yq_factor_engine::derive::chip_dist::ChipDistRequest {
                start_date: date("start-date")?,
                end_date: date("end-date")?,
                date_batch_size: flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                threads: flags.get("threads").map(|v| v.parse()).transpose()?.unwrap_or(2),
                overwrite: flag_bool(&flags, "overwrite", false),
            })?;
        }
        "derive-logsigrnn" | "derive-minute-logsig" => {
            let command = args[0].as_str();
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "date-batch-size", "threads", "overwrite", "config", "project-config"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported {command} flag --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err(format!("{command} requires --asset stock")));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("project-config").or_else(|| flags.get("config")).map(PathBuf::from))?;
            if command == "derive-minute-logsig" {
                yq_factor_engine::derive::minute_logsig::derive(&config, &yq_factor_engine::derive::minute_logsig::MinuteLogsigRequest {
                    start_date: date("start-date")?, end_date: date("end-date")?,
                    date_batch_size: flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                    threads: flags.get("threads").map(|v| v.parse()).transpose()?.unwrap_or(2),
                    overwrite: flag_bool(&flags, "overwrite", false),
                })?;
                return Ok(());
            }
            yq_factor_engine::derive::logsigrnn::derive(&config, &yq_factor_engine::derive::logsigrnn::LogsigRnnRequest {
                start_date: date("start-date")?, end_date: date("end-date")?,
                date_batch_size: flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                threads: flags.get("threads").map(|v| v.parse()).transpose()?.unwrap_or(2),
                overwrite: flag_bool(&flags, "overwrite", false),
            })?;
        }
        "derive-amount-bar-multiwindow" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "date-batch-size", "threads", "overwrite", "bars-only", "config", "project-config"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-amount-bar-multiwindow flag --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-amount-bar-multiwindow requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("project-config").or_else(|| flags.get("config")).map(PathBuf::from))?;
            yq_factor_engine::derive::amount_bar_multiwindow::derive(&config, &yq_factor_engine::derive::amount_bar_multiwindow::AmountBarRequest {
                start_date: date("start-date")?, end_date: date("end-date")?,
                date_batch_size: flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                threads: flags.get("threads").map(|v| v.parse()).transpose()?.unwrap_or(2),
                overwrite: flag_bool(&flags, "overwrite", false),
                bars_only: flag_bool(&flags, "bars-only", false),
            })?;
        }
        "derive-gsm-alpha" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "variant", "date-batch-size", "threads", "overwrite", "config", "project-config"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-gsm-alpha flag --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-gsm-alpha requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("project-config").or_else(|| flags.get("config")).map(PathBuf::from))?;
            yq_factor_engine::derive::gsm_alpha::derive(&config, &yq_factor_engine::derive::gsm_alpha::GsmAlphaRequest {
                start_date: date("start-date")?, end_date: date("end-date")?,
                variant: flags.get("variant").map(String::as_str).unwrap_or("all").parse()?,
                date_batch_size: flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                threads: flags.get("threads").map(|v| v.parse()).transpose()?.unwrap_or(2),
                overwrite: flag_bool(&flags, "overwrite", false),
            })?;
        }
        "derive-logsig-price" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["asset", "start-date", "end-date", "variant", "date-batch-size", "threads", "overwrite", "config", "project-config"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-logsig-price flag --{key}")));
                }
            }
            if flags.get("asset").map(String::as_str) != Some("stock") {
                return Err(yq_factor_engine::error::err("derive-logsig-price requires --asset stock"));
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let variant = flags.get("variant").map(String::as_str).unwrap_or("all").parse()?;
            let config = EngineConfig::discover(flags.get("project-config").or_else(|| flags.get("config")).map(PathBuf::from))?;
            yq_factor_engine::derive::logsig_price::derive(&config, &yq_factor_engine::derive::logsig_price::PriceLogsigRequest {
                start_date: date("start-date")?, end_date: date("end-date")?,
                date_batch_size: flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_DERIVE_DATE_BATCH_SIZE),
                threads: flags.get("threads").map(|v| v.parse()).transpose()?.unwrap_or(2),
                overwrite: flag_bool(&flags, "overwrite", false),
                variant,
            })?;
        }
        "derive-logsig" => {
            let request = parse_derive_logsig_request(&args[1..])?;
            let engine = DeriveEngine::from_logsig_request(&request)?;
            let report = engine.run_logsig(&request)?;
            println!(
                "derive-logsig complete: dates={} rows={} skipped={} missing_input_dates={:?}",
                report.processed_dates,
                report.total_rows,
                report.skipped_existing_dates.len(),
                report.missing_input_dates
            );
        }
        "derive-future-main-oi" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["start-date", "end-date", "config", "date-batch-size", "include-next-trading-day"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-future-main-oi flag: --{key}")));
                }
            }
            let date = |key: &str| -> Result<i32> {
                parse_yyyymmdd(flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            let batch_size = flags.get("date-batch-size").map(|v| v.parse()).transpose()?.unwrap_or(DEFAULT_RUN_DATE_BATCH_SIZE);
            let files = yq_factor_engine::derive::future_main_oi::derive(
                &config, date("start-date")?, date("end-date")?, batch_size,
                flag_enabled(&flags, "include-next-trading-day"),
            )?;
            println!("derived futures open-interest mapping files: {files}");
        }
        "derive-future-main-pool" => {
            let flags = parse_flags(&args[1..])?;
            for key in flags.keys() {
                if !["start-date", "end-date", "config", "date-batch-size"].contains(&key.as_str()) {
                    return Err(yq_factor_engine::error::err(format!("unsupported derive-future-main-pool flag: --{key}")));
                }
            }
            let date = |key: &str| -> Result<i32> {
                let value = flags.get(key).ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?;
                parse_yyyymmdd(value, key)
            };
            let config = EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
            let batch_size = flags.get("date-batch-size").map(|value| value.parse()).transpose()?
                .unwrap_or(DEFAULT_RUN_DATE_BATCH_SIZE);
            let report = yq_factor_engine::derive::future_main_pool::derive(
                &config, date("start-date")?, date("end-date")?, batch_size,
            )?;
            println!(
                "derive-future-main-pool complete: pool_id={} files={} rows={} members_per_year={:?} missing_target_dates={:?}",
                yq_factor_engine::derive::future_main_pool::POOL_ID, report.files_written, report.rows_written,
                report.members_per_year, report.missing_target_dates,
            );
        }
        "derive-bar" => {
            let request = parse_derive_bar_request(&args[1..])?;
            let engine = DeriveEngine::from_request(&request)?;
            let report = engine.run_bar(&request)?;
            print_derive_bar_report(&report);
        }
        "derive-consensus" => {
            let request = parse_derive_consensus_request(&args[1..])?;
            let engine = DeriveEngine::from_consensus_request(&request)?;
            let report = engine.run_analyst_consensus(&request)?;
            print_derive_consensus_report(&report);
        }
        command => {
            return Err(yq_factor_engine::error::err(format!(
                "unknown command: {command}"
            )));
        }
    }
    Ok(())
}

fn parse_derive_logsig_request(args: &[String]) -> Result<DeriveLogsigRequest> {
    let flags = parse_flags(args)?;
    for key in flags.keys() {
        if ![
            "asset",
            "start-date",
            "end-date",
            "threads",
            "overwrite",
            "project-config",
            "config",
        ]
        .contains(&key.as_str())
        {
            return Err(yq_factor_engine::error::err(format!(
                "unsupported derive-logsig flag: --{key}; definition is fixed at 5m/20d/order10"
            )));
        }
    }
    let date = |key: &str| -> Result<i32> {
        parse_yyyymmdd(
            flags
                .get(key)
                .ok_or_else(|| yq_factor_engine::error::err(format!("missing --{key}")))?,
            key,
        )
    };
    Ok(DeriveLogsigRequest {
        asset_class: flags
            .get("asset")
            .and_then(|v| AssetClass::parse(v))
            .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --asset stock"))?,
        start_date: date("start-date")?,
        end_date: date("end-date")?,
        threads: flags
            .get("threads")
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(2),
        overwrite: flag_bool(&flags, "overwrite", true),
        project_config_path: flags
            .get("project-config")
            .or_else(|| flags.get("config"))
            .map(PathBuf::from),
    })
}

fn parse_derive_bar_request(args: &[String]) -> Result<DeriveBarRequest> {
    let flags = parse_flags(args)?;
    let asset_class = flags
        .get("asset")
        .and_then(|value| AssetClass::parse(value))
        .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --asset stock"))?;
    let source = flags
        .get("source")
        .and_then(|value| BarSource::parse(value))
        .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --source minute"))?;
    let bar_size = flags
        .get("bar-size")
        .ok_or_else(|| yq_factor_engine::error::err("missing --bar-size N"))?
        .parse::<usize>()?;
    let start_date = parse_yyyymmdd(
        flags
            .get("start-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --start-date YYYYMMDD"))?,
        "start-date",
    )?;
    let end_date = parse_yyyymmdd(
        flags
            .get("end-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --end-date YYYYMMDD"))?,
        "end-date",
    )?;
    let date_batch_size = match flags.get("date-batch-size") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--date-batch-size must be greater than 0",
                ));
            }
            parsed
        }
        None => DEFAULT_DERIVE_DATE_BATCH_SIZE,
    };
    Ok(DeriveBarRequest {
        columns: flags.get("columns").map(|value| parse_csv_values(value)),
        asset_class,
        source,
        bar_size,
        start_date,
        end_date,
        overwrite: flag_bool(&flags, "overwrite", true),
        date_batch_size,
        threads: flags.get("threads").map(|value| value.parse()).transpose()?,
        project_config_path: flags
            .get("project-config")
            .or_else(|| flags.get("config"))
            .map(PathBuf::from),
    })
}

fn parse_derive_consensus_request(args: &[String]) -> Result<AnalystConsensusRequest> {
    let flags = parse_flags(args)?;
    let start_date = parse_yyyymmdd(
        flags
            .get("start-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --start-date YYYYMMDD"))?,
        "start-date",
    )?;
    let end_date = parse_yyyymmdd(
        flags
            .get("end-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --end-date YYYYMMDD"))?,
        "end-date",
    )?;
    let date_batch_size = match flags.get("date-batch-size") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--date-batch-size must be greater than 0",
                ));
            }
            parsed
        }
        None => DEFAULT_CONSENSUS_DATE_BATCH_SIZE,
    };
    Ok(AnalystConsensusRequest {
        columns: flags.get("columns").map(|value| parse_csv_values(value)),
        start_date,
        end_date,
        overwrite: flag_bool(&flags, "overwrite", true),
        date_batch_size,
        project_config_path: flags
            .get("project-config")
            .or_else(|| flags.get("config"))
            .map(PathBuf::from),
    })
}

fn parse_strategy_run_request(args: &[String]) -> Result<StrategyRunRequest> {
    let flags = parse_flags(args)?;
    let config_path = flags
        .get("config")
        .map(PathBuf::from)
        .ok_or_else(|| yq_factor_engine::error::err("strategy-run requires --config path"))?;
    Ok(StrategyRunRequest {
        config_path,
        project_config_path: flags.get("project-config").map(PathBuf::from),
        detail: flags
            .get("detail")
            .map(|_| flag_bool(&flags, "detail", false)),
    })
}

fn parse_barra_run_request(args: &[String], dry_run: bool) -> Result<BarraRunRequest> {
    let flags = parse_flags(args)?;
    let asset_class = flags
        .get("asset")
        .and_then(|value| AssetClass::parse(value))
        .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --asset stock|future"))?;
    let frequency = flags
        .get("frequency")
        .and_then(|value| Frequency::parse(value))
        .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --frequency daily"))?;
    let start_date = parse_yyyymmdd(
        flags
            .get("start-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --start-date YYYYMMDD"))?,
        "start-date",
    )?;
    let end_date = parse_yyyymmdd(
        flags
            .get("end-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --end-date YYYYMMDD"))?,
        "end-date",
    )?;
    let exposure_ids = flags.get("exposures").map(|value| parse_csv_values(value));
    let tags = flags.get("tags").map(|value| parse_csv_values(value));
    let families = flags.get("families").map(|value| parse_csv_values(value));
    if exposure_ids.is_some() && tags.is_some() {
        return Err(yq_factor_engine::error::err(
            "--exposures and --tags cannot be used together",
        ));
    }
    let exposure_batch_size = match flags.get("exposure-batch-size") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--exposure-batch-size must be greater than 0",
                ));
            }
            parsed
        }
        None => 1,
    };
    let date_batch_size = match flags.get("date-batch-size") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--date-batch-size must be greater than 0",
                ));
            }
            parsed
        }
        None => DEFAULT_DATE_BATCH_SIZE,
    };
    let threads = match flags.get("threads") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--threads must be greater than 0",
                ));
            }
            Some(parsed)
        }
        None => None,
    };
    let config_path = flags.get("config").map(PathBuf::from);
    let profile = flag_enabled(&flags, "profile");
    let raw_model = flags
        .get("model")
        .cloned()
        .unwrap_or_else(|| DEFAULT_BARRA_MODEL.to_string());
    if !raw_model.eq_ignore_ascii_case(DEFAULT_BARRA_MODEL) {
        return Err(yq_factor_engine::error::err(format!(
            "--model currently only supports {}",
            DEFAULT_BARRA_MODEL
        )));
    }
    let model = DEFAULT_BARRA_MODEL.to_string();
    Ok(BarraRunRequest {
        asset_class,
        frequency,
        model,
        start_date,
        end_date,
        exposure_ids,
        tags,
        families,
        config_path,
        dry_run,
        exposure_batch_size,
        date_batch_size,
        threads,
        profile,
    })
}

fn run_future_minute_backtest(flags: &HashMap<String, String>) -> Result<()> {
    use yq_factor_engine::backtest::future_minute::{
        run, FactorSelection, FutureMinuteBacktestRequest, QuantileMode, DEFAULT_TAIL_QUANTILE,
    };
    use yq_factor_engine::derive::future_main_pool::POOL_ID;
    use yq_factor_engine::error::err;

    for key in flags.keys() {
        if !matches!(key.as_str(), "asset" | "frequency" | "start-date" | "end-date" |
            "factors" | "tags" | "all-factors" | "label" | "labels" | "products" | "future-pool-id" |
            "factor-root" | "label-root" | "output-dir" | "config" | "quantile-mode" |
            "quantile" | "date-batch-size" | "factor-batch-size" | "threads" | "profile" |
            "groups" | "rebalance" | "neutralize" | "universe" | "benchmark" | "barra" |
            "exclude-limit" | "exclude-st" | "limit-side" | "factor-fill" | "detail" | "detail-sector")
        {
            return Err(err(format!("unsupported futures minute backtest flag --{key}")));
        }
    }
    let date = |key: &str| {
        parse_yyyymmdd(flags.get(key).ok_or_else(|| err(format!("missing --{key} YYYYMMDD")))?, key)
    };
    let columns = |key: &str| -> Result<Vec<String>> {
        let values = parse_csv_values(flags.get(key).ok_or_else(|| err(format!("missing --{key}")))?);
        if values.is_empty() || values == ["true"] {
            return Err(err(format!("provide comma-separated values for --{key}")));
        }
        Ok(values)
    };
    let labels = match (flags.contains_key("label"), flags.contains_key("labels")) {
        (true, true) => return Err(err("use either --label or --labels")),
        (true, false) => columns("label")?,
        (false, true) => columns("labels")?,
        (false, false) => vec!["future_open_return_5m".to_string()],
    };
    let [label_column]: [String; 1] = labels.try_into().map_err(|_| {
        err("futures minute backtest requires a single --label per summary")
    })?;
    let factor_selection = match (
        flags.contains_key("factors"),
        flags.contains_key("tags"),
        flag_enabled(flags, "all-factors"),
    ) {
        (true, false, false) => FactorSelection::Columns(columns("factors")?),
        (false, true, false) => FactorSelection::Tags(columns("tags")?),
        (false, false, true) => FactorSelection::All,
        (false, false, false) => return Err(err("backtest requires --factors, --tags or --all-factors")),
        _ => return Err(err("--factors, --tags and --all-factors cannot be used together")),
    };
    let request = FutureMinuteBacktestRequest {
        start_date: date("start-date")?,
        end_date: date("end-date")?,
        factor_selection,
        label_column,
        products: flags.get("products").map(|_| columns("products")).transpose()?.unwrap_or_default(),
        pool_id: match flags.get("future-pool-id").map(String::as_str) {
            None => Some(POOL_ID.to_string()),
            Some("none") => None,
            Some("true") => return Err(err("--future-pool-id requires a pool ID or none")),
            Some(id) => Some(id.to_string()),
        },
        factor_root: flags.get("factor-root").map(PathBuf::from),
        label_root: flags.get("label-root").map(PathBuf::from),
        output_dir: flags.get("output-dir").map(PathBuf::from),
        quantile_mode: flags.get("quantile-mode").map(|value| QuantileMode::parse(value)).transpose()?.unwrap_or_default(),
        quantile: flags.get("quantile").map(|value| value.parse::<u8>()).transpose()?.unwrap_or(DEFAULT_TAIL_QUANTILE),
        factor_batch_size: backtest_batch_size(flags, "factor-batch-size", DEFAULT_BACKTEST_FACTOR_BATCH_SIZE)?,
        date_batch_size: backtest_batch_size(flags, "date-batch-size", DEFAULT_BACKTEST_DATE_BATCH_SIZE)?,
        threads: flags.get("threads").map(|value| value.parse::<usize>()).transpose()?,
        profile: flag_enabled(flags, "profile"),
    };
    let config = yq_factor_engine::config::EngineConfig::discover(flags.get("config").map(PathBuf::from))?;
    for path in run(&config, &request)? {
        println!("wrote {}", path.display());
    }
    Ok(())
}

fn backtest_batch_size(flags: &HashMap<String, String>, name: &str, default: usize) -> Result<usize> {
    let size = flags.get(name).map(|value| value.parse::<usize>()).transpose()?.unwrap_or(default);
    if size == 0 {
        return Err(yq_factor_engine::error::err(format!("--{name} must be greater than 0")));
    }
    Ok(size)
}

fn parse_backtest_run_request(flags: &HashMap<String, String>) -> Result<BacktestRunRequest> {
    if flags.contains_key("write-detail") {
        return Err(yq_factor_engine::error::err(
            "--write-detail has been removed; backtest now always writes returns, ic and factor_stats files",
        ));
    }
    let asset_class = flags
        .get("asset")
        .and_then(|value| AssetClass::parse(value))
        .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --asset stock"))?;
    let frequency = flags
        .get("frequency")
        .and_then(|value| Frequency::parse(value))
        .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --frequency daily"))?;
    let start_date = parse_yyyymmdd(
        flags
            .get("start-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --start-date YYYYMMDD"))?,
        "start-date",
    )?;
    let end_date = parse_yyyymmdd(
        flags
            .get("end-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --end-date YYYYMMDD"))?,
        "end-date",
    )?;
    let factor_ids = flags.get("factors").map(|value| parse_csv_values(value));
    let tags = flags.get("tags").map(|value| parse_csv_values(value));
    let all_factors = flag_enabled(flags, "all-factors");
    let selection_count =
        usize::from(factor_ids.is_some()) + usize::from(tags.is_some()) + usize::from(all_factors);
    if selection_count > 1 {
        return Err(yq_factor_engine::error::err(
            "--factors, --tags and --all-factors cannot be used together",
        ));
    }
    if selection_count == 0 {
        return Err(yq_factor_engine::error::err(
            "backtest requires --factors, --tags or --all-factors",
        ));
    }
    let factor_root = flags.get("factor-root").map(PathBuf::from);
    let groups = match flags.get("groups") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--groups must be greater than 0",
                ));
            }
            parsed
        }
        None => DEFAULT_GROUPS,
    };
    let rebalance = flags
        .get("rebalance")
        .map(|value| RebalanceRule::parse(value))
        .transpose()?
        .unwrap_or(RebalanceRule::Daily);
    let neutralize = flags
        .get("neutralize")
        .map(|value| NeutralizeSpec::parse(value))
        .transpose()?
        .unwrap_or(NeutralizeSpec::None);
    let factor_batch_size =
        backtest_batch_size(flags, "factor-batch-size", DEFAULT_BACKTEST_FACTOR_BATCH_SIZE)?;
    let date_batch_size =
        backtest_batch_size(flags, "date-batch-size", DEFAULT_BACKTEST_DATE_BATCH_SIZE)?;
    let threads = match flags.get("threads") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--threads must be greater than 0",
                ));
            }
            Some(parsed)
        }
        None => None,
    };
    let factor_fill = flags
        .get("factor-fill")
        .map(|value| FactorFill::parse(value))
        .transpose()?
        .unwrap_or(FactorFill::None);
    let detail = flags
        .get("detail")
        .map(|value| BacktestDetail::parse(value))
        .transpose()?
        .unwrap_or_else(BacktestDetail::none);
    let detail_sector = flags
        .get("detail-sector")
        .map(|value| BacktestDetailSector::parse(value))
        .transpose()?
        .unwrap_or(BacktestDetailSector::ShenwanL1);
    Ok(BacktestRunRequest {
        asset_class,
        frequency,
        start_date,
        end_date,
        factor_ids,
        tags,
        all_factors,
        factor_root,
        label_id: flags
            .get("label")
            .cloned()
            .unwrap_or_else(|| DEFAULT_BACKTEST_LABEL.to_string()),
        groups,
        rebalance,
        neutralize,
        universe: flags
            .get("universe")
            .cloned()
            .unwrap_or_else(|| DEFAULT_UNIVERSE.to_string()),
        benchmark: flags
            .get("benchmark")
            .cloned()
            .unwrap_or_else(|| DEFAULT_BENCHMARK.to_string()),
        exclude_limit: flag_bool(flags, "exclude-limit", DEFAULT_EXCLUDE_LIMIT),
        exclude_st: flag_bool(flags, "exclude-st", DEFAULT_EXCLUDE_ST),
        limit_side: flags
            .get("limit-side")
            .map(|value| LimitSide::parse(value))
            .transpose()?
            .unwrap_or(LimitSide::Both),
        factor_batch_size,
        date_batch_size,
        threads,
        factor_fill,
        detail,
        detail_sector,
        output_dir: flags.get("output-dir").map(PathBuf::from),
        config_path: flags.get("config").map(PathBuf::from),
    })
}

fn parse_label_run_request(args: &[String], dry_run: bool) -> Result<LabelRunRequest> {
    let flags = parse_flags(args)?;
    let asset_class = flags
        .get("asset")
        .and_then(|value| AssetClass::parse(value))
        .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --asset stock|future"))?;
    let frequency = flags
        .get("frequency")
        .and_then(|value| Frequency::parse(value))
        .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --frequency daily|minute_1m"))?;
    let start_date = parse_yyyymmdd(
        flags
            .get("start-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --start-date YYYYMMDD"))?,
        "start-date",
    )?;
    let end_date = parse_yyyymmdd(
        flags
            .get("end-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --end-date YYYYMMDD"))?,
        "end-date",
    )?;
    let label_ids = flags.get("labels").map(|value| parse_csv_values(value));
    let tags = flags.get("tags").map(|value| parse_csv_values(value));
    if label_ids.is_some() && tags.is_some() {
        return Err(yq_factor_engine::error::err(
            "--labels and --tags cannot be used together",
        ));
    }
    let label_batch_size = parse_label_batch_size(&flags)?;
    let date_batch_size = match flags.get("date-batch-size") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--date-batch-size must be greater than 0",
                ));
            }
            parsed
        }
        None => DEFAULT_DATE_BATCH_SIZE,
    };
    let threads = match flags.get("threads") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--threads must be greater than 0",
                ));
            }
            Some(parsed)
        }
        None => None,
    };
    let config_path = flags.get("config").map(PathBuf::from);
    let profile = flag_enabled(&flags, "profile");
    let refresh_label_cache = flag_enabled(&flags, "refresh-label-cache");
    let future_minute = parse_future_minute_options(&flags, asset_class, frequency)?;
    Ok(LabelRunRequest {
        asset_class,
        frequency,
        start_date,
        end_date,
        label_ids,
        tags,
        config_path,
        dry_run,
        label_batch_size,
        date_batch_size,
        threads,
        profile,
        refresh_label_cache,
        future_minute,
    })
}

fn parse_run_request(args: &[String], dry_run: bool) -> Result<RunRequest> {
    let flags = parse_flags(args)?;
    let asset_class = flags
        .get("asset")
        .and_then(|value| AssetClass::parse(value))
        .ok_or_else(|| yq_factor_engine::error::err("missing or invalid --asset stock|future"))?;
    let frequency = flags
        .get("frequency")
        .and_then(|value| Frequency::parse(value))
        .ok_or_else(|| {
            yq_factor_engine::error::err("missing or invalid --frequency daily|minute_1m")
        })?;
    let start_date = parse_yyyymmdd(
        flags
            .get("start-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --start-date YYYYMMDD"))?,
        "start-date",
    )?;
    let end_date = parse_yyyymmdd(
        flags
            .get("end-date")
            .ok_or_else(|| yq_factor_engine::error::err("missing --end-date YYYYMMDD"))?,
        "end-date",
    )?;
    let factor_ids = flags.get("factors").map(|value| parse_csv_values(value));
    let tags = flags.get("tags").map(|value| parse_csv_values(value));
    if factor_ids.is_some() && tags.is_some() {
        return Err(yq_factor_engine::error::err(
            "--factors and --tags cannot be used together",
        ));
    }
    let factor_batch_size = match flags.get("factor-batch-size") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--factor-batch-size must be greater than 0",
                ));
            }
            parsed
        }
        None => DEFAULT_FACTOR_BATCH_SIZE,
    };
    let date_batch_size = match flags.get("date-batch-size") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--date-batch-size must be greater than 0",
                ));
            }
            parsed
        }
        None => DEFAULT_RUN_DATE_BATCH_SIZE,
    };
    let threads = match flags.get("threads") {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--threads must be greater than 0",
                ));
            }
            Some(parsed)
        }
        None => None,
    };
    let config_path = flags.get("config").map(PathBuf::from);
    let profile = flag_enabled(&flags, "profile");
    let refresh_minute_cache = flag_enabled(&flags, "refresh-minute-cache");
    if flags.contains_key("shared-minute-cache-mib") {
        return Err(yq_factor_engine::error::err(
            "--shared-minute-cache-mib was removed; use --shared-minute-cache",
        ));
    }
    let shared_minute_cache = flags.contains_key("shared-minute-cache")
        .then(|| flag_enabled(&flags, "shared-minute-cache"));
    let future_minute = parse_future_minute_options(&flags, asset_class, frequency)?;
    let include_deprecated = flag_enabled(&flags, "include-deprecated");
    if include_deprecated && (factor_ids.as_ref().is_none_or(Vec::is_empty) || tags.is_some()) {
        return Err(yq_factor_engine::error::err(
            "--include-deprecated requires explicit --factors and cannot be used with --tags",
        ));
    }
    Ok(RunRequest {
        include_deprecated,
        asset_class,
        frequency,
        start_date,
        end_date,
        factor_ids,
        tags,
        config_path,
        dry_run,
        factor_batch_size,
        date_batch_size,
        threads,
        profile,
        refresh_minute_cache,
        shared_minute_cache,
        future_minute,
    })
}

fn parse_future_minute_options(
    flags: &HashMap<String, String>,
    asset: AssetClass,
    frequency: Frequency,
) -> Result<FutureMinuteOptions> {
    let mut options = FutureMinuteOptions::default();
    let switches = [
        ("future-main-only", &mut options.main_only),
        ("future-adjust-daily", &mut options.adjust_daily),
        ("future-adjust-night", &mut options.adjust_night),
        ("future-adjust-morning", &mut options.adjust_morning),
        ("future-adjust-noon", &mut options.adjust_noon),
    ];
    let source = flags.get("future-main-source");
    let warmup_source = flags.get("future-warmup-source");
    if (source.is_some() || warmup_source.is_some() || switches.iter().any(|(name, _)| flags.contains_key(*name)))
        && (asset != AssetClass::Future || frequency != Frequency::Minute1)
    {
        return Err(yq_factor_engine::error::err("future adjustment options require --asset future --frequency minute_1m"));
    }
    for (name, target) in switches {
        if let Some(value) = flags.get(name) {
            *target = match value.as_str() {
                "true" => true,
                "false" => false,
                _ => return Err(yq_factor_engine::error::err(format!("--{name} expects true or false"))),
            };
        }
    }
    if let Some(source) = source {
        options.main_source = match source.as_str() {
            "open-interest" => FutureMainSource::OpenInterest,
            "fut-mapping" => FutureMainSource::FutMapping,
            "all-contracts" => FutureMainSource::AllContracts,
            _ => return Err(yq_factor_engine::error::err("--future-main-source expects open-interest, fut-mapping or all-contracts")),
        };
    }
    if let Some(source) = warmup_source {
        options.warmup_source = match source.as_str() {
            "main-sequence" => FutureWarmupSource::MainSequence,
            "same-contract" => FutureWarmupSource::SameContract,
            _ => return Err(yq_factor_engine::error::err("--future-warmup-source expects main-sequence or same-contract")),
        };
    }
    Ok(options)
}

fn parse_label_batch_size(flags: &HashMap<String, String>) -> Result<usize> {
    let batch_size = flags.get("label-batch-size");
    let batch_num = flags.get("label-batch-num");
    if let (Some(batch_size), Some(batch_num)) = (batch_size, batch_num) {
        if batch_size != batch_num {
            return Err(yq_factor_engine::error::err(
                "--label-batch-size and --label-batch-num cannot be different",
            ));
        }
    }
    let value = batch_size.or(batch_num);
    match value {
        Some(value) => {
            let parsed = value.parse::<usize>()?;
            if parsed == 0 {
                return Err(yq_factor_engine::error::err(
                    "--label-batch-size/--label-batch-num must be greater than 0",
                ));
            }
            Ok(parsed)
        }
        None => Ok(DEFAULT_LABEL_BATCH_SIZE),
    }
}

fn parse_yyyymmdd(value: &str, name: &str) -> Result<i32> {
    if value.len() != 8 || !value.chars().all(|ch| ch.is_ascii_digit()) {
        return Err(yq_factor_engine::error::err(format!(
            "--{name} must be an 8-digit YYYYMMDD date, got {value}"
        )));
    }
    Ok(value.parse::<i32>()?)
}

fn engine_from_flags(flags: &HashMap<String, String>) -> Result<Engine> {
    let config_path = flags.get("config").map(PathBuf::from);
    Ok(Engine::new(EngineConfig::discover(config_path)?))
}

fn label_engine_from_flags(flags: &HashMap<String, String>) -> Result<LabelEngine> {
    let config_path = flags.get("config").map(PathBuf::from);
    Ok(LabelEngine::new(EngineConfig::discover(config_path)?))
}

fn barra_engine_from_flags(flags: &HashMap<String, String>) -> Result<BarraEngine> {
    if let Some(model) = flags.get("model") {
        if !model.eq_ignore_ascii_case(DEFAULT_BARRA_MODEL) {
            return Err(yq_factor_engine::error::err(format!(
                "--model currently only supports {}",
                DEFAULT_BARRA_MODEL
            )));
        }
    }
    let config_path = flags.get("config").map(PathBuf::from);
    Ok(BarraEngine::new(EngineConfig::discover(config_path)?))
}

fn parse_flags(args: &[String]) -> Result<HashMap<String, String>> {
    let mut flags = HashMap::new();
    let mut idx = 0;
    while idx < args.len() {
        let key = args[idx].strip_prefix("--").ok_or_else(|| {
            yq_factor_engine::error::err(format!("expected --flag, got {}", args[idx]))
        })?;
        if args
            .get(idx + 1)
            .is_some_and(|value| !value.starts_with("--"))
        {
            flags.insert(key.to_string(), args[idx + 1].clone());
            idx += 2;
        } else {
            flags.insert(key.to_string(), "true".to_string());
            idx += 1;
        }
    }
    Ok(flags)
}

fn flag_enabled(flags: &HashMap<String, String>, name: &str) -> bool {
    flags
        .get(name)
        .map(|value| value == "true" || value == "1" || value.eq_ignore_ascii_case("yes"))
        .unwrap_or(false)
}

fn flag_bool(flags: &HashMap<String, String>, name: &str, default: bool) -> bool {
    flags
        .get(name)
        .map(|value| match value.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "y" => true,
            "false" | "0" | "no" | "n" => false,
            _ => default,
        })
        .unwrap_or(default)
}

fn parse_csv_values(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn matches_tag_filter(row_tags: &[String], tags_filter: &Option<Vec<String>>) -> bool {
    let asks_for_deprecated = tags_filter
        .as_ref()
        .is_some_and(|tags| tags.iter().any(|tag| tag == "deprecated"));
    if !asks_for_deprecated && row_tags.iter().any(|tag| tag == "deprecated") {
        return false;
    }
    match tags_filter {
        Some(tags) => tags
            .iter()
            .all(|tag| row_tags.iter().any(|row_tag| row_tag == tag)),
        None => true,
    }
}

fn print_report(label: &str, report: &yq_factor_engine::RunReport) {
    if let Some(message) = &report.status_message {
        println!("{message}");
        return;
    }
    println!("{} complete", label);
    println!("factors: {}", report.factor_count);
    println!("output files: {}", report.output_file_count);
    println!("load_start_date: {}", report.load_start_date);
    if let (Some(start_date), Some(end_date)) =
        (report.effective_start_date, report.effective_end_date)
    {
        println!("effective date range: {}..{}", start_date, end_date);
    }
    println!("target dates: {}", report.target_dates.len());
    if !report.execution_stages.is_empty() {
        println!("execution stages: {}", report.execution_stages.join(","));
    }
    println!("date batches: {}", report.date_batch_count);
    println!("factor batches: {}", report.factor_batch_count);
    println!("execution batches: {}", report.execution_batch_count);
    println!("selected factors:");
    for factor_id in &report.selected_factor_ids {
        println!("  {}", factor_id);
    }
    for request in &report.loaded_requests {
        let entity = request
            .entity_id
            .as_ref()
            .map(|value| format!(" entity={value}"))
            .unwrap_or_default();
        println!(
            "load {}{} columns={}",
            request.dataset.as_str(),
            entity,
            request.columns.join(",")
        );
    }
    for request in &report.loaded_intraday_raw_requests {
        println!(
            "load intraday_raw {} daily_lookback={}",
            request.raw_id, request.daily_lookback
        );
    }
    if !report.profiles.is_empty() {
        println!("profile:");
        for batch in &report.profiles {
            println!(
                "  stage={} date_batch={} factor_batch={} dates={}..{} factors={} providers={} load_ms={} compute_ms={} write_ms={} loaded_rows={} indexed_rows={} result_rows={}",
                batch.stage,
                batch.date_batch_index,
                batch.factor_batch_index,
                batch.start_date,
                batch.end_date,
                batch.factor_count,
                batch.provider_count,
                batch.load_ms,
                batch.compute_ms,
                batch.write_ms,
                batch.loaded_table_rows,
                batch.indexed_rows,
                batch.result_rows
            );
            if !batch.disclosure_cache.is_empty() {
                let summary = batch
                    .disclosure_cache
                    .iter()
                    .map(|entry| {
                        let year = entry
                            .year
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "unknown".to_string());
                        format!(
                            "{}:{} cols={} rows={}",
                            entry.dataset.as_str(),
                            year,
                            entry.loaded_columns,
                            entry.row_count
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                println!("    disclosure_cache {summary}");
            }
            if let Some(financial) = &batch.financial_context {
                println!(
                    "    financial_context builds={} source_rows={} source_cols={} pit_records={} mainbz_records={} dividend_records={} analyst_records={} fund_portfolio_records={}",
                    financial.builds,
                    financial.source_rows,
                    financial.source_columns,
                    financial.pit_records,
                    financial.main_business_records,
                    financial.dividend_records,
                    financial.analyst_records,
                    financial.fund_portfolio_records
                );
            }
            for factor in &batch.factors {
                println!(
                    "    {} rows={} non_null={}",
                    factor.factor_id, factor.row_count, factor.non_null_count
                );
            }
        }
    }
}

fn print_label_report(label: &str, report: &yq_factor_engine::LabelRunReport) {
    if let Some(message) = &report.status_message {
        println!("{message}");
        return;
    }
    println!("{} complete", label);
    println!("labels: {}", report.label_count);
    println!("output files: {}", report.output_file_count);
    println!("max_lookahead: {}", report.max_lookahead);
    if let (Some(start_date), Some(end_date)) =
        (report.effective_start_date, report.effective_end_date)
    {
        println!("effective date range: {}..{}", start_date, end_date);
    }
    println!("target dates: {}", report.target_dates.len());
    println!("skipped dates: {}", report.skipped_dates.len());
    println!("date batches: {}", report.date_batch_count);
    println!("label batches: {}", report.label_batch_count);
    println!("execution batches: {}", report.execution_batch_count);
    println!("selected labels:");
    for label_id in &report.selected_label_ids {
        println!("  {}", label_id);
    }
    for request in &report.loaded_requests {
        let entity = request
            .entity_id
            .as_ref()
            .map(|value| format!(" entity={value}"))
            .unwrap_or_default();
        println!(
            "load {}{} columns={}",
            request.dataset.as_str(),
            entity,
            request.columns.join(",")
        );
    }
    for request in &report.loaded_intraday_raw_requests {
        println!(
            "load label_intraday_raw {} daily_lookback={}",
            request.raw_id, request.daily_lookback
        );
    }
    if !report.profiles.is_empty() {
        println!("profile:");
        for batch in &report.profiles {
            println!(
                "  stage={} date_batch={} label_batch={} dates={}..{} labels={} load_ms={} compute_ms={} write_ms={}",
                batch.stage,
                batch.date_batch_index,
                batch.factor_batch_index,
                batch.start_date,
                batch.end_date,
                batch.factor_count,
                batch.load_ms,
                batch.compute_ms,
                batch.write_ms
            );
            for label in &batch.factors {
                println!(
                    "    {} rows={} non_null={}",
                    label.factor_id, label.row_count, label.non_null_count
                );
            }
        }
    }
}

fn print_barra_report(label: &str, report: &yq_factor_engine::BarraRunReport) {
    if let Some(message) = &report.status_message {
        println!("{message}");
        return;
    }
    println!("{} complete", label);
    println!("model: {}", report.model);
    println!("exposures: {}", report.exposure_count);
    println!("output files: {}", report.output_file_count);
    println!("load_start_date: {}", report.load_start_date);
    if let (Some(start_date), Some(end_date)) =
        (report.effective_start_date, report.effective_end_date)
    {
        println!("effective date range: {}..{}", start_date, end_date);
    }
    println!("target dates: {}", report.target_dates.len());
    println!("date batches: {}", report.date_batch_count);
    println!("exposure batches: {}", report.exposure_batch_count);
    println!("execution batches: {}", report.execution_batch_count);
    println!("selected exposures:");
    for exposure_id in &report.selected_exposure_ids {
        println!("  {}", exposure_id);
    }
    for request in &report.loaded_requests {
        let entity = request
            .entity_id
            .as_ref()
            .map(|value| format!(" entity={value}"))
            .unwrap_or_default();
        println!(
            "load {}{} columns={}",
            request.dataset.as_str(),
            entity,
            request.columns.join(",")
        );
    }
    if !report.profiles.is_empty() {
        println!("profile:");
        for batch in &report.profiles {
            println!(
                "  stage={} date_batch={} exposure_batch={} dates={}..{} exposures={} load_ms={} compute_ms={} write_ms={}",
                batch.stage,
                batch.date_batch_index,
                batch.factor_batch_index,
                batch.start_date,
                batch.end_date,
                batch.factor_count,
                batch.load_ms,
                batch.compute_ms,
                batch.write_ms
            );
            if let Some(financial) = &batch.financial_context {
                println!(
                    "    financial_context builds={} source_rows={} source_cols={} pit_records={} mainbz_records={} dividend_records={} analyst_records={} fund_portfolio_records={}",
                    financial.builds,
                    financial.source_rows,
                    financial.source_columns,
                    financial.pit_records,
                    financial.main_business_records,
                    financial.dividend_records,
                    financial.analyst_records,
                    financial.fund_portfolio_records
                );
            }
            for exposure in &batch.factors {
                println!(
                    "    {} rows={} non_null={}",
                    exposure.factor_id, exposure.row_count, exposure.non_null_count
                );
            }
        }
    }
}

fn print_backtest_report(report: &BacktestRunReport) {
    println!("backtest complete");
    println!("factors: {}", report.factor_count);
    println!("rebalance dates: {}", report.rebalance_count);
    println!("output_dir: {}", report.output_dir.display());
    println!("output files: {}", report.output_files.len());
    for path in &report.output_files {
        println!("  {}", path.display());
    }
    println!("selected factors:");
    let display_limit = 50;
    for factor_id in report.selected_factor_ids.iter().take(display_limit) {
        println!("  {}", factor_id);
    }
    if report.selected_factor_ids.len() > display_limit {
        println!(
            "  ... {} more",
            report.selected_factor_ids.len() - display_limit
        );
    }
}

fn print_strategy_report(report: &StrategyRunReport) {
    println!("strategy-run complete");
    println!("strategy_id: {}", report.strategy_id);
    println!("asset_class: {}", report.asset_class);
    println!("trades: {}", report.trade_count);
    println!("output files: {}", report.output_files.len());
    for path in &report.output_files {
        println!("  {}", path.display());
    }
}

fn print_derive_bar_report(report: &yq_factor_engine::DeriveBarReport) {
    println!("derive-bar complete");
    println!("processed dates: {}", report.processed_dates);
    println!("total rows: {}", report.total_rows);
    println!("output files: {}", report.output_files.len());
    if !report.missing_input_dates.is_empty() {
        println!("missing input dates: {}", report.missing_input_dates.len());
    }
    if !report.skipped_existing_dates.is_empty() {
        println!(
            "skipped existing dates: {}",
            report.skipped_existing_dates.len()
        );
    }
    for path in &report.output_files {
        println!("  {}", path.display());
    }
}

fn print_derive_consensus_report(report: &yq_factor_engine::AnalystConsensusReport) {
    println!("derive-consensus complete");
    println!("processed dates: {}", report.processed_dates);
    println!("total rows: {}", report.total_rows);
    println!("output files: {}", report.output_files.len());
    if !report.skipped_existing_dates.is_empty() {
        println!(
            "skipped existing dates: {}",
            report.skipped_existing_dates.len()
        );
    }
    for path in &report.output_files {
        println!("  {}", path.display());
    }
}

fn print_help() {
    println!("  migrate-factor-files --start-date YYYYMMDD --end-date YYYYMMDD [--factor-root PATH] [--dry-run]");
    println!("  remove-factor-columns --start-date YYYYMMDD --end-date YYYYMMDD --columns IDS [--factor-root PATH]");
    println!("  derive-chip-age --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 20] [--config path]");
    println!("  derive-siglip-chip-age --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 20] [--config path]");
    println!("  derive-gfzq-intraday-daily --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 120] [--overwrite true|false]");
    println!("  derive-market-difficulty --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 120]");
    println!("  derive-chip-dist-tcn --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 120] [--threads 2] [--overwrite true|false]");
    println!("  derive-stock-relations --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 20] [--threads N] [--config path]");
    println!("  derive-analyst-coverage --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--window-months 6] [--date-batch-size 20] [--threads N] [--config path]");
    println!("  derive-fundamental-lfq --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size N] [--threads N] [--config path]");
    println!("  derive-lstm-graph --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size N] [--threads N] [--config path]");
    println!("  derive-analyst-gat-inputs --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 20] [--threads N] [--config path]");
    println!("  derive-stock-events --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 20] [--threads N] [--config path]");
    println!("  derive-hist-concepts --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 20] [--threads N] [--config path]");
    println!("  derive-logsigrnn --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 120] [--threads 2] [--overwrite true|false]");
    println!("  derive-minute-logsig --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size 120] [--threads 2] [--overwrite true|false]");
    println!("    5m seven-channel/order4 daily Lyndon features and moments -> derived/stock/logsigrnn_week; 21-session assembly in Python");
    println!("  derive-logsig --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--threads 2] [--overwrite true|false]");
    println!("    raw minute volume -> 5m/20d/order10 (226 columns), daily Snappy derived/stock/logsig_v; sequential dates with rolling state");
    println!("  derive-logsig-price --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--variant all|v|c|oc|hl] [--date-batch-size 120] [--threads 2] [--overwrite true|false]");
    println!("  derive-gsm-alpha --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--variant all|5m|daily] [--date-batch-size 120] [--threads 2] [--overwrite true|false]");
    println!("  derive-amount-bar-multiwindow --asset stock --start-date YYYYMMDD --end-date YYYYMMDD [--bars-only true|false] [--date-batch-size 120] [--threads 2] [--overwrite true|false]");
    println!("    all four Logsig-Alpha inputs by default; --variant selects one dataset");
    println!("YuminQuant factor engine MVP");
    println!();
    println!("commands:");
    println!("  metadata [--config D:/path/to/config.toml]");
    println!("  future-factor-families");
    println!("  list [--asset stock|future] [--frequency daily|minute_1m] [--ids-only true]");
    println!("  plan --asset stock|future --frequency daily|minute_1m --start-date YYYYMMDD --end-date YYYYMMDD");
    println!("  run  --asset stock|future --frequency daily|minute_1m --start-date YYYYMMDD --end-date YYYYMMDD");
    println!("  label-metadata [--config D:/path/to/config.toml]");
    println!("  label-list [--asset stock|future] [--frequency daily|minute_1m] [--ids-only true]");
    println!(
        "  label-plan --asset stock|future --frequency daily|minute_1m --start-date YYYYMMDD --end-date YYYYMMDD"
    );
    println!(
        "  label-run  --asset stock|future --frequency daily|minute_1m --start-date YYYYMMDD --end-date YYYYMMDD"
    );
    println!("  barra-metadata [--config D:/path/to/config.toml]");
    println!("  barra-list [--asset stock|future] [--frequency daily] [--ids-only true]");
    println!(
        "  barra-plan --asset stock --frequency daily --start-date YYYYMMDD --end-date YYYYMMDD"
    );
    println!(
        "  barra-run  --asset stock --frequency daily --start-date YYYYMMDD --end-date YYYYMMDD"
    );
    println!(
        "  backtest --asset stock --frequency daily --start-date YYYYMMDD --end-date YYYYMMDD --factors factor_id[,factor_id...]"
    );
    println!("  backtest --asset future --frequency minute_1m --start-date YYYYMMDD --end-date YYYYMMDD (--factors column[,column...] | --tags tag[,tag...] | --all-factors) [--future-pool-id liquidity_001|none] [--quantile-mode daily|trailing-5] [--quantile 95] [--label column] [--products RB.SHF,IF.CFX] [--label-root PATH]");
    println!("  strategy-run --config strategy_config/stock/strategy_001.toml");
    println!(
        "  derive-bar --asset stock --source minute --bar-size N --start-date YYYYMMDD --end-date YYYYMMDD"
    );
    println!("    derive-bar stock minute allowed N: divisors of 240 with 1 < N <= 120");
    println!("  derive-future-main-oi --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size N] [--include-next-trading-day true]");
    println!("  derive-future-main-pool --start-date YYYYMMDD --end-date YYYYMMDD [--date-batch-size N] [--config path]");
    println!(
        "  derive-consensus --start-date YYYYMMDD --end-date YYYYMMDD [--columns column1,column2]"
    );
    println!();
    println!("optional flags:");
    println!("  --factors factor_id[,factor_id...]");
    println!("  --all-factors (backtest all non-deprecated factors)");
    println!("  --include-deprecated (run/plan only; requires explicit --factors)");
    println!("  --labels label_id[,label_id...]");
    println!("  --exposures exposure_id[,exposure_id...]");
    println!("  --families barra_family[,barra_family...]");
    println!("  --model CNE6");
    println!("  --tags tag[,tag...]");
    println!("  --label label_id (backtest default future_vwap_return_1d)");
    println!(
        "  --factor-root D:/path/to/root (backtest external factor root; supports --factors or --all-factors)"
    );
    println!("  --groups N (backtest default 10)");
    println!("  --rebalance daily|N|weekly|biweekly|monthly|quarterly");
    println!("  --neutralize none|sector|ci_l1|barra:SIZE|barra:SIZE+sector|barra:SIZE+ci_l1|barra:all+sector (sector = Shenwan L1, ci_l1 = CITIC L1)");
    println!("  --universe mkt_all|000300.SH|000905.SH|000852.SH|000985.CSI|custom_id");
    println!("  --benchmark mkt_mean|000300.SH|000905.SH|000852.SH|000985.CSI|custom_id");
    println!(
        "  --factor-fill none|ffill (backtest default none; ffill supports low-frequency alpha)"
    );
    println!(
        "  --detail none|holdings|industry_weights|all (backtest optional rebalance detail output)"
    );
    println!("  --detail-sector sw_l1|ci_l1 (backtest detail industry source; default sw_l1)");
    println!("  --exclude-limit true|false (backtest default true)");
    println!("  --exclude-st true|false (backtest default true)");
    println!("  --limit-side both|up|down (backtest default both)");
    println!("  --output-dir D:/path/to/output");
    println!(
        "  --factor-batch-size N (run default {}, backtest default {})",
        DEFAULT_FACTOR_BATCH_SIZE, DEFAULT_BACKTEST_FACTOR_BATCH_SIZE
    );
    println!(
        "  --date-batch-size N (run default {}, backtest default {})",
        DEFAULT_RUN_DATE_BATCH_SIZE, DEFAULT_BACKTEST_DATE_BATCH_SIZE
    );
    println!(
        "  --date-batch-size N for derive-bar controls concurrent dates (default {})",
        DEFAULT_DERIVE_DATE_BATCH_SIZE
    );
    println!(
        "  --date-batch-size N for derive-consensus controls sequential date batches (default {})",
        DEFAULT_CONSENSUS_DATE_BATCH_SIZE
    );
    println!(
        "  --label-batch-size N (default {})",
        DEFAULT_LABEL_BATCH_SIZE
    );
    println!("  --label-batch-num N (alias of --label-batch-size)");
    println!("  --exposure-batch-size N (default 1 for one Barra family per batch)");
    println!(
        "  --threads N (backtest default {})",
        DEFAULT_BACKTEST_THREADS
    );
    println!("  --profile");
    println!("  --refresh-minute-cache");
    println!("  --shared-minute-cache true|false (stock daily run; default: HDFS on, local off)");
    println!("  --future-main-source open-interest|fut-mapping|all-contracts (default fut-mapping)");
    println!("  --future-main-only true|false (default true; falls back to all contracts when mapping is absent)");
    println!("  --future-warmup-source main-sequence|same-contract (default main-sequence)");
    println!("  --future-adjust-daily true|false (default true)");
    println!("  --future-adjust-night|--future-adjust-morning|--future-adjust-noon true|false (default false)");
    println!("  --refresh-label-cache");
    println!("  --config D:/path/to/config.toml");
    println!("  --project-config D:/path/to/config.toml (project config)");
    println!("  --detail true|false (strategy-run per-fill Parquet output; default false)");
    println!("  --overwrite true|false (derive-bar default true)");
    println!("  --columns volume,amount,... (derive-bar: project minute inputs and replace output with selected fields; keys always included)");
}
