use super::*;
use crate::engine::shared_raw::{RawPipeline, RawVisibility, SharedInputs};
use crate::storage::OutputBatch;
use std::sync::{Condvar, Mutex};

pub(super) fn has_shared_stage_state(
    groups: &[ExecutionGroup],
    factors: &[Box<dyn Factor>],
) -> bool {
    let keys = groups
        .iter()
        .map(|group| {
            group
                .factor_indices
                .iter()
                .map(|&i| factors[i].compute_provider_key())
                .collect::<BTreeSet<_>>()
        })
        .collect::<Vec<_>>();
    let mut occurrences = HashMap::new();
    for group in &keys {
        for key in group {
            *occurrences.entry(key).or_insert(0) += 1;
        }
    }
    occurrences.values().any(|&count| count > 1)
}

struct Work<'a> {
    group: usize,
    index: usize,
    factors: Vec<&'a dyn Factor>,
    requirements: ContextualRequirements,
    requests: Vec<DataRequest>,
    raw_ids: Vec<String>,
    sources: BTreeSet<DatasetId>,
}

struct GroupInput {
    requests: Vec<DataRequest>,
    context: FactorContext,
}

type DailyStates = BTreeMap<String, Box<dyn Any + Send>>;
type DailySourcePlan = BTreeMap<DatasetId, Vec<DataRequest>>;

#[derive(Default)]
struct DailySources {
    ready: Mutex<(BTreeMap<DatasetId, Arc<DataPool>>, Option<String>)>,
    changed: Condvar,
}

impl DailySources {
    fn publish(&self, dataset: DatasetId, result: Result<DataPool>) {
        let mut ready = self.ready.lock().unwrap();
        match result {
            Ok(data) => {
                ready.0.insert(dataset, Arc::new(data));
            }
            Err(error) => ready.1 = Some(error.to_string()),
        }
        self.changed.notify_all();
    }

    fn next<'a>(&self, wave: &mut Vec<Work<'a>>) -> Result<(Work<'a>, DataPool)> {
        let mut ready = self.ready.lock().unwrap();
        loop {
            if let Some(error) = &ready.1 {
                return Err(err(error.clone()));
            }
            if let Some(index) = wave
                .iter()
                .position(|job| job.sources.iter().all(|id| ready.0.contains_key(id)))
            {
                let job = wave.remove(index);
                let pools = job
                    .sources
                    .iter()
                    .map(|key| Arc::clone(&ready.0[key]))
                    .collect::<Vec<_>>();
                drop(ready);
                let mut pool = DataPool::default();
                for source in pools {
                    pool.extend(source.as_ref().clone());
                }
                return Ok((job, pool));
            }
            ready = self.changed.wait(ready).unwrap();
        }
    }
}

pub(super) struct DirectWork<'a> {
    context: FactorContext,
    jobs: Vec<Work<'a>>,
}

pub(super) fn direct_plan<'a>(
    groups: &[ExecutionGroup],
    dates: &[i32],
    specs: &[FactorSpec],
    factors: &'a [Box<dyn Factor>],
    calendar: &TradingCalendar,
    request: &RunRequest,
) -> BTreeMap<i32, Vec<DirectWork<'a>>> {
    let mut plan = BTreeMap::<i32, Vec<DirectWork<'a>>>::new();
    let states = BTreeMap::new();
    for (g, group) in groups
        .iter()
        .enumerate()
        .filter(|(_, g)| matches!(g.stage, ExecutionStage::IntradayDaily { .. }))
    {
        let lookback = group
            .factor_indices
            .iter()
            .map(|&i| spec_calendar_lookback_days(&specs[i]))
            .max()
            .unwrap_or(0);
        let batches =
            provider_factor_batches(factors, &group.factor_indices, request.factor_batch_size);
        for &date in dates {
            let start = calendar.warmup_start(date, lookback);
            let context = FactorContext {
                asset_class: request.asset_class,
                frequency: request.frequency,
                start_date: date,
                end_date: date,
                load_start_date: start,
                load_dates: calendar.open_dates_between(start, date),
                target_dates: vec![date],
            };
            let jobs = batches
                .iter()
                .enumerate()
                .map(|(index, indices)| {
                    make_work(
                        g, index, indices, factors, specs, &context, calendar, &states,
                    )
                })
                .collect();
            plan.entry(date)
                .or_default()
                .push(DirectWork { context, jobs });
        }
    }
    plan
}

pub(super) fn direct_reads(
    plan: &BTreeMap<i32, Vec<DirectWork<'_>>>,
) -> BTreeMap<i32, Vec<(FactorContext, Vec<DataRequest>)>> {
    plan.iter()
        .map(|(&date, groups)| {
            (
                date,
                groups
                    .iter()
                    .flat_map(|g| {
                        g.jobs
                            .iter()
                            .map(|job| (g.context.clone(), job.requests.clone()))
                    })
                    .collect(),
            )
        })
        .collect()
}

fn make_work<'a>(
    group: usize,
    index: usize,
    indices: &[usize],
    factors: &'a [Box<dyn Factor>],
    specs: &[FactorSpec],
    context: &FactorContext,
    calendar: &TradingCalendar,
    states: &DailyStates,
) -> Work<'a> {
    let factors = indices
        .iter()
        .map(|&i| factors[i].as_ref())
        .collect::<Vec<_>>();
    let specs = indices
        .iter()
        .map(|&i| specs[i].clone())
        .collect::<Vec<_>>();
    let requirements =
        contextual_requirements_for_factor_batch(&factors, &specs, context, calendar, states);
    let requests = merge_requests(requirements.all.clone());
    let mut sources = requests
        .iter()
        .filter(|r| {
            r.dataset.frequency() == Frequency::Daily
                && !crate::data::pool::is_financial_context_dataset(r.dataset)
        })
        .map(|r| r.dataset)
        .collect::<BTreeSet<_>>();
    if requests
        .iter()
        .any(|r| crate::data::pool::needs_stock_universe(r.dataset))
    {
        sources.insert(DatasetId::StockBasic);
    }
    Work {
        group,
        index,
        factors,
        requirements,
        requests,
        raw_ids: raw_ids_for_specs(&specs),
        sources,
    }
}

pub(super) fn compute(
    groups: &[ExecutionGroup],
    dates: &[i32],
    specs: &[FactorSpec],
    factors: &[Box<dyn Factor>],
    request: &RunRequest,
    calendar: &Arc<TradingCalendar>,
    loader: &MarketDataLoader,
    storage: &FactorStorage,
    raw_storage: &IntradayDailyRawStorage,
    mut raw: RawPipeline<'_>,
    mut direct: BTreeMap<i32, Vec<DirectWork<'_>>>,
    threads: &rayon::ThreadPool,
    progress: &ProgressBar,
    disclosure_cache: &mut DisclosureTableCache,
    states: &mut BTreeMap<String, Box<dyn Any + Send>>,
    profiles: &mut Vec<BatchProfile>,
    output_paths: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let batch_size = request.factor_batch_size.max(1);
    let mut direct_states = DailyStates::new();
    let mut raw_states = DailyStates::new();
    let mut raw_disclosure = DisclosureTableCache::default();
    let mut direct_index = 0;
    let batches = groups
        .iter()
        .enumerate()
        .filter(|(_, g)| !matches!(g.stage, ExecutionStage::IntradayDaily { .. }))
        .map(|(g, _)| {
            (
                g,
                provider_factor_batches(factors, &groups[g].factor_indices, batch_size),
            )
        })
        .collect::<Vec<_>>();
    for (date_index, dates) in dates.chunks(request.date_batch_size.max(1)).enumerate() {
        let start = dates[0];
        let end = dates[dates.len() - 1];
        let mut inputs = BTreeMap::new();
        let mut work = Vec::new();
        for (g, batches) in &batches {
            let group = &groups[*g];
            let group_states = if matches!(group.stage, ExecutionStage::DailyNoMinute) {
                &*states
            } else {
                &raw_states
            };
            let group_factors = group
                .factor_indices
                .iter()
                .map(|&i| factors[i].as_ref())
                .collect::<Vec<_>>();
            let group_specs = group
                .factor_indices
                .iter()
                .map(|&i| specs[i].clone())
                .collect::<Vec<_>>();
            let lookback = group_factors
                .iter()
                .zip(&group_specs)
                .map(|(factor, spec)| retained_lookback(*factor, spec, start, group_states))
                .max()
                .unwrap_or(0);
            let load_start = calendar.warmup_start(start, lookback);
            let context = FactorContext {
                asset_class: request.asset_class,
                frequency: request.frequency,
                start_date: start,
                end_date: end,
                load_start_date: load_start,
                load_dates: calendar.open_dates_between(load_start, end),
                target_dates: dates.to_vec(),
            };
            let requirements = contextual_requirements_for_factor_batch(
                &group_factors,
                &group_specs,
                &context,
                calendar,
                group_states,
            );
            let requests = merge_requests(requirements.all);
            inputs.insert(*g, GroupInput { context, requests });
            for (index, indices) in batches.iter().enumerate() {
                for provider in provider_factor_batches(factors, indices, 1) {
                    work.push(make_work(
                        *g,
                        index,
                        &provider,
                        factors,
                        specs,
                        &inputs[g].context,
                        calendar,
                        group_states,
                    ));
                }
            }
        }
        let output = Mutex::new(OutputBatch::default());
        let physical_requests = daily_requests(&inputs, work.iter());
        let (ready, needs_raw): (Vec<_>, Vec<_>) =
            work.into_iter().partition(|w| w.raw_ids.is_empty());
        let shared = DailySources::default();
        std::thread::scope(|scope| -> Result<()> {
            let raw = &mut raw;
            let direct = &mut direct;
            let direct_states = &mut direct_states;
            let direct_index = &mut direct_index;
            let output = &output;
            let inputs = &inputs;
            let raw_states = &mut raw_states;
            let raw_disclosure = &mut raw_disclosure;
            let shared = &shared;
            if let Some(first) = inputs.values().next() {
                let load_start_date = inputs
                    .values()
                    .map(|i| i.context.load_start_date)
                    .min()
                    .unwrap();
                let context = Arc::new(FactorContext {
                    load_start_date,
                    load_dates: calendar.open_dates_between(load_start_date, end),
                    ..first.context.clone()
                });
                for (dataset, requests) in physical_requests {
                    let context = Arc::clone(&context);
                    scope.spawn(move || {
                        // The backend controls open rate and concurrent IO across all sources.
                        let result = if requests.is_empty() {
                            let mut pool = DataPool::default();
                            pool.load_stock_universe(loader, &context).map(|()| pool)
                        } else {
                            DataPool::load_batch_inputs(
                                loader,
                                &requests,
                                &context,
                                &mut DisclosureTableCache::default(),
                                None,
                            )
                        };
                        shared.publish(dataset, result);
                    });
                }
            }
            let advance = scope.spawn(move || -> Result<Vec<BatchProfile>> {
                raw.advance(
                    end,
                    raw_storage,
                    calendar,
                    request,
                    threads,
                    progress,
                    |date, minute, visibility| {
                        if let Some(groups) = direct.remove(&date) {
                            for group in groups {
                                for job in group.jobs {
                                    run_direct(
                                        job,
                                        &group.context,
                                        date,
                                        *direct_index,
                                        minute,
                                        visibility,
                                        raw_storage,
                                        calendar,
                                        threads,
                                        direct_states,
                                        output,
                                    )?;
                                }
                            }
                            *direct_index += 1;
                        }
                        Ok(())
                    },
                )?;
                if request.profile {
                    println!("daily_batch_raw_ready dates={start}..{end}");
                }
                let mut profiles = Vec::new();
                if !needs_raw.is_empty() {
                    compute_work(
                        needs_raw,
                        inputs,
                        shared,
                        groups,
                        date_index,
                        request,
                        calendar,
                        loader,
                        raw_storage,
                        Some(&raw.visibility),
                        threads,
                        progress,
                        raw_disclosure,
                        raw_states,
                        &mut profiles,
                        output,
                    )?;
                }
                Ok(profiles)
            });
            let early = compute_work(
                ready,
                inputs,
                shared,
                groups,
                date_index,
                request,
                calendar,
                loader,
                raw_storage,
                None,
                threads,
                progress,
                disclosure_cache,
                states,
                profiles,
                output,
            );
            profiles.extend(advance.join().unwrap()?);
            early?;
            Ok(())
        })?;
        let written = output.into_inner().unwrap().write_factors(storage)?;
        if request.profile {
            println!(
                "daily_batch_publish dates={start}..{end} files={}",
                written.len()
            );
        }
        output_paths.extend(written);
    }
    raw.finish(raw_storage, request.profile)
}

fn daily_requests<'a>(
    inputs: &BTreeMap<usize, GroupInput>,
    work: impl Iterator<Item = &'a Work<'a>>,
) -> DailySourcePlan {
    let mut requests = DailySourcePlan::new();
    for job in work {
        for &dataset in &job.sources {
            let columns = requests.entry(dataset).or_default();
            for r in job.requests.iter().filter(|r| r.dataset == dataset) {
                let dates = r.resolved_dates(&inputs[&job.group].context);
                columns.push(r.clone().with_explicit_dates(dates));
            }
        }
    }
    requests
}

fn run_direct(
    job: Work<'_>,
    context: &FactorContext,
    date: i32,
    date_index: usize,
    minute: &mut SharedInputs<'_>,
    visibility: &RawVisibility,
    raw_storage: &IntradayDailyRawStorage,
    calendar: &Arc<TradingCalendar>,
    threads: &rayon::ThreadPool,
    states: &mut DailyStates,
    output: &Mutex<OutputBatch>,
) -> Result<()> {
    let mut pool = minute.load(&job.requests, context)?;
    pool.set_trading_calendar(Arc::clone(calendar));
    if !job.raw_ids.is_empty() {
        let raw = raw_storage.load_raw_by_dates(
            context.asset_class,
            &job.raw_ids,
            &context.load_dates,
        )?;
        pool.set_intraday_daily_raw_panel(
            visibility.at(raw, (job.group, date_index, job.index))?,
            context,
        )?;
    }
    let results = compute_factor_batch(
        &job.factors,
        context,
        &pool,
        &job.requirements,
        states,
        Some(threads),
    )?;
    validate_factor_series_target_dates(&results, &[date])?;
    output.lock().unwrap().push_factors(results);
    Ok(())
}

fn compute_work(
    work: Vec<Work<'_>>,
    inputs: &BTreeMap<usize, GroupInput>,
    shared: &DailySources,
    groups: &[ExecutionGroup],
    date_index: usize,
    request: &RunRequest,
    calendar: &Arc<TradingCalendar>,
    loader: &MarketDataLoader,
    raw_storage: &IntradayDailyRawStorage,
    visibility: Option<&RawVisibility>,
    threads: &rayon::ThreadPool,
    progress: &ProgressBar,
    disclosure_cache: &mut DisclosureTableCache,
    states: &mut DailyStates,
    profiles: &mut Vec<BatchProfile>,
    output: &Mutex<OutputBatch>,
) -> Result<()> {
    if work.is_empty() {
        return Ok(());
    }
    let start = inputs[&work[0].group].context.start_date;
    let end = inputs[&work[0].group].context.end_date;
    let batch_size = request.factor_batch_size.max(1);
    let mut financial = BTreeMap::<usize, Option<Arc<FinancialBatchContext>>>::new();
    // factor-batch-size controls dispatch; the date batch owns the only output container.
    let mut pending = work.into_iter().peekable();
    while pending.peek().is_some() {
        let mut wave = Vec::new();
        let mut count = 0;
        while let Some(next) = pending.peek() {
            if count > 0 && count + next.factors.len() > batch_size {
                break;
            }
            count += next.factors.len();
            wave.push(pending.next().unwrap());
        }
        progress.update(format!(
            "stage=parallel_daily dates={start}..{end} groups={} factors={count}",
            wave.len()
        ));
        wave.sort_by_key(|job| {
            job.requests
                .iter()
                .any(|r| crate::data::pool::is_financial_context_dataset(r.dataset))
        });
        let (send, receive) = std::sync::mpsc::channel();
        threads.in_place_scope(|scope| -> Result<()> {
            let mut order = 0;
            while !wave.is_empty() {
                let started = Instant::now();
                let (job, physical) = shared.next(&mut wave)?;
                let input = &inputs[&job.group];
                let context = &input.context;
                let mut pool = physical.load_from_batch_inputs(
                    loader,
                    &job.requests,
                    context,
                    disclosure_cache,
                )?;
                let financial_context = if job
                    .requests
                    .iter()
                    .any(|r| crate::data::pool::is_financial_context_dataset(r.dataset))
                {
                    match financial.entry(job.group) {
                        std::collections::btree_map::Entry::Occupied(entry) => entry.get().clone(),
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            let windows = disclosure_windows_for_requests(
                                &input.requests,
                                start,
                                context.load_start_date,
                                end,
                            );
                            disclosure_cache.retain_disclosure_windows_and_columns(
                                &windows,
                                &disclosure_columns_for_requests(&input.requests),
                            )?;
                            entry
                                .insert(FinancialBatchContext::build(
                                    loader,
                                    &input.requests,
                                    context,
                                    disclosure_cache,
                                )?)
                                .clone()
                        }
                    }
                } else {
                    None
                };
                pool.set_financial_context(financial_context);
                pool.set_trading_calendar(Arc::clone(calendar));
                if !job.raw_ids.is_empty() {
                    let raw = raw_storage.load_raw_by_dates(
                        request.asset_class,
                        &job.raw_ids,
                        &context.load_dates,
                    )?;
                    let raw = visibility
                        .expect("raw prepared for parallel daily groups")
                        .at(raw, (job.group, date_index, job.index))?;
                    pool.set_intraday_daily_raw_panel(raw, context)?;
                }
                let mut job_states = job
                    .requirements
                    .by_provider
                    .keys()
                    .filter_map(|key| states.remove_entry(key))
                    .collect::<BTreeMap<_, _>>();
                let load_ms = started.elapsed().as_millis();
                let stage = groups[job.group].stage.name();
                let send = send.clone();
                let index = order;
                order += 1;
                scope.spawn(move |_| {
                    let started = Instant::now();
                    if request.profile && index == 0 {
                        println!(
                            "daily_batch_compute dates={start}..{end} ready={}",
                            if visibility.is_some() { "raw" } else { "daily" }
                        );
                    }
                    let result = compute_factor_batch(
                        &job.factors,
                        context,
                        &pool,
                        &job.requirements,
                        &mut job_states,
                        None,
                    )
                    .and_then(|results| {
                        validate_factor_series_target_dates(&results, &context.target_dates)?;
                        Ok(results)
                    });
                    let compute_ms = started.elapsed().as_millis();
                    let profile = request.profile.then(|| BatchProfile {
                        stage,
                        date_batch_index: date_index + 1,
                        factor_batch_index: job.index + 1,
                        start_date: start,
                        end_date: end,
                        factor_count: job.factors.len(),
                        load_ms,
                        compute_ms,
                        write_ms: 0,
                        provider_count: job.requirements.by_provider.len(),
                        loaded_table_rows: pool.loaded_table_row_count(),
                        indexed_rows: pool.indexed_row_count(),
                        result_rows: result
                            .as_ref()
                            .map_or(0, |rows| rows.iter().map(|s| s.values.len()).sum()),
                        disclosure_cache: Vec::new(),
                        financial_context: (job.index == 0)
                            .then(|| pool.financial_context_profile())
                            .flatten(),
                        factors: result.as_ref().map_or_else(
                            |_| Vec::new(),
                            |rows| {
                                rows.iter()
                                    .map(|s| FactorProfile {
                                        factor_id: s.spec.id.clone(),
                                        row_count: s.values.len(),
                                        non_null_count: s
                                            .values
                                            .iter()
                                            .filter(|v| v.value.is_some())
                                            .count(),
                                    })
                                    .collect()
                            },
                        ),
                    });
                    let result = result.map(|series| output.lock().unwrap().push_factors(series));
                    send.send((index, result, job_states, profile)).unwrap();
                });
            }
            Ok(())
        })?;
        drop(send);
        let mut computed = receive.into_iter().collect::<Vec<_>>();
        computed.sort_unstable_by_key(|(order, _, _, _)| *order);
        for (_, result, job_states, profile) in computed {
            result?;
            states.extend(job_states);
            profiles.extend(profile);
            progress.tick(format!("stage=parallel_daily date={end}"));
        }
    }
    Ok(())
}
