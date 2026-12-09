use super::*;
use crate::engine::shared_raw::RawVisibility;

pub(super) fn independent_groups(
    groups: &[ExecutionGroup],
    factors: &[Box<dyn Factor>],
) -> BTreeSet<usize> {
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
    let independent = groups
        .iter()
        .enumerate()
        .filter(|(i, group)| {
            !matches!(group.stage, ExecutionStage::IntradayDaily { .. })
                && keys[*i].iter().all(|key| occurrences[key] == 1)
        })
        .map(|(i, _)| i)
        .collect::<BTreeSet<_>>();
    // Cross-stage provider state and direct intraday execution retain their own schedule.
    if independent.len() < 2 {
        BTreeSet::new()
    } else {
        independent
    }
}

struct Work<'a> {
    group: usize,
    index: usize,
    factors: Vec<&'a dyn Factor>,
    requirements: ContextualRequirements,
    requests: Vec<DataRequest>,
    raw_ids: Vec<String>,
}

struct GroupInput {
    context: FactorContext,
    financial: Option<Arc<FinancialBatchContext>>,
}

pub(super) fn compute(
    selected: &BTreeSet<usize>,
    groups: &[ExecutionGroup],
    dates: &[i32],
    specs: &[FactorSpec],
    factors: &[Box<dyn Factor>],
    request: &RunRequest,
    calendar: &Arc<TradingCalendar>,
    loader: &MarketDataLoader,
    storage: &FactorStorage,
    raw_storage: &IntradayDailyRawStorage,
    visibility: Option<&RawVisibility>,
    threads: &rayon::ThreadPool,
    progress: &ProgressBar,
    disclosure_cache: &mut DisclosureTableCache,
    states: &mut BTreeMap<String, Box<dyn Any + Send>>,
    profiles: &mut Vec<BatchProfile>,
    output_paths: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let batch_size = request.factor_batch_size.max(1);
    let batches = selected
        .iter()
        .map(|&g| {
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
                .map(|(factor, spec)| retained_lookback(*factor, spec, start, states))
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
                states,
            );
            let requests = merge_requests(requirements.all);
            let windows = disclosure_windows_for_requests(&requests, start, load_start, end);
            disclosure_cache.retain_disclosure_windows_and_columns(
                &windows,
                &disclosure_columns_for_requests(&requests),
            )?;
            let financial =
                FinancialBatchContext::build(loader, &requests, &context, disclosure_cache)?;
            inputs.insert(*g, GroupInput { context, financial });
            for (index, indices) in batches.iter().enumerate() {
                let batch_factors = indices
                    .iter()
                    .map(|&i| factors[i].as_ref())
                    .collect::<Vec<_>>();
                let batch_specs = indices
                    .iter()
                    .map(|&i| specs[i].clone())
                    .collect::<Vec<_>>();
                let requirements = contextual_requirements_for_factor_batch(
                    &batch_factors,
                    &batch_specs,
                    &inputs[g].context,
                    calendar,
                    states,
                );
                let requests = merge_requests(requirements.all.clone());
                work.push(Work {
                    group: *g,
                    index,
                    factors: batch_factors,
                    requirements,
                    requests,
                    raw_ids: raw_ids_for_specs(&batch_specs),
                });
            }
        }

        // Preserve factor-batch-size as the unit of accumulation and never queue another date batch.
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
            let start_load = Instant::now();
            let shared_requests = wave
                .iter()
                .map(|job| {
                    job.requests
                        .iter()
                        .filter(|r| request_has_daily_panel_dates(r))
                        .cloned()
                        .map(|r| {
                            let dates = r.resolved_dates(&inputs[&job.group].context);
                            r.with_explicit_dates(dates)
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let load_start = wave
                .iter()
                .map(|j| inputs[&j.group].context.load_start_date)
                .min()
                .unwrap();
            let shared_context = FactorContext {
                load_start_date: load_start,
                load_dates: calendar.open_dates_between(load_start, end),
                ..inputs[&wave[0].group].context.clone()
            };
            let mut shared = DataPool::load_reused_batch_inputs(
                loader,
                &merge_requests(shared_requests.iter().flatten().cloned()),
                &shared_requests,
                &shared_context,
                disclosure_cache,
                None,
            )?;
            if shared.stock_universe_panel().is_err()
                && wave.iter().any(|job| {
                    job.requests
                        .iter()
                        .any(|r| crate::data::pool::needs_stock_universe(r.dataset))
                })
            {
                shared.load_stock_universe(loader, &shared_context)?;
            }
            let load_shared_ms = start_load.elapsed().as_millis();
            let (send, receive) = std::sync::mpsc::channel();
            threads.in_place_scope(|scope| -> Result<()> {
                for (order, job) in wave.into_iter().enumerate() {
                    let started = Instant::now();
                    let input = &inputs[&job.group];
                    let context = &input.context;
                    let mut pool = shared.load_from_batch_inputs(
                        loader,
                        &job.requests,
                        context,
                        disclosure_cache,
                    )?;
                    pool.set_financial_context(input.financial.clone());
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
                    let load_ms =
                        started.elapsed().as_millis() + if order == 0 { load_shared_ms } else { 0 };
                    let stage = groups[job.group].stage.name();
                    let send = send.clone();
                    scope.spawn(move |_| {
                        let started = Instant::now();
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
                        send.send((order, result, job_states, profile)).unwrap();
                    });
                }
                Ok(())
            })?;
            drop(send);
            let mut computed = receive.into_iter().collect::<Vec<_>>();
            computed.sort_unstable_by_key(|(order, _, _, _)| *order);
            let mut results = Vec::new();
            let profile_start = profiles.len();
            for (_, result, job_states, profile) in computed {
                results.extend(result?);
                states.extend(job_states);
                profiles.extend(profile);
                progress.tick(format!("stage=parallel_daily date={end}"));
            }
            let started = Instant::now();
            output_paths.extend(storage.write_results(&results)?);
            if let Some(profile) = profiles.get_mut(profile_start) {
                profile.write_ms = started.elapsed().as_millis();
            }
        }
    }
    Ok(())
}
