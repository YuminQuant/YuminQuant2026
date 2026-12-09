use super::*;
use crate::core::{FactorRowKey, IntradayDailyRawSeries};
use crate::data::table::{ColumnData, Table};

type Source = (DatasetId, Option<usize>, i32);
type Scope = (usize, usize, usize);

pub(super) struct RawInput {
    pub requests: Vec<DataRequest>,
    pub auxiliary: Vec<IntradayDailyRawAuxiliaryRequest>,
    pub context: FactorContext,
}

impl RawInput {
    fn auxiliary_context(
        &self,
        calendar: &TradingCalendar,
        targets: Vec<i32>,
    ) -> Option<FactorContext> {
        if self.auxiliary.is_empty() || targets.is_empty() {
            return None;
        }
        let start = targets[0];
        let end = *targets.last()?;
        let lookback = self
            .auxiliary
            .iter()
            .map(|a| a.daily_lookback)
            .max()
            .unwrap_or(0);
        let load_start = calendar.warmup_start(start, lookback);
        Some(FactorContext {
            start_date: start,
            end_date: end,
            load_start_date: load_start,
            load_dates: calendar.open_dates_between(load_start, end),
            target_dates: targets,
            ..self.context.clone()
        })
    }

    pub(super) fn load(
        &self,
        calendar: &TradingCalendar,
        mut load: impl FnMut(&[DataRequest], &FactorContext) -> Result<DataPool>,
    ) -> Result<DataPool> {
        let mut pool = load(&self.requests, &self.context)?;
        let source = &self.requests[0];
        let targets = auxiliary_target_dates(
            source.dataset,
            source.bar_size,
            &pool,
            &self.context.target_dates,
        );
        if let Some(context) = self.auxiliary_context(calendar, targets) {
            pool.extend(load(&self.auxiliary_requests(), &context)?);
        }
        Ok(pool)
    }

    fn auxiliary_requests(&self) -> Vec<DataRequest> {
        merge_requests(self.auxiliary.iter().map(|a| a.request.clone()))
    }
}

struct Step {
    input: RawInput,
    job: StepJob,
    scope: Scope,
}

enum StepJob {
    Stateless(Vec<RawJob>),
    Stateful {
        session: usize,
        write: bool,
        last: bool,
    },
}

struct Session {
    factor: Arc<dyn Factor>,
    raw_ids: Vec<String>,
    state: Option<Box<dyn Any + Send>>,
}

#[derive(Default)]
pub(super) struct SharedRawPlan {
    scope: Scope,
    steps: BTreeMap<i32, Vec<Step>>,
    sessions: Vec<Session>,
    specs: BTreeMap<String, IntradayDailyRawSpec>,
}

#[derive(Default)]
pub(super) struct RawVisibility {
    // Most groups share the same universe. Record only keys introduced after an earlier read.
    late: BTreeMap<i32, BTreeMap<String, Scope>>,
}

impl RawVisibility {
    pub(super) fn at(&self, table: Table, scope: Scope) -> Result<Table> {
        if self.late.is_empty() {
            return Ok(table);
        }
        let dates = table.required_i32("trade_date")?;
        let codes = table.required_utf8("ts_code")?;
        let selected = dates
            .iter()
            .zip(codes)
            .enumerate()
            .filter_map(|(i, (date, code))| {
                let later = date
                    .and_then(|date| self.late.get(&date))
                    .and_then(|rows| code.as_ref().and_then(|code| rows.get(code)))
                    .is_some_and(|&first| first > scope);
                (!later).then_some(i)
            })
            .collect::<Vec<_>>();
        if selected.len() == table.len {
            Ok(table)
        } else {
            table.take(&selected)
        }
    }
}

impl SharedRawPlan {
    pub(super) fn add_specs(&mut self, specs: Vec<IntradayDailyRawSpec>) {
        self.specs
            .extend(specs.into_iter().map(|spec| (spec.raw_id.clone(), spec)));
    }

    pub(super) fn push_stateless(&mut self, input: RawInput, jobs: Vec<RawJob>) {
        self.steps
            .entry(input.context.end_date)
            .or_default()
            .push(Step {
                input,
                job: StepJob::Stateless(jobs),
                scope: self.scope,
            });
    }

    pub(super) fn push_stateful(
        &mut self,
        factor: Arc<dyn Factor>,
        raw_ids: Vec<String>,
        targets: BTreeSet<i32>,
        dates: Vec<i32>,
        requests: Vec<DataRequest>,
        auxiliary: Vec<IntradayDailyRawAuxiliaryRequest>,
        asset: AssetClass,
        planned: &mut BTreeSet<(String, i32)>,
    ) -> Result<()> {
        // Preserve the old per-invocation state, including its reset and warmup boundaries.
        let session = self.sessions.len();
        for date in &targets {
            for id in &raw_ids {
                if !planned.insert((id.clone(), *date)) {
                    return Err(err(format!(
                        "shared minute plan would overwrite planned stateful raw {id} on {date}; use the default path"
                    )));
                }
            }
        }
        self.sessions.push(Session {
            factor,
            raw_ids,
            state: None,
        });
        let last_date = dates.last().copied();
        for date in dates {
            let context = FactorContext {
                asset_class: asset,
                frequency: Frequency::Daily,
                start_date: date,
                end_date: date,
                load_start_date: date,
                load_dates: vec![date],
                target_dates: vec![date],
            };
            self.steps.entry(date).or_default().push(Step {
                input: RawInput {
                    requests: requests.clone(),
                    auxiliary: auxiliary.clone(),
                    context,
                },
                job: StepJob::Stateful {
                    session,
                    write: targets.contains(&date),
                    last: Some(date) == last_date,
                },
                scope: self.scope,
            });
        }
        Ok(())
    }
}

#[derive(Default)]
struct InputUse {
    columns: BTreeSet<String>,
    last: i32,
}

struct SharedInputs<'a> {
    loader: &'a MarketDataLoader,
    uses: BTreeMap<Source, InputUse>,
    tables: BTreeMap<Source, Option<(Arc<Table>, usize)>>,
    bytes: usize,
    budget: usize,
    peak_bytes: usize,
    peak_tables: usize,
    hits: usize,
}

impl SharedInputs<'_> {
    fn load(&mut self, requests: &[DataRequest], context: &FactorContext) -> Result<DataPool> {
        let (minute, other): (Vec<_>, Vec<_>) = requests
            .iter()
            .cloned()
            .partition(|request| request.dataset.frequency() == Frequency::Minute1);
        let mut pool = DataPool::load(self.loader, &other, context)?;
        for request in minute {
            for &date in &context.load_dates {
                let key = (request.dataset, request.bar_size, date);
                if !self.tables.contains_key(&key) {
                    let need = self
                        .uses
                        .get(&key)
                        .ok_or_else(|| err(format!("unplanned minute input {key:?}")))?;
                    let columns = need.columns.iter().cloned().collect::<Vec<_>>();
                    let table = if let (DatasetId::StockDerivedBar, Some(bar_size)) =
                        (request.dataset, request.bar_size)
                    {
                        self.loader
                            .load_stock_derived_bar_by_date(bar_size, &columns, &[date])?
                    } else {
                        self.loader
                            .load_minute_by_date(request.dataset, &columns, &[date])?
                    }
                    .remove(&date);
                    let table = if let Some(table) = table {
                        let bytes = retained_bytes(&table);
                        let total = self.bytes.saturating_add(bytes);
                        if total > self.budget {
                            return Err(err(format!(
                                "shared minute cache requires at least {} MiB at {key:?}; budget is {} MiB",
                                total.div_ceil(1024 * 1024), self.budget / (1024 * 1024),
                            )));
                        }
                        self.bytes = total;
                        self.peak_bytes = self.peak_bytes.max(total);
                        Some((Arc::new(table), bytes))
                    } else {
                        None
                    };
                    self.tables.insert(key, table);
                    self.peak_tables = self.peak_tables.max(self.tables.len());
                } else if self.tables[&key].is_some() {
                    self.hits += 1;
                }
                if let Some((table, _)) = &self.tables[&key] {
                    pool.insert_shared_minute(
                        request.dataset,
                        request.bar_size,
                        date,
                        Arc::clone(table),
                    );
                }
            }
        }
        Ok(pool)
    }

    fn release_through(&mut self, date: i32) {
        self.tables.retain(|key, table| {
            let keep = self.uses[key].last > date;
            if !keep {
                self.bytes -= table.as_ref().map_or(0, |(_, bytes)| *bytes);
            }
            keep
        });
    }
}

fn retained_bytes(table: &Table) -> usize {
    fn vec_bytes<T>(values: &Vec<Option<T>>) -> usize {
        values.capacity() * std::mem::size_of::<Option<T>>()
    }
    std::mem::size_of::<Table>()
        + table
            .columns
            .iter()
            .map(|(name, column)| {
                name.capacity()
                    + std::mem::size_of::<(String, ColumnData)>()
                    + match column {
                        ColumnData::Utf8(v) => {
                            vec_bytes(v) + v.iter().flatten().map(String::capacity).sum::<usize>()
                        }
                        ColumnData::I32(v) => vec_bytes(v),
                        ColumnData::I64(v) => vec_bytes(v),
                        ColumnData::F32(v) => vec_bytes(v),
                        ColumnData::F64(v) => vec_bytes(v),
                        ColumnData::Bool(v) => vec_bytes(v),
                    }
            })
            .sum::<usize>()
}

fn record_uses(
    uses: &mut BTreeMap<Source, InputUse>,
    requests: &[DataRequest],
    context: &FactorContext,
    consumption_date: i32,
) {
    for request in requests
        .iter()
        .filter(|r| r.dataset.frequency() == Frequency::Minute1)
    {
        for &date in &context.load_dates {
            let need = uses
                .entry((request.dataset, request.bar_size, date))
                .or_default();
            need.columns.extend(request.columns.iter().cloned());
            need.last = need.last.max(consumption_date);
        }
    }
}

fn raw_outputs(
    mut series: Vec<IntradayDailyRawSeries>,
    ids: &[String],
    date: i32,
    write: bool,
) -> Result<Vec<IntradayDailyRawSeries>> {
    if !write {
        return Ok(Vec::new());
    }
    series.retain(|item| ids.contains(&item.spec.raw_id));
    for id in ids {
        let Some(item) = series.iter().find(|item| &item.spec.raw_id == id) else {
            return Err(err(format!(
                "shared minute provider did not return raw {id} on {date}"
            )));
        };
        if item.values.iter().any(|item| item.key.trade_date() != date) {
            return Err(err(format!(
                "shared minute provider returned raw {id} outside {date}"
            )));
        }
    }
    Ok(series)
}

pub(super) fn prepare(
    groups: &[ExecutionGroup],
    target_dates: &[i32],
    specs: &[FactorSpec],
    factors: &[Box<dyn Factor>],
    requirements: &[IntradayRawRequirement],
    providers: &BTreeMap<String, RawProvider>,
    loader: &MarketDataLoader,
    storage: &IntradayDailyRawStorage,
    calendar: &TradingCalendar,
    request: &RunRequest,
    budget: usize,
    threads: Option<&rayon::ThreadPool>,
    progress: &ProgressBar,
) -> Result<RawVisibility> {
    let started = Instant::now();
    if !request.refresh_minute_cache {
        storage.validate_shared_raw_versions(requirements.iter().map(|raw| &raw.spec))?;
    }
    let mut plan = SharedRawPlan::default();
    let mut planned = BTreeSet::new();
    let mut first_read = BTreeMap::new();
    // Declare work in legacy group/batch order (first producer owns a cache cell).
    for (g, group) in groups.iter().enumerate() {
        if !group
            .factor_indices
            .iter()
            .any(|&i| spec_has_intraday_raw_dependency(&specs[i]))
        {
            continue;
        }
        let lookback = group
            .factor_indices
            .iter()
            .map(|&i| spec_calendar_lookback_days(&specs[i]))
            .max()
            .unwrap_or(0);
        let batches =
            provider_factor_batches(factors, &group.factor_indices, request.factor_batch_size);
        for (i, dates) in
            date_batches_for_stage(&group.stage, target_dates, request.date_batch_size)
                .into_iter()
                .enumerate()
        {
            let start = dates[0];
            let end = dates[dates.len() - 1];
            let load_start = calendar.warmup_start(start, lookback);
            let context = FactorContext {
                asset_class: request.asset_class,
                frequency: request.frequency,
                start_date: start,
                end_date: end,
                load_start_date: load_start,
                load_dates: calendar.open_dates_between(load_start, end),
                target_dates: dates,
            };
            for (j, batch) in batches.iter().enumerate() {
                let ids =
                    raw_ids_for_specs(&batch.iter().map(|&k| specs[k].clone()).collect::<Vec<_>>());
                if !ids.is_empty() {
                    plan.scope = (g, i, j);
                    for &date in &context.load_dates {
                        first_read.entry(date).or_insert(plan.scope);
                    }
                    materialize_intraday_raw_table(
                        &ids,
                        requirements,
                        providers,
                        loader,
                        storage,
                        calendar,
                        request,
                        &context,
                        i + 1,
                        j + 1,
                        threads,
                        &mut planned,
                        progress,
                        false,
                        Some(&mut plan),
                    )?;
                }
            }
        }
    }
    let mut uses = BTreeMap::new();
    for (&date, steps) in &plan.steps {
        for step in steps {
            let input = &step.input;
            record_uses(&mut uses, &input.requests, &input.context, date);
            // Include possible fallback in the column union, but load it only if requested.
            if let Some(context) =
                input.auxiliary_context(calendar, input.context.target_dates.clone())
            {
                record_uses(&mut uses, &input.auxiliary_requests(), &context, date);
            }
        }
    }
    let plan_ms = started.elapsed().as_millis();
    let mut inputs = SharedInputs {
        loader,
        uses,
        tables: BTreeMap::new(),
        bytes: 0,
        budget,
        peak_bytes: 0,
        peak_tables: 0,
        hits: 0,
    };
    let (mut load_ms, mut compute_ms, mut write_ms) = (0, 0, 0);
    let dates = plan.steps.len();
    let mut visibility = RawVisibility::default();
    for (date, steps) in plan.steps {
        progress.update(format!(
            "stage=intraday_raw_shared date={date} steps={}",
            steps.len()
        ));
        let mut output = Vec::new();
        let mut first_rows = BTreeMap::new();
        for step in steps {
            let before = output.len();
            let started = Instant::now();
            let pool = step
                .input
                .load(calendar, |requests, context| inputs.load(requests, context))?;
            load_ms += started.elapsed().as_millis();
            let started = Instant::now();
            match step.job {
                StepJob::Stateless(jobs) => {
                    let compute = |job: &RawJob| {
                        raw_outputs(
                            job.factor
                                .minute_compute_many(&job.raw_ids, &job.context, &pool)?,
                            &job.raw_ids,
                            date,
                            true,
                        )
                    };
                    let results = if let Some(threads) = threads {
                        threads.install(|| jobs.par_iter().map(compute).collect::<Vec<_>>())
                    } else {
                        jobs.iter().map(compute).collect()
                    };
                    for result in results {
                        output.extend(result?);
                    }
                }
                StepJob::Stateful {
                    session,
                    write,
                    last,
                } => {
                    let session = &mut plan.sessions[session];
                    let state = session.state.get_or_insert_with(|| {
                        session.factor.initial_intraday_raw_state(&session.raw_ids)
                    });
                    let series = session.factor.minute_compute_stateful_many(
                        &session.raw_ids,
                        &step.input.context,
                        &pool,
                        state.as_mut(),
                    )?;
                    output.extend(raw_outputs(series, &session.raw_ids, date, write)?);
                    if last {
                        session.state = None;
                    }
                }
            }
            compute_ms += started.elapsed().as_millis();
            for series in &output[before..] {
                for item in &series.values {
                    if let FactorRowKey::Daily { ts_code, .. } = &item.key {
                        first_rows
                            .entry(ts_code.as_str().to_owned())
                            .or_insert(step.scope);
                    }
                }
            }
        }
        inputs.release_through(date);
        if !output.is_empty() {
            let started = Instant::now();
            first_rows
                .retain(|_, scope| first_read.get(&date).is_some_and(|first| *scope > *first));
            if !first_rows.is_empty() {
                let existing = storage.load_raw_by_dates(request.asset_class, &[], &[date])?;
                for code in existing.required_utf8("ts_code")?.iter().flatten() {
                    first_rows.remove(code);
                }
                if !first_rows.is_empty() {
                    visibility.late.insert(date, first_rows);
                }
            }
            storage.write_results(&output)?;
            write_ms += started.elapsed().as_millis();
        }
    }
    if !plan.specs.is_empty() {
        storage.write_metadata(&plan.specs.into_values().collect::<Vec<_>>())?;
    }
    if request.profile {
        println!(
            "shared_minute_profile dates={dates} hits={} peak_tables={} peak_bytes={} budget_bytes={budget} plan_ms={plan_ms} load_ms={load_ms} compute_ms={compute_ms} raw_write_ms={write_ms}",
            inputs.hits, inputs.peak_tables, inputs.peak_bytes
        );
    }
    Ok(visibility)
}
