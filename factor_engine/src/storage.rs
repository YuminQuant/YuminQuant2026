use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::core::{
    AssetClass, BarraSeries, BarraSpec, FactorRowKey, FactorSeries, FactorSpec, Frequency,
    IntradayDailyRawSeries, IntradayDailyRawSpec, LabelSeries, LabelSpec,
};
use crate::data::parquet_io::{
    parquet_column_names, read_parquet, read_parquet_wide_excluding, write_parquet, write_parquet_wide,
};
use crate::data::table::{ColumnData, Table};
use crate::error::{err, Result};

#[derive(Clone, Debug)]
pub struct FactorStorage {
    factor_root: PathBuf,
}

#[derive(Clone, Debug)]
pub struct IntradayDailyRawStorage {
    cache_root: PathBuf,
}

#[derive(Clone, Debug)]
pub struct LabelStorage {
    label_root: PathBuf,
}

#[derive(Clone, Debug)]
pub struct BarraStorage {
    barra_root: PathBuf,
    model: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
struct OutputKey {
    ts_code: String,
    trade_time: Option<String>,
}

#[derive(Clone, Debug, Default)]
struct PendingFrame {
    values: BTreeMap<OutputKey, BTreeMap<String, Option<f64>>>,
}

/// Target-only, columnar accumulation with one copy of each row key per day.
#[derive(Default)]
pub(crate) struct OutputBatch {
    frames: BTreeMap<(AssetClass, Frequency, i32), OutputColumns>,
}

#[derive(Default)]
struct OutputColumns {
    keys: BTreeMap<OutputKey, usize>,
    columns: BTreeMap<String, (Vec<Option<f64>>, Vec<bool>)>,
}

impl OutputBatch {
    pub(crate) fn push_factors(&mut self, series: Vec<FactorSeries>) {
        for series in series {
            let column = series.spec.output_column();
            let mut rows = BTreeMap::<i32, Vec<_>>::new();
            for item in series.values {
                let FactorRowKey::Daily { trade_date, ts_code } = item.key else {
                    unreachable!("stock daily batch returned a minute key");
                };
                rows.entry(trade_date).or_default().push((ts_code, item.value));
            }
            for (date, rows) in rows {
                let frame = self.frames.entry((series.spec.asset_class, series.spec.frequency, date)).or_default();
                let (data, changed) = frame.columns.entry(column.clone()).or_default();
                for (ts_code, value) in rows {
                    let next = frame.keys.len();
                    let index = *frame.keys.entry(OutputKey { ts_code, trade_time: None }).or_insert(next);
                    if data.len() <= index { data.resize(index + 1, None); changed.resize(index + 1, false); }
                    data[index] = value;
                    changed[index] = true;
                }
            }
        }
    }

    pub(crate) fn write_factors(self, storage: &FactorStorage) -> Result<Vec<PathBuf>> {
        self.write(true, |asset, frequency, date| storage.output_path(asset, frequency, date))
    }

    pub fn push_barra(&mut self, series: Vec<BarraSeries>) {
        for series in series {
            self.push(series.spec.asset_class, series.spec.frequency, series.spec.output_column(), series.values);
        }
    }

    pub fn push_labels(&mut self, series: Vec<LabelSeries>) {
        for series in series {
            self.push(series.spec.asset_class, series.spec.frequency, series.spec.output_column(), series.values);
        }
    }

    fn push(&mut self, asset: AssetClass, frequency: Frequency, column: String, values: Vec<crate::core::FactorValue>) {
        for item in values {
            let date = item.key.trade_date();
            let key = match item.key {
                FactorRowKey::Daily { ts_code, .. } => OutputKey { ts_code, trade_time: None },
                FactorRowKey::Minute { ts_code, trade_time, .. } => OutputKey { ts_code, trade_time: Some(trade_time) },
            };
            let frame = self.frames.entry((asset, frequency, date)).or_default();
            let next = frame.keys.len();
            let index = *frame.keys.entry(key).or_insert(next);
            let (data, changed) = frame.columns.entry(column.clone()).or_default();
            if data.len() <= index { data.resize(index + 1, None); changed.resize(index + 1, false); }
            data[index] = item.value;
            changed[index] = true;
        }
    }

    pub fn write_barra(self, storage: &BarraStorage) -> Result<Vec<PathBuf>> {
        self.write(false, |asset, frequency, date| storage.output_path(asset, frequency, date))
    }

    pub fn write_labels(self, storage: &LabelStorage) -> Result<Vec<PathBuf>> {
        self.write(false, |asset, frequency, date| storage.output_path(asset, frequency, date))
    }

    fn write(self, compact_daily: bool, path: impl Fn(AssetClass, Frequency, i32) -> PathBuf) -> Result<Vec<PathBuf>> {
        let jobs = self.frames.into_iter()
            .map(|((asset, frequency, date), frame)| (path(asset, frequency, date), asset, frequency, date, frame))
            .collect::<Vec<_>>();
        let Some((first, ..)) = jobs.first() else { return Ok(Vec::new()); };
        let root = first.clone();
        crate::data::read_ahead::write_files(&root, jobs, |(destination, asset, frequency, date, frame)| {
            let _guard = crate::artifact_io::lock(&destination)?;
            if compact_daily && frequency == Frequency::Daily {
                let table = merge_daily_output_columns(&destination, date, frame)?;
                write_parquet(&destination, &table)?;
                return Ok(destination);
            }
            let mut updates = BTreeMap::new();
            for (name, (data, changed)) in frame.columns {
                let values = frame.keys.iter().filter_map(|(key, index)| {
                    if !changed.get(*index).copied().unwrap_or(false) { return None; }
                    let key = match &key.trade_time {
                        Some(time) => FactorRowKey::Minute { trade_date: date, ts_code: key.ts_code.clone(), trade_time: time.clone() },
                        None => FactorRowKey::Daily { trade_date: date, ts_code: key.ts_code.clone() },
                    };
                    Some(crate::core::FactorValue { key, value: data[*index] })
                }).collect::<Vec<_>>();
                updates.insert(name, values);
            }
            let refs = updates.iter().map(|(name, values)| (name.clone(), values.iter().collect())).collect();
            let table = merge_factor_columns(&destination, asset, frequency, date, &refs)?;
            write_factor_parquet(&destination, asset, frequency, &table)?;
            Ok(destination)
        })
    }
}

fn merge_daily_output_columns(path: &Path, date: i32, mut frame: OutputColumns) -> Result<Table> {
    let existing = if crate::artifact_io::exists(path)? { read_parquet(path, None)? } else { Table::empty() };
    let mut old_rows = Vec::with_capacity(existing.len);
    if existing.len != 0 {
        for (row, code) in existing.required_utf8("ts_code")?.iter().enumerate() {
            if let Some(code) = code {
                let next = frame.keys.len();
                let index = *frame.keys.entry(OutputKey { ts_code: code.clone(), trade_time: None }).or_insert(next);
                old_rows.push((row, index));
            }
        }
    }
    let count = frame.keys.len();
    let mut old_by_index = vec![None; count];
    for (row, index) in old_rows.into_iter().rev() { old_by_index[index] = Some(row); }
    let (codes, order): (Vec<_>, Vec<_>) = frame.keys.into_iter().map(|(key, idx)| (Some(key.ts_code), idx)).unzip();
    let mut table = Table::empty();
    table.insert("trade_date", ColumnData::I32(vec![Some(date); count]))?;
    table.insert("ts_code", ColumnData::Utf8(codes))?;
    let names = existing.columns.keys().chain(frame.columns.keys())
        .filter(|name| !matches!(name.as_str(), "trade_date" | "ts_code" | "trade_time"))
        .cloned().collect::<BTreeSet<_>>();
    for name in names {
        let old = existing.columns.contains_key(&name).then(|| existing.required_f64_cast(&name)).transpose()?;
        let update = frame.columns.remove(&name);
        let values = order.iter().map(|&index| {
            if let Some((data, changed)) = &update {
                if changed.get(index) == Some(&true) { return data[index]; }
            }
            old_by_index[index].and_then(|row| old.as_ref().and_then(|old| old[row]))
        }).collect();
        table.insert(name, value_column(values, OutputValueDtype::F32))?;
    }
    Ok(table)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputValueDtype {
    F32,
    F64,
}

#[derive(Clone, Debug)]
struct MetadataRow {
    factor_id: String,
    aliases_json: String,
    version: String,
    output_column: String,
    name: String,
    asset_class: String,
    frequency: String,
    tags_json: String,
    dependencies_json: String,
    description: String,
    updated_at: String,
}

struct FactorMetadataLock {
    _guard: Option<Box<dyn crate::artifact_io::ArtifactGuard>>,
}

impl FactorMetadataLock {
    fn acquire(root: &Path) -> Result<Self> {
        let path = root.join("factor_metadata.lock");
        Ok(Self { _guard: crate::artifact_io::lock(&path)? })
    }
}

#[derive(Clone, Debug)]
struct BarraMetadataRow {
    exposure_id: String,
    aliases_json: String,
    version: String,
    output_column: String,
    name: String,
    model: String,
    asset_class: String,
    frequency: String,
    tags_json: String,
    dependencies_json: String,
    description: String,
    updated_at: String,
}

#[derive(Clone, Debug)]
struct RawMetadataRow {
    raw_id: String,
    version: String,
    asset_class: String,
    source_dataset: String,
    source_bar_size: Option<i32>,
    columns_json: String,
    window_days: i32,
    updated_at: String,
}

impl RawMetadataRow {
    fn matches(&self, spec: &IntradayDailyRawSpec) -> bool {
        self.raw_id == spec.raw_id
            && self.asset_class == spec.asset_class.as_str()
            && self.version == spec.version
            && self.source_dataset == spec.source_dataset.as_str()
            && self.source_bar_size == spec.source_bar_size.map(|value| value as i32)
            && self.window_days == spec.window_days as i32
            && parse_string_list_json(&self.columns_json) == spec.columns
    }
}

#[derive(Clone, Debug)]
pub struct FactorMetadata {
    pub factor_id: String,
    pub aliases: Vec<String>,
    pub aliases_json: String,
    pub version: String,
    pub output_column: String,
    pub name: String,
    pub asset_class: String,
    pub frequency: String,
    pub tags: Vec<String>,
    pub tags_json: String,
    pub dependencies_json: String,
    pub description: String,
    pub updated_at: String,
    pub storage_partition: String,
}

#[derive(Clone, Debug)]
pub struct LabelMetadata {
    pub label_id: String,
    pub aliases: Vec<String>,
    pub aliases_json: String,
    pub version: String,
    pub output_column: String,
    pub name: String,
    pub asset_class: String,
    pub frequency: String,
    pub tags: Vec<String>,
    pub tags_json: String,
    pub dependencies_json: String,
    pub description: String,
    pub updated_at: String,
}

#[derive(Clone, Debug)]
pub struct BarraMetadata {
    pub exposure_id: String,
    pub aliases: Vec<String>,
    pub aliases_json: String,
    pub version: String,
    pub output_column: String,
    pub name: String,
    pub model: String,
    pub asset_class: String,
    pub frequency: String,
    pub tags: Vec<String>,
    pub tags_json: String,
    pub dependencies_json: String,
    pub description: String,
    pub updated_at: String,
}

impl FactorMetadata {
    pub fn from_spec(spec: &FactorSpec) -> Self {
        Self {
            factor_id: spec.id.clone(), aliases: spec.aliases.clone(),
            aliases_json: string_list_json(&spec.aliases), version: spec.version.clone(),
            output_column: spec.output_column(), name: spec.name.clone(),
            asset_class: spec.asset_class.as_str().into(), frequency: spec.frequency.as_str().into(),
            tags: spec.tags.clone(), tags_json: string_list_json(&spec.tags),
            dependencies_json: dependencies_json(spec), description: spec.description.clone(),
            updated_at: String::new(),
            storage_partition: "manual".into(),
        }
    }
}

impl LabelMetadata {
    pub fn from_spec(spec: &LabelSpec) -> Self {
        Self {
            label_id: spec.id.clone(), aliases: spec.aliases.clone(),
            aliases_json: string_list_json(&spec.aliases), version: spec.version.clone(),
            output_column: spec.output_column(), name: spec.name.clone(),
            asset_class: spec.asset_class.as_str().into(), frequency: spec.frequency.as_str().into(),
            tags: spec.tags.clone(), tags_json: string_list_json(&spec.tags),
            dependencies_json: label_dependencies_json(spec), description: spec.description.clone(),
            updated_at: String::new(),
        }
    }
}

impl BarraMetadata {
    pub fn from_spec(spec: &BarraSpec) -> Self {
        Self {
            exposure_id: spec.id.clone(), aliases: spec.aliases.clone(),
            aliases_json: string_list_json(&spec.aliases), version: spec.version.clone(),
            output_column: spec.output_column(), name: spec.name.clone(), model: spec.model.clone(),
            asset_class: spec.asset_class.as_str().into(), frequency: spec.frequency.as_str().into(),
            tags: spec.tags.clone(), tags_json: string_list_json(&spec.tags),
            dependencies_json: barra_dependencies_json(spec), description: spec.description.clone(),
            updated_at: String::new(),
        }
    }
}

impl FactorStorage {
    pub fn remove_columns(&self, path: &Path, columns: &[String]) -> Result<bool> {
        if columns.iter().any(|c| matches!(c.as_str(), "trade_date" | "ts_code" | "trade_time")) {
            return Err(err("cannot delete factor row keys"));
        }
        let _guard = crate::artifact_io::lock(path)?;
        let mut table = read_parquet(path, None)?;
        let previous = table.columns.len();
        table.columns.retain(|name,_| !columns.contains(name));
        if table.columns.len() == previous { return Ok(false); }
        write_parquet(path, &table)?;
        Ok(true)
    }
    pub fn new(factor_root: PathBuf) -> Self {
        Self { factor_root }
    }

    pub(crate) fn future_minute_day(&self, date: i32) -> FutureMinuteFactorDay {
        FutureMinuteFactorDay {
            path: self.output_path(AssetClass::Future, Frequency::Minute1, date),
            date,
            pending: None,
        }
    }

    pub fn write_results(&self, results: &[FactorSeries]) -> Result<Vec<PathBuf>> {
        self.write_results_with_progress(results, |_, _, _, _| {})
    }

    pub fn write_results_with_progress(
        &self,
        results: &[FactorSeries],
        mut progress: impl FnMut(usize, usize, i32, &str),
    ) -> Result<Vec<PathBuf>> {
        let mut grouped = BTreeMap::<_, BTreeMap<String, Vec<&crate::core::FactorValue>>>::new();
        for series in results {
            let column_name = series.spec.output_column();
            for item in &series.values {
                let trade_date = item.key.trade_date();
                grouped
                    .entry((series.spec.asset_class, series.spec.frequency, trade_date))
                    .or_default()
                    .entry(column_name.clone())
                    .or_default()
                    .push(item);
            }
        }

        let total = grouped.len();
        if crate::artifact_io::backend(&self.factor_root).is_some() {
            let written = crate::data::read_ahead::write_files(
                &self.factor_root, grouped.into_iter().collect(),
                |((asset, frequency, date), columns)| {
                    let path = self.output_path(asset, frequency, date);
                    let _guard = crate::artifact_io::lock(&path)?;
                    let table = merge_factor_columns(&path, asset, frequency, date, &columns)?;
                    write_factor_parquet(&path, asset, frequency, &table)?;
                    Ok((date, path))
                },
            )?;
            return Ok(written.into_iter().enumerate().map(|(index, (date, path))| {
                progress(index + 1, total, date, "complete");
                path
            }).collect());
        }
        let mut written = Vec::new();
        for ((asset_class, frequency, trade_date), columns) in grouped {
            let path = self.output_path(asset_class, frequency, trade_date);
            let _guard = crate::artifact_io::lock(&path)?;
            progress(written.len(), total, trade_date, "merge");
            let table = merge_factor_columns(&path, asset_class, frequency, trade_date, &columns)?;
            progress(written.len(), total, trade_date, "write");
            write_factor_parquet(&path, asset_class, frequency, &table)?;
            written.push(path);
            progress(written.len(), total, trade_date, "complete");
        }
        Ok(written)
    }

    pub fn write_metadata(&self, specs: &[FactorSpec]) -> Result<()> {
        crate::artifact_io::create_dir_all(&self.factor_root)?;
        let _lock = FactorMetadataLock::acquire(&self.factor_root)?;
        let path = self.factor_root.join("factor_metadata.parquet");

        let updated_at = unix_timestamp_string();
        let mut rows = Vec::new();
        for spec in specs {
            rows.push(MetadataRow {
                factor_id: spec.id.clone(),
                aliases_json: string_list_json(&spec.aliases),
                version: spec.version.clone(),
                output_column: spec.output_column(),
                name: spec.name.clone(),
                asset_class: spec.asset_class.as_str().to_string(),
                frequency: spec.frequency.as_str().to_string(),
                tags_json: string_list_json(&spec.tags),
                dependencies_json: dependencies_json(spec),
                description: spec.description.clone(),
                updated_at: updated_at.clone(),
            });
        }

        let external_path = self.factor_root.join("factor_metadata.ml_alpha.parquet");
        let external = if crate::artifact_io::exists(&external_path)? {
            read_metadata_records(&external_path)?
        } else if crate::artifact_io::exists(&path)? {
            read_metadata_records(&path)?
                .into_iter()
                .filter(|row| row.tags.iter().any(|tag| tag == "model_generated"))
                .collect()
        } else {
            Vec::new()
        };
        let ids = rows
            .iter()
            .map(|row| row.factor_id.as_str())
            .collect::<BTreeSet<_>>();
        if external
            .iter()
            .any(|row| ids.contains(row.factor_id.as_str()))
        {
            return Err(err("Rust and ml_alpha factor metadata IDs collide"));
        }
        let columns = rows.iter().map(|row| (row.asset_class.as_str(), row.frequency.as_str(), row.output_column.as_str()))
            .chain(external.iter().map(|row| (row.asset_class.as_str(), row.frequency.as_str(), row.output_column.as_str())))
            .collect::<BTreeSet<_>>();
        if columns.len() != rows.len() + external.len() {
            return Err(err("Rust and ml_alpha metadata output columns must have one owner"));
        }
        let external_rows = external
            .into_iter()
            .map(|row| MetadataRow {
                factor_id: row.factor_id,
                aliases_json: row.aliases_json,
                version: row.version,
                output_column: row.output_column,
                name: row.name,
                asset_class: row.asset_class,
                frequency: row.frequency,
                tags_json: row.tags_json,
                dependencies_json: row.dependencies_json,
                description: row.description,
                updated_at: row.updated_at,
            })
            .collect::<Vec<_>>();
        write_parquet(
            &external_path,
            &metadata_rows_to_table(external_rows.clone())?,
        )?;
        write_parquet(
            &self.factor_root.join("factor_metadata.rust.parquet"),
            &metadata_rows_to_table(rows.clone())?,
        )?;
        rows.extend(external_rows);
        rows.sort_by(|a, b| {
            (&a.asset_class, &a.frequency, &a.factor_id).cmp(&(
                &b.asset_class,
                &b.frequency,
                &b.factor_id,
            ))
        });
        write_parquet(&path, &metadata_rows_to_table(rows)?)
    }

    pub fn read_metadata(&self) -> Result<Vec<FactorMetadata>> {
        let path = self.factor_root.join("factor_metadata.parquet");
        if !crate::artifact_io::exists(&path)? {
            return Err(err(format!(
                "factor metadata not found: {}. Run `metadata` first.",
                path.display()
            )));
        }
        read_metadata_records(&path)
    }

    fn output_path(
        &self,
        asset_class: AssetClass,
        frequency: Frequency,
        trade_date: i32,
    ) -> PathBuf {
        let year = trade_date / 10_000;
        self.factor_root
            .join(asset_class.as_str())
            .join(frequency.as_str())
            .join(year.to_string())
            .join(format!("{}.parquet", trade_date))
    }
}

/// A single-date job holds one compact wide table and publishes it once.
pub(crate) struct FutureMinuteFactorDay {
    path: PathBuf,
    date: i32,
    pending: Option<PendingFutureMinuteDay>,
}

struct PendingFutureMinuteDay {
    table: Table,
    _guard: Option<Box<dyn crate::artifact_io::ArtifactGuard>>,
}

impl FutureMinuteFactorDay {
    pub(crate) fn merge(&mut self, results: &[FactorSeries]) -> Result<()> {
        let mut updates = BTreeMap::<String, Vec<_>>::new();
        for series in results.iter().filter(|series| !series.values.is_empty()) {
            debug_assert_eq!(series.spec.asset_class, AssetClass::Future);
            debug_assert_eq!(series.spec.frequency, Frequency::Minute1);
            debug_assert!(series.values.iter().all(|item| item.key.trade_date() == self.date));
            updates.entry(series.spec.output_column()).or_default().extend(&series.values);
        }
        if updates.is_empty() {
            return Ok(());
        }
        let PendingFutureMinuteDay { table, _guard } = match self.pending.take() {
            Some(pending) => pending,
            None => {
                let guard = crate::artifact_io::lock(&self.path)?;
                let table = read_future_minute_output(&self.path, &updates)?;
                PendingFutureMinuteDay { table, _guard: guard }
            }
        };
        let table = merge_future_minute_columns(table, self.date, &updates)?;
        self.pending = Some(PendingFutureMinuteDay { table, _guard });
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<Option<PathBuf>> {
        if let Some(pending) = self.pending {
            write_parquet_wide(&self.path, &pending.table)?;
            return Ok(Some(self.path));
        }
        Ok(None)
    }
}

fn write_factor_parquet(
    path: &Path,
    asset: AssetClass,
    frequency: Frequency,
    table: &Table,
) -> Result<()> {
    if asset == AssetClass::Future && frequency == Frequency::Minute1 {
        write_parquet_wide(path, table)
    } else {
        write_parquet(path, table)
    }
}

fn is_factor_output_key(name: &str) -> bool {
    matches!(name, "trade_date" | "ts_code" | "trade_time")
}

fn read_future_minute_output(
    path: &Path,
    updates: &BTreeMap<String, Vec<&crate::core::FactorValue>>,
) -> Result<Table> {
    if crate::artifact_io::exists(path)? {
        read_parquet_wide_excluding(path, |name| {
            !is_factor_output_key(name) && updates.contains_key(name)
        })
    } else {
        Ok(Table::empty())
    }
}

// Build only one day's column buffers; explicit null updates overwrite old values.
fn merge_factor_columns(
    path: &Path,
    asset_class: AssetClass,
    frequency: Frequency,
    trade_date: i32,
    updates: &BTreeMap<String, Vec<&crate::core::FactorValue>>,
) -> Result<Table> {
    if asset_class == AssetClass::Future && frequency == Frequency::Minute1 {
        let existing = read_future_minute_output(path, updates)?;
        return merge_future_minute_columns(existing, trade_date, updates);
    }
    let existing = if crate::artifact_io::exists(path)? {
        read_parquet(path, None)?
    } else {
        Table::empty()
    };
    let mut old_keys = Vec::with_capacity(existing.len);
    if existing.len > 0 {
        let codes = existing.required_utf8("ts_code")?;
        let times = if frequency == Frequency::Minute1 {
            Some(existing.required_utf8("trade_time")?)
        } else {
            None
        };
        for idx in 0..existing.len {
            old_keys.push(codes[idx].as_ref().map(|code| OutputKey {
                ts_code: code.clone(),
                trade_time: times.and_then(|values| values[idx].clone()),
            }));
        }
    }
    let key_of = |value: &crate::core::FactorValue| match &value.key {
        FactorRowKey::Daily { ts_code, .. } => OutputKey {
            ts_code: ts_code.clone(),
            trade_time: None,
        },
        FactorRowKey::Minute {
            ts_code,
            trade_time,
            ..
        } => OutputKey {
            ts_code: ts_code.clone(),
            trade_time: Some(trade_time.clone()),
        },
    };
    let mut keys = BTreeSet::new();
    keys.extend(old_keys.iter().flatten().cloned());
    for values in updates.values() {
        keys.extend(values.iter().map(|value| key_of(value)));
    }
    let keys = keys.into_iter().collect::<Vec<_>>();
    let positions = keys
        .iter()
        .enumerate()
        .map(|(idx, key)| (key, idx))
        .collect::<BTreeMap<_, _>>();
    let mut seen = BTreeSet::new();
    let old_positions = old_keys
        .iter()
        .map(|key| {
            key.as_ref()
                .filter(|key| seen.insert(*key))
                .and_then(|key| positions.get(key).copied())
        })
        .collect::<Vec<_>>();
    let mut table = Table::empty();
    table.insert(
        "trade_date",
        ColumnData::I32(vec![Some(trade_date); keys.len()]),
    )?;
    table.insert(
        "ts_code",
        ColumnData::Utf8(keys.iter().map(|key| Some(key.ts_code.clone())).collect()),
    )?;
    if frequency == Frequency::Minute1 {
        table.insert(
            "trade_time",
            ColumnData::Utf8(keys.iter().map(|key| key.trade_time.clone()).collect()),
        )?;
    }
    let names = existing
        .columns
        .keys()
        .chain(updates.keys())
        .filter(|name| !matches!(name.as_str(), "trade_date" | "ts_code" | "trade_time"))
        .cloned()
        .collect::<BTreeSet<_>>();
    for name in names {
        let mut values = vec![None; keys.len()];
        if existing.columns.contains_key(&name) {
            let old = existing.required_f64_cast(&name)?;
            for (idx, dest) in old_positions.iter().enumerate() {
                if let Some(dest) = dest {
                    // Match the old merge's first-row-wins rule for duplicate keys.
                    values[*dest] = old[idx];
                }
            }
        }
        if let Some(changes) = updates.get(&name) {
            for item in changes {
                values[positions[&key_of(item)]] = item.value;
            }
        }
        table.insert(name, value_column(values, OutputValueDtype::F32))?;
    }
    Ok(table)
}

fn future_minute_key(value: &crate::core::FactorValue) -> (Option<&str>, &str) {
    match &value.key {
        FactorRowKey::Daily { ts_code, .. } => (None, ts_code),
        FactorRowKey::Minute { trade_time, ts_code, .. } => (Some(trade_time), ts_code),
    }
}

fn merge_future_minute_columns(
    existing: Table,
    trade_date: i32,
    updates: &BTreeMap<String, Vec<&crate::core::FactorValue>>,
) -> Result<Table> {
    let has_untouched_columns = existing.columns.keys()
        .any(|name| !is_factor_output_key(name) && !updates.contains_key(name));
    let mut columns = BTreeMap::new();

    let (same_rows, old_row_for_output) = {
        let old_keys = if existing.len == 0 {
            Vec::new()
        } else {
            let codes = existing.required_utf8("ts_code")?;
            let times = existing.required_utf8("trade_time")?;
            codes.iter().zip(times).map(|(code, time)| {
                code.as_deref().map(|code| (time.as_deref(), code))
            }).collect::<Vec<_>>()
        };
        // Borrow row keys and let tuple order sort by timestamp, then contract.
        let mut positions = BTreeMap::new();
        if has_untouched_columns {
            positions.extend(old_keys.iter().flatten().map(|&key| (key, 0)));
        }
        for changes in updates.values() {
            for item in changes {
                positions.entry(future_minute_key(item)).or_insert(0);
            }
        }
        for (index, position) in positions.values_mut().enumerate() {
            *position = index;
        }
        let len = positions.len();
        let same_rows = existing.len != 0
            && positions.keys().copied().map(Some).eq(old_keys.iter().copied());
        let mut old_row_for_output = Vec::new();
        if !same_rows {
            columns.insert("ts_code".into(), ColumnData::Utf8(
                positions.keys().map(|&(_, code)| Some(code.to_owned())).collect(),
            ));
            columns.insert("trade_time".into(), ColumnData::Utf8(
                positions.keys().map(|&(time, _)| time.map(str::to_owned)).collect(),
            ));
            if has_untouched_columns {
                old_row_for_output.resize(len, None);
                for (row, key) in old_keys.iter().enumerate() {
                    if let Some(index) = key.and_then(|key| positions.get(&key)) {
                        // Duplicate old keys retain the first row, including its null values.
                        old_row_for_output[*index].get_or_insert(row);
                    }
                }
            }
        }
        columns.insert("trade_date".into(), ColumnData::I32(vec![Some(trade_date); len]));
        for (name, changes) in updates.iter().filter(|(name, _)| !is_factor_output_key(name)) {
            // Futures updates replace the entire column; absent new rows stay null.
            let mut values = vec![None; len];
            for item in changes {
                values[positions[&future_minute_key(item)]] = item.value.map(|value| value as f32);
            }
            columns.insert(name.clone(), ColumnData::F32(values));
        }
        (same_rows, old_row_for_output)
    };

    for (name, column) in existing.columns {
        if columns.contains_key(&name) {
            continue;
        }
        let column = match column {
            ColumnData::F32(_) if same_rows => column,
            _ if is_factor_output_key(&name) => column,
            ColumnData::F32(values) => ColumnData::F32(
                old_row_for_output.iter().map(|row| row.and_then(|row| values[row])).collect(),
            ),
            ColumnData::F64(_) | ColumnData::I32(_) | ColumnData::I64(_) => {
                let values = if same_rows {
                    (0..column.len()).map(|row| column.numeric_at(row).map(|value| value as f32)).collect()
                } else {
                    old_row_for_output.iter().map(|row| {
                        row.and_then(|row| column.numeric_at(row)).map(|value| value as f32)
                    }).collect()
                };
                ColumnData::F32(values)
            }
            _ => return Err(err(format!("column {} cannot be cast to float64", name))),
        };
        columns.insert(name, column);
    }
    Table::new(columns)
}

impl LabelStorage {
    pub fn new(label_root: PathBuf) -> Self {
        Self { label_root }
    }

    pub fn write_results(&self, results: &[LabelSeries]) -> Result<Vec<PathBuf>> {
        let mut grouped: BTreeMap<(AssetClass, Frequency, i32), PendingFrame> = BTreeMap::new();
        for series in results {
            let column_name = series.spec.output_column();
            for item in &series.values {
                let trade_date = item.key.trade_date();
                let FactorRowKey::Daily { ts_code, .. } = &item.key else {
                    return Err(err("label storage only supports daily row keys"));
                };
                grouped
                    .entry((series.spec.asset_class, series.spec.frequency, trade_date))
                    .or_default()
                    .values
                    .entry(OutputKey {
                        ts_code: ts_code.clone(),
                        trade_time: None,
                    })
                    .or_default()
                    .insert(column_name.clone(), item.value);
            }
        }

        crate::data::read_ahead::write_files(&self.label_root, grouped.into_iter().collect(), |((asset_class, frequency, trade_date), mut frame)| {
            let path = self.output_path(asset_class, frequency, trade_date);
            let _guard = crate::artifact_io::lock(&path)?;
            merge_existing_output(&path, frequency, trade_date, &mut frame)?;
            let table =
                pending_frame_to_table(frequency, trade_date, &frame, OutputValueDtype::F32)?;
            write_parquet(&path, &table)?;
            Ok(path)
        })
    }

    pub fn write_metadata(&self, specs: &[LabelSpec]) -> Result<()> {
        crate::artifact_io::create_dir_all(&self.label_root)?;
        let path = self.label_root.join("label_metadata.parquet");

        let updated_at = unix_timestamp_string();
        let mut rows = Vec::new();
        for spec in specs {
            rows.push(MetadataRow {
                factor_id: spec.id.clone(),
                aliases_json: string_list_json(&spec.aliases),
                version: spec.version.clone(),
                output_column: spec.output_column(),
                name: spec.name.clone(),
                asset_class: spec.asset_class.as_str().to_string(),
                frequency: spec.frequency.as_str().to_string(),
                tags_json: string_list_json(&spec.tags),
                dependencies_json: label_dependencies_json(spec),
                description: spec.description.clone(),
                updated_at: updated_at.clone(),
            });
        }

        let table = label_metadata_rows_to_table(rows)?;
        write_parquet(&path, &table)
    }

    pub fn read_metadata(&self) -> Result<Vec<LabelMetadata>> {
        let path = self.label_root.join("label_metadata.parquet");
        if !crate::artifact_io::exists(&path)? {
            return Err(err(format!(
                "label metadata not found: {}. Run `label-metadata` first.",
                path.display()
            )));
        }
        read_label_metadata_records(&path)
    }

    fn output_path(
        &self,
        asset_class: AssetClass,
        frequency: Frequency,
        trade_date: i32,
    ) -> PathBuf {
        let year = trade_date / 10_000;
        self.label_root
            .join(asset_class.as_str())
            .join(frequency.as_str())
            .join(year.to_string())
            .join(format!("{}.parquet", trade_date))
    }
}

impl BarraStorage {
    pub fn new(barra_root: PathBuf) -> Self {
        Self::with_model(barra_root, "CNE6")
    }

    pub fn with_model(barra_root: PathBuf, model: &str) -> Self {
        Self {
            barra_root,
            model: model.to_string(),
        }
    }

    pub fn write_results(&self, results: &[BarraSeries]) -> Result<Vec<PathBuf>> {
        let mut grouped: BTreeMap<(AssetClass, Frequency, i32), PendingFrame> = BTreeMap::new();
        for series in results {
            let column_name = series.spec.output_column();
            for item in &series.values {
                let trade_date = item.key.trade_date();
                let FactorRowKey::Daily { ts_code, .. } = &item.key else {
                    return Err(err("barra storage only supports daily row keys"));
                };
                grouped
                    .entry((series.spec.asset_class, series.spec.frequency, trade_date))
                    .or_default()
                    .values
                    .entry(OutputKey {
                        ts_code: ts_code.clone(),
                        trade_time: None,
                    })
                    .or_default()
                    .insert(column_name.clone(), item.value);
            }
        }

        crate::data::read_ahead::write_files(&self.barra_root, grouped.into_iter().collect(), |((asset_class, frequency, trade_date), mut frame)| {
            let path = self.output_path(asset_class, frequency, trade_date);
            let _guard = crate::artifact_io::lock(&path)?;
            merge_existing_output(&path, frequency, trade_date, &mut frame)?;
            let table =
                pending_frame_to_table(frequency, trade_date, &frame, OutputValueDtype::F32)?;
            write_parquet(&path, &table)?;
            Ok(path)
        })
    }

    pub fn write_metadata(&self, specs: &[BarraSpec]) -> Result<()> {
        crate::artifact_io::create_dir_all(&self.barra_root)?;
        let path = self.barra_root.join("barra_metadata.parquet");

        let updated_at = unix_timestamp_string();
        let mut rows = Vec::new();
        for spec in specs {
            rows.push(BarraMetadataRow {
                exposure_id: spec.id.clone(),
                aliases_json: string_list_json(&spec.aliases),
                version: spec.version.clone(),
                output_column: spec.output_column(),
                name: spec.name.clone(),
                model: spec.model.clone(),
                asset_class: spec.asset_class.as_str().to_string(),
                frequency: spec.frequency.as_str().to_string(),
                tags_json: string_list_json(&spec.tags),
                dependencies_json: barra_dependencies_json(spec),
                description: spec.description.clone(),
                updated_at: updated_at.clone(),
            });
        }

        let table = barra_metadata_rows_to_table(rows)?;
        write_parquet(&path, &table)
    }

    pub fn read_metadata(&self) -> Result<Vec<BarraMetadata>> {
        let path = self.barra_root.join("barra_metadata.parquet");
        if !crate::artifact_io::exists(&path)? {
            return Err(err(format!(
                "barra metadata not found: {}. Run `barra-metadata` first.",
                path.display()
            )));
        }
        read_barra_metadata_records(&path)
    }

    fn output_path(
        &self,
        asset_class: AssetClass,
        frequency: Frequency,
        trade_date: i32,
    ) -> PathBuf {
        let year = trade_date / 10_000;
        self.barra_root
            .join(asset_class.as_str())
            .join(frequency.as_str())
            .join(&self.model)
            .join(year.to_string())
            .join(format!("{}.parquet", trade_date))
    }
}

impl IntradayDailyRawStorage {
    pub fn new(factor_root: PathBuf) -> Self {
        Self::with_cache_root(factor_root.join("_cache").join("intraday_daily"))
    }

    pub fn with_cache_root(cache_root: PathBuf) -> Self {
        Self { cache_root }
    }

    pub fn missing_dates(
        &self,
        spec: &IntradayDailyRawSpec,
        dates: &[i32],
        refresh: bool,
    ) -> Result<Vec<i32>> {
        Ok(self
            .missing_dates_many(&[spec], dates, refresh)?
            .remove(&spec.raw_id)
            .expect("cache check includes the requested raw"))
    }

    /// Share metadata and footer reads for this scan; no schema state survives it.
    pub fn missing_dates_many(
        &self,
        specs: &[&IntradayDailyRawSpec],
        dates: &[i32],
        refresh: bool,
    ) -> Result<BTreeMap<String, Vec<i32>>> {
        let mut missing = specs
            .iter()
            .map(|spec| (spec.raw_id.clone(), Vec::new()))
            .collect::<BTreeMap<_, _>>();
        if specs.is_empty() {
            return Ok(missing);
        }
        let metadata_path = self.metadata_path();
        if refresh || !crate::artifact_io::exists(&metadata_path)? {
            for values in missing.values_mut() {
                values.extend_from_slice(dates);
            }
            return Ok(missing);
        }
        let rows = read_raw_metadata_records(&metadata_path)?;
        let mut by_asset = BTreeMap::<AssetClass, Vec<&IntradayDailyRawSpec>>::new();
        for spec in specs {
            let matches = rows.iter().any(|row| row.matches(spec));
            if matches {
                by_asset.entry(spec.asset_class).or_default().push(spec);
            } else {
                missing
                    .get_mut(&spec.raw_id)
                    .unwrap()
                    .extend_from_slice(dates);
            }
        }
        for (asset, specs) in by_asset {
            for date in dates {
                let path = self.output_path(asset, *date);
                let columns = if crate::artifact_io::exists(&path)? {
                    Some(parquet_column_names(&path)?)
                } else {
                    None
                };
                for spec in &specs {
                    if columns
                        .as_ref()
                        .map_or(true, |names| !names.contains(&spec.raw_id))
                    {
                        missing.get_mut(&spec.raw_id).unwrap().push(*date);
                    }
                }
            }
        }
        Ok(missing)
    }

    pub fn write_results(&self, results: &[IntradayDailyRawSeries]) -> Result<Vec<PathBuf>> {
        let mut grouped: BTreeMap<(AssetClass, i32), PendingFrame> = BTreeMap::new();
        for series in results {
            for item in &series.values {
                let trade_date = item.key.trade_date();
                let FactorRowKey::Daily { ts_code, .. } = &item.key else {
                    return Err(err("intraday daily raw cache only supports daily row keys"));
                };
                grouped
                    .entry((series.spec.asset_class, trade_date))
                    .or_default()
                    .values
                    .entry(OutputKey {
                        ts_code: ts_code.clone(),
                        trade_time: None,
                    })
                    .or_default()
                    .insert(series.spec.raw_id.clone(), item.value);
            }
        }

        crate::data::read_ahead::write_files(&self.cache_root, grouped.into_iter().collect(), |((asset_class, trade_date), mut frame)| {
            let path = self.output_path(asset_class, trade_date);
            let _guard = crate::artifact_io::lock(&path)?;
            merge_existing_output(&path, Frequency::Daily, trade_date, &mut frame)?;
            let table = pending_frame_to_table(
                Frequency::Daily,
                trade_date,
                &frame,
                OutputValueDtype::F64,
            )?;
            write_parquet(&path, &table)?;
            Ok(path)
        })
    }

    pub fn load_raw_by_dates(
        &self,
        asset_class: AssetClass,
        raw_ids: &[String],
        dates: &[i32],
    ) -> Result<Table> {
        let mut requested = vec!["trade_date".to_string(), "ts_code".to_string()];
        requested.extend(raw_ids.iter().cloned());
        let mut output = Table::empty();
        for date in dates {
            let path = self.output_path(asset_class, *date);
            if !crate::artifact_io::exists(&path)? {
                continue;
            }
            let mut table = read_parquet(&path, Some(&requested))?;
            ensure_raw_columns(&mut table, raw_ids)?;
            output.append(&table)?;
        }
        if output.columns.is_empty() {
            let mut columns = BTreeMap::new();
            columns.insert("trade_date".to_string(), ColumnData::I32(Vec::new()));
            columns.insert("ts_code".to_string(), ColumnData::Utf8(Vec::new()));
            for raw_id in raw_ids {
                columns.insert(raw_id.clone(), ColumnData::F64(Vec::new()));
            }
            output = Table::new(columns)?;
        }
        Ok(output)
    }

    /// Persist explicit null/empty outputs so a completed owner is safe to read without fallback writes.
    pub fn complete_prepared_dates(
        &self,
        asset: AssetClass,
        raw_ids: &[String],
        dates: &[i32],
    ) -> Result<()> {
        for date in dates {
            let path = self.output_path(asset, *date);
            let columns = if crate::artifact_io::exists(&path)? {
                parquet_column_names(&path)?
            } else {
                BTreeSet::new()
            };
            if raw_ids.iter().all(|id| columns.contains(id)) { continue; }
            let _guard = crate::artifact_io::lock(&path)?;
            let mut table = if crate::artifact_io::exists(&path)? {
                read_parquet(&path, None)?
            } else {
                let mut table = Table::empty();
                table.insert("trade_date", ColumnData::I32(Vec::new()))?;
                table.insert("ts_code", ColumnData::Utf8(Vec::new()))?;
                table
            };
            ensure_raw_columns(&mut table, raw_ids)?;
            write_parquet(&path, &table)?;
        }
        Ok(())
    }

    pub fn write_metadata(&self, specs: &[IntradayDailyRawSpec]) -> Result<()> {
        let path = self.metadata_path();
        let _guard = crate::artifact_io::lock(&path)?;
        let mut rows = if crate::artifact_io::exists(&path)? {
            read_raw_metadata_records(&path)?
        } else {
            Vec::new()
        };
        let updated_at = unix_timestamp_string();
        for spec in specs {
            rows.retain(|row| {
                !(row.raw_id == spec.raw_id && row.asset_class == spec.asset_class.as_str())
            });
            rows.push(RawMetadataRow {
                raw_id: spec.raw_id.clone(),
                version: spec.version.clone(),
                asset_class: spec.asset_class.as_str().to_string(),
                source_dataset: spec.source_dataset.as_str().to_string(),
                source_bar_size: spec.source_bar_size.map(|value| value as i32),
                columns_json: string_list_json(&spec.columns),
                window_days: spec.window_days as i32,
                updated_at: updated_at.clone(),
            });
        }
        rows.sort_by(|left, right| {
            left.asset_class
                .cmp(&right.asset_class)
                .then_with(|| left.raw_id.cmp(&right.raw_id))
        });
        let table = raw_metadata_rows_to_table(rows)?;
        write_parquet(&path, &table)
    }

    fn output_path(&self, asset_class: AssetClass, trade_date: i32) -> PathBuf {
        let year = trade_date / 10_000;
        self.cache_root
            .join(intraday_daily_raw_namespace(asset_class))
            .join(year.to_string())
            .join(format!("{}.parquet", trade_date))
    }

    fn metadata_path(&self) -> PathBuf {
        self.cache_root.join("raw_metadata.parquet")
    }

    pub(crate) fn validate_shared_raw_versions<'a>(
        &self, specs: impl IntoIterator<Item = &'a IntradayDailyRawSpec>,
    ) -> Result<()> {
        let path = self.metadata_path();
        if !crate::artifact_io::exists(&path)? {
            return Ok(());
        }
        let rows = read_raw_metadata_records(&path)?;
        for spec in specs {
            if rows.iter().any(|row| row.raw_id == spec.raw_id
                && row.asset_class == spec.asset_class.as_str() && !row.matches(spec))
            {
                return Err(err(format!(
                    "shared minute cache found outdated raw {}; use --refresh-minute-cache or a fresh raw root",
                    spec.raw_id
                )));
            }
        }
        Ok(())
    }
}

fn intraday_daily_raw_namespace(asset_class: AssetClass) -> &'static str {
    match asset_class {
        AssetClass::Stock => "chn_stock",
        AssetClass::Future => "future",
    }
}

fn merge_existing_output(
    path: &Path,
    frequency: Frequency,
    trade_date: i32,
    frame: &mut PendingFrame,
) -> Result<()> {
    if !crate::artifact_io::exists(&path)? {
        return Ok(());
    }
    let table = read_parquet(path, None)?;
    let ts_codes = table
        .required_utf8("ts_code")
        .map_err(|source| err(format!("{source} in {}", path.display())))?;
    let trade_times = if frequency == Frequency::Minute1 {
        Some(
            table
                .required_utf8("trade_time")
                .map_err(|source| err(format!("{source} in {}", path.display())))?,
        )
    } else {
        None
    };
    let factor_columns = table
        .column_names()
        .into_iter()
        .filter(|name| name != "trade_date" && name != "ts_code" && name != "trade_time")
        .collect::<Vec<_>>();
    let mut factor_values = BTreeMap::new();
    for column in &factor_columns {
        factor_values.insert(
            column.clone(),
            table
                .required_f64_cast(column)
                .map_err(|source| err(format!("{source} in {}", path.display())))?,
        );
    }

    for idx in 0..table.len {
        let Some(ts_code) = ts_codes[idx].clone() else {
            continue;
        };
        let key = OutputKey {
            ts_code,
            trade_time: trade_times.and_then(|values| values[idx].clone()),
        };
        let row = frame.values.entry(key).or_default();
        for column in &factor_columns {
            if row.contains_key(column) {
                continue;
            }
            if let Some(values) = factor_values.get(column) {
                row.insert(column.clone(), values[idx]);
            }
        }
    }

    if table.len > 0 {
        let _ = trade_date;
    }
    Ok(())
}

fn pending_frame_to_table(
    frequency: Frequency,
    trade_date: i32,
    frame: &PendingFrame,
    value_dtype: OutputValueDtype,
) -> Result<Table> {
    let mut factor_columns = BTreeSet::new();
    for row in frame.values.values() {
        factor_columns.extend(row.keys().cloned());
    }
    let factor_columns = factor_columns.into_iter().collect::<Vec<_>>();

    let len = frame.values.len();
    let mut trade_dates = Vec::with_capacity(len);
    let mut ts_codes = Vec::with_capacity(len);
    let mut trade_times = Vec::with_capacity(len);
    let mut factors: BTreeMap<String, Vec<Option<f64>>> = factor_columns
        .iter()
        .map(|name| (name.clone(), Vec::with_capacity(len)))
        .collect();

    for (key, row) in &frame.values {
        trade_dates.push(Some(trade_date));
        ts_codes.push(Some(key.ts_code.clone()));
        if frequency == Frequency::Minute1 {
            trade_times.push(key.trade_time.clone());
        }
        for column in &factor_columns {
            factors
                .get_mut(column)
                .expect("factor column initialized")
                .push(row.get(column).copied().unwrap_or(None));
        }
    }

    let mut table = Table::empty();
    table.insert("trade_date", ColumnData::I32(trade_dates))?;
    if frequency == Frequency::Minute1 {
        table.insert("trade_time", ColumnData::Utf8(trade_times))?;
    }
    table.insert("ts_code", ColumnData::Utf8(ts_codes))?;
    for (column, values) in factors {
        table.insert(column, value_column(values, value_dtype))?;
    }
    Ok(table)
}

fn value_column(values: Vec<Option<f64>>, dtype: OutputValueDtype) -> ColumnData {
    match dtype {
        OutputValueDtype::F32 => ColumnData::F32(
            values
                .into_iter()
                .map(|value| value.map(|v| v as f32))
                .collect(),
        ),
        OutputValueDtype::F64 => ColumnData::F64(values),
    }
}

fn read_metadata_records(path: &Path) -> Result<Vec<FactorMetadata>> {
    let table = read_parquet(path, None)?;
    let factor_id = table.required_utf8("factor_id")?;
    let aliases = if table.columns.contains_key("aliases_json") {
        Some(table.required_utf8("aliases_json")?)
    } else {
        None
    };
    let version = table.required_utf8("version")?;
    let output_column = table.required_utf8("output_column")?;
    let name = table.required_utf8("name")?;
    let asset_class = table.required_utf8("asset_class")?;
    let frequency = table.required_utf8("frequency")?;
    let tags_json = table.required_utf8("tags_json")?;
    let dependencies_json = table.required_utf8("dependencies_json")?;
    let description = table.required_utf8("description")?;
    let updated_at = table.required_utf8("updated_at")?;

    let mut rows = Vec::new();
    for idx in 0..table.len {
        let aliases_json_value = aliases
            .as_ref()
            .and_then(|values| values[idx].clone())
            .unwrap_or_default();
        let tags_json_value = tags_json[idx].clone().unwrap_or_default();
        let inferred = if parse_string_list_json(&tags_json_value).iter().any(|t| t == "model_generated") { "ml" } else { "manual" };
        let partition = table.columns.get("storage_partition").map(|_| table.required_utf8("storage_partition")).transpose()?
            .and_then(|values| values[idx].as_deref()).filter(|s| !s.is_empty()).unwrap_or(inferred);
        if partition != inferred { return Err(err("factor storage_partition conflicts with model_generated tag")); }
        let row = FactorMetadata {
            factor_id: factor_id[idx].clone().unwrap_or_default(),
            aliases: parse_string_list_json(&aliases_json_value),
            aliases_json: aliases_json_value,
            version: version[idx].clone().unwrap_or_default(),
            output_column: output_column[idx].clone().unwrap_or_default(),
            name: name[idx].clone().unwrap_or_default(),
            asset_class: asset_class[idx].clone().unwrap_or_default(),
            frequency: frequency[idx].clone().unwrap_or_default(),
            tags: parse_string_list_json(&tags_json_value),
            tags_json: tags_json_value,
            dependencies_json: dependencies_json[idx].clone().unwrap_or_default(),
            description: description[idx].clone().unwrap_or_default(),
            updated_at: updated_at[idx].clone().unwrap_or_default(),
            storage_partition: partition.into(),
        };
        rows.push(row);
    }
    Ok(rows)
}

fn read_label_metadata_records(path: &Path) -> Result<Vec<LabelMetadata>> {
    let table = read_parquet(path, None)?;
    let label_id = table.required_utf8("label_id")?;
    let aliases = if table.columns.contains_key("aliases_json") {
        Some(table.required_utf8("aliases_json")?)
    } else {
        None
    };
    let version = table.required_utf8("version")?;
    let output_column = table.required_utf8("output_column")?;
    let name = table.required_utf8("name")?;
    let asset_class = table.required_utf8("asset_class")?;
    let frequency = table.required_utf8("frequency")?;
    let tags_json = table.required_utf8("tags_json")?;
    let dependencies_json = table.required_utf8("dependencies_json")?;
    let description = table.required_utf8("description")?;
    let updated_at = table.required_utf8("updated_at")?;

    let mut rows = Vec::new();
    for idx in 0..table.len {
        let aliases_json_value = aliases
            .as_ref()
            .and_then(|values| values[idx].clone())
            .unwrap_or_default();
        let tags_json_value = tags_json[idx].clone().unwrap_or_default();
        rows.push(LabelMetadata {
            label_id: label_id[idx].clone().unwrap_or_default(),
            aliases: parse_string_list_json(&aliases_json_value),
            aliases_json: aliases_json_value,
            version: version[idx].clone().unwrap_or_default(),
            output_column: output_column[idx].clone().unwrap_or_default(),
            name: name[idx].clone().unwrap_or_default(),
            asset_class: asset_class[idx].clone().unwrap_or_default(),
            frequency: frequency[idx].clone().unwrap_or_default(),
            tags: parse_string_list_json(&tags_json_value),
            tags_json: tags_json_value,
            dependencies_json: dependencies_json[idx].clone().unwrap_or_default(),
            description: description[idx].clone().unwrap_or_default(),
            updated_at: updated_at[idx].clone().unwrap_or_default(),
        });
    }
    Ok(rows)
}

fn read_barra_metadata_records(path: &Path) -> Result<Vec<BarraMetadata>> {
    let table = read_parquet(path, None)?;
    let exposure_id = table.required_utf8("exposure_id")?;
    let aliases = if table.columns.contains_key("aliases_json") {
        Some(table.required_utf8("aliases_json")?)
    } else {
        None
    };
    let version = table.required_utf8("version")?;
    let output_column = table.required_utf8("output_column")?;
    let name = table.required_utf8("name")?;
    let model = if table.columns.contains_key("model") {
        Some(table.required_utf8("model")?)
    } else {
        None
    };
    let asset_class = table.required_utf8("asset_class")?;
    let frequency = table.required_utf8("frequency")?;
    let tags_json = table.required_utf8("tags_json")?;
    let dependencies_json = table.required_utf8("dependencies_json")?;
    let description = table.required_utf8("description")?;
    let updated_at = table.required_utf8("updated_at")?;

    let mut rows = Vec::new();
    for idx in 0..table.len {
        let aliases_json_value = aliases
            .as_ref()
            .and_then(|values| values[idx].clone())
            .unwrap_or_default();
        let tags_json_value = tags_json[idx].clone().unwrap_or_default();
        rows.push(BarraMetadata {
            exposure_id: exposure_id[idx].clone().unwrap_or_default(),
            aliases: parse_string_list_json(&aliases_json_value),
            aliases_json: aliases_json_value,
            version: version[idx].clone().unwrap_or_default(),
            output_column: output_column[idx].clone().unwrap_or_default(),
            name: name[idx].clone().unwrap_or_default(),
            model: model
                .as_ref()
                .and_then(|values| values[idx].clone())
                .unwrap_or_else(|| "CNE6".to_string()),
            asset_class: asset_class[idx].clone().unwrap_or_default(),
            frequency: frequency[idx].clone().unwrap_or_default(),
            tags: parse_string_list_json(&tags_json_value),
            tags_json: tags_json_value,
            dependencies_json: dependencies_json[idx].clone().unwrap_or_default(),
            description: description[idx].clone().unwrap_or_default(),
            updated_at: updated_at[idx].clone().unwrap_or_default(),
        });
    }
    Ok(rows)
}

fn parse_string_list_json(value: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut current = String::new();
    let mut in_string = false;
    let mut escaped = false;

    for ch in value.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && in_string {
            escaped = true;
            continue;
        }
        if ch == '"' {
            if in_string {
                items.push(current.clone());
                current.clear();
            }
            in_string = !in_string;
            continue;
        }
        if in_string {
            current.push(ch);
        }
    }

    items
}

fn metadata_rows_to_table(rows: Vec<MetadataRow>) -> Result<Table> {
    let mut table = Table::empty();
    table.insert("storage_partition", ColumnData::Utf8(rows.iter().map(|row| Some(
        if parse_string_list_json(&row.tags_json).iter().any(|tag| tag == "model_generated") { "ml" } else { "manual" }.into()
    )).collect()))?;
    table.insert(
        "factor_id",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.factor_id.clone())).collect()),
    )?;
    table.insert(
        "aliases_json",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.aliases_json.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "version",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.version.clone())).collect()),
    )?;
    table.insert(
        "output_column",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.output_column.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "name",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.name.clone())).collect()),
    )?;
    table.insert(
        "asset_class",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.asset_class.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "frequency",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.frequency.clone())).collect()),
    )?;
    table.insert(
        "tags_json",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.tags_json.clone())).collect()),
    )?;
    table.insert(
        "dependencies_json",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.dependencies_json.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "description",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.description.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "updated_at",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.updated_at.clone()))
                .collect(),
        ),
    )?;
    Ok(table)
}

fn label_metadata_rows_to_table(rows: Vec<MetadataRow>) -> Result<Table> {
    let mut table = Table::empty();
    table.insert(
        "label_id",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.factor_id.clone())).collect()),
    )?;
    table.insert(
        "aliases_json",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.aliases_json.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "version",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.version.clone())).collect()),
    )?;
    table.insert(
        "output_column",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.output_column.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "name",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.name.clone())).collect()),
    )?;
    table.insert(
        "asset_class",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.asset_class.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "frequency",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.frequency.clone())).collect()),
    )?;
    table.insert(
        "tags_json",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.tags_json.clone())).collect()),
    )?;
    table.insert(
        "dependencies_json",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.dependencies_json.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "description",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.description.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "updated_at",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.updated_at.clone()))
                .collect(),
        ),
    )?;
    Ok(table)
}

fn barra_metadata_rows_to_table(rows: Vec<BarraMetadataRow>) -> Result<Table> {
    let mut table = Table::empty();
    table.insert(
        "exposure_id",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.exposure_id.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "aliases_json",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.aliases_json.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "version",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.version.clone())).collect()),
    )?;
    table.insert(
        "output_column",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.output_column.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "name",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.name.clone())).collect()),
    )?;
    table.insert(
        "model",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.model.clone())).collect()),
    )?;
    table.insert(
        "asset_class",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.asset_class.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "frequency",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.frequency.clone())).collect()),
    )?;
    table.insert(
        "tags_json",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.tags_json.clone())).collect()),
    )?;
    table.insert(
        "dependencies_json",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.dependencies_json.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "description",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.description.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "updated_at",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.updated_at.clone()))
                .collect(),
        ),
    )?;
    Ok(table)
}

fn read_raw_metadata_records(path: &Path) -> Result<Vec<RawMetadataRow>> {
    let table = read_parquet(path, None)?;
    let raw_id = table.required_utf8("raw_id")?;
    let version = table.required_utf8("version")?;
    let asset_class = table.required_utf8("asset_class")?;
    let source_dataset = table.required_utf8("source_dataset")?;
    let source_bar_size = if table.columns.contains_key("source_bar_size") {
        table.required_i32("source_bar_size")?.clone()
    } else {
        vec![None; table.len]
    };
    let columns_json = table.required_utf8("columns_json")?;
    let window_days = table.required_i32("window_days")?;
    let updated_at = table.required_utf8("updated_at")?;

    let mut rows = Vec::new();
    for idx in 0..table.len {
        rows.push(RawMetadataRow {
            raw_id: raw_id[idx].clone().unwrap_or_default(),
            version: version[idx].clone().unwrap_or_default(),
            asset_class: asset_class[idx].clone().unwrap_or_default(),
            source_dataset: source_dataset[idx].clone().unwrap_or_default(),
            source_bar_size: source_bar_size[idx],
            columns_json: columns_json[idx].clone().unwrap_or_default(),
            window_days: window_days[idx].unwrap_or_default(),
            updated_at: updated_at[idx].clone().unwrap_or_default(),
        });
    }
    Ok(rows)
}

fn raw_metadata_rows_to_table(rows: Vec<RawMetadataRow>) -> Result<Table> {
    let mut table = Table::empty();
    table.insert(
        "raw_id",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.raw_id.clone())).collect()),
    )?;
    table.insert(
        "version",
        ColumnData::Utf8(rows.iter().map(|row| Some(row.version.clone())).collect()),
    )?;
    table.insert(
        "asset_class",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.asset_class.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "source_dataset",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.source_dataset.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "source_bar_size",
        ColumnData::I32(rows.iter().map(|row| row.source_bar_size).collect()),
    )?;
    table.insert(
        "columns_json",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.columns_json.clone()))
                .collect(),
        ),
    )?;
    table.insert(
        "window_days",
        ColumnData::I32(rows.iter().map(|row| Some(row.window_days)).collect()),
    )?;
    table.insert(
        "updated_at",
        ColumnData::Utf8(
            rows.iter()
                .map(|row| Some(row.updated_at.clone()))
                .collect(),
        ),
    )?;
    Ok(table)
}

fn ensure_raw_columns(table: &mut Table, raw_ids: &[String]) -> Result<()> {
    for raw_id in raw_ids {
        if !table.columns.contains_key(raw_id) {
            table.insert(raw_id.clone(), ColumnData::F64(vec![None; table.len]))?;
        }
    }
    Ok(())
}

fn string_list_json(values: &[String]) -> String {
    let items = values
        .iter()
        .map(|value| format!("\"{}\"", escape_json(value)))
        .collect::<Vec<_>>();
    format!("[{}]", items.join(","))
}

fn dependencies_json(spec: &FactorSpec) -> String {
    let mut items = spec
        .dependencies
        .iter()
        .map(dependency_json)
        .collect::<Vec<_>>();
    items.extend(spec.intraday_raw_dependencies.iter().map(|dependency| {
        format!(
            "{{\"intraday_raw\":\"{}\",\"daily_lookback\":{}}}",
            escape_json(&dependency.raw_id),
            dependency.daily_lookback
        )
    }));
    format!("[{}]", items.join(","))
}

fn label_dependencies_json(spec: &LabelSpec) -> String {
    let mut items = spec
        .dependencies
        .iter()
        .map(dependency_json)
        .collect::<Vec<_>>();
    items.push(format!(
        "{{\"lookahead_trading_days\":{}}}",
        spec.lookahead.trading_days
    ));
    format!("[{}]", items.join(","))
}

fn barra_dependencies_json(spec: &BarraSpec) -> String {
    let mut items = spec
        .dependencies
        .iter()
        .map(dependency_json)
        .collect::<Vec<_>>();
    items.push(format!(
        "{{\"lookback_trading_days\":{}}}",
        spec.lookback.trading_days
    ));
    format!("[{}]", items.join(","))
}

fn dependency_json(dependency: &crate::core::DataRequest) -> String {
    let entity = dependency
        .entity_id
        .as_ref()
        .map(|entity_id| format!(",\"entity_id\":\"{}\"", escape_json(entity_id)))
        .unwrap_or_default();
    format!(
        "{{\"dataset\":\"{}\"{},\"columns\":{}}}",
        dependency.dataset.as_str(),
        entity,
        string_list_json(&dependency.columns)
    )
}

fn escape_json(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

fn unix_timestamp_string() -> String {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs().to_string())
        .unwrap_or_else(|_| "0".to_string())
}
