//! Ordered projected reads; local inputs stay serial.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use rayon::prelude::*;

use crate::artifact_io::{self, ReadOptions, StorageReader};
use crate::data::parquet_io::PreparedProjection;
use crate::data::Table;
use crate::error::{err, Result};

struct ReadAhead {
    io: rayon::ThreadPool,
    compute: rayon::ThreadPool,
    width: usize,
    spacing: Duration,
    next_open: Mutex<Instant>,
}
static REMOTE: OnceLock<ReadAhead> = OnceLock::new();
static INIT: Mutex<()> = Mutex::new(());
static THREADS: AtomicUsize = AtomicUsize::new(0);
static WRITERS: OnceLock<std::result::Result<rayon::ThreadPool, rayon::ThreadPoolBuildError>> = OnceLock::new();

/// Dispatch independent remote destinations in the shared 50-thread write pool.
pub(crate) fn write_files<I: Send, T: Send>(
    root: &Path,
    items: Vec<I>,
    write: impl Fn(I) -> Result<T> + Sync + Send,
) -> Result<Vec<T>> {
    if items.len() < 2 || artifact_io::backend(root).is_none() {
        return items.into_iter().map(write).collect();
    }
    let pool = WRITERS.get_or_init(|| rayon::ThreadPoolBuilder::new()
        .num_threads(50).thread_name(|i| format!("output-write-{i}")).build())
        .as_ref().map_err(|e| err(format!("cannot build remote write pool: {e}")))?;
    pool.install(|| items.into_par_iter().map(write).collect())
}
pub(crate) fn configure_threads(threads: usize) { THREADS.store(threads, Ordering::Relaxed); }

impl ReadAhead {
    fn new(options: ReadOptions, adapter_paces: bool) -> Result<Self> {
        if options.concurrency == 0 || !options.opens_per_second.is_finite()
            || (options.opens_per_second != 0.0 && !(0.01..=10000.0).contains(&options.opens_per_second))
        { return Err(err("invalid remote read options")); }
        let requested = THREADS.load(Ordering::Relaxed);
        let width = options.concurrency;
        Ok(Self {
            io: rayon::ThreadPoolBuilder::new().num_threads(width).thread_name(|i| format!("input-plan-{i}")).build()?,
            compute: crate::resources::thread_pool((requested > 0).then_some(requested))?,
            width,
            spacing: if adapter_paces || options.opens_per_second == 0.0 { Duration::ZERO }
                else { Duration::from_secs_f64(1.0 / options.opens_per_second) },
            next_open: Mutex::new(Instant::now()),
        })
    }

    fn project(
        &self,
        path: &Path,
        prepare: impl FnOnce(StorageReader) -> Result<PreparedProjection> + Send,
    ) -> Result<Table> {
        let prepared = self.io.install(|| -> Result<_> {
            let prepared = prepare(self.open(path)?)?;
            prepared.prefetch()?;
            Ok(prepared)
        })?;
        self.compute.install(|| prepared.read(path))
    }

    fn open(&self, path: &Path) -> Result<StorageReader> {
        if !self.spacing.is_zero() {
            let start = {
                let mut next = self.next_open.lock().map_err(|_| err("read rate limiter poisoned"))?;
                let start = (*next).max(Instant::now());
                *next = start + self.spacing;
                start
            };
            std::thread::sleep(start.saturating_duration_since(Instant::now()));
        }
        artifact_io::open_reader(path)
    }
}

/// Concurrent backtest sources share one IO pool. Never wait for a second
/// remote input on a decode worker. Local reads remain sequential.
pub(crate) fn visit_backtest_tables<T: Send>(
    paths: &[PathBuf],
    prepare: impl Fn(usize, StorageReader) -> Result<PreparedProjection> + Sync,
    finish: impl Fn(usize, Table) -> Result<T> + Sync,
    consume: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    let Some(first) = paths.first() else { return Ok(()); };
    let Some(reader) = remote(first)? else {
        return visit_tables(paths, prepare, finish, consume);
    };
    visit_ordered(paths.len(), reader.width, |index| {
        let path = &paths[index];
        let table = reader.project(path, |file| prepare(index, file))?;
        finish(index, table)
    }, consume)
}

fn remote(path: &Path) -> Result<Option<&'static ReadAhead>> {
    let Some(backend) = artifact_io::backend(path) else { return Ok(None); };
    if REMOTE.get().is_none() {
        let _init = INIT.lock().map_err(|_| err("read-ahead initialization poisoned"))?;
        if REMOTE.get().is_none() {
            let _ = REMOTE.set(ReadAhead::new(backend.read_options(), backend.paces_read_opens())?);
        }
    }
    Ok(REMOTE.get())
}

/// Small file plans/status results only, never decoded historical tables.
pub(crate) fn plan_files<T: Send>(paths: &[PathBuf], plan: impl Fn(&Path) -> Result<T> + Sync + Send) -> Result<Vec<T>> {
    if let Some(first) = paths.first() {
        if let Some(reader) = remote(first)? {
            return reader.io.install(|| paths.par_iter().map(|path| plan(path)).collect());
        }
    }
    paths.iter().map(|path| plan(path)).collect()
}

/// Read independently filtered files with the remote IO pool, without staging compressed chunks.
pub(crate) fn read_filtered_inputs<I: Sync, T: Send>(
    root: &Path,
    inputs: &[I],
    read: impl Fn(&I) -> Result<T> + Sync + Send,
) -> Result<Vec<T>> {
    if let Some(reader) = remote(root)? {
        return reader.io.install(|| inputs.par_iter().map(read).collect());
    }
    inputs.iter().map(read).collect()
}

pub(crate) fn visit_filtered_inputs<I: Sync, T: Send>(
    root: &Path,
    inputs: &[I],
    read: impl Fn(&I) -> Result<T> + Sync,
    mut consume: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    if inputs.is_empty() { return Ok(()); }
    if let Some(reader) = remote(root)? {
        return visit_ordered(inputs.len(), reader.width,
            |index| read(&inputs[index]), |_, result| consume(result));
    }
    for input in inputs { consume(read(input)?)?; }
    Ok(())
}

pub(crate) fn visit_projected_files(
    paths: &[PathBuf], columns: &[String],
    mut consume: impl FnMut(&Path, Table) -> Result<()>,
) -> Result<()> {
    visit_tables(paths,
        |i, reader| PreparedProjection::new(reader, &paths[i], columns, &BTreeSet::new()),
        |_, table| Ok(table),
        |i, table| consume(&paths[i], table))
}

/// A mixed manual/ML read resolves ownership from the first file's schema.
pub(crate) fn read_secondary(path: &Path, columns: &[String]) -> Result<Table> {
    let Some(reader) = remote(path)? else {
        return crate::data::parquet_io::read_parquet(path, Some(columns));
    };
    reader.project(path, |file| PreparedProjection::new(file, path, columns, &BTreeSet::new()))
}

/// IO workers fetch selected compressed chunks. The compute pool decodes them.
/// Only consumption is ordered, so a slow file cannot block other readers.
pub(crate) fn visit_tables<T: Send>(
    paths: &[PathBuf],
    prepare: impl Fn(usize, StorageReader) -> Result<PreparedProjection> + Sync,
    finish: impl Fn(usize, Table) -> Result<T> + Sync,
    mut consume: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    if paths.is_empty() { return Ok(()); }
    let Some(reader) = remote(&paths[0])? else {
        for (i, path) in paths.iter().enumerate() {
            let prepared = prepare(i, artifact_io::open_reader(path)?)?;
            consume(i, finish(i, prepared.read(path)?)?)?;
        }
        return Ok(());
    };
    visit_ordered(paths.len(), reader.width, |index| {
        let path = &paths[index];
        let prepared = prepare(index, reader.open(path)?)?;
        prepared.prefetch()?;
        reader.compute.install(|| finish(index, prepared.read(path)?))
    }, consume)
}

fn visit_ordered<T: Send>(
    len: usize,
    concurrency: usize,
    read: impl Fn(usize) -> Result<T> + Sync,
    mut consume: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    let width = concurrency.min(len);
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        for _ in 0..width {
            let tx = tx.clone();
            let next = &next;
            let read = &read;
            scope.spawn(move || loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= len { break; }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read(index)))
                    .unwrap_or_else(|_| Err(err(format!("ordered read panicked at input {index}"))));
                if result.is_err() {
                    // Earlier indices have already been claimed. Finish those
                    // for deterministic error delivery, but start no new IO.
                    next.store(len, Ordering::Relaxed);
                }
                if tx.send((index, result)).is_err() {
                    break;
                }
            });
        }
        drop(tx);
        let mut ready = BTreeMap::new();
        let mut cursor = 0;
        while cursor < len {
            let (index, result) = rx.recv()
                .map_err(|_| err("projected read workers stopped early"))?;
            ready.insert(index, result);
            while let Some(result) = ready.remove(&cursor) {
                consume(cursor, result?)?;
                cursor += 1;
            }
        }
        Ok(())
    })
}
