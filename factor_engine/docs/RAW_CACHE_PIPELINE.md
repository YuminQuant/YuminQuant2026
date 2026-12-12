# Raw Cache Placement

## Task-Local Cache

An optional `[paths].intraday_raw_root` redirects only minute-derived daily raw
files and their metadata. Source inputs, final factors and factor metadata keep
their existing roots. Without this setting, the existing persistent cache under
`factor_root/_cache/intraday_daily` is unchanged.

```toml
[paths]
base_data_dir = "/project/data"
factor_root = "/project/data/factors"
intraday_raw_root = "/scratch/task-unique/intraday_raw"
```

The regular `run` command calculates missing raw with its declared warmup,
reuses the cache within the task, and writes final factors. Parallel annual jobs
must use different raw roots, including different paths when assigned to the
same node. Warmup can overlap because no raw files are shared. This deliberately
recomputes overlapping history rather than coordinating cross-task writers.

The deployment owns temporary-directory creation and cleanup after success,
failure and catchable cancellation. Only the explicit raw directory may be local
when inputs/final outputs use a remote backend. Node loss or an uncatchable kill
requires an external terminal-task cleanup; shell traps alone cannot guarantee it.

## Minute Input and Daily Batches

Minute raw is read, computed and written one target day at a time. Cross-day
raw loads only its declared source window or advances a rolling state one day at a
time. `--date-batch-size` applies to daily postprocessing, not to the number of
minute tables loaded for separate target days.

## Explicit Shared Preparation

The existing `run` and `raw-run` commands keep their default behavior. Shared parallel
preparation is opt-in and does not change factor formulas or PIT visibility.

## Three Steps

1. Publish the selected raw metadata once with `raw-metadata`, before workers run.
2. Prepare disjoint date ranges with `raw-run --owned-target-dates true`.
3. Run factors with `run --prepared-raw-only true` after all owners covering their
   target dates and raw lookback have succeeded.

```bash
cargo run --release --manifest-path factor_engine/Cargo.toml -- raw-metadata --asset stock --frequency daily --start-date 20251201 --end-date 20260130 --factors cvar95_week
cargo run --release --manifest-path factor_engine/Cargo.toml -- raw-run --asset stock --frequency daily --start-date 20251201 --end-date 20251231 --factors cvar95_week --owned-target-dates true
cargo run --release --manifest-path factor_engine/Cargo.toml -- raw-run --asset stock --frequency daily --start-date 20260101 --end-date 20260130 --factors cvar95_week --owned-target-dates true
cargo run --release --manifest-path factor_engine/Cargo.toml -- run --asset stock --frequency daily --start-date 20260101 --end-date 20260130 --factors cvar95_week --prepared-raw-only true
```

Use the same selection, versions and storage root for all steps. The example
prepares December history for January; production planners must derive the actual
lookback from the selected factors rather than assume a one-month boundary.

## Guarantees

- Ownership applies to published raw dates, not source-read dates. Providers still
  load their original source warmup and auxiliary dependencies, but cannot publish
  raw rows outside the owned interval.
- Owned preparations never update the shared raw metadata. A completed date with
  no source observations is represented by an empty, typed cache; a missing leg
  is represented by null values. Existing missing-history/min-periods behavior is
  retained without requiring fallback writes in readers.
- Prepared-only factor runs validate cache completeness, fail on missing files,
  columns or incompatible versions, and never calculate/write raw as a fallback.
- A cache file has exactly one preparation owner; final factor files have their
  own disjoint target-date ownership. File locks and atomic publication remain.

Concurrency and memory requests belong to the scheduler. A yearly factor may
depend on its own raw owner and earlier owners needed for warmup; it need not wait
for future years. Bound the total active pipeline, not merely each stage in
isolation, to avoid doubling concurrent IO when preparation and factors overlap.
