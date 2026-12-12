# Storage and Execution

## Unified entrypoint

Run from the repository root. Factor arguments match the Rust CLI; direct Cargo commands remain available.

```bash
python scripts/yq.py run --asset stock --frequency daily --start-date 20260401 --end-date 20260424 --factors ret20 --date-batch-size 120 --factor-batch-size 10 --threads 2 --profile
python scripts/yq.py --dry-run run --asset stock --frequency daily --start-date 20260401 --end-date 20260424 --factors ret20
python scripts/yq.py --single-task run --asset stock --frequency daily --start-date 20260401 --end-date 20260424 --factors roe_enhance
python scripts/yq.py factor-train --config ml_alpha/factors/bar_gru_15m.toml
python scripts/yq.py factor-predict --config ml_alpha/factors/bar_gru_15m.toml
```

Release builds are the default. Use `--no-build` to reuse a build or `--binary PATH` to select a local executable. Dry runs inspect the calendar and plan without refreshing metadata or producing data.

## Metadata

The entrypoint refreshes the relevant metadata once. Both backends use separate Rust and ML source tables plus the merged `factor_metadata.parquet`; colliding IDs fail rather than overwrite each other.

Factor, label and Barra production select code registries without a metadata existence/freshness gate. Metadata describes registration, not historical column availability. Backtests/models may still need descriptions; deployment launchers can supply read-only submission-time copies through `YQ_METADATA_SNAPSHOTS`.

## Task boundaries

Factors, labels and Barra are split by trading-calendar target dates. The last slice may be shorter. Local execution is sequential; an external scheduler can dispatch the same plan concurrently. Each task reads its own history and writes only its target dates.

Existing slow/hold state survives within a task, not across tasks. Initialization can differ from a single uninterrupted hold run, so compare backends using identical slices. Use `--single-task` when continuous state is required. Strategies, backtests and training default to one task; inference retains its model windows.

One preparation task generates shared minute raw artifacts before date consumers start. These are reusable outputs, not node database caches. Factor batching remains internal to each task.

Each independent task reads its own warmup. A 20-session finite mean needs 19 prior sessions; a 5-session metric followed by a 20-session mean needs 23. The engine takes the maximum of ordinary, DataRequest and raw-dependency lookbacks, adding the raw producer's own minute window for missing raw. Only target dates are written. Missing source history, new stocks and infinite-history recursions such as EMA can still differ from an uninterrupted run.

## Independent training tasks

Training splits by model windows, not factor date batches. The dedicated entrypoint plans against the full configuration/calendar, retaining IDs, train/validation dates and label-maturity purging. Each child fits one model. Local tasks run sequentially; deployment schedulers may dispatch the same plan concurrently. Planning does not load tensors or instantiate models.

```bash
python scripts/train_models.py factor-train --config ml_alpha/factors/bar_gru_15m.toml --dry-run
python scripts/train_models.py factor-train --config ml_alpha/factors/bar_gru_15m.toml --resume
python scripts/train_models.py model-train --config ml_alpha/models/mdl_000001.toml
python scripts/yq.py --split-training-windows factor-train --config ml_alpha/factors/bar_gru_15m.toml
```

Select cadence with train_scheme.refit_frequency. Calendar windows with validation_lookback support yearly, semiannual, quarterly and monthly refits at the preceding period's final trading close. Existing annual IDs and dates remain unchanged. Other schemes retain their refit rules, including fixed trading-day steps; static configurations still produce one model.

Each child writes its own artifact_dir/window_id/, without predictions or concurrent aggregate-diagnostic writes. A final step aggregates diagnostics only after all children succeed. Use --window-id annual_2020 for a retry; factor resume still validates manifests. Prediction locates the same models with the original configuration and retains sequential state. Ordinary training through scripts/yq.py remains single-task unless splitting is requested.

## Paths and adapters

Public configuration supports `base_data_dir` and optional factor, label and Barra roots. Local `data/` defaults remain unchanged. `YQ_ENGINE_CONFIG` selects an engine configuration unless explicitly overridden.

Keep deployment launchers and organizational configuration outside Git. An ignored project TOML can select an adapter; public code contains no enterprise client, hostnames, credentials or authorized root:

```toml
[execution]
deployment_module = "deployment_package.runner"
module_root = "/absolute/private/module-directory"
deployment_config = "/absolute/private/storage.toml"
```

Deployment scripts own scheduling, resource/IO limits, renewable authentication, failure logs and cleanup. Only code, executables, configuration and credentials may be staged on nodes, never datasets, features or computed results.

## IO contract

Rust exposes `ArtifactBackend` through `artifact_io`: stat/list, random reads, streaming writes, removal, rename and locking. `ReadAt` implements Parquet's chunk reader, preserving footer reads, column projection and filtering; streaming tables and text use the same backend.

Register a backend once at startup; local execution needs no registration. Remote clients are process-reused and IO-limited, without node data-cache scans or full input manifests. DataRequest isolation and PIT/report-type semantics are unchanged.

Python routes tables, calendars, features and models through `output.artifact_io`. Remote tensor assembly stays in RAM under `YQ_TENSOR_MEMORY_BYTES`; excess fails explicitly, never spills to node memmaps. Reusable features/models go to remote storage. Existing local memmap choices remain available.

New table Parquets default to Snappy, without rewriting history. Wide-table updates lock, merge by keys, write a same-backend temporary file and publish atomically. Failed writes leave the previous file intact.

```bash
python scripts/yq.py remove-factor-columns --start-date 20260401 --end-date 20260424 --columns obsolete_factor
```

Column removal uses the same locking/publication contract, protects row keys and does not unregister factors. Profiling reports bytes, opens, directory/status calls and IO timing. Generic counters represent logical calls, not exact NameNode RPCs.
