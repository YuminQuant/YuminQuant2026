# ML Alpha Training Workflow

Run these commands from the repository root. See the [ML Alpha quickstart](../README.md) for installation and prediction. Replace the example TOML filenames, label IDs, and window IDs with your actual values.

## Prepare configuration and data

| Section | What to check |
| --- | --- |
| `[features]`, `[features.params]` | Input paths, columns, and history length |
| `[label]`, `[[label.auxiliary]]` | Primary and auxiliary label IDs, coverage, and maturity |
| `[dates]`, `[train_scheme]`, `[sample]` | Date ranges, refit frequency, validation split, and sampling interval |
| `[universe]`, `[filters]` | Stock or instrument universe and filters |
| `[model]`, `[model.params]` | Device, training parameters, and artifact directory |

Prepare the calendar, market data, labels, and required derived inputs. Input history must cover the lookback before the first sample. Market data for forward-return labels must extend through the last label's maturity. After listing the registered labels, check the dates and columns in the stored files.

The commands below use daily stock labels as an example. See the [Factor Engine guide](../../factor_engine/README.md) for data derivation commands.

```bash
python scripts/yq.py label-list --asset stock --frequency daily
python scripts/yq.py label-run --asset stock --frequency daily --start-date 20110104 --end-date 20251231 --labels LABEL_ID
```

## Inspect training windows

Fixed training uses `type = "static"`. Rolling training follows the configured train, validation, and prediction windows. If the prediction range defines the refit calendar, keep it in the configuration for training-only runs too.

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml --list-windows
python -m yq_ml_alpha model-train --config ml_alpha/models/model.toml --list-windows
```

Check window IDs, validation splits, and label maturity. For example, a 10-day return from T+1 to T+11 matures 11 trading sessions after its sample date. The shared planner excludes immature labels at the validation and prediction boundaries. The sampling interval can move the actual final cross-section earlier.

## Train and rerun

Use `factor-train` for end-to-end factors and `model-train` for model signals. By default the command runs the configured training plan. Use `--window-id` to select a window. For end-to-end factors, `--resume` validates existing artifact manifests and skips matching windows.

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml
python -m yq_ml_alpha model-train --config ml_alpha/models/model.toml
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml --window-id WINDOW_ID --resume
```

## Train multiple configurations

Repeat `--config` to plan training across configurations. Training normally splits by configuration and window. Configurations that depend on previous windows run sequentially. Set concurrency and per-task threads in the [execution configuration](../execution.example.toml). The deployment adapter defines cluster resources, HDFS paths, and data-production dependencies.

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/a.toml --config ml_alpha/factors/b.toml --execution-config ml_alpha/execution.example.toml --list-tasks
python -m yq_ml_alpha factor-train --config ml_alpha/factors/a.toml --config ml_alpha/factors/b.toml --execution-config ml_alpha/execution.example.toml --task-id TASK_ID
```

## Check weights and diagnostics

Review window dates, loaded rows, and elapsed times in the training logs. Implementations with diagnostic support can log per-epoch metrics through `[diagnostics]`. Once all windows finish, collect the available diagnostics. Recheck the plan and artifact directory after changing the data version, labels, or window rules.

```text
<artifact_dir>/<window_id>/model.pkl
<artifact_dir>/<window_id>/model.manifest.json
```

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml --aggregate-diagnostics-only
```

`[model].artifact_dir` sets the artifact directory. Predict with the same configuration and a matching manifest. See the [quickstart](../README.md) for commands.
