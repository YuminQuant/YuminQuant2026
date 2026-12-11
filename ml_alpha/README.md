# ML Alpha Quickstart

`ml_alpha` trains models, generates model signals, and publishes end-to-end factors. A TOML configuration specifies inputs, labels, training windows, and output paths.

## 1. Install

From the repository root, install in the Python environment that will run the job. Install the optional dependencies required by your configuration and use a GPU backend compatible with the execution node.

```bash
python -m pip install -e ./ml_alpha
python -m yq_ml_alpha --help
```

## 2. Choose a configuration and prepare data

| Goal | Config directory | Command prefix |
|---|---|---|
| Model signals | [`models/`](models/) | `model-*` |
| End-to-end factors | [`factors/`](factors/) | `factor-*` |

[`factor_registry.toml`](factor_registry.toml) and [`model_registry.toml`](model_registry.toml) hold registration metadata. Register each new end-to-end factor with its configuration path and tags, and add the `deprecated` tag to retire it. Edit inputs, return labels, training, and output settings in the corresponding runtime configuration.

Before running, check the configured inputs, labels, date ranges, and device. Follow the [training workflow](docs/TRAINING_WORKFLOW.md) to prepare dependencies and inspect training windows. Replace the placeholder filenames `model.toml` and `factor.toml` below with the actual configuration names.

## 3. Train and predict

Model signals

```bash
python -m yq_ml_alpha model-train --config ml_alpha/models/model.toml
python -m yq_ml_alpha model-predict --config ml_alpha/models/model.toml
```

End-to-end factors

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml
python -m yq_ml_alpha factor-predict --config ml_alpha/factors/factor.toml
```

Add `--list-windows` to a training command to preview its windows. If weights already exist, run prediction directly. Use `model-run` or `factor-run` to train and predict in one command. Repeat `--config` in a prediction command to merge multiple outputs into one write per date.

## 4. Find outputs

- Weights are saved under `[model].artifact_dir`.
- Predictions are written under `[output].root` using `[output].id` as the output column. Daily stock end-to-end factors are stored in `YYYYMMDD_ml.parquet`.
