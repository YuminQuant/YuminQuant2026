# ML Alpha 快速入门 / ML Alpha Quickstart

`ml_alpha` 用于训练模型、生成模型信号和发布端到端因子。通过 TOML 选择输入、标签、训练窗口和输出位置。

`ml_alpha` trains models, generates model signals, and publishes end-to-end factors. A TOML configuration specifies inputs, labels, training windows, and output paths.

## 1. 安装 / Install

在仓库根目录用运行任务的 Python 环境安装。按所选配置安装需要的可选依赖，GPU 配置使用与运行节点兼容的后端。

From the repository root, install in the Python environment that will run the job. Install the optional dependencies required by your configuration and use a GPU backend compatible with the execution node.

```bash
python -m pip install -e ./ml_alpha
python -m yq_ml_alpha --help
```

## 2. 选择配置并准备数据 / Choose a configuration and prepare data

| 目标 / Goal | 配置目录 / Config directory | 命令前缀 / Command prefix |
|---|---|---|
| 模型信号 / Model signals | [`models/`](models/) | `model-*` |
| 端到端因子 / End-to-end factors | [`factors/`](factors/) | `factor-*` |

[`factor_registry.toml`](factor_registry.toml) 和 [`model_registry.toml`](model_registry.toml) 保存注册信息。新增端到端因子时登记配置路径和标签，废弃时在注册表标签里加入 `deprecated`。输入、标签收益、训练和输出设置在各自的运行配置里修改。

[`factor_registry.toml`](factor_registry.toml) and [`model_registry.toml`](model_registry.toml) hold registration metadata. Register each new end-to-end factor with its configuration path and tags, and add the `deprecated` tag to retire it. Edit inputs, return labels, training, and output settings in the corresponding runtime configuration.

运行前确认配置里的输入、标签、日期范围和设备。参考[训练工作流](docs/TRAINING_WORKFLOW.md)准备依赖数据和核对训练窗口。下面命令中的 `model.toml` 和 `factor.toml` 是占位文件名，替换成所选配置。

Before running, check the configured inputs, labels, date ranges, and device. Follow the [training workflow](docs/TRAINING_WORKFLOW.md) to prepare dependencies and inspect training windows. Replace the placeholder filenames `model.toml` and `factor.toml` below with the actual configuration names.

## 3. 训练与预测 / Train and predict

模型信号 / Model signals

```bash
python -m yq_ml_alpha model-train --config ml_alpha/models/model.toml
python -m yq_ml_alpha model-predict --config ml_alpha/models/model.toml
```

端到端因子 / End-to-end factors

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml
python -m yq_ml_alpha factor-predict --config ml_alpha/factors/factor.toml
```

训练命令加 `--list-windows` 可先查看窗口计划。已有权重时可直接预测。要一次执行训练和预测，使用 `model-run` 或 `factor-run`。联合预测可在同一条预测命令中重复传入 `--config`，按日合并写出结果。

Add `--list-windows` to a training command to preview its windows. If weights already exist, run prediction directly. Use `model-run` or `factor-run` to train and predict in one command. Repeat `--config` in a prediction command to merge multiple outputs into one write per date.

## 4. 查看产物 / Find outputs

- 权重保存于 `[model].artifact_dir`。Weights are saved under `[model].artifact_dir`.
- 预测结果写入 `[output].root` 配置的目录，以 `[output].id` 作为输出列。股票日频端到端因子写入 `YYYYMMDD_ml.parquet`。Predictions are written under `[output].root` using `[output].id` as the output column. Daily stock end-to-end factors are stored in `YYYYMMDD_ml.parquet`.
