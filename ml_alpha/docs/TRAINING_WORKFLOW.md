# ML Alpha 训练工作流 / ML Alpha Training Workflow

从仓库根目录执行命令。安装和预测入口见 [ML Alpha 快速入门](../README.md)。下文的 TOML 文件名、标签 ID 和窗口 ID 均为占位示例。

Run these commands from the repository root. See the [ML Alpha quickstart](../README.md) for installation and prediction. Replace the example TOML filenames, label IDs, and window IDs with your actual values.

## 1. 准备配置与数据 / Prepare configuration and data

| 配置项 / Section | 训练前检查 / What to check |
| --- | --- |
| `[features]`、`[features.params]` | 输入路径、列和历史长度 / Input paths, columns, and history length |
| `[label]`、`[[label.auxiliary]]` | 主标签和辅助标签的 ID、覆盖日期及到期日 / Primary and auxiliary label IDs, coverage, and maturity |
| `[dates]`、`[train_scheme]`、`[sample]` | 日期范围、重训频率、验证划分和采样间隔 / Date ranges, refit frequency, validation split, and sampling interval |
| `[universe]`、`[filters]` | 股票池或品种池及筛选条件 / Stock or instrument universe and filters |
| `[model]`、`[model.params]` | 运行设备、训练参数和权重目录 / Device, training parameters, and artifact directory |

准备交易日历、行情、标签和配置所需的派生数据。历史输入要覆盖第一个样本日前的回看区间。收益标签所需的行情还要延伸到最后一个样本的标签到期日。查看标签清单后，核对存储文件的实际日期和列。

Prepare the calendar, market data, labels, and required derived inputs. Input history must cover the lookback before the first sample. Market data for forward-return labels must extend through the last label's maturity. After listing the registered labels, check the dates and columns in the stored files.

下面以股票日频标签为例。派生数据的入口见 [Factor Engine 使用说明](../../factor_engine/README.md)。

The commands below use daily stock labels as an example. See the [Factor Engine guide](../../factor_engine/README.md) for data derivation commands.

```bash
python scripts/yq.py label-list --asset stock --frequency daily
python scripts/yq.py label-run --asset stock --frequency daily --start-date 20110104 --end-date 20251231 --labels LABEL_ID
```

## 2. 核对训练窗口 / Inspect training windows

固定训练使用 `type = "static"`。滚动训练按配置划定训练、验证和预测窗口。以预测区间确定重训周期的配置，即使只执行训练，也要保留预测日期。

Fixed training uses `type = "static"`. Rolling training follows the configured train, validation, and prediction windows. If the prediction range defines the refit calendar, keep it in the configuration for training-only runs too.

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml --list-windows
python -m yq_ml_alpha model-train --config ml_alpha/models/model.toml --list-windows
```

检查窗口 ID、验证划分和标签到期边界。例如 T+1 到 T+11 的 10 日收益在样本日后第 11 个交易日到期。公共窗口规划在验证和预测边界隔离未到期标签，采样后的实际最后一个截面可能更早。

Check window IDs, validation splits, and label maturity. For example, a 10-day return from T+1 to T+11 matures 11 trading sessions after its sample date. The shared planner excludes immature labels at the validation and prediction boundaries. The sampling interval can move the actual final cross-section earlier.

## 3. 训练与补跑 / Train and rerun

端到端因子使用 `factor-train`，模型信号使用 `model-train`。默认执行配置中的训练计划。指定 `--window-id` 可以只跑选中的窗口。端到端因子的 `--resume` 校验已有权重清单并跳过匹配窗口。

Use `factor-train` for end-to-end factors and `model-train` for model signals. By default the command runs the configured training plan. Use `--window-id` to select a window. For end-to-end factors, `--resume` validates existing artifact manifests and skips matching windows.

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml
python -m yq_ml_alpha model-train --config ml_alpha/models/model.toml
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml --window-id WINDOW_ID --resume
```

## 4. 多配置训练 / Train multiple configurations

用重复的 `--config` 规划多份配置。训练通常按配置和窗口拆分。有前序窗口依赖的配置按顺序执行。并发和单任务线程数在 [执行配置](../execution.example.toml) 中设置。集群资源、HDFS 路径和数据生产依赖由部署适配器配置。

Repeat `--config` to plan training across configurations. Training normally splits by configuration and window. Configurations that depend on previous windows run sequentially. Set concurrency and per-task threads in the [execution configuration](../execution.example.toml). The deployment adapter defines cluster resources, HDFS paths, and data-production dependencies.

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/a.toml --config ml_alpha/factors/b.toml --execution-config ml_alpha/execution.example.toml --list-tasks
python -m yq_ml_alpha factor-train --config ml_alpha/factors/a.toml --config ml_alpha/factors/b.toml --execution-config ml_alpha/execution.example.toml --task-id TASK_ID
```

## 5. 核对权重与诊断 / Check weights and diagnostics

检查训练日志里的窗口、加载行数和耗时。支持训练诊断的实现可通过 `[diagnostics]` 记录逐轮指标。分窗训练全部结束后，可汇总已有诊断。更换数据版本、标签或窗口规则时，重新核对训练计划与产物目录。

Review window dates, loaded rows, and elapsed times in the training logs. Implementations with diagnostic support can log per-epoch metrics through `[diagnostics]`. Once all windows finish, collect the available diagnostics. Recheck the plan and artifact directory after changing the data version, labels, or window rules.

```text
<artifact_dir>/<window_id>/model.pkl
<artifact_dir>/<window_id>/model.manifest.json
```

```bash
python -m yq_ml_alpha factor-train --config ml_alpha/factors/factor.toml --aggregate-diagnostics-only
```

权重目录由 `[model].artifact_dir` 指定。预测用同一份配置和匹配的权重清单，命令见[快速入门](../README.md)。

`[model].artifact_dir` sets the artifact directory. Predict with the same configuration and a matching manifest. See the [quickstart](../README.md) for commands.
