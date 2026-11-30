# Stock model numbering / 股票模型编号

股票模型配置按 `mdl_000001` 至 `mdl_000040` 连续编号。期货分钟模型仍使用
`mdl_100000`，当前配置和登记名称见 [模型注册表](../model_registry.toml)。

| 旧配置编号 | 新配置编号 | 模型 |
| --- | --- | --- |
| `mdl_000027` | `mdl_000025` | 因子时序 CNN |
| `mdl_000028` | `mdl_000026` | 投资者分歧 LightGBM 集成 |
| `mdl_000029` | `mdl_000027` | 样本加权有序回归 NN |
| `mdl_000030` | `mdl_000028` | TimesNet |
| `mdl_000031` | `mdl_000029` | FactorGCL |
| `mdl_000032` | `mdl_000030` | Neural ODE |
| `mdl_000033` | `mdl_000031` | 多任务 MLP（UW） |
| `mdl_000034` | `mdl_000032` | 多任务 MLP（DWA） |
| `mdl_000035` | `mdl_000033` | 分析师共同覆盖 GAT |
| `mdl_000036` | `mdl_000034` | 自身事件 XGBoost |
| `mdl_000037` | `mdl_000035` | 自身及关联公司事件 XGBoost |
| `mdl_000038` | `mdl_000036` | 股票间 Transformer |
| `mdl_000039` | `mdl_000037` | 量价因子 XGBoost＋Optuna |
| `mdl_000040` | `mdl_000038` | 基本面因子 XGBoost＋Optuna |
| `mdl_000043` | `mdl_000039` | DFQ-TRA2 |
| `mdl_000044` | `mdl_000040` | RRL |
| `mdl_000044_logsig` | `mdl_000040_logsig` | 四个 Logsig 因子的 RRL 对照配置 |

改号配置的 `run_id` 和 `alpha_id` 使用新编号。权重继续通过各配置的
`[model].artifact_dir` 读取，目录保留原训练时的编号，已有权重仍按常规清单验证。
例如，量价 XGBoost 用 `models/mdl_000037.toml`，权重仍位于
`data/model_workspace/mdl_000039/rolling60m_5d_vwap5d/artifacts/`。

改号模型的预测按日合并到 `data/models/stock_v2/YYYY/YYYYMMDD.parquet`，列名采用新编号。
旧 `data/models/YYYY/YYYYMMDD.parquet` 中的历史分数仍须按旧编号解释。首次用新编号回测时，
指定 `--factor-root data/models/stock_v2` 读新预测，并用
`--output-dir data/backtest/stock/model_stock_v2` 存回测结果，以免与旧编号结果混用。
在 HDFS 上使用相同的项目相对路径。
