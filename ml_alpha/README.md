# ML Alpha / 机器学习 Alpha

`ml_alpha` 使用 Python 机器学习框架训练和推理模型信号、端到端正式因子。支持因子表、bar 序列、派生特征及部分图/文本特征；具体输入和训练窗口由 TOML 配置决定。

`ml_alpha` trains and serves model signals and end-to-end formal factors using Python ML frameworks. Inputs include factor tables, bar sequences, derived features and selected graph/text features. TOML configurations define inputs and training windows.

## 配置层次 / Configuration layers

本地文件读写串行。HDFS 读写各最多 50 并发，共用每进程每秒 1,000 次客户端文件操作的限流。远程按有界队列读写独立文件，按日期顺序更新状态和组装样本；日频宽表同一目标仍使用文件锁和原子发布。

Local file I/O is serial. HDFS allows up to 50 reads and 50 writes, sharing a per-process rate of 1,000 client file operations per second. Bounded queues handle independent remote files while state updates and sample assembly remain date ordered. Daily wide tables retain per-file locks and atomic publication.

The deployment adapter controls remote concurrency and pacing. On xz336 the settings are 50 workers and 1,000 filesystem operations per second. Local reads run serially on the caller thread. Remote workers read independent files, and the caller updates caches and assembles samples in date order. Nested reads run inline. Remote daily output shares the worker queue.

公共日截面缓存按需载入 RAM，默认跨训练、验证和 epoch 保留预处理结果。缓存命中的日期直接从内存读取。缓存与当前张量、标签和运行时共同占用任务内存。

公共联合预测按配置复用已声明 `prediction_inputs_readonly` 的 DatasetBuilder，历史截面RAM缓存因此能跨预测批次保留，结束或异常退出时统一释放。未声明输入只读的模型继续按原来的每批生命周期执行。缓存按 Dataset 生命周期释放。

一次联合预测调用内，`__all__` 的物理因子列仅按输入根路径、日期上限扫描一次；缓存的是有序列名，各模型独立应用排除规则，下次调用重新扫描。此缓存不会保存矩阵或写磁盘。日志分别报告数据集初始化、输入加载、推理和合并写出耗时，写出进度使用已完成交易日数；历史缓存日志可核对跨批次加载/淘汰量。

| 目录 / Directory | 用途 / Purpose |
|---|---|
| `models/*.toml` | 模型实验与组合信号 / Model experiments and combined signals |
| `factors/*.toml` | 注册为正式因子的端到端模型 / End-to-end models registered as formal factors |
| `model_registry.toml` | 模型标识与配置目录 / Model identifiers and configurations |
| `docs/` | 模型结构、研究口径和开发规范 / Architectures, methodology and development contracts |

正式因子的文件名、factor_id 和输出列使用一致的语义名称；模型编号不等同于正式因子名。支持传统回归/分类、树模型、序列神经网络及图模型，是否可运行取决于对应依赖和数据。

Formal factor filenames, IDs and output columns use matching semantic names. Model IDs are separate from formal factor names. Implementations cover regression/classification, tree ensembles, sequence networks and graph models; each requires its own dependencies and data.

`analyst_coverage_gat_40d` 使用原始行情派生的40日反转、换手率和波动率，
结合分析师共同覆盖GAT生成单列正式因子；见 [Raw 40-day coverage GAT](docs/ANALYST_COVERAGE_GAT_40D.md)。

`mdl_000035` 为华泰分析师共同覆盖 GAT：季度二值关系图与单日正式因子输入，
单层注意力加独立残差投影输出一个分数。
数据派生、网络和 CLI 见 [Analyst coverage GAT / 分析师共同覆盖](docs/ANALYST_COVERAGE_GAT.md)。

`mdl_000036` / `mdl_000037` 为华泰事件XGBoost分类模型，分别使用自身28类事件，
以及自身事件加Top3共同覆盖公司的事件；完整事件源尚待接入。
输入协议、派生和CLI见 [Analyst events / 关联事件模型](docs/ANALYST_EVENTS.md)。

`mdl_000038` 为华泰股票间Transformer：以当日股票为token，对完整股票截面做注意力，
10／20日双任务采用DWA训练后等权输出。与现有单股票时间轴的`rawbar_transformer`独立，
详见 [Stock Transformer / 股票间注意力](docs/HUATAI_STOCK_TRANSFORMER.md)。

`mdl_000033` / `mdl_000034` 为华泰多任务因子合成 MLP，分别采用 UW / DWA 损失加权，
共享网络同时预测 10/20 日收益排序，再等权输出单分数。
结构、双标签到期隔离和 CLI 见 [Multi-task learning / 多任务学习](docs/HUATAI_MULTITASK.md)。

华泰多频率 GRU 系列包含 `bar_gru_15m`、`bar_gru_attention_15m`、
`multi_bar_gru_daily_15m` 和 `residual_multi_bar_gru`；输入、网络、统一训练口径
及命令见 [研报对齐说明 / Report alignment](docs/BAR_GRU_REPORT_ALIGNMENT.md)。

`rawbar_elstm` 为东北证券指数门控 eLSTM 量价端到端因子，使用 60 日日线量价和公共 rawbar 预处理，
以逐日 Pearson IC 训练单层 64 维 eLSTM，详见 [eLSTM](docs/RAWBAR_ELSTM.md)。

`logsigrnn_week` 为东北证券多变量Logsig-RNN：21日5分钟量价路径分段提取4阶log-signature，
双层LSTM输出单个分数。需先用Rust `derive-logsigrnn` 派生日特征，详见 [Logsig-RNN](docs/LOGSIGRNN_WEEK.md)。


`adwm_model3_daily` 是东方证券 ADWM Model3 端到端因子，以基本面和 CNE6 构造弱 alpha 与风险暴露，再按个股状态动态加权。详见 [ADWM Model3](docs/ADWM_MODEL3.md)。

`diversify_daily` 是东方证券 DFQ-Diversify 的日线版，使用 30 日量价历史做自监督领域划分和收益对抗解耦。详见 [DFQ-Diversify](docs/DIVERSIFY_DAILY.md)。

编号模型 mdl_000001–mdl_000038 统一采用近60个月滚动窗口（前57个月训练、后3个月验证）、每季度重训、5日截面采样和10日VWAP主标签。2016年起训练，2021年起预测；神经网络股票编码块为5000。mdl_000033/034/038保留20日辅助任务。因子输入默认包含有效手工和ML因子，排除deprecated及自身输出；公共读取按股票键outer合并，既有股票池筛选和完整历史要求继续生效。权重存入各模型的 rolling60m_5d_vwap10d/artifacts，避免混用旧方案。
mdl_000039 是量价专用 XGBoost＋Optuna：手工量价及量价端到端因子，5日采样、5日VWAP标签；mdl_000040 是基本面专用版本：排除分析师、事件及模型生成输入，20日采样、20日VWAP标签。两者均采用季度更新和近60个月57/3划分，其他搜索参数沿用 mdl_000021。
`factor_vae_daily`、`factor_vae_pro_daily` 和 `hist_daily` 使用与 `diversify_daily` 相同的 19 项日线量价特征。HIST 额外使用主营业务概念和当日市值。详见 [FactorVAE](docs/FACTOR_VAE.md) 和 [DFQ-HIST](docs/DFQ_HIST.md)。

`mdl_000043` 是 [DFQ-TRA tra2](docs/DFQ_TRA.md) 因子合成模型。正式因子和 CNE6 两路独立训练，输出等权平均。
因子范围由公共读取层的 features.params.include_tags_any / exclude_tags_any 控制；前者任一标签匹配即可，后者及 deprecated/模型自身排除优先，include_model_generated 仍独立生效。启用标签筛选时必须有因子元数据；权重 manifest 记录实际输入列。

## 安装 / Installation

从仓库根目录安装，按所选配置选择 extras。GPU/CUDA/OpenCL 与模型库版本需要匹配，不要求所有机器采用同一个个人环境。

Install from the repository root and choose extras for the selected configuration. GPU/CUDA/OpenCL and library versions must be compatible; no particular personal machine environment is required.

```bash
python -m pip install -e "./ml_alpha"
python -m pip install -e "./ml_alpha[ml,xgb,torch,optuna]"
```

第二条会安装较多可选依赖，可仅选所需组合。安装后从仓库根目录运行以下示例，并检查 TOML 中的数据路径、训练/验证/预测日期和设备设置。

The second command installs several optional dependencies; select only what you need. Run examples from the repository root after checking data paths, train/validation/prediction dates and device settings in the TOML.

## 常用命令 / Common commands

量价系列17份正式因子配置现采用年度重训、近60个月57/3划分、5日采样与5000股票编码块；
标签成熟、筹码年度分片和独立产物目录见[量价滚动训练](docs/PRICE_FACTOR_ROLLING.md)。

`lsg_alpha` 为西南证券LSG完整双分支因子，输入本地9项CNE6一级暴露和7项量价，不含EMA/MACD技术指标；沿用年度60个月57/3训练口径，无需派生数据。结构、归一化和CLI见 [LSG](docs/LSG.md)。

`dtan_alpha` 复用同一16维输入协议，使用40日Transformer和输出/潜空间两个WGAN-GP Critic；潜特征库仅在训练集构造，预测只用生成器。口径、记忆库版本规则和CLI见 [DTAN](docs/DTAN.md)。

```bash
python -m yq_ml_alpha --help
python scripts/yq.py model-train --config ml_alpha/models/mdl_000001.toml
python scripts/yq.py model-predict --config ml_alpha/models/mdl_000001.toml
python scripts/yq.py factor-train --config ml_alpha/factors/bar_gru_15m.toml
python scripts/train_models.py factor-train --config ml_alpha/factors/bar_gru_15m.toml --dry-run
python scripts/yq.py factor-predict --config ml_alpha/factors/bar_gru_15m.toml
python -m yq_ml_alpha factor-metadata
```

`model-run` / `factor-run` 连续执行训练与预测。派生数据统一由 Rust `derive-*` 命令生产，Python 只读取产物；Python 派生计算入口和样本导出功能已移除，旧配置中的样本导出字段会被拒绝。不要批量盲跑示例配置：不同配置可能依赖尚未生成的派生数据或标签。

`model-run` / `factor-run` combine training and inference. Rust `derive-*` commands produce derived datasets; Python only reads the outputs. Python derived-data computation and sample export have been removed, and legacy sample-export settings are rejected. Do not run all example configurations blindly: some require derived inputs or labels that have not been generated.

### 期货分钟模型

`mdl_100000` 使用 `minute_factor_frame` 读取分日的期货因子和标签，并按
`trade_date, trade_time, ts_code` 一对一对齐。57 个月训练段和 3 个月验证段
均每 5 个交易日取一天，保留采样日的分钟样本。GPU XGBoost 使用 Optuna
在前 57 个月训练，在后 3 个月按验证 MSE 选参，随后合并两段重拟合。
每半年更新，逐日输出下一个半年的分钟预测。搜索空间沿用 `mdl_000021`，
最多 20 次试验，连续 5 次未达到 0.01% 的相对改善时结束搜索。
输出位于 `data/models/future/minute_1m/YYYY/YYYYMMDD.parquet`，可以将
`data/models` 作为期货分钟回测的 `--factor-root`，通过 `--factors mdl_100000` 选择。

期货分钟配置默认启用 `[filters].future_liquidity_enabled`，使用
`future_pool_id = "liquidity_001"`。训练、验证和预测按交易日读取年度池表
`data/future_data/basic/mapping_pool/<pool_id>/YYYY.parquet`，用
`mapping_ts_code` 匹配当日实际合约。整日缺池数据时停止并报告日期。

`[preprocess].future_sector_ic_align` 默认关闭。开启后，每个训练窗口从
`future_sector_ic_summary_root` 下各因子的 `summary.parquet` 读取训练日的
板块 Pearson IC，按日平均后翻转负方向。模型清单保存该窗口的方向表和
板块映射，验证和预测使用同一份方向。摘要的标签、流动性池和训练日期须匹配。
板块映射使用仓库的 `factor_engine/docs/FUTURE_SECTORS.md`。
只打包 Python 源码的远程作业可将该文档发布到数据目录，并将
`[preprocess].future_sector_map` 设为相对 `data_root` 的路径。
`future_sector_ic_summary_root` 也相对于 `data_root`，默认为
`backtest/future/minute_1m`。

部署启动器需注册 HDFS 后端并设置 `YQ_STORAGE_BACKEND=hdfs`，将逻辑
`data/factors/future/minute_1m` 和 `data/label/future/minute_1m` 映射到 HDFS。
`features.params.require_hdfs = true` 会在输入路径未被接管时报错。复用
`minute_factor_frame` 的其他配置可以用同一读取接口访问本地分区。

```bash
python scripts/yq.py model-train --config ml_alpha/models/mdl_100000.toml --list-windows
python scripts/yq.py model-train --config ml_alpha/models/mdl_100000.toml --window-id semiannual_2025_H1
python scripts/yq.py model-train --config ml_alpha/models/mdl_100000.toml
python scripts/yq.py model-predict --config ml_alpha/models/mdl_100000.toml
```

刷新 Rust 与 ML metadata 可使用 `factor-metadata-all`；ML 因子保留独立 metadata 来源，不应手工修改合并表来注册模型。
Use `factor-metadata-all` to refresh Rust and ML metadata. ML factors maintain their own metadata source; do not manually register models by editing the merged table.

## 输出与复用 / Outputs and reuse

多模型训练支持按原始 refit 窗口独立调度；联合预测支持不同窗口，兼容输入共享、
有界分数缓冲及每日多列一次写出。本地默认串行，可通过独立执行 TOML 开启并发。
详见[多模型执行](docs/MULTI_MODEL_EXECUTION.md)，执行示例为 `execution.example.toml`。

Multi-model fits can run as independent original refit windows. Grouped prediction
supports different windows, compatible input sharing, shared score buffers and
one multi-column daily write. Local defaults are serial; a separate execution TOML
controls concurrency. See [multi-model execution](docs/MULTI_MODEL_EXECUTION.md).

统一入口在正式 ML 因子生产前刷新一次 metadata；原模块命令保留。普通训练入口默认单任务；scripts/train_models.py 按配置中的模型窗口拆成独立任务，本机顺序执行，部署调度器可并发。带 validation_lookback 的窗口支持年度、半年度、季度、月度更新；窗口 ID、标签清洗和模型路径保持一致。远程张量在内存中组装。详见[统一计算与存储](../factor_engine/docs/ARTIFACT_STORAGE.md)。
The unified entrypoint refreshes metadata once before ML factor production; module commands remain available. Ordinary training remains single-task. scripts/train_models.py creates one task per configured model window, sequential locally or concurrent through deployment scheduling. Calendar windows with validation_lookback support annual, semiannual, quarterly and monthly refits while retaining window IDs, label purging and artifact paths. Remote tensors are assembled in memory. See [execution and storage](../factor_engine/docs/ARTIFACT_STORAGE.md).

- 模型信号通常写入 `data/models/{year}/{date}.parquet`；ML 正式因子写入 `data/factors/stock/daily/{year}/{date}_ml.parquet`，手工因子保留 `{date}.parquet`。公共读取、并发及旧文件迁移见 [双文件存储](docs/FACTOR_FILE_PARTITIONS.md)。
  Model signals normally go to `data/models`; formal factors go to the daily factor library.
- 模型、manifest 和特征缓存由配置的 `data/model_workspace/` 子目录管理。预测复用已训练模型，并检查配置/特征身份。
  Model artifacts, manifests and feature caches live in configured workspace directories. Inference reuses trained artifacts with identity checks.
- 避免独立预测进程同时修改同一批日文件；先确认写入协调机制。标准入口默认本地存储。
  Avoid independent prediction processes writing the same daily files without coordination. Standard entrypoints use local storage.

## 研究与资源边界 / Research and resource boundaries

Parquet 输入通过统一存储接口直接读取，本机与远程使用相同的按列读取逻辑。日表的 schema 和数据共用一次受控打开；可选缺失列仍填空，IO 或损坏文件错误不会退回全列读取。进程内 LRU 仅缓存原始 Arrow 表和 footer，不缓存预处理结果或模型输出，也不写节点磁盘缓存。

Parquet inputs use the same projected reader through the storage backend locally and remotely. Daily schema checks and data reads share one managed file handle. Optional missing columns remain null; IO/corruption errors never trigger a full-column fallback. The process-local LRU stores only source Arrow tables and footers, not transformed samples or predictions, and never spills to node disk.

Parquet 表和元数据缓存保留至失效或 Dataset 关闭，不设置内存或条目数量上限。

Parquet tables and metadata are retained until invalidation or dataset closure, with no memory or entry-count budget.

训练与验证必须遵守标签成熟时间；固定训练、滚动训练及验证划分不是全项目统一常量，以配置和专题说明为准。按行划分验证集不保证时间隔离，不能把它当作严格样本外检验。

Training and validation must respect label maturity. Fixed/rolling training and validation splits are configuration-specific. Row-based validation does not guarantee temporal separation and is not a strict out-of-sample test.

先小范围物化和训练，再调整 batch、缓存与设备参数；更新特征数值口径时应重新生成一致的数据并重训，不能混用旧模型和新特征。

Start with small materialization/training runs before tuning batches, caches and devices. Changed feature definitions require consistent regeneration and retraining rather than mixing old models with new inputs.

## 专题文档 / Guides

- [开发流程 / Development workflow](docs/DEVELOPMENT_README.md) · [性能工作流 / Performance workflow](docs/PERFORMANCE_WORKFLOW.md)
- [传统模型基线 / Classical baselines](docs/HUATAI_BASELINES.md)
- [Bar GRU](docs/BAR_GRU_REPORT_ALIGNMENT.md) · [Raw-bar models](docs/RAWBAR_ALPHA.md) · [ResNet-GRU](docs/RESNET_GRU.md)
- [多变量 GRU / Multivariate GRU](docs/MULTIVARIATE_GRU.md) · [RESTCN / Transformer](docs/RAWBAR_TEMPORAL.md)
- [FactorVAE](docs/FACTOR_VAE.md) · [图与序列模型 / Graph and temporal models](docs/GRAPH_TEMPORAL.md)
- [FactorGCL](docs/DFQ_FACTOR_GCL.md) · [TimesNet](docs/DFQ_TIMESNET.md) · [Neural ODE](docs/DFQ_NEURAL_ODE.md)
- [研报情绪 / Report sentiment](docs/REPORT_SENTIMENT.md)
- [回测与分析 / Backtest analysis](../analysis_tools/README.md)

验证脚本、测试数据和本机安装记录不属于 README 或版本库内容。
Keep validation scripts, fixtures and machine-specific installation logs out of README overviews and version control.

批量与 I/O 使用统一规则。远端输入和宽表落盘各 50 并发，读取每秒 1,000 次。已移除分钟 4 文件窗口、内存预算、分数缓冲预算、模型驻留数量上限和缓存淘汰上限。旧 TOML 的预算字段已删除。

Remote input and wide-table output use independent 50-worker pools, with 1,000 read operations per second. Minute file windows, RAM budgets, score limits, model-residency limits and cache eviction limits are removed from code and TOML configurations.
