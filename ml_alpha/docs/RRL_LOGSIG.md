# 东北证券 Logsig-Alpha 价格分支与 RRL

参考东北证券《强化学习与基于 RRL 的因子合成方法》第 3 章。

## 四路 Logsig 派生

`derive-logsig-price` 默认输出 `v`、`c`、`oc` 和 `hl` 四路，可用
`--variant v|c|oc|hl` 只生产指定分支。默认跳过已存在文件，只读取待写出
日期所需的输入和预热数据。旧 `derive-logsig` 命令仍可单独生产 `v`。

`v` 沿用原始 1 分钟成交量聚合和 10 阶 Logsig 计算，写入
`data/derived/stock/logsig_v`。三路价格从已有 5 分钟 OHLC 和日频复权因子读取。同一交易日的 OHLC
只读一次，完整股票日要求 48 根五分钟 Bar，每根包含 5 条分钟记录。
三个分支共用过去 20 个交易日及跨日增量。所有价格乘当日复权因子，再除以
窗口末日最后一根 Bar 的复权收盘价。对两个坐标统一缩放，等价于在投影前按阶缩放
签名。派生在内存中复用单日签名和按交易日历对齐的完整 5 日块，
块内包含跨日增量，窗口组装时仅补两端及段与段之间的增量。

| 因子 | 二维路径 | 派生目录 |
| --- | --- | --- |
| `logsig_alpha_v` | 对数成交量 lead–lag | `data/derived/stock/logsig_v` |
| `logsig_alpha_c` | 收盘价 lead–lag，先推进 lead | `data/derived/stock/logsig_c` |
| `logsig_alpha_oc` | 开盘价、收盘价 | `data/derived/stock/logsig_oc` |
| `logsig_alpha_hl` | 最高价、最低价 | `data/derived/stock/logsig_hl` |

双变量分支直接构造二维路径，未额外做 lead–lag。每个分支输出 10 阶 Lyndon
坐标 226 列，按年、日原子写出。年度作业自动读前 19 个交易日作为预热。
三个配置沿用 `logsig_alpha_v` 的正交 MLP、年度 57/3 个月划分、每 5 个交易日
采样、5 日 VWAP 标签和种子 42，分别保存权重，预测每天各写一列正式 ML 因子。
这是项目训练口径，原文使用 20 日收益、3 年训练加 1 年验证与三种子集成。

```powershell
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-logsig-price --asset stock --start-date 20110101 --end-date 20260424 --date-batch-size 120
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-logsig-price --asset stock --start-date 20110101 --end-date 20260424 --date-batch-size 120 --variant v
python -B -u -m yq_ml_alpha factor-train --config ml_alpha/factors/logsig_alpha_c.toml
python -B -u -m yq_ml_alpha factor-predict --config ml_alpha/factors/logsig_alpha_c.toml --config ml_alpha/factors/logsig_alpha_oc.toml --config ml_alpha/factors/logsig_alpha_hl.toml
```

三路训练各用对应 TOML。因子权重在 `data/model_workspace/<factor>/artifacts/annual_YYYY/`，
输出列位于 `data/factors/stock/daily/YYYY/YYYYMMDD_ml.parquet`。

## RRL 因子合成

`mdl_000040.toml` 默认选取有效正式手工与 ML 因子，按日期和股票外连接。
显式四列对照配置 `mdl_000040_logsig.toml` 使用独立的权重目录和信号列。
全因子的列顺序随权重保存，预测按该窗口的训练清单读取。
所有输入按交易日 MAD5 缩尾、截面标准化，统计仅使用有效观测。
每只股票按其有效列的权重和重新归一，完全缺失的股票输出空值。

每因子状态包括最近已成熟的 20 日与 10 日 RankIC，以及最近 20 个交易日内
按 5 日间隔取得的已成熟 5 日 RankIC 的均值除以标准差。统计不可用时值填零，
同时提供缺失标记。对 T 日决策，三个状态期限最晚的因子截面分别是
T−21、T−11、T−6。因子与收益在各列有效股票上做配对 Spearman 排名。

GRU 为每条 12 步轨迹重新从零初始化，每步间隔 20 个交易日。策略头为
线性层加 Softmax，输出全市场共用的因子权重。训练轨迹终点每 5 个交易日采样，
每轮遍历全部完整训练轨迹。标签为 20 日 VWAP。训练使用线性分桶的可微秩近似，
最大化终点 IC + 0.1 × 轨迹 ICIR − 0.1 × 权重与等权的均方差。
验证使用精确 RankIC，对验证期内终点计算均值及 ICIR，并按同一权重选权重文件。
训练窗口为过去 60 个月（57 个月训练、末 3 个月验证），季度重训。
预测每天回看同样的 12 步，使用最后的权重，无需前一预测任务的模型状态。

计算状态所需的历史截面与 IC 在任务内复用，无磁盘预处理缓存。监督训练截面只向
训练设备搬运一次。运行 RRL 需要 PyTorch 和 SciPy 1.10+，可安装 `ml_alpha[rrl]`。

```powershell
python -B -u -m yq_ml_alpha model-train --config ml_alpha/models/mdl_000040.toml
python -B -u -m yq_ml_alpha model-predict --config ml_alpha/models/mdl_000040.toml
```

权重按季度写入 `data/model_workspace/mdl_000044/artifacts/` 下的窗口目录。
信号走公共模型写出入口，落在 `data/models/stock_v2/YYYY/YYYYMMDD.parquet`。
