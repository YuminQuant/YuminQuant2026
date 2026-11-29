# 东北证券等成交额多尺度多窗口因子

`amount_bar_multiwindow` 对应《时间序列重采样与多尺度多窗口信息融合模型》的
多尺度多窗口结构。输入为个股 1 分钟 OHLC、成交量和成交额。

## 派生数据

- 对每股每天累计成交额，按全天成交额的 `k/48` 和 `k/24` 确定两个尺度的
  目标边界。每次选择最近的可用分钟边界，距离相同时取较早边界。每个区间至少
  保留一分钟，最后一根恰好覆盖至收盘。输入要求 240 个有效分钟、正的日成交额。
- 每根 Bar 依次取开、高、低、收，成交量及成交额在所属整分钟内分别求和。
  两个尺度均保留全天成交量及成交额，实际分段成交额会偏离等额目标。
  每日同时生成两个尺度，日志按 48、24 的顺序记录成交额相对偏差的均值和最大值。
- 每个尺度回看 1、3、5、10、20、60 个交易日。OHLC 用当日复权因子，量额取
  `log1p`。六个通道各自用窗口内的均值和标准差规范化。按 Bar 序号等距加时间
  坐标和零基点，每对变量取标准 Lyndon 基的五阶 Logsig。15 对变量每对 80 维，
  每个窗口 1,200 维。模型股票池要求完整 60 日窗口。
- Rust 在滚动窗口中复用每日及五日路径签名和矩统计，按自然交易日历固定五日块，
  用 Chen 乘积拼接。按年提交时会自动读取首个目标日前 59 个交易日，预热日期
  不写出。派生时每日两路只读一遍原始分钟表，路径中间量留在内存。

| 产物 | 相对路径 |
| --- | --- |
| 重采样 OHLCVA，`bar_count` 区分 48／24，`end_minute_index` 从 0 开始 | `data/derived/stock/amount_bar_ohlcva/YYYY/YYYYMMDD.parquet` |
| 两个 `float32` 定长向量，分别按 6 窗口顺序展平 | `data/derived/stock/amount_bar_multiwindow/YYYY/YYYYMMDD.parquet` |
| 年度两尺度权重 | `data/model_workspace/amount_bar_multiwindow/artifacts/annual_YYYY/model.pkl` |
| 预测列 `amount_bar_multiwindow` | `data/factors/stock/daily/YYYY/YYYYMMDD_ml.parquet` |

每个股票日的 Logsig 源特征占 57,600 字节，以上是压缩前的向量净数据量。
例如 4,000 只股票时，每日未压缩约 220 MiB。全量派生前可按小范围实际 Parquet
体积估算存储。Rust 的日路径签名和五日块保留 `float64` 以保持六十日窗口拼接精度。
按 5,000 只股票每个历史日均有数据估算，两尺度路径签名本体约 29 GiB，另有输入
预读与写出缓冲。读入后逐日逐列截面 z-score，默认在 RAM 中以 `float16` 保留标准化
输入，在模型中以 `float32` 运算。可通过 `ram_dtype` 配置保留 `float32` 输入。

## 训练与预测

每个尺度独立训练。六个窗口共用第一层投影，其后的 MLP 各自独立。尺度内用
同一门控网络生成互补掩码，共享表示取平均，窗口特有表示拼接，经线性头得到
每股一个分数。损失为负 Pearson IC、共享表示余弦向 1 对齐和特有表示余弦向 0
对齐三项。温度为 1，两项辅助损失各乘 0.1。每个尺度独立按验证 Pearson IC
早停选权重，最终对两个分数分别按日标准化后在内存中等权平均，只写一列。

沿用项目口径，年度重训、过去 60 个月、57/3 月训练验证划分、固定每 5 日采样、
单种子 42、最多 100 轮、10 轮早停。20 日 VWAP 标签经申万一级行业＋CNE6 SIZE
中性化和截面标准化，使用公共层 21 个交易日标签到期规则。

```powershell
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-amount-bar-multiwindow --asset stock --start-date 20110101 --end-date 20260424 --date-batch-size 120
python -B -u -m yq_ml_alpha factor-train --config ml_alpha/factors/amount_bar_multiwindow.toml
python -B -u -m yq_ml_alpha factor-predict --config ml_alpha/factors/amount_bar_multiwindow.toml
```

派生命令加 `--bars-only true` 时只写 OHLCVA，可以用于检查分钟重采样结果。
