# 东北证券等成交额多窗口因子

`amount_bar_multiwindow` 对应《时间序列重采样与多尺度多窗口信息融合模型》的
多窗口特征解耦结构。输入为个股 1 分钟 OHLC、成交量和成交额，每天采样 48 根。

## 派生数据

- 对每股每天累计成交额，按全天成交额的 `k/48` 确定目标边界。
  每次选择最近的可用分钟边界，距离相同时取较早候选边界。每个区间至少
  保留一分钟，最后一根恰好覆盖至收盘。输入要求 240 个有效分钟、正的日成交额。
- 每根 Bar 依次取开、高、低、收，成交量及成交额在所属整分钟内分别求和。
  保留全天成交量及成交额。日志记录实际分段成交额相对等额目标的平均和最大偏差。
- 回看 10、20、40 个交易日。OHLC 用当日复权因子，量额取
  `log1p`。六个通道各自用窗口内的均值和标准差规范化。按 Bar 序号等距加时间
  坐标和零基点，每对变量取标准 Lyndon 基的五阶 Logsig。15 对变量每对 80 维，
  每个窗口 1,200 维。模型股票池要求完整 40 日窗口。
- Rust 在滚动窗口中复用每日及五日路径签名和矩统计，按自然交易日历固定五日块，
  用 Chen 乘积拼接。按年提交时会自动读取首个目标日前 39 个交易日，预热日期
  不写出。已有同版本 OHLCVA 时直接复用，包括预热日期。首次生成或显式覆盖时
  才从原始分钟表重采样，路径中间量留在内存。

| 产物 | 相对路径 |
| --- | --- |
| 48 根重采样 OHLCVA，`bar_count` 为 48，`end_minute_index` 从 0 开始 | `data/derived/stock/amount_bar_ohlcva/v2/YYYY/YYYYMMDD.parquet` |
| `logsig_48` 为一个 3,600 维 `float32` 定长向量，按 10、20、40 日顺序展平 | `data/derived/stock/amount_bar_multiwindow/v3/YYYY/YYYYMMDD.parquet` |
| 年度权重 | `data/model_workspace/amount_bar_multiwindow/artifacts/annual_YYYY/model.pkl` |
| 预测列 `amount_bar_multiwindow` | `data/factors/stock/daily/YYYY/YYYYMMDD_ml.parquet` |

每个股票日的 Logsig 源特征占 14,400 字节，按 5,000 只股票计算，每日未压缩约
69 MiB。Rust 的日路径签名和五日块以 `float64` 保持拼接精度。按 5,000 只股票和
40 日＋8 个五日块估算，单进程签名本体约 9.7 GiB，另计预读与写出缓冲。读入后
逐日逐列截面 z-score，默认在 RAM 中以 `float16` 保留标准化
输入，在模型中以 `float32` 运算。可通过 `ram_dtype` 配置保留 `float32` 输入。

## 训练与预测

三个窗口共用第一层投影，其后的 MLP 各自独立。同一门控网络生成互补掩码，
共享表示取平均，窗口特有表示拼接，经线性头得到每股一个分数。损失为负
Pearson IC、共享表示余弦向 1 对齐和特有表示余弦向 0 对齐三项。温度为 1，
两项辅助损失各乘 0.1。按验证 Pearson IC 早停选权重，预测分数按日标准化后写一列。

沿用项目口径，年度重训、过去 60 个月、57/3 月训练验证划分、固定每 5 日采样、
单种子 42、最多 100 轮、10 轮早停。20 日 VWAP 标签经申万一级行业＋CNE6 SIZE
中性化和截面标准化，使用公共层 21 个交易日标签到期规则。

```powershell
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-amount-bar-multiwindow --asset stock --start-date 20110101 --end-date 20260424 --date-batch-size 120
python -B -u -m yq_ml_alpha factor-train --config ml_alpha/factors/amount_bar_multiwindow.toml
python -B -u -m yq_ml_alpha factor-predict --config ml_alpha/factors/amount_bar_multiwindow.toml
```

派生命令加 `--bars-only true` 时只写 OHLCVA，可以用于检查分钟重采样结果。
