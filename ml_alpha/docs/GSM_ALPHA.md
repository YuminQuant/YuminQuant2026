# 东北证券 GSM-Alpha

参考《GSM-Alpha，提取时序特征的统一框架》第 17–22 页，实现固定两两投影版。
`gsm_alpha_min` 只用分钟路，`gsm_alpha` 在同一套分钟特征上再加入日线路。两者
使用同一个模型类和同一份分钟派生数据，分别训练、分别保存权重。

## 派生数据

- 分钟路读取过去 20 个交易日的 5 分钟 OHLCV，每日要求完整 48 根 Bar，每根
  含 5 个有效分钟。日线路读取过去 60 个交易日的日频 OHLCV。两路均要求完整窗口。
- OHLC 乘当日复权因子，成交量取 `log1p`，再分别做窗口内时序 z-score。
  价格除窗口末根收盘价的缩放会在 z-score 中约去。零方差通道置零。
- 五个变量取 10 对，加入按交易 Bar 顺序等距分布的时间坐标 `[0,1]`，
  在增强后的路径首端加三维零基点。每对输出 5 阶、三维路径的 80 个 Lyndon 坐标，
  每路共 800 列。分钟路复用每日签名及矩统计，在窗口内拼接跨日增量。
- 若按年提交，入口自动读取第一日前 19 日或 59 日进行预热。
  默认按日补齐缺失文件，可用 `--variant 5m` 或 `--variant daily` 单独派生。

| 分支 | 输出 |
| --- | --- |
| 5 分钟 | `data/derived/stock/gsm_alpha_5m/YYYY/YYYYMMDD.parquet` |
| 日线 | `data/derived/stock/gsm_alpha_daily/YYYY/YYYYMMDD.parquet` |

每个文件含日期、股票、定义版本和 float32 特征，Snappy 压缩并原子发布。

## 模型与时间口径

每路将 800 维投影为 64 维，再作带 LayerNorm 和 GELU 的残差指标混合。
双路按股票对齐后拼成 128 维。4 头注意力在同一日期全截面计算，
查询分块读取完整截面 K/V，最后输出每只股票一个分数。
日线加分钟的版本使用两路都具备完整历史的股票。

按项目配置以 60 个月为窗口，前 57 个月训练、后 3 个月验证，固定每 5 个
交易日采样，年度重训，单种子 42。标签为 20 日 VWAP 收益，经申万一级行业
和 CNE6 SIZE 中性化、截面标准化，按公共标签到期规则隔离。
训练最小化负加权 Pearson IC，权重按当日有效股票的模型分数排名指数衰减，
半衰期为有效股票数的 0.5 倍。验证用同一指标选权重，最多 100 轮、10 轮早停。
预测分数按日做 MAD5 缩尾和 z-score，再做申万一级＋CNE6 SIZE 中性化。

公共 Rust 中性化支持 `sector`（申万一级）和 `ci_l1`（中信一级），
也支持分别与 Barra 组合，例如 `barra:SIZE+ci_l1`。两份 GSM 配置的标签和
预测都使用 `barra:SIZE+sector`。

```powershell
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-gsm-alpha --asset stock --start-date 20110101 --end-date 20260424 --date-batch-size 120
python -B -u -m yq_ml_alpha factor-train --config ml_alpha/factors/gsm_alpha.toml --config ml_alpha/factors/gsm_alpha_min.toml
python -B -u -m yq_ml_alpha factor-predict --config ml_alpha/factors/gsm_alpha.toml --config ml_alpha/factors/gsm_alpha_min.toml
```

权重保存在 `data/model_workspace/<factor>/artifacts/annual_YYYY/model.pkl`。
两列由联合预测入口每交易日合并写入 `data/factors/stock/daily/YYYY/YYYYMMDD_ml.parquet`。
