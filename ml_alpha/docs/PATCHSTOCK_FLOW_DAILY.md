# 东北证券 PatchStock 日级资金流版

`patchstock_flow_daily` 是三路日级输入的端到端因子。每个截面在内存中完成
三路编码、股票间交互和融合，联合预测写出 `patchstock_flow_daily` 一列。

| 分支 | 历史长度 | 输入和预处理 |
| --- | --- | --- |
| 风险 | 60 个交易日 | CNE6 九项一级风格暴露。每日逐列截面 z-score，个别缺值填 0。要求完整日期且每天有可用暴露 |
| 量价 | 60 个交易日 | 复权 OHLC 在整窗内共用一个均值和标准差，成交量单独做时序 z-score |
| 资金流 | 20 个交易日 | 小单、中单、大单、特大单各计算买卖成交额失衡 `(买−卖)/(买+卖)` 和分档成交额占四档合计的比例，再逐股逐列做时序 z-score |

分档无成交时该档失衡和占比为 0。股票整日资金流记录缺失、金额缺失或为负时，
该股票在包含该日的资金流窗口中不可用。目标日股票池取三路完整历史交集后应用
股票过滤。数据直接读取现有 `pv`、`adj_factor`、`moneyflow` 和 CNE6 日文件，
复用公共 HDFS 预读及进程内缓存，无需生产派生数据。

三路分别使用 DPT。时序 Transformer 沿交易日做注意力，iTransformer 沿变量做
注意力，两路结果相加后投影为每股向量，再做同日全截面股票间注意力。三路的
股票向量拼接后经一个线性层输出分数。模型只使用上述三路输入。

年度重训回看 60 个月，57 个月训练、3 个月验证，固定 5 日采样且每轮遍历
全部采样日。首窗只取自 `2011-01-04` 起已有完整 60 日历史的截面，仍从
2016 年开始预测。20 日 VWAP 收益标签按 21 个交易日的到期规则隔离，训练用
申万一级行业与 CNE6 SIZE 中性化、截面标准化后的标签最小化负 Pearson IC。
验证用 Pearson IC 选权重，单种子 42、最多 100 轮、连续 10 轮无改善早停。
输出分数按日 MAD5 缩尾、标准化后做同口径中性化。

```powershell
python -B -u -m yq_ml_alpha factor-train --config ml_alpha/factors/patchstock_flow_daily.toml
python -B -u -m yq_ml_alpha factor-predict --config ml_alpha/factors/patchstock_flow_daily.toml
```

权重位于 `data/model_workspace/patchstock_flow_daily/artifacts/annual_YYYY/model.pkl`。
因子列位于 `data/factors/stock/daily/YYYY/YYYYMMDD_ml.parquet`。
