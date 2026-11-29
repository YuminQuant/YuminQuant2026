# DFQ-Diversify 日线因子

`diversify_daily` 复现东方证券第 115 篇研报的三步交替训练，以本地日线量价取代研报的混频输入。研报披露了 60 项特征的类别，未逐项提供可复刻的字段和公式。本版本固定使用以下 19 项日线特征。

| 数量 | 输入 | 项目计算口径 |
|---:|---|---|
| 6 | 复权开、高、低、收、前收、VWAP | 价格乘当日复权因子。未复权 VWAP 为千元成交额 × 10 ÷ 手数。观测到零成交时 VWAP 为 0。 |
| 3 | 成交量、成交额、自由流通换手 | 股数、人民币元、原始 `turnover_rate_f`。 |
| 6 | 对数收益 | 收、开、高、低、VWAP 分别相对当日前收，以及收相对开。VWAP 非正时对应对数收益缺失。 |
| 4 | 振幅、真实波幅、Amihud、平方收益 | 振幅与真实波幅分别除以前收。Amihud 为绝对简单收益除以元成交额，平方收益取简单收盘收益的平方。 |

数据从 `chn_stock_data/daily/{pv,basic,adj_factor}` 读取，按交易日和股票代码对齐。历史每日截面按 MAD5 缩尾、z-score，缺失填 0，随后组成 30 个交易日的历史。2011-01-04、2011-06-30、2016-01-04、2026-04-24 的 HDFS 文件均已抽查字段。分钟、Level‑2、TWAP、行业指数超额收益和分钟资金流均排除在首版输入外。

每年用过去 60 个月重训，前 57 个月训练、后 3 个月验证，每 5 个交易日取一个训练截面。用 10 日 VWAP 收益，标签到期隔离为 11 个交易日，全部有效截面每轮依次经过以下步骤。

1. 共享单层 32 维 GRU。领域侧以现有伪标签训练领域分类，收益对抗头通过梯度反转约束领域表示。
2. 对训练集的完整 30 日预处理特征展平，按两类领域概率加权求中心，按余弦相似度刷新伪标签。两个流式遍历复用同一份预处理每日截面缓存，无需存储全量重叠窗口。
3. 收益侧以截面标准化收益计算 MSE，领域对抗头通过梯度反转约束收益表示。缺失标签的股票仍可参与领域学习。

两侧各有 64 维线性瓶颈，Adam 学习率为 0.0003，梯度反转系数 0.1。批大小 5000 仅控制股票编码分块，每个交易日完整截面更新一次。单种子 42，至多 100 轮，最近 5 轮参数平均，按验证集日均 Pearson IC 连续 10 轮未改善早停。逐轮日志分别记录领域更新、伪标签刷新和收益更新的耗时。

预测只走共享 GRU 和收益分支，每只股票每天输出一列 `diversify_daily`，写入 `data/factors/stock/daily/YYYY/YYYYMMDD_ml.parquet`。年度权重在 `data/model_workspace/diversify_daily/artifacts/annual_YYYY/model.pkl`。

```powershell
& $py -B -u -m yq_ml_alpha factor-train --config ml_alpha\factors\diversify_daily.toml
& $py -B -u -m yq_ml_alpha factor-predict --config ml_alpha\factors\diversify_daily.toml
```
