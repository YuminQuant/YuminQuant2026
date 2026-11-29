# eLSTM量价端到端因子

参考东北证券2024-09-08《人工智能系列之四：指数门控在LSTM中的应用，eLSTM》。正式因子 `rawbar_elstm`，券商tag `DBZQ`，配置 `factors/rawbar_elstm.toml`。每个交易日为每只符合条件的股票输出一个分数；独立于既有因子合成模型eLSTM＋RankNet。

## 输入

输入为截至样本日的连续 60 个交易日，包含 OHLC、VWAP 和成交量。直接读取现有日频行情和复权因子。

与 `rawbar_lstm` 复用同一预处理。复权后的五项价格除以窗口末日复权收盘价，成交量除以末日成交量。随后按特征使用训练面板统计量做 ±5σ 缩尾和标准化，验证与预测复用训练统计量。股票池为 `mkt_all`，剔除 ST 和北交所。

公共 bar panel 加载器在内存中复用每日行情和已组装的训练、验证张量。HDFS 读取沿用部署并发配置，本地串行。

## 网络与目标

`[股票数, 60, 6] → 单层64维eLSTM末步隐藏状态 → LayerNorm → Dropout(0.3) → Linear(64,1)`。

与普通LSTM不同，输入门和遗忘门使用指数函数，候选记忆为tanh，输出门为sigmoid；引入归一化状态n。共享eLSTM单元执行：

```text
m = max(a_f + m_prev, a_i).detach()
i = exp(a_i - m)
f = exp(a_f + m_prev - m)
c = f * c_prev + i * tanh(a_g)
n = f * n_prev + i
h = sigmoid(a_o) * c / (n + eps)
```

稳定器 m 不参与梯度。初始化 h/c/n/m 为 0，线性权重用 Xavier uniform 初始化，bias 为 0。

使用项目 10 日 VWAP 标签，训练和验证均以逐日负 Pearson IC 为目标，预测输出一个股票分数。

## 训练和输出

- 年度重训，近60个月：前57个月训练，后3个月验证。2011起训练，2016起逐年预测至2026-04-24。
- 固定每5个交易日取训练/验证截面，每个epoch遍历所有已选日期，不再抽取日期子集；股票小批次顺序可打乱。
- 10日VWAP、lookahead_days=11，继续使用公共标签到期清洗和训练/验证隔离，不由本模型另行推断可用标签日期。
- Adam，学习率 0.001，weight_decay=0。batch_size=5000，单种子 42，最多 100 轮，验证 IC 连续 10 轮未改善时早停。GPU 可用时自动使用 GPU。
- 公共训练日志记录每轮训练损失、验证损失和早停计数。

权重保存到 `data/model_workspace/rawbar_elstm/artifacts/annual_YYYY/model.pkl`，包含网络和训练面板预处理统计量。同目录由公共流程写出模型清单和训练诊断。预测写入 `data/factors/stock/daily/YYYY/YYYYMMDD_ml.parquet` 的 `rawbar_elstm` 列，使用日期锁和原子合并写出，支持重复 `--config` 联合预测。

## CLI

在仓库根目录使用现有环境，无需先派生：

```powershell
& $py -B -u -m yq_ml_alpha factor-train --config ml_alpha\factors\rawbar_elstm.toml
& $py -B -u -m yq_ml_alpha factor-predict --config ml_alpha\factors\rawbar_elstm.toml
# 或训练并预测：
& $py -B -u -m yq_ml_alpha factor-run --config ml_alpha\factors\rawbar_elstm.toml
```
