# 东北证券 Mamba 日级资金流版

`mamba_risk_flow` 对应第九篇《Mamba_MoE，风险中性化与多模型融合》的双任务
选股架构。首版使用 5 日和 10 日两个专家。每个专家输出每天每股一个 Alpha，
将两组分数各自截面标准化后在内存中等权平均。联合预测只写 `mamba_risk_flow`
一列。两个专家的权重保存在同一份年度模型文件内。

## 输入

- **分钟量价。** 根据已有的 5 分钟 OHLCV 生成每股每日的 829 维五阶 Logsig。
  要求每日 48 根完整 Bar。OHLC 复权、成交量取 `log1p`。派生文件保存日内
  归一化后的系数和矩统计。模型读取最近 20 个派生日，利用 Lyndon 坐标的齐次性
  将各日系数换算到 20 日窗口共同的 OHLC 标准差和独立的成交量标准差。
  每日独立成段。日级派生任务可按年度并发。
- **资金流。** 直接读取四档日买卖成交额，复用 PatchStock 的四个买卖失衡和四个
  成交占比。在每只股票的 20 日窗口内逐列标准化后与分钟 Logsig 对齐。
  当日某档无成交时相应输入置零。缺记录的窗口不进入股票交集。`include_flow`
  可关闭模型的资金流输入用于消融，消融沿用同一股票交集。
- **图风险。** 使用同日标准化后的九项 CNE6 一级风格暴露。边为同申万一级行业，
  以及过去 30 个交易日的复权日收益 Pearson 相关性大于 `0.7`。行业聚合不显式
  展开股票对，相似度按块计算后保留 CSR 边。风险图在训练窗内按日期构造一次，
  两专家跨轮复用。收益历史缺失的股票可以参与已有的行业关系。

三路日文件读取使用项目公共 I/O。模型在 RAM 中保留日级数组、行号和归一化参数，
按股票块组装输入。两个专家在同一截面共享组装和输入传输。

## 训练和产物

Mamba 使用因果深度卷积和输入依赖的选择性状态空间扫描。在图分支，异质图
残差层分别聚合行业和相似度邻居，输出一项非线性风险。选股标签为行业＋CNE6
SIZE 中性化后的 VWAP 收益，风险标签为行业＋九项风格共同中性化后的同期限
收益。动态风险分数和九项 Barra 暴露共同参与 Alpha 截面相关系数平方惩罚，
两路 MSE 和相关性惩罚联合反传。惩罚系数、网络宽度和分块大小由 TOML 提供。

按年重训，近五年按 57/3 个月切分、固定 5 日采样、单种子 42。每轮遍历专家
各自的全部采样日。公共层按 6 日和 11 日分别检查标签成熟并按日投影对应标签列。
各专家最多 100 轮，按其验证 Alpha MSE 选权重，10 轮无改善早停。每个窗口分别
记录各专家损失和日期数。首版使用本地 PyTorch
算子的关联扫描，无需额外安装 Mamba CUDA 扩展。

```powershell
cargo run --release --manifest-path factor_engine/Cargo.toml -- derive-minute-logsig --asset stock --start-date 20101207 --end-date 20260424 --date-batch-size 120
python -B -u -m yq_ml_alpha factor-train --config ml_alpha/factors/mamba_risk_flow.toml
python -B -u -m yq_ml_alpha factor-predict --config ml_alpha/factors/mamba_risk_flow.toml
```

- 派生数据 `data/derived/stock/minute_ohlcv_logsig/YYYY/YYYYMMDD.parquet`
- 权重 `data/model_workspace/mamba_risk_flow/artifacts/annual_YYYY/model.pkl`
- 因子列 `data/factors/stock/daily/YYYY/YYYYMMDD_ml.parquet`
