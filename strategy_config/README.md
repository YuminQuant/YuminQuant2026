# Strategy Configuration / 策略配置

本目录按资产类别保存事件驱动策略的 TOML 配置。策略代码定义交易逻辑，配置指定数据、日期、资金、成交假设和策略参数；配置本身不下载数据或生成模型信号。

This directory stores TOML configurations for event-driven strategies by asset class. Code defines trading logic; configuration selects data, dates, capital, execution assumptions and strategy parameters. It does not download data or generate model signals.

## 常用入口 / Common entrypoints

从仓库根目录运行，先检查配置中的路径、信号和日期。示例所需数据必须已生成。
Run from the repository root after checking paths, signals and dates. Required input data must already exist.

```bash
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/stock/strategy_001.toml
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/stock/strategy_002.toml
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/future/ag_sma_20.toml
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/future/ag_sma_20.toml --detail true
cargo run --release --manifest-path factor_engine/Cargo.toml -- strategy-run --config strategy_config/future/mdl_100000.toml
```

股票目录提供不同持仓数量、排名筛选及成交假设的配置；期货目录提供 SMA 和 CTA 示例。选择适合研究的问题，不将示例参数视为推荐投资组合。

Stock examples vary portfolio size, rank filters and execution assumptions; futures examples include SMA and CTA strategies. Select settings for your research question, not as recommended portfolios.

## 配置内容 / Configuration contents

`stock::strategy_002` 使用历史中证 1000 权重、申万一级行业及 CNE6 暴露构建指数增强组合。示例采用 043、044、045 三模型排名等权。风险估计在回放进程中计算。调仓输出包括连续目标、整手目标和使用本轮风险估计计算的日终风险诊断。

在 `[strategy]` 中选择 `risk_profile`，再用示例 TOML 中的字段覆盖其默认限制。权重、换手和年化跟踪误差用小数填写，风格偏离用标准化暴露表示。启用 `index_bands` 时，可以用 `csi1000_min_weight` 和 `csi1000_max_weight` 等字段分别设置中证 1000、中证 500 和沪深 300 的成分权重区间。

HDFS 报告任务运行 `analysis_tools/scripts/report_strategy002.py <strategy_id> <HDFS项目相对输出目录> <commit>`，从回测输出中的 `run_config.toml` 读取资金、调仓周期、费率和风险限制。

股票策略可设置 `[execution].min_commission`（元，默认 0）。001 与 002 的分钟拆单按同一调仓周期、同一股票、同一方向累计计提，印花税另计。

| 字段或分组 / Field or section | 用途 / Purpose |
|---|---|
| `asset_class / strategy_class` | 资产与策略实现 / Asset class and implementation |
| `strategy_id` | 输出目录标识；不同实验使用不同 ID / Output identifier; use separate IDs for experiments |
| `start_date / end_date / initial_cash` | 时间范围与初始资金 / Date range and starting capital |
| `[paths]` | 输入和输出路径 / Input and output paths |
| `[clock]` | 日频或分钟时钟 / Daily or minute clock |
| `[execution]` | 成交价、费用、整手与涨跌停假设 / Fill prices, costs, lot size and price limits |
| `[market] / [future]` | 行情范围与期货保证金设置 / Market scope and futures margin settings |
| `[strategy]` | 策略自身解释的参数 / Strategy-specific parameters |
| `[output]` | 输出明细粒度 / Output detail level |

`fill_price = "next_open"` 表示普通 `on_bar` 订单在下一根 bar 开盘撮合；具体回调和订单行为见策略开发文档。关闭涨跌停限制的配置仅用于假设性比较，不代表真实可成交。

With `fill_price = "next_open"`, ordinary `on_bar` orders fill at the next bar open. Consult the development guide for callback and order semantics. Disabling price limits is a hypothetical comparison, not a claim of executable trades.

## `cta_strategy_001` 期货 CTA

配置使用 `strategy_class = "future::cta_strategy_001"` 选择策略，通过 `[strategy].signal_id = "mdl_100000"` 选择预测列，`strategy_id` 仅标识实验输出。示例区间为 2020-01-01 至 2026-04-24。策略从每日主力映射选择真实合约，并读取 `data/models/future/minute_1m/YYYY/YYYYMMDD.parquet` 的分钟预测。P1/P99 取同品种过去五个交易日各自主力的日分位数均值。分钟信号超过 P99 时尝试开多，低于 P1 时尝试开空，成交时点为该合约下一根分钟行情的开盘。有反向旧仓时，先提交平仓，再用该分钟剩余的可成交量和可用保证金开新仓。成交量只够平仓时只平旧仓，无法平仓时保留旧仓。同向持仓不加仓。001 默认每次开仓提交一个当前 `min_lots` 单位，平仓提交该方向实际剩余持仓的全量，例如持有 6 手就提交平 6 手。旧方向未完全平掉时也允许提交反向开仓；未完成平仓会在后续每根可用 bar 重试。撮合成交量不超过实际剩余持仓。

公共层按期货日历加载交易日和合约资料。最小开仓手数优先读取 HDFS `future_data/basic/order_limits/YYYY.parquet` 的当日接口记录；接口缺失时使用有来源和生效日期的人工规则。`[future.min_lots_by_product]` 和 `[execution].lot_size` 只可提高这一开仓下限。平仓最小手数单独处理，不能把开仓 5 手的限制套到平仓。`fut_basic.per_unit` 仅用于每手实物数量与乘数换算。详见 [下单数量口径](../factor_engine/docs/FUTURE_ORDER_LIMITS.md)。开启 `[future].daily_costs` 后，公共层每天读取上一交易日的结算快照，路径可用 `[paths].future_settle_root` 覆盖。快照缺失或合约参数无效时，该合约跳过交易。郑商所使用可用的按手平今费用，其他缺失平今字段使用普通手续费。中金所股指按成交金额计费，国债按手计费。双持保证金按两侧分别计提。

尾盘由策略根据合约交易时间进入平仓窗口，撤销该合约待开仓信号，逐分钟尝试平掉两侧。撮合使用开盘价和该分钟成交量约束，日涨跌停文件可用时检查开盘价。日终未成交的仓位按原合约和方向隔夜，下一交易日从该合约第一根行情开始优先平仓。若仍无法成交，逐分钟重试，直到仓位平掉。换主力后仍加载持仓旧合约的行情和交易参数。隔夜仓按普通平仓费用结算。用 `--detail true` 导出逐笔成交。

期货 `[execution]` 支持 `spread_ticks` 和 `slippage_ticks`，默认均为零。`mdl_100000` 每笔开仓和平仓各计入 0.5 tick spread 与 0.1 tick 滑点，每边合计 0.6 tick。每手成本等于 tick 数乘以该合约的最小变动价位和乘数，计入开仓资金校验与 `slippage` 日结。最小变动价位取自 `fut_basic.parquet` 的 `quote_unit_desc`。启用 tick 成本时，待撮合合约缺少最小变动价位会报错。期货配置中的 `slippage_bps` 已移除，出现该字段会报错；股票仍支持 bps 配置。成交价和交易所手续费沿用原口径。

## 输出与分析 / Outputs and analysis

分析端使用 `yq_analysis.cta_report.load_cta_report` 读取单次或分年度回测产物，生成组合绩效、品种绩效和累计净 PnL 序列。品种的 `avg_holding_minutes` 使用逐笔成交和合约分钟行情，按合约和方向 FIFO 配对。先按平仓交易日汇总同品种各合约，以当日已平仓手数加权计算当日均值，再对所选区间内有平仓的交易日等权平均。盘间及隔夜休市时段从持仓计时中扣除。

期货策略在 `[output]` 设置 `product_pnl = true` 后，同目录写出 `product_pnl.parquet`，按交易日和品种各一行。账户日结仍在 `holdings.parquet`。品种毛盈亏为当日已实现盈亏加未实现盈亏变动，扣除手续费与滑点得到净盈亏。另输出累计净盈亏、成交笔数、成交手数、双边成交额和成交额除以日初账户权益的换手率。日结直接使用成交和估值，不依赖分钟明细输出。

股票和期货的单日独立输入共用 50 路读取池。HDFS 操作由部署后端按每秒 1,000 次限流。引擎收齐输入后，在回放线程按时间顺序更新账户和撮合。策略可以在 `session_files` 中声明输入，并在 `on_session_inputs` 接收按名称索引的表。

策略还可在 TOML 添加任意命名的分日 Parquet 输入。相对路径从数据根目录解析，支持 `{year}` 和 `{date}`。省略列名时读全表，`optional = true` 时允许文件缺失。配置分日额外输入时，引擎逐日安排读取。

```toml
[session_inputs.indicators]
path = "research/indicators/{year}/{date}.parquet"
columns = "trade_date,ts_code,score"
optional = true
```

```text
data/strategy/{asset_class}/{strategy_id}/holdings.parquet
```

根目录可由配置调整。分钟、日频策略的 `holdings.parquet` 均按交易日输出账户快照。`--detail true` 或 `[output].detail = true` 另外写出 `trades.parquet`，一笔实际成交一行。明细保留成交所属交易日、时间、方向、数量、价格及成本。仅有日频行情时，`fill_time` 为空，撮合阶段记在 `execution_phase`。同一个策略 ID 重跑时，关闭 detail 会清理上次的成交明细。

The root is configurable. Daily and minute strategies write end-of-day snapshots. Enabling detail also writes one row per execution in `trades.parquet`. Daily bars retain a trade date and execution phase, with a null `fill_time`.

分析时使用与回测相同的初始资金。资金不足、整手、缺行情及成交限制会影响实际持仓，不保证信号选中的股票全部成交。

Use the same starting capital when analyzing results. Cash constraints, lot sizes, missing prices and execution limits can prevent selected signals from becoming positions.

- [策略开发与执行口径 / Strategy development and execution](../factor_engine/docs/STRATEGY_README.md)
- [报告与绘图 / Reporting and plotting](../analysis_tools/README.md)
- [引擎命令 / Engine commands](../factor_engine/README.md)
