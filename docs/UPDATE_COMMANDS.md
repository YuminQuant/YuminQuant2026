# Data Updates / 数据更新命令

## Factor inputs / 因子输入

Use `scripts/update_incremental.py` for recurring updates and date-range backfills. A date range without `--groups` selects `factor_inputs`: A-share market data (daily and minute), security and industry masters, index quotes and weights, statements, earnings forecasts and express reports, dividends, main business, analyst details, and fund holdings. Add `--with-derived` to generate the stock-derived inputs after the raw steps succeed, or pass the specific derived groups shown by `--help`. This does not train models, predict, or produce factors. Use `--plan` to list the groups without calling APIs or writing data.

日常更新或补历史缺口统一用 `scripts/update_incremental.py`。只传日期默认选 `factor_inputs`：A 股日线和分钟、基础信息与行业、指数行情及权重、三大报表、预告快报、分红、主营业务、分析师明细及基金持仓。需要同时生成一致预期、Barra、分钟聚合和 ML 使用的派生输入时加 `--with-derived`；也可通过 `--groups` 单选派生步骤。不自动训练、预测或生产因子。`--plan` 仅打印计划，不下载、不写出。

Select `--groups future_inputs` for futures factor inputs, or `--groups factor_inputs future_inputs` for both markets. Futures include basic information, daily/minute quotes, limits and main-contract mappings. / 期货因子输入用 `--groups future_inputs`，两类一起更新用 `--groups factor_inputs future_inputs`。期货包括基础信息、日线和分钟、涨跌停及主力映射。

```bash
python scripts/update_incremental.py --start-date 20261201 --end-date 20261208 --plan
python scripts/update_incremental.py --start-date 20261201 --end-date 20261208 --mode incremental
python scripts/update_incremental.py --groups stock_financial stock_mainbz fund_portfolio --mode historical --start-date 20090101 --end-date 20261208
python scripts/update_incremental.py --groups stock_derived_bar stock_consensus stock_barra --start-date 20261201 --end-date 20261208
```

| Source / 数据 | Incremental / 增量 | Historical / 历史 |
| --- | --- | --- |
| Daily/minute, dividends, analyst / 日线分钟、分红、分析师 | Requested date range / 日期区间 | Same API and range / 同接口、同区间 |
| Statements / 三大报表 | Requested quarters plus two preceding quarters, with PIT cutoff / 区间报告期加前两期，按实际公告日（缺失用公告日）限制截止 | Quarter ends in range with PIT cutoff / 区间报告期，按 PIT 截止 |
| Earnings forecast/express / 预告快报 | Calendar announcement dates / 按自然日公告日期 | Quarters and announcement cutoff / 按报告期及公告截止 |
| Main business / 主营业务 | 0430/0831/1031 checkpoints / 固定披露检查日 | Quarter ends / 报告期 |
| Fund holdings / 基金持仓 | Requested quarters plus latest prior quarter, with announcement cutoff / 区间报告期加最近一期，限制公告截止 | Quarter ends and announcement cutoff / 报告期及公告截止 |
| Masters / 基础信息 | Current snapshot / 当前快照 | Same snapshot, not historical reconstruction / 同一快照，不重建历史 |

On a cluster, append `--hdfs-deployment /path/to/private-deployment`. The updater uses the external path configuration and credentials, stages raw downloads in isolated server scratch, and publishes to HDFS atomically. The project `config.toml` still configures Tushare; `TUSHARE_TOKEN` can supply the token without putting it on the command line. Generated inputs run through the configured engine, not Tushare.

服务器加 `--hdfs-deployment /path/to/private-deployment`，使用私有路径配置和鉴权。原始下载按批在服务器临时目录处理，原子发布到 HDFS，退出时清理暂存。Tushare 参数仍用项目配置；可用 `TUSHARE_TOKEN` 环境变量提供凭据。派生数据走计算引擎，不重新下载。

Index quotes use `index_data/daily/{code_with_underscore}/{year}.parquet` on both backends. Refresh merges on `trade_date`, taking the new row, and publishes atomically. There is no daily-file reader or writer. `--compact-index-daily` is a standalone, no-download migration; it merges, reads back for verification, then permanently removes the legacy `YYYY/` folders. Index weights and industry-index datasets are not migrated.

两端指数行情统一为 `index_data/daily/{下划线代码}/{year}.parquet`。更新按 `trade_date` 合并，新值覆盖同日旧值，原子替换。指数行情日片不再读写。`--compact-index-daily` 是独立的无下载迁移，合并回读核验后直接移除旧 `YYYY/`，不动指数权重及行业指数表。

本文档介绍本地原始数据的常用历史下载与增量更新方式。命令从仓库根目录运行，路径使用正斜杠，适用于 PowerShell 和常见 Linux shell。先在 `config.toml` 中设置自己的数据根目录、接口凭证与访问频率。

This guide covers common historical downloads and incremental updates for local source data. Run commands from the repository root; forward-slash paths work in PowerShell and common Linux shells. Configure your data root, API credentials and rate limits in `config.toml` first.

## 更新顺序 / Update order

先更新日历和基础信息，再更新日线，最后更新分钟线及其派生 bar。股票和期货分钟下载器依赖本地日线确定有效标的范围；计算派生 bar 前需要已有分钟数据。

Update calendars and reference data first, daily data second, and minute data and derived bars last. Stock and futures minute downloaders use local daily data to identify eligible instruments. Derived bars require minute inputs.

```bash
python scripts/update_incremental.py --groups calendar stock_static future_static
python scripts/update_incremental.py --groups stock_daily future_daily --start-date 20260401 --end-date 20260424
python scripts/update_incremental.py --groups stock_minute future_minute --start-date 20260401 --end-date 20260424
python scripts/update_incremental.py --groups stock_derived_bar --derived-bar-sizes 5,15 --start-date 20260401 --end-date 20260424
```

`stock_daily` 同时更新行情、复权因子、涨跌停、估值、停牌、资金流与 ST 数据，并生成交易过滤表；`stock_derived_bar` 调用 Rust 引擎，需安装 Cargo。

The daily stock group includes prices, adjustment factors, limits, valuation data, suspensions, money flows and ST data, and builds trade filters. Derived bars invoke the Rust engine and require Cargo.

## 默认流程 / Default pipeline

```bash
python scripts/update_incremental.py --start-date 20260401 --end-date 20260424
```

默认任务按下列顺序执行；也可以用 `--groups` 只运行其中几组。

Defaults run in the following order. Use `--groups` to select only the groups you need.

| 任务组 / Group | 内容 / Scope |
|---|---|
| `calendar` | 交易日历 / Trading calendars |
| `stock_static` | A 股基础信息 / A-share reference data |
| `fund_basic` | 基金基础信息快照 / Current fund reference snapshot |
| `fund_portfolio` | 基金持仓，按区间内季度末报告期触发 / Fund holdings, triggered by quarter-end periods within the range |
| `stock_daily` | A 股日频数据和交易过滤 / Daily A-share data and trade filters |
| `stock_minute` | A 股分钟数据 / A-share minute data |
| `stock_derived_bar` | 默认 5m、15m 聚合 bar / Aggregated bars, default 5m and 15m |
| `future_static` | 期货基础信息 / Futures reference data |
| `future_daily` | 期货日频数据 / Futures daily data |
| `future_minute` | 期货分钟数据 / Futures minute data |

默认流程不包含所有已接入接口。其他基金接口、财报、分红、分析师明细和主营业务需要显式选择。按组补数更便于控制数据量和排查问题。

The default pipeline does not run every available endpoint. Other fund sources, financial statements, dividends, analyst reports and main-business data require explicit selection. Separate groups make data volume and failures easier to manage.

## 静态与分类数据 / Reference and classification data

```bash
python scripts/update_incremental.py --groups static
```

`static` 包含交易日历、股票、期货、ETF、期权、指数及港美股基础数据；指数部分包括分类和行业成分，港美股部分包括各自日历。基金基础信息使用单独的 `fund_basic` 组。

The static group covers calendars and stock, futures, ETF, options, index, Hong Kong and US reference data. Index updates include classifications and industry membership; Hong Kong and US updates include their calendars. Fund reference data uses the separate `fund_basic` group.

可独立选择以下任务组，多个组用空格分隔：
Select individual groups below, separated by spaces:

```bash
python scripts/update_incremental.py --groups stock_static future_static fund_basic
python scripts/update_incremental.py --groups etf_static option_static index_static hk_static us_static
```

基础信息是接口当前快照，不应将历史起止日期理解为历史版本还原。
Reference tables are current API snapshots; historical date arguments do not reconstruct past versions.

## 期货主力映射 / Futures main contract mapping

```bash
python scripts/update_incremental.py --groups future_mapping --start-date 20260423 --end-date 20260424
```

`future_mapping` 按交易日下载 `fut_mapping`，将缺失日期追加合并到 `future_data/basic/mapping/YYYY.parquet`。同步某年时会合并该年已有的旧版按日文件。分钟因子使用 `--future-main-source fut-mapping` 时，下载区间需包含预热交易日。

`future_daily` 下载日线后调用 Rust 派生本地持仓量主力映射，包括下载区间结束后的下一交易日。也可单独运行 `python scripts/yq.py derive-future-main-oi --start-date 20260423 --end-date 20260424 --date-batch-size 120`。派生时从本地日线起点重放换月状态，只写请求日期。输出位于 `future_data/basic/mapping_oi/YYYY.parquet`，包含 `ts_code`、`trade_date`、`mapping_ts_code`、`source_trade_date` 和 `oi`。

重算时在年度文件中替换对应交易日，保留其他日期。无主力映射的交易日保留一条合约列为空的日期标记。引擎优先读年度文件，只对年度文件中未覆盖的日期回读旧版日文件。

## 期货交易参数 / Futures trade parameters

```bash
python scripts/update_incremental.py --groups future_trade_param --start-date 20260924 --end-date 20260924
```

`future_trade_param` 是单独选择的增量组。省略开始日期时只处理结束日期，结束日期默认为北京时间当天。四个接口各用对应交易所的日历，保留接口默认返回的列，写入 `future_data/basic/trade_param/<交易所>/YYYY/YYYYMMDD.parquet`。四个接口共享 `api.rate_limits.fut_trade_param`，默认上限为每分钟 500 次。满 3,000 条继续分页，收齐后发布当天文件。

该组完成后还将郑商所的 `min_order_qty` 规范化至 `future_data/basic/order_limits/YYYY.parquet`，保留原始代码和来源，保留接口原始合约标识；引擎先精确匹配，并兼容历史三位郑商所代码。其他交易所接口缺少该字段时不填造历史值。策略优先使用该表中的当日记录，缺失时使用有生效日期及来源的人工规则；详见 [期货下单数量口径](../factor_engine/docs/FUTURE_ORDER_LIMITS.md)。`fut_basic.per_unit` 是每手实物数量，不能作为最小下单手数。

Select `future_trade_param` explicitly. The start date defaults to the end date, which defaults to today in Beijing time. The four endpoints use their exchange calendars and share the `api.rate_limits.fut_trade_param` ceiling of 500 requests per minute by default. Each date is published after pagination completes, with the default response columns.

## 期货结算参数 / Futures settlement parameters

```bash
python scripts/update_incremental.py --groups future_settle --start-date 20260401 --end-date 20260430
```

`future_settle` 按各交易所的日历下载 `fut_settle`。省略开始日期时只处理结束日期，结束日期默认为北京时间当天。六家交易所共享 `api.rate_limits.fut_settle`，默认每分钟 480 次。请求页长由 `api.page_limits.fut_settle` 配置，默认 1600，按实际返回行数递增偏移，直到返回空页。

每个非空快照校验后写入 `future_data/basic/settle/<交易所>/YYYY/YYYYMMDD.parquet`，目录由 `paths.fut_settle_dir` 配置。已有文件会跳过。以 `trade_date` 和 `ts_code` 为主键，保留结算价、交易及交割手续费、保证金率、`offset_today_fee` 和 `exchange`，费用和费率按接口原值保存，保留缺失值。

`future_settle` reads each exchange calendar and writes complete daily snapshots by exchange. Request size and rate are configurable. Fee fields retain the source units and nulls.

## 财报、分红与分析师 / Financial statements, dividends and analysts

三大报表的增量调度从指定区间中选出季度末报告期，按报告期请求，而非逐个公告日请求。未包含季度末的区间会跳过；`stock_financial` 只更新三大报表。

Statement updates select quarter-end reporting periods within the requested range and query by period, rather than by each announcement date. Ranges without quarter ends are skipped. This group updates only income, balance-sheet and cash-flow statements.

```bash
python scripts/update_incremental.py --groups stock_financial --start-date 20260331 --end-date 20260331
python scripts/update_incremental.py --groups stock_dividend stock_alt --start-date 20260401 --end-date 20260424
```

`stock_dividend` 更新分红，`stock_alt` 更新分析师明细。它们与三大报表使用不同的下载入口；是否有可用数据取决于接口权限和实际披露情况。

The dividend group updates distributions, while the alternative-data group updates analyst reports. Their download paths differ from statements; availability depends on permissions and actual disclosures.

主营业务在区间包含 `0430/0831/1031` 检查日时触发；`0430` 请求上一年年报和当年一季报，另外两个检查日分别请求半年报和三季报。

Main-business updates trigger on April 30, August 31 and October 31 within the range. April 30 requests the prior annual and current Q1 periods; the other checkpoints request H1 and Q3.

```bash
python scripts/update_incremental.py --groups stock_mainbz --start-date 20260430 --end-date 20260430
```

## 历史初始化 / Historical initialization

以下示例覆盖 2009 年起的历史，截止日期为示例值；运行前确认所需时间范围。历史下载和增量调度是不同入口。

These examples initialize history from 2009 with an example cutoff. Choose your range before running. Historical initialization and incremental scheduling use different entrypoints.

```bash
python scripts/init_stk_financial.py --start-year 2009 --end-date 20260424
python scripts/init_stk_mainbz.py --start-year 2009 --end-date 20260424
python scripts/init_fund_data.py --datasets basic portfolio --start-year 2009 --end-date 20260424
```

三大报表脚本只处理 income、balancesheet、cashflow，不下载分析师或分红；其截止参数同时用于限制报告期和实际披露日期。主营业务没有公告日，截止参数只限制报告期。基金 `basic` 为当前快照，忽略历史截止日期；`portfolio` 使用历史参数。

The statement script handles only income, balance-sheet and cash-flow data, not analyst reports or dividends; its cutoff restricts periods and disclosure dates. Main-business data has no announcement date, so its cutoff restricts periods only. Fund basic data is a current snapshot and ignores historical cutoffs; portfolio data uses the historical parameters.

## 常用参数 / Common options

| 参数 / Option | 含义 / Meaning |
|---|---|
| `--groups` | 选择一个或多个任务组，按给定顺序执行 / Select groups to run in the specified order |
| `--start-date / --end-date` | `YYYYMMDD`；具体含义由任务组决定 / Dates whose semantics depend on the group |
| `--calendar-end-date` | 日历截止日，默认北京时间当年的年末 / Calendar cutoff, defaulting to the current Beijing year end |
| `--derived-bar-sizes` | 聚合周期，逗号分隔，默认 `5,15` / Comma-separated bar sizes, default `5,15` |
| `--ts-code` | 为指数行情或权重选择单个指数 / Select one index for daily prices or weights |
| `--rebuild` | 仅对支持该参数的组生效，例如分红 / Rebuild only where supported, such as dividends |

大部分组的结束日期默认北京时间当天；指数权重默认取上一完整月末。三大报表和基金持仓未指定开始日期时从当天判断报告期，不自动补齐全部历史。不要把 `--groups all` 当作轻量日常更新，它会调用所有注册组。

Most groups default to today's Beijing date; index weights default to the prior complete month end. Statements and fund holdings default to checking today's reporting period rather than backfilling all history. The all-groups option invokes every registered group and is not a lightweight daily update.

```bash
python scripts/update_incremental.py --help
```

更多存储粒度见[下载粒度说明](DOWNLOAD_GRANULARITY.md)，基金接口见[基金数据说明](fund_data.md)。
See [download granularity](DOWNLOAD_GRANULARITY.md) and [fund data](fund_data.md) for additional details.
