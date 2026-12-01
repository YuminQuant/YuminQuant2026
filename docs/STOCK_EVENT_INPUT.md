# 股票事件数据输入协议 / Stock Event Input Contract

默认原始入口为 `data/chn_stock_data/stock_events/`，仅接入规范化Parquet，不绑定某一家
供应商接口。后续Wind、其他数据源或自建适配器负责把源事件转换成以下格式。

```text
data/chn_stock_data/stock_events/
  manifest.json
  <available_year>.parquet
```

年度表列：

| 字段 | 类型 | 含义 |
|---|---|---|
| `event_id` | UTF-8 | 稳定事件标识；重复导出不得增加次数 |
| `ts_code` | UTF-8 | 项目股票代码，例如000001.SZ |
| `available_date` | Int32 YYYYMMDD | 首次可用于收盘后计算的交易日，不是活动发生日 |
| `event_type` | UTF-8 | 下表28个固定英文key之一 |
| `source` | UTF-8 | 来源及其接口／表标识 |

适配器应按可见公告日期映射交易日；非交易日公告映射下一交易日，有明确收盘后时间戳的
公告同样延至下一交易日。不推断供应商历史入库时间。未来信息不得通过回填活动日期提前。
同一真实事件的重传、预测年度重复行或重复参与人不能变成多个事件。
去重键为`(source,event_id)`，同键的日期、股票、类别冲突会报错；
跨股票或跨机构类别的记录应生成不同event_id，不能直接复用活动编号。
同一真实事件来自不同供应商时，适配器须先统一选源／去重，不能仅因source不同重复计数。
调研按“活动＋股票＋机构类别”形成事件，同类别多个机构参与同一活动计一次；
同一活动涉及不同机构类别，可在各类别各计一次。不同真实事件即使同日同股也分别计数。

`manifest.json`必须声明 `version="stock_events_source_v1"`、有序`event_types`、
`coverage_start`、`coverage_end`、`complete=true`、
`availability="explicit_first_available_trading_day"`、`universe="all_a_shares"`，
以及非空`source_revision`。日期为YYYYMMDD整数。完整性声明必须覆盖全A股、全部28类，
而不是“这次恰好拿到哪些记录”；不能用过滤后的事件样本宣布完整。
在完整区间内，某类别可以没有任何事件记录，不要求28类都实际发生。
请求涉及的每个年度文件都必须存在，无事件年度也应提供保留上述schema的空表。
示例manifest字段中的`event_types`为下表全部英文key，按表顺序排列。

| # | `event_type` | 事件 |
|---|---|---|
| 1 | `earnings_profit` | 业绩预盈 |
| 2 | `equity_incentive` | 股权激励 |
| 3 | `major_contract` | 签订重大合同 |
| 4 | `fiscal_subsidy` | 财政补贴 |
| 5 | `shareholder_increase` | 股东增持股票 |
| 6 | `litigation_win` | 诉讼胜诉 |
| 7 | `negative_rumor_clarification` | 澄清利空传闻 |
| 8 | `dishonest_execution_removed` | 移出失信执行 |
| 9 | `issuer_rating_upgrade` | 主体评级上调 |
| 10 | `earnings_loss_warning` | 业绩预警亏损 |
| 11 | `enforcement_subject` | 被执行人 |
| 12 | `shareholder_reduction_plan` | 股东拟减持股票 |
| 13 | `equity_freeze` | 股权冻结 |
| 14 | `regulatory_rectification` | 监管机构整改 |
| 15 | `litigation_defendant` | 诉讼被告方 |
| 16 | `dishonest_execution` | 失信执行 |
| 17 | `issuer_rating_downgrade` | 主体评级下调 |
| 18 | `exchange_inquiry` | 交易所问询函 |
| 19 | `abnormal_auditor_change` | 会计师事务所异常变更 |
| 20 | `seasoned_offering_termination` | 增发方案终止 |
| 21 | `survey_securities_asset_management` | 证券公司资管调研 |
| 22 | `survey_securities_proprietary` | 证券公司自营调研 |
| 23 | `survey_fund` | 基金公司调研 |
| 24 | `survey_insurance` | 保险公司调研 |
| 25 | `survey_investment` | 投资公司调研 |
| 26 | `survey_foreign` | 外资机构调研 |
| 27 | `survey_securities` | 证券公司调研 |
| 28 | `survey_other` | 其他调研 |
