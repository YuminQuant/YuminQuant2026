# Stock Event Input Contract

The engine reads normalized Parquet files. Vendor adapters must convert their events to this layout:

```text
data/chn_stock_data/stock_events/
  manifest.json
  <available_year>.parquet
```

Partition rows by the year of `available_date`.

| Column | Type | Meaning |
|---|---|---|
| `event_id` | UTF-8 | Stable event identifier across exports |
| `ts_code` | UTF-8 | Stock code, e.g. `000001.SZ` |
| `available_date` | Int32 YYYYMMDD | First session eligible for after-close computation, not the activity date |
| `event_type` | UTF-8 | One of the 28 keys below |
| `source` | UTF-8 | Provider and endpoint or table identifier |

## Availability and identity

Use the public disclosure date. Move announcements on nontrading days or with explicit after-close timestamps to the next session. Do not infer historical vendor ingestion times or backdate records to the underlying activity.

Deduplicate by `(source, event_id)`. Conflicting dates, stocks or categories for the same key are errors. Adapters must resolve duplicate sources before export. Retransmissions, multiple forecast years and repeated participants do not create additional events.

For surveys, assign one event per activity, stock and institution category. Multiple institutions of the same category count once. Use distinct IDs across stocks or categories. Count separate activities independently even on the same stock and date.

## Manifest

`manifest.json` must contain:

- `version="stock_events_source_v1"` and a nonempty `source_revision`.
- `event_types` with all 28 keys in the order below.
- `coverage_start` and `coverage_end` as YYYYMMDD integers.
- `complete=true`, `availability="explicit_first_available_trading_day"` and `universe="all_a_shares"`.

Coverage must include the entire A-share universe and every category, not just a filtered sample. Categories may have no events. Supply a file for every requested year, including a typed empty table for years without events.

| # | `event_type` | Event |
|---|---|---|
| 1 | `earnings_profit` | Profit forecast |
| 2 | `equity_incentive` | Equity incentive plan |
| 3 | `major_contract` | Major contract signed |
| 4 | `fiscal_subsidy` | Government subsidy |
| 5 | `shareholder_increase` | Shareholder increases stake |
| 6 | `litigation_win` | Lawsuit won |
| 7 | `negative_rumor_clarification` | Negative rumor clarified |
| 8 | `dishonest_execution_removed` | Removal from the dishonest judgment debtor list |
| 9 | `issuer_rating_upgrade` | Issuer rating upgrade |
| 10 | `earnings_loss_warning` | Loss warning |
| 11 | `enforcement_subject` | Subject of enforcement proceedings |
| 12 | `shareholder_reduction_plan` | Planned shareholder stake reduction |
| 13 | `equity_freeze` | Equity freeze |
| 14 | `regulatory_rectification` | Regulatory rectification order |
| 15 | `litigation_defendant` | Defendant in litigation |
| 16 | `dishonest_execution` | Listing as a dishonest judgment debtor |
| 17 | `issuer_rating_downgrade` | Issuer rating downgrade |
| 18 | `exchange_inquiry` | Exchange inquiry letter |
| 19 | `abnormal_auditor_change` | Unusual change of auditor |
| 20 | `seasoned_offering_termination` | Termination of follow-on offering |
| 21 | `survey_securities_asset_management` | Survey by securities asset managers |
| 22 | `survey_securities_proprietary` | Survey by proprietary trading desks |
| 23 | `survey_fund` | Survey by fund managers |
| 24 | `survey_insurance` | Survey by insurers |
| 25 | `survey_investment` | Survey by investment companies |
| 26 | `survey_foreign` | Survey by foreign institutions |
| 27 | `survey_securities` | Survey by securities firms |
| 28 | `survey_other` | Other survey |
