# `liquidity_001`: Futures Main-Contract Liquidity Pool

## Selection rules

1. Use the 240 futures trading sessions ending on the final trading session of the previous year, inclusive.
2. For each product and session, resolve the actual main contract from the existing main-contract mapping and use that contract's daily volume (`vol`). A complete 240-session main-contract volume history establishes the minimum listing history. Valid zero volumes enter the average. Missing values stay missing.
3. Include every product with a complete history and an average daily volume of at least 10,000 lots per session.
4. Membership is fixed for the following year. For each session, emit the actual main contract using the existing mapping and symbol format. A missing product mapping produces no row for that product. A session with no mapping is skipped and reported.

Each `YYYY.parquet` contains `trade_date` (`YYYYMMDD`), `ts_code` (product code), and `mapping_ts_code` (actual main-contract code). Reruns replace only requested sessions with source mappings. If the previous year's ranking inputs are revised, regenerate the full affected year.
