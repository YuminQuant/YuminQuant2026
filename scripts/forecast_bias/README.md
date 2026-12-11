# Forecast Bias

This tool compares local annual analyst forecasts with disclosed financial results, grouping errors by forecast horizon, company size and industry. It neither downloads data nor modifies consensus tables or produces trading factors.

## Setup and usage

Requires Python 3.11+, pandas, numpy, pyarrow and matplotlib. Run from the repository root; data paths default to `config.toml`.

```bash
python scripts/forecast_bias/analyze.py --start-date 20220101 --end-date 20231231 --metric np --forecast-year 2023 --as-of 20260424
python scripts/forecast_bias/analyze.py --start-date 20220101 --end-date 20231231 --metric op_rt --industry sw --as-of 20260424 --save-observations
```

| Option | Meaning |
|---|---|
| `--start-date / --end-date` | Inclusive report dates, not forecast fiscal years |
| `--metric` | `np` for net profit, `op_rt` for revenue or `eps` for earnings per share |
| `--forecast-year` | Optional fiscal years; annual Q4 forecasts only |
| `--as-of` | Actual-disclosure cutoff; defaults to today and cannot precede end-date |
| `--industry` | `ci` for CITIC level 1 (default) or `sw` for Shenwan level 1 |
| `--size-bins` | Size groups, default 10 |
| `--min-actual-abs` | Minimum absolute actual value, default 0 |
| `--config / --data-root` | Configuration or data root |
| `--output-dir` | A new, non-existing output directory |
| `--save-observations` | Save observation-level results |

Run `python scripts/forecast_bias/analyze.py --help` for more options.

## Methodology

Absolute error is `abs(forecast - actual) / abs(actual)` and signed error is `(forecast - actual) / abs(actual)`. The calculation excludes zero actuals, accepts negative actuals and uses the original denominator without clipping. Near-zero actuals can produce extreme errors. Use medians, quantiles and counts to interpret the results.

Forecast metrics `np`, `op_rt` and `eps` map to actual fields `n_income_attr_p`, `revenue` and `basic_eps`. The tool converts monetary actuals from yuan to ten-thousand yuan. EPS uses its original unit and has no extra share-count adjustment. Use the first consolidated annual disclosure (type 1 or 4), dating it with `f_ann_date` and falling back to `ann_date`. On ties, prefer type 1 and then a higher `update_flag`. A missing value in the first disclosure stays missing.

Evaluate only reports that precede disclosure. Where stock, report date, institution, author, title and fiscal year match, retain the earliest update. Forecasts on different dates receive equal weight.

Size uses market data on or before the report date; industry uses historical membership. Horizon is the month difference between actual disclosure and report publication. Each grouping uses its available observations, with fiscal-year breakdowns.

## Outputs and limitations

The default output is `output/<metric>_<date>_<timestamp>/` under this directory. It contains comparison plots, `bias_by_*.csv`, `run_metadata.json` and optional `observations.parquet`. Run metadata records the exclusions. Evaluation requires a disclosed actual value.

This is retrospective descriptive research, not a strictly PIT trading signal. Vendor update timestamps do not establish first availability, overwritten history cannot be recovered, and actual-disclosure months are hindsight information. The tool does not filter ST/new listings or report categories, or generate analyst weights.
