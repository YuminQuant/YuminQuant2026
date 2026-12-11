<p align="center">
  <img src="docs/logo_v1.png" alt="YuminQuant logo" width="360">
</p>

# YuminQuant

YuminQuant is a local-first quantitative research workspace connecting data collection, derived datasets, factor research, machine learning and backtesting. Python provides downloaders, models and analysis; Rust provides factors, labels, risk exposures and simulation. Data is stored as Parquet and managed separately from source code.

## Features and modules

| Module | Scope | Guide |
|---|---|---|
| `data_manager`, `scripts` | Market, financial, analyst, business and fund data. Historical and incremental updates | [Data commands](docs/UPDATE_COMMANDS.md) |
| `factor_engine` | Stock and futures factors, labels, risk exposures, derived data, cross-sectional backtests and event-driven strategies | [Rust engine](factor_engine/README.md) |
| `ml_alpha` | Model signals and end-to-end factors: training, inference and feature materialization | [ML Alpha](ml_alpha/README.md) |
| `analysis_tools` | Backtest loading, performance/IC reports and plots | [Analysis](analysis_tools/README.md) |
| `strategy_config` | Stock and futures strategy configurations | [Strategy configs](strategy_config/README.md) |

Data permissions, historical coverage and update schedules vary by endpoint. Available code does not imply that its input data is already present.

## Setup

Install Rust stable/Cargo and a Python environment suitable for the selected modules. Run the following commands from the repository root; forward-slash paths work in PowerShell and common Linux shells.

```bash
python -m pip install pandas numpy pyarrow tqdm tomli tushare
cp config.example.toml config.toml
cargo check --manifest-path factor_engine/Cargo.toml
```

Set your own `[paths].base_data_dir`, API credentials and rate limits in `config.toml`. Do not copy another machine's absolute paths. Install model and plotting dependencies separately as described in their module guides.

If the template omits the data root, add it inside the existing `[paths]` section without duplicating that section:

```toml
base_data_dir = "data"
```

This relative path assumes commands run from the repository root; an absolute path is also supported.

## Typical workflow

Prepare calendars and required raw inputs first, followed by any required derived data, labels or risk exposures. Start with one factor over a short interval before expanding a run.

```bash
python scripts/update_incremental.py --groups calendar stock_static
python scripts/update_incremental.py --groups stock_daily --start-date 20260420 --end-date 20260424
cargo run --release --manifest-path factor_engine/Cargo.toml -- metadata
cargo run --release --manifest-path factor_engine/Cargo.toml -- list --asset stock --frequency daily --ids-only true
cargo run --release --manifest-path factor_engine/Cargo.toml -- plan --asset stock --frequency daily --start-date 20260420 --end-date 20260424 --factors ret20
python scripts/yq.py run --asset stock --frequency daily --start-date 20260420 --end-date 20260424 --factors ret20 --date-batch-size 120 --profile
```

`plan` inspects execution without producing factors; it is not a complete data-quality check. Example dates are not restrictions, and lookback windows can require earlier inputs.

## Data and outputs

These paths are relative to the configured data root. Raw datasets and generated outputs are not distributed through Git.

```text
chn_stock_data/                           A-share inputs
fund_data/                                Fund data
derived/                                  Derived datasets
factors/{asset}/{frequency}/{year}/       Formal factors
label/{asset}/{frequency}/{year}/         Return labels
barra/{asset}/daily/CNE6/{year}/          Risk exposures
models/{year}/                            Model signals
model_workspace/                          Model artifacts and feature caches
backtest/                                 Factor backtests
strategy/                                 Strategy simulations
```

Model signals, formal factors and strategy account returns are distinct outputs. The unified entrypoint defaults to local IO and can delegate remote storage/scheduling to an external adapter. See [execution and storage](factor_engine/docs/ARTIFACT_STORAGE.md).

## Documentation

- [Download granularity](docs/DOWNLOAD_GRANULARITY.md) · [Fund data](docs/fund_data.md)
- [Factor development](factor_engine/docs/FACTOR_DEVELOPMENT_README.md)
- [Financial PIT factors](factor_engine/docs/FINANCIAL_FACTOR_DEVELOPMENT_README.md)
- [Fund-holdings factors](factor_engine/docs/FUND_HOLDINGS_FACTOR_DEVELOPMENT_README.md)
- [Consensus indicators](factor_engine/docs/CONSENSUS_DERIVED_README.md)
- [ML training workflow](ml_alpha/docs/TRAINING_WORKFLOW.md)
- [Strategy development](factor_engine/docs/STRATEGY_README.md)

## Safety and license

Keep credentials, local configuration, datasets, models and validation artifacts untracked; inspect `git status` before committing. Environment-specific authentication and company deployment configuration belong outside the public project. Keep validation scripts and artifacts in ignored `tmp/`.

Licensed under Apache License 2.0; see [LICENSE](LICENSE).
