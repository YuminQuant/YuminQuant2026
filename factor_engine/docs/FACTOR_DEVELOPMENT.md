# Factor Development Navigation

This file is intentionally a short navigation page. For the full tutorial, read:

```text
factor_engine/docs/FACTOR_DEVELOPMENT_README.md
```

## Common Entry Points

```text
factor_engine/src/factor/chn_stock/daily/      stock daily factor files
factor_engine/src/factor/chn_stock/minute/     true minute-frequency factors
factor_engine/src/factor/future/daily/         future daily factor files
factor_engine/src/factor/common/               reusable panel/minute/raw helpers
factor_engine/src/operators/time_series/       time-series operators
factor_engine/src/operators/cross_sectional/   cross-sectional operators
```

## Minimal Workflow

1. Create one `.rs` file with a snake_case id.
2. Declare metadata, tags, dependencies, lookback, and aliases in `spec()`.
3. Implement the formal formula in `compute()`.
4. For minute-derived factors, add intraday raw specs and `minute_compute()`.
5. Validate with metadata, plan, and a one-day run.

## Useful Commands

```powershell
cargo run --release --manifest-path factor_engine\Cargo.toml -- metadata
cargo run --release --manifest-path factor_engine\Cargo.toml -- plan --asset stock --frequency daily --start-date 20260424 --end-date 20260424 --factors your_factor
cargo run --release --manifest-path factor_engine\Cargo.toml -- run --asset stock --frequency daily --start-date 20260424 --end-date 20260424 --factors your_factor --profile
cargo run --release --manifest-path factor_engine\Cargo.toml -- run --asset stock --frequency daily --start-date 20260424 --end-date 20260424 --factors your_factor --profile --refresh-minute-cache
```

## Full Guide

See [./FACTOR_DEVELOPMENT_README.md](./FACTOR_DEVELOPMENT_README.md).
