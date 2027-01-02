# Strategy README

The strategy module is for concrete trading simulations. It differs from `backtest`: `backtest` is a fast factor test with returns and IC; `strategy-run` is an event-driven account simulator where strategies place orders and the engine handles execution, costs, positions, margin, and PnL.

## Quick Runs

```powershell
cargo run --release --manifest-path factor_engine\Cargo.toml -- strategy-run --config strategy_config\stock\strategy_001.toml
cargo run --release --manifest-path factor_engine\Cargo.toml -- strategy-run --config strategy_config\future\ag_sma_20.toml
cargo run --release --manifest-path factor_engine\Cargo.toml -- strategy-run --config strategy_config\future\ag_sma_20.toml --detail true
```

Output:

```text
data/strategy/{asset_class}/{strategy_id}/holdings.parquet
```

`holdings.parquet` holds one end-of-day snapshot per trading session. `detail=true` enables a separate `trades.parquet` with one row per fill across stocks and futures.

For futures, `product_pnl = true` under `[output]` enables daily product attribution with an account reconciliation check. Use `cta_strategy.ipynb` or `analysis_tools/yq_analysis/future/strategy/report.py` for analysis. The output directory also contains a copy of the input configuration as `run_config.toml`.

## Event Loop

Fixed timing:

```text
load current bar
-> call on_start() once, at the first available frame
-> fill pending orders at current bar open
-> on the first frame of the session, call on_session_open() and fill its orders
-> call on_bar_open() and fill its orders at current bar open
-> update account and mark to market at current bar close
-> process stock lifecycle exits when due
-> call strategy.on_bar()
-> queue new orders for next bar open
-> call on_session_end() on the last frame of the trading date
-> write fills when detail is enabled and the account snapshot at session end
```

`on_fill()` follows each matching pass. `on_session_open()` runs after pending orders on the first frame; its orders can fill at that frame's open. `on_bar_open()` runs on every frame and submits orders for the current open. Orders from `on_bar()` are attempted on the next frame. Missing bars and unfilled balances are not automatically retried.

Open callbacks expose the full bar through the context, but strategy decisions must use only information available at the open. The matcher uses full-minute volume as a fill cap. Orders created in `on_start()`, `on_fill()`, `on_session_end()` or `on_end()` are currently discarded.

## Strategy Trait

```rust
// Main replay callbacks; see strategy.rs for the complete trait.
pub trait Strategy {
    fn name(&self) -> &'static str;
    fn on_start(&mut self, ctx: &mut StrategyContext) -> Result<()> { Ok(()) }
    fn on_session_open(&mut self, ctx: &mut StrategyContext, event: &SessionOpenEvent) -> Result<()> { Ok(()) }
    fn on_bar_open(&mut self, ctx: &mut StrategyContext, event: &BarEvent) -> Result<()> { Ok(()) }
    fn on_bar(&mut self, ctx: &mut StrategyContext, event: &BarEvent) -> Result<()>;
    fn on_fill(&mut self, ctx: &mut StrategyContext, event: &FillEvent) -> Result<()> { Ok(()) }
    fn on_session_end(&mut self, ctx: &mut StrategyContext, event: &BarEvent) -> Result<()> { Ok(()) }
    fn on_end(&mut self, ctx: &mut StrategyContext) -> Result<()> { Ok(()) }
}
```

The preparation hooks are defined in [strategy.rs](../src/strategy/strategy.rs).

| Hook | Purpose and order |
|---|---|
| `prepare_run(config, dates)` | Initialize the run |
| `prepare_future_run(config, calendar, dates)` | Initialize futures mappings and warmup dates |
| `select_future_contracts(config, date, contracts)` | Select contracts before daily IO; the engine also includes held contracts |
| `session_files(config, date, symbols)` | Declare extra daily inputs after selection |
| `on_session_inputs(date, inputs)` | Receive loaded inputs on the replay thread |
| `prepare_session(config, account, date)` | Prepare daily state; stocks also use its pre-IO return value for selection without today's signal |
| `input_batch_days()` | Defaults to 1; batching is restricted to eligible stock minute runs and must respect decision boundaries |

`session_files` returns `SessionFile` declarations. `on_session_inputs` receives `SessionInputs` indexed by name on the replay thread. Use `[session_inputs.<name>]` to declare additional daily Parquet inputs in TOML. See the [strategy configuration guide](../../strategy_config/README.md).

A strategy can access:

```rust
ctx.config()                      // TOML config and strategy params
ctx.account()                     // cash, equity, positions, PnL
ctx.market()                      // current bars and prices
ctx.order_quantity(symbol, qty)   // signed quantity order
ctx.order_target_quantity(symbol, target_qty)
ctx.order_value(symbol, value)
ctx.order_target_value(symbol, target_value)
```

Positive `order_quantity` buys or goes long; negative values sell or go short. Stock is long-only by default; futures support long, short, and reversal.

The futures CTA uses explicit order-side methods and the SMA uses signed net positions.

```rust
ctx.order_future_side(symbol, OrderSide::Buy, lots, signal_time);   // open long
ctx.order_future_side(symbol, OrderSide::Sell, lots, signal_time);  // close long
ctx.order_future_side(symbol, OrderSide::Short, lots, signal_time); // open short
ctx.order_future_side(symbol, OrderSide::Cover, lots, signal_time); // close short
ctx.account().future_position(symbol, side); // Buy/Sell -> long; Short/Cover -> short
ctx.account().futures_positions();          // both sides, including held old contracts
```

Explicit-side CTA orders require daily contract specifications (`daily_costs = true`). Long and short positions are stored separately; use `future_position()` rather than net-position helpers. Matching checks lot size, remaining minute volume, margin and configured price limits, processing orders in submission order. Minimum opening quantities use daily API records first and dated fallback rules otherwise; closing minimums are independent. See [quantity sources and effective dates](FUTURE_ORDER_LIMITS.md).

## Built-In Strategies

### Stock Top Signal Equal Weight

Config:

```text
strategy_config/stock/strategy_001.toml
```

Logic:

- Read the configured `signal_id`, such as `mdl_000019`, from `data/models/{year}/{date}.parquet`.
- Rebalance every `rebalance_days` trading days. Exclude `.BJ` and select the `top_n` highest signals. Target equal market value as a share of account equity.
- When an open buy slot hits the minute opening price limit, replace the stock with the next eligible name by signal rank. Cancel the original buy order for that rebalance.
- `[strategy].limit_replacement_candidates` sets the maximum number of candidates loaded. It defaults to `top_n`. Set it to `0` to disable replacement.

Run:

```powershell
cargo run --release --manifest-path factor_engine\Cargo.toml -- strategy-run --config strategy_config\stock\strategy_001.toml
```

### Futures SMA

Config:

```text
strategy_config/future/ag_sma_20.toml
```

Logic:

- Use minute replay and filter AG contracts with `[market].products = "AG"`.
- Maintain an SMA separately for each contract. Target long above the SMA and short below it.
- Add `add_quantity` to an existing same-side position. Margin usage is subject to `[future].max_margin_ratio`.

Run:

```powershell
cargo run --release --manifest-path factor_engine\Cargo.toml -- strategy-run --config strategy_config\future\ag_sma_20.toml
cargo run --release --manifest-path factor_engine\Cargo.toml -- strategy-run --config strategy_config\future\ag_sma_20.toml --detail true
```

### Model CTA

`CtaStrategy001` is implemented in [cta_strategy_001.rs](../src/strategy/strategies/future/cta_strategy_001.rs), registered as `future::cta_strategy_001`, and configured by [mdl_100000.toml](../../strategy_config/future/mdl_100000.toml).

- Read `trade_date`, `ts_code`, `trade_time` and the required `[strategy].signal_id` column from `<model_root>/future/minute_1m/YYYY/YYYYMMDD.parquet`. The model root defaults to `models` under the data root. Override it with `[paths].model_root`. Date mismatches and duplicate contract-time keys are errors. Missing files and nonfinite signals produce no trading signal.
- Compute daily P1, P3, P97 and P99 from each product's ordinary main-contract signal over the previous five sessions and average each threshold. A day missing a valid quantile prevents new entries for that product. Read the current session's signal only in its `on_bar` callback.
- Enter long strictly above P99 and short strictly below P1. Each side uses one minimum trading unit. Same-side signals leave the position size unchanged. Store the order intent in `on_bar` and submit it at the next available `on_bar_open` for that contract. Reversals submit the close before the entry. Fills remain subject to available volume, margin and price limits.
- Stop entering and attempt liquidation every minute during the last five minutes of the contract's day session. On the next trading date, prioritize liquidation of any overnight position and retain market data for the original contract. Assign night bars to the corresponding trading date.
- `strategy_class` selects the implementation, `strategy_id` identifies the experiment output, and `[strategy].signal_id` selects the signal. The lookback, thresholds and liquidation timing are defined in the implementation.

```toml
strategy_class = "future::cta_strategy_001"
strategy_id = "mdl_100000"

[strategy]
signal_id = "mdl_100000"
```

Futures spread and slippage are configured in ticks only; `slippage_bps` is rejected. Exchange fees still come from daily snapshots. Stock bps settings are unchanged.

```powershell
cargo run --release --manifest-path factor_engine\Cargo.toml -- strategy-run --config strategy_config\future\mdl_100000.toml --detail true
```

## CTA entry pool

### CTA 001 Exit Rules

Long positions exit strictly below P3 and short positions exit strictly above P97. All thresholds use the average of the past five daily quantiles. Execute at the next available bar. An opposite entry can be submitted with an outstanding close, which retries on subsequent bars. The strategy exits in the last five minutes and continues on the next session if needed.

CTA 001 has no holding-time limit.

### CTA 002 fixed holding period

Select `future::cta_strategy_002` and set a positive integer
`[strategy].holding_bars`. See [the five-bar example](../../strategy_config/future/cta_002_h05.toml).
Use a distinct strategy ID for each signal and horizon. Entry thresholds, contract
selection, liquidation and transaction costs follow CTA 001.

An entry filled at open i targets open i + holding_bars on the same contract.
Only observed contract bars advance the clock, including bars without scores.
While invested, ignore all new entry and reversal signals. Retry any unfilled
exit on subsequent opens. A new intent requires a signal observed while flat.
The final five minutes and overnight liquidation take precedence over the timer.

Set `pool_id = "liquidity_001"` under `[future]` in `mdl_100000.toml`. New entries require the exact contract in that day's pool and must pass any `[market]` filter. A missing pool session disables entries. Held contracts remain eligible for standard exits, including overnight liquidation after a pool change or contract roll. P99/P1 still use the ordinary main-contract signals from the previous five sessions. Omitting `pool_id` selects the ordinary main-contract mapping for entries.

## holdings.parquet Columns

Core columns:

```text
strategy_id, asset_class, trade_date, trade_time
cash, account_pnl, realized_pnl_cum, net_realized_pnl_cum, unrealized_pnl
gross_market_value, net_market_value, margin_required, available_margin
position_count, buy_count, sell_count, short_count, cover_count
symbols_json, quantities_json, signed_quantities_json, directions_json
avg_costs_json, market_values_json, unrealized_pnls_json
multipliers_json, margin_ratios_json, margin_values_json
trade_symbols_json, trade_sides_json, trade_quantities_json
trade_signed_quantities_json, trade_prices_json, trade_realized_pnls_json, trade_net_pnls_json
```

JSON fields use `"[]"` when empty. `directions_json` and `trade_sides_json` store numeric directions. Stock longs are positive and futures shorts are negative.

## Add A Strategy

1. Create a `.rs` file under the relevant asset class.

   ```text
   factor_engine/src/strategy/strategies/stock/my_strategy.rs
   factor_engine/src/strategy/strategies/future/my_cta.rs
   ```

2. Implement `Strategy` and a configuration constructor, such as `CtaStrategy001::from_config()` returning `Result<Self>` or `SmaStrategy::from_context_config()`. Read and validate custom parameters from `config.strategy_params`.

3. Declare the module in the asset class `mod.rs`. For example, add `pub mod my_cta;` to `strategies/future/mod.rs`. Then import the type and register its `strategy_class` in `engine.rs::create_strategy()`.

   ```rust
   // engine.rs imports
   use crate::strategy::strategies::future::my_cta::MyCta;

   // create_strategy() match arm; constructor returns Result<Self>
   "future::my_cta" => Ok(Box::new(MyCta::from_config(config)?)),
   ```

4. Add a TOML file under `strategy_config/{asset}/`. Use a `strategy_class` that matches the factory registration and a distinct `strategy_id` for each experiment.

5. Run the configured strategy.

   ```powershell
   cargo run --release --manifest-path factor_engine\Cargo.toml -- strategy-run --config strategy_config\stock\my_strategy.toml
   ```

## Validation

Rust tests remain in the repository, including `strategy/tests.rs` referenced by `engine.rs`. Some use the system temporary directory; ensure temporary paths and tool caches are on an allowed drive before running them. Keep new validation scripts, fixtures, benchmarks and generated artifacts under ignored `tmp/`, never commit or push them, and keep `ml_alpha/tests/` untracked.

```powershell
cargo fmt --manifest-path factor_engine\Cargo.toml
cargo check --release --all-targets --manifest-path factor_engine\Cargo.toml
```

Suggested checks:

- Orders from `on_bar` execute at the next bar open.
- Orders from `on_session_open` execute at the session's first bar open.
- Manually reconcile PnL for buys, sells, short entries, short exits and reversals.
- Check stock lot sizes, cash constraints, fees and slippage.
- Check futures multipliers, margin ratios and margin caps.
