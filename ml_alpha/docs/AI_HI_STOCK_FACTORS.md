# Huachuang AI+HI stock factors

Each configuration in the table writes one score per stock and trade date to the daily ML factor partition. Annual fits use 57 months for training and the next 3 months for validation, sample every five trading sessions, and use seed 42. The common window planner applies an 11-session label lookahead to both splits.

| Report | Config IDs | Model and supervision |
| --- | --- | --- |
| 1 | `rawbar_gru50_hczq`, `rawbar_gru3_hczq`, `rawbar_gru_hybrid_hczq` | 30 daily bars. Respectively use return IC on the mean of 50 components, three-class cross-entropy, and ten IC epochs followed by cross-entropy on the shared GRU. The hybrid averages the return score and the difference between take-profit and stop-loss probabilities. |
| 2 | `rawbar_patchtst`, `rawbar_tsmixer`, `rawbar_moderntcn` | 30 daily bars, three separate temporal encoders, and return IC on 50 equally weighted components. The standalone Transformer baseline is already available as `rawbar_transformer`. |
| 4 | `crossgru_daily`, `csagru_daily` | A 30-bar recurrent encoder followed by full-date stock interaction. CrossGRU uses cross-attention in both directions between market tokens and stocks. CsAGRU uses a single learned market context. |
| 5 | `crossgru2_daily_30d`, `crossgru2_daily_90d`, `crossgru2_30m` | Two temporal patch scales exchange information before cross-sectional attention. The half-hour input uses 10 trading sessions. |
| 6 | `rawbar_gru_dro`, `rawbar_gru_const`, `rawbar_gru_const_strong` | 90 daily bars with stride-3 convolution, GRU and an MLP. The return label is neutralized against CITIC level-one industries and CNE6 SIZE, then ranked. DRO uses three LIQUIDITY groups with a 25% weight floor. CONST penalizes absolute correlation above 0.2 with LIQUIDITY and Residual_Volatility, with penalty coefficients 0.01 and 0.1. |
| 7 | `decomp_gru_daily`, `decomp_gru_daily_mse` | 150 daily bars, trend/residual split, and stock interactions through five SIZE groups. The variants use IC and return-weighted MSE. |
| 8 | `decomp_grn_daily`, `decomp_grn_daily_mse`, `decomp_grn_30m` | Linear recurrent cells and 20 SIZE groups. Daily variants use 150 bars. The half-hour IC variant uses 35 sessions. Ten-session VWAP return represents the report's average-price return. |

Daily OHLC, VWAP and volume form the standard six-channel input. The half-hour versions read the project's derived 30-minute bars and calculate interval turnover from traded shares and point-in-time free float. The Decomp models neutralize the labels against Shenwan level-one industries and CNE6 SIZE. Report 8 uses the existing `future_vwap_return_10d`, while the other return-label variants use `future_close_return_10d`.

The GRU classification and hybrid configs require `future_hczq_triplebarrier_10d`. The three barrier labels use the first ±5% hit on adjusted daily closes after entry at T+1, through T+6, T+11 or T+21 for the 5-, 10- and 20-session horizons. The stored classes are 0 for stop loss, 1 for hold, and 2 for take profit. With a binary built from this revision, populate the usual label store before training these two configs.

```powershell
cargo run --release --manifest-path factor_engine/Cargo.toml -- label-metadata
cargo run --release --manifest-path factor_engine/Cargo.toml -- label-run --asset stock --frequency daily --start-date 20110101 --end-date 20251231 --labels future_hczq_triplebarrier_10d --date-batch-size 120
```

The trainable inputs, labels, and fixed cross-sectional groups are prepared before the first epoch and retained in RAM. HDFS reads use the deployment IO policy. There are no model-specific prefetch budgets or disk caches. Checkpoints follow `data/model_workspace/<factor_id>/artifacts/annual_YYYY/`; the feature columns use the common daily ML partitions under `data/factors/stock/daily`.
