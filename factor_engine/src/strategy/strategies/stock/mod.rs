mod model_ranks;
pub mod strategy_001;
pub mod strategy_002;
pub mod strategy_003;

use crate::error::{err, Result};
use crate::strategy::config::StrategyRunConfig;

#[derive(Clone, Copy)]
struct TurnoverPolicy {
    // The optimizers use half the sum of absolute trades.
    base: f64,
    step: f64,
    maximum: f64,
    two_way: bool,
}

impl TurnoverPolicy {
    fn from_config(config: &StrategyRunConfig, two_way: bool) -> Result<Self> {
        let params = &config.strategy_params;
        let read = |key: &str, default: f64| -> Result<f64> {
            Ok(params.get(key).map(|v| v.parse()).transpose()?.unwrap_or(default))
        };
        if two_way {
            let base = read("two_way_turnover_limit", 0.20)?;
            let step = read("two_way_turnover_step", 0.01)?;
            let maximum = read("two_way_turnover_max", 0.25)?;
            if params.contains_key("one_way_turnover_limit")
                || !(0.0..=2.0).contains(&base)
                || !(base..=2.0).contains(&maximum)
                || !(0.0001..=2.0).contains(&step)
            {
                return Err(err("invalid two-way turnover settings"));
            }
            Ok(Self { base: base / 2.0, step: step / 2.0, maximum: maximum / 2.0, two_way })
        } else {
            let base = read("one_way_turnover_limit", 0.20)?;
            if !(0.0..=1.0).contains(&base) {
                return Err(err("one_way_turnover_limit must be in [0, 1]"));
            }
            Ok(Self { base, step: 0.10, maximum: 1.0, two_way })
        }
    }

    fn solve<T>(
        self,
        date: i32,
        initial: bool,
        mut solve: impl FnMut(f64) -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        let mut attempt = 0;
        loop {
            let limit = (self.base + f64::from(attempt) * self.step).min(self.maximum);
            if attempt > 0 {
                if self.two_way {
                    eprintln!("[rebalance] {date} retry two_way_turnover_limit={:.4}", 2.0 * limit);
                } else {
                    eprintln!("[rebalance] {date} retry one_way_turnover_limit={limit:.4}");
                }
            }
            let result = solve(limit)?;
            if result.is_some() || initial || limit >= self.maximum {
                return Ok(result);
            }
            attempt += 1;
        }
    }
}
