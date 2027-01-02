//! Fixed-horizon variant of the minute CTA. Both variants use the same
//! main-contract selection, entry quantiles, order routing and liquidation.
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use crate::error::{err, Result};
use crate::strategy::config::StrategyRunConfig;

pub type CtaStrategy002 = super::cta_strategy_001::MinuteCta<true>;

pub(super) struct FixedHolding {
    bars: usize,
    elapsed: BTreeMap<String, usize>,
}

impl FixedHolding {
    pub(super) fn from_config(config: &StrategyRunConfig) -> Result<Self> {
        let bars = config
            .strategy_params
            .get("holding_bars")
            .and_then(|s| s.parse::<NonZeroUsize>().ok())
            .ok_or_else(|| err("cta_strategy_002 requires positive [strategy].holding_bars"))?;
        Ok(Self {
            bars: bars.get(),
            elapsed: BTreeMap::new(),
        })
    }

    // The entry bar counts as the first completed bar. The order is
    // executed at the next open, so entry at i exits at i + holding_bars.
    pub(super) fn due_after_close(&mut self, symbol: &str) -> bool {
        let count = self.elapsed.entry(symbol.to_owned()).or_default();
        *count = count.saturating_add(1);
        *count >= self.bars
    }

    pub(super) fn closed(&mut self, symbol: &str) {
        self.elapsed.remove(symbol);
    }
}
