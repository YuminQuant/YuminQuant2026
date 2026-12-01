use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, Frequency, LabelSeries, LabelSpec, Lookahead,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::label::Label;

pub(super) struct HczqTripleBarrier {
    pub(super) horizon: usize,
}

impl Label for HczqTripleBarrier {
    fn spec(&self) -> LabelSpec {
        let horizon = self.horizon;
        let end = horizon + 1;
        LabelSpec {
            id: format!("future_hczq_triplebarrier_{horizon}d"),
            aliases: Vec::new(),
            name: format!("Stock HCZQ {horizon}-day adjusted close triple-barrier class"),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "1.0.0".to_string(),
            tags: ["label", "classification", "adjusted", "daily", "hczq"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            description: format!(
                "First -/+5% hit after t+1 close through t+{end}: 0 stop, 1 hold, 2 take profit."
            ),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["close"]).with_panel_only(),
                DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only(),
            ],
            lookahead: Lookahead { trading_days: end },
        }
    }

    fn compute(&self, _context: &FactorContext, data: &DataPool) -> Result<LabelSeries> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let adjustment =
            panel.column_from_panel(data.daily_panel(DatasetId::StockAdjFactor)?, "adj_factor")?;
        let close = panel
            .column("close")?
            .zip_binary(&adjustment, |price, factor| positive(price? * factor?))?;
        let horizon = self.horizon;
        let classes = close.ts_parallel(|prices| {
            (0..prices.len())
                .map(|idx| barrier_class(prices.get(idx + 1..=idx + horizon + 1)?))
                .collect()
        })?;
        Ok(classes.to_label_series(self.spec()))
    }
}

fn positive(value: f64) -> Option<f64> {
    (value.is_finite() && value > 0.0).then_some(value)
}

fn barrier_class(path: &[Option<f64>]) -> Option<f64> {
    let entry = path[0]?;
    for &price in &path[1..] {
        let price = price?;
        if price >= 1.05 * entry {
            return Some(2.0);
        }
        if price <= 0.95 * entry {
            return Some(0.0);
        }
    }
    Some(1.0)
}
