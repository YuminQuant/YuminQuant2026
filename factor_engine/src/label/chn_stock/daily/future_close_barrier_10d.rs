use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, Frequency, LabelSeries, LabelSpec, Lookahead,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::label::Label;

pub struct StockDailyFutureCloseBarrier10d;

pub fn create() -> Box<dyn Label> {
    Box::new(StockDailyFutureCloseBarrier10d)
}

impl Label for StockDailyFutureCloseBarrier10d {
    fn spec(&self) -> LabelSpec {
        LabelSpec {
            id: "future_close_barrier_10d".to_string(),
            aliases: Vec::new(),
            name: "Stock 10-day adjusted close first-hit class".to_string(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "1.0.0".to_string(),
            tags: ["label", "classification", "adjusted", "daily"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            description:
                "First -/+5% hit after t+1 close through t+11: 0 stop, 1 hold, 2 take profit."
                    .to_string(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["close"]).with_panel_only(),
                DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only(),
            ],
            lookahead: Lookahead { trading_days: 11 },
        }
    }

    fn compute(&self, _context: &FactorContext, data: &DataPool) -> Result<LabelSeries> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let adjustment =
            panel.column_from_panel(data.daily_panel(DatasetId::StockAdjFactor)?, "adj_factor")?;
        let close = panel
            .column("close")?
            .zip_binary(&adjustment, |price, factor| positive(price? * factor?))?;
        let classes = close.ts_parallel(|prices| {
            (0..prices.len())
                .map(|idx| barrier_class(prices.get(idx + 1..=idx + 11)?))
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
