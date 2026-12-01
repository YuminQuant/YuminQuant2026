use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, Frequency, IntradayDailyRawRequest,
    LabelSeries, LabelSpec, Lookahead,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::label::Label;

pub(super) struct OpeningVwapReturn {
    pub(super) minutes: usize,
    pub(super) horizon: usize,
}

impl OpeningVwapReturn {
    fn raw_id(&self) -> String {
        format!("open_{}m_vwap", self.minutes)
    }
}

impl Label for OpeningVwapReturn {
    fn spec(&self) -> LabelSpec {
        let minutes = self.minutes;
        let horizon = self.horizon;
        let end = horizon + 1;
        let raw_id = self.raw_id();
        LabelSpec {
            id: format!("future_{raw_id}_return_{horizon}d"),
            aliases: Vec::new(),
            name: format!("Stock future {horizon}-day opening {minutes}-minute adjusted VWAP"),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.4.0".to_string(),
            tags: ["label", "future_return", "adjusted", "vwap", "minute_vwap", &raw_id, "daily"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            description: format!(
                "Future adjusted return from t+1 09:31-09:{:02} VWAP to t+{end} 09:31-09:{:02} VWAP.",
                30 + minutes, 30 + minutes
            ),
            dependencies: vec![DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only()],
            lookahead: Lookahead { trading_days: end },
        }
    }

    fn intraday_raw_dependencies(&self) -> Vec<IntradayDailyRawRequest> {
        vec![IntradayDailyRawRequest::new(&self.raw_id(), 0)]
    }

    fn compute(&self, _context: &FactorContext, data: &DataPool) -> Result<LabelSeries> {
        let raw_id = self.raw_id();
        let panel = data.intraday_daily_raw_panel(&raw_id)?;
        let adjustment =
            panel.column_from_panel(data.daily_panel(DatasetId::StockAdjFactor)?, "adj_factor")?;
        let raw_vwap = panel.column(&raw_id)?;
        let adjusted = raw_vwap.zip_binary(&adjustment, |vwap, factor| {
            Some(vwap.filter(|v| !v.is_nan())? * factor.filter(|v| !v.is_nan())?)
        })?;
        let horizon = self.horizon;
        let returns = adjusted.ts_parallel(|values| {
            (0..values.len())
                .map(|idx| {
                    let start = values
                        .get(idx + 1)
                        .copied()
                        .flatten()
                        .filter(|v| !v.is_nan())?;
                    let end = values
                        .get(idx + horizon + 1)
                        .copied()
                        .flatten()
                        .filter(|v| !v.is_nan())?;
                    (start.abs() > f64::EPSILON).then(|| end / start - 1.0)
                })
                .collect()
        })?;
        Ok(returns.to_label_series(self.spec()))
    }
}
