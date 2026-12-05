use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::factor::common::stock_daily_ops::{mask_bj, neutralize_size_sector};
use crate::factor::Factor;
use crate::operators::ts_mean;

const WINDOW: usize = 20;
const MIN_PERIODS: usize = 1;
const PRICE_FIELDS: &[&str] = &["open", "high", "low", "close", "pre_close"];

pub struct StockDailyKplus;

pub fn create() -> Box<dyn Factor> {
    Box::new(StockDailyKplus)
}

impl Factor for StockDailyKplus {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: "kplus".into(),
            aliases: vec!["KPLUS".into()],
            name: "KPLUS".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["DWZQ", "price_volume", "reversal", "daily", "neutralize", "barra", "size", "sector"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            description: "20-session rolling mean of the Williams lower-minus-upper shadow less the overnight return, both scaled by daily pre_close. Uses at least one valid session; excludes BJ and neutralizes SW L1 and Barra SIZE. Lower values are favored.".into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, PRICE_FIELDS).with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: Vec::new(),
            lookback: Lookback {
                trading_days: WINDOW - 1,
            },
        }
    }

    fn compute(&self, _context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let open = panel.column("open")?;
        let high = panel.column("high")?;
        let low = panel.column("low")?;
        let close = panel.column("close")?;
        let pre_close = panel.column("pre_close")?;
        let daily = (0..panel.shape_len())
            .map(|i| {
                daily_kplus(
                    open.values()[i],
                    high.values()[i],
                    low.values()[i],
                    close.values()[i],
                    pre_close.values()[i],
                )
            })
            .collect();
        let raw = panel
            .column_from_values(daily)?
            .ts(|values| ts_mean(values, WINDOW, MIN_PERIODS))?;
        let raw = mask_bj(&raw, panel)?;
        let factor = neutralize_size_sector(&raw, panel, data)?;
        Ok(factor.to_factor_series(self.spec()))
    }
}

fn daily_kplus(
    open: Option<f64>,
    high: Option<f64>,
    low: Option<f64>,
    close: Option<f64>,
    pre_close: Option<f64>,
) -> Option<f64> {
    fn price(value: Option<f64>) -> Option<f64> {
        value.filter(|price| price.is_finite() && *price > 0.0)
    }

    let (open, high, low, close, pre_close) = (
        price(open)?,
        price(high)?,
        price(low)?,
        price(close)?,
        price(pre_close)?,
    );
    let value = ((close - low) - (high - close) - (open - pre_close)) / pre_close;
    value.is_finite().then_some(value)
}
