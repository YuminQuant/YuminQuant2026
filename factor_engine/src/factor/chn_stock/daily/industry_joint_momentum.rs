use std::collections::HashMap;

use rayon::prelude::*;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::vector::clean;
use crate::factor::common::{ClassificationLevel, ClassificationMap};
use crate::factor::Factor;

const WINDOW: usize = 20;
const UPSIDE: usize = 5;
const DOWNSIDE: usize = 15;
const MIN_OBS: usize = 15;

struct IndustryJointMomentum;

pub fn create() -> Box<dyn Factor> {
    Box::new(IndustryJointMomentum)
}

impl Factor for IndustryJointMomentum {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: "industry_joint_momentum".into(),
            aliases: vec!["CMC".into()],
            name: "Industry Co-Momentum Combined".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["GXZQ", "price_volume", "cs_network", "momentum", "return", "daily"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            description: "GXZQ CMC: rank stock daily return times volume within the last 20 trading sessions. Proxy industry returns with the equal-weight mean of valid non-BJ constituent returns for each historical SW L1 industry and date, including the target stock. Take rank-decayed sums on the top five and bottom fifteen valid sessions, then subtract the latter. Exact endpoint weights are 1 and 0.5; no normalization or neutralization. Require at least 15 valid stock sessions and an industry return on each selected day.".into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["close", "pre_close", "vol"])
                    .with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![],
            lookback: Lookback { trading_days: WINDOW - 1 },
        }
    }

    fn compute(&self, _: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let sector = ClassificationMap::from_table(
            data.daily(DatasetId::StockSwClassification)?,
            ClassificationLevel::Sector,
        )?;

        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let closes = panel.column("close")?;
        let previous = panel.column("pre_close")?;
        let volume = panel.column("vol")?;
        let days = panel.dates();
        let stocks = panel.instruments();
        let n = stocks.len();
        let mut values = vec![None; panel.shape_len()];
        if n == 0 {
            return Ok(panel
                .column_from_values(values)?
                .to_factor_series(self.spec()));
        }
        let eligible: Vec<_> = stocks.iter().map(|code| !is_bj_stock(code)).collect();
        let history: Vec<_> = days
            .par_iter()
            .enumerate()
            .map(|(day, &date)| {
                let mut totals = HashMap::<&str, (f64, usize)>::new();
                let mut ranked_inputs = vec![(None, None); n];
                for (j, code) in stocks.iter().enumerate() {
                    let i = day * n + j;
                    if !eligible[j] || !panel.is_present_offset(i) {
                        continue;
                    }
                    let (Some(ret), Some(vol)) = (
                        daily_return(closes.values()[i], previous.values()[i]),
                        clean(volume.values()[i]).filter(|v| *v > 0.0),
                    ) else {
                        continue;
                    };
                    let industry = sector.group_for(date, code);
                    if let Some(industry) = industry {
                        let (sum, count) = totals.entry(industry).or_default();
                        *sum += ret;
                        *count += 1;
                    }
                    ranked_inputs[j] = (clean(Some(ret * vol)), industry);
                }
                // Resolve each historical benchmark once, before reusing it in rolling windows.
                ranked_inputs
                    .into_iter()
                    .map(|(score, industry)| {
                        let benchmark = industry.and_then(|industry| {
                            let &(sum, count) = totals.get(industry)?;
                            clean(Some(sum / count as f64))
                        });
                        (score, benchmark)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let up = weights::<UPSIDE>();
        let down = weights::<DOWNSIDE>();
        values.par_chunks_mut(n).enumerate().for_each(|(end, row)| {
            if end + 1 < WINDOW || !panel.is_target_date(days[end]) {
                return;
            }
            let start = end + 1 - WINDOW;
            for (j, value) in row.iter_mut().enumerate() {
                if !panel.is_present_offset(end * n + j) || !eligible[j] {
                    continue;
                }
                let mut ranked = [(0.0, 0usize); WINDOW];
                let mut count = 0;
                for day in start..=end {
                    if let Some(score) = history[day][j].0 {
                        ranked[count] = (score, day);
                        count += 1;
                    }
                }
                if count < MIN_OBS {
                    continue;
                }
                let ranked = &mut ranked[..count];
                ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let industry_ret = |&(_, idx): &(f64, usize)| history[idx][j].1;
                let up = weighted_sum(ranked.iter().rev().take(UPSIDE).map(industry_ret), &up);
                let down = weighted_sum(ranked.iter().take(DOWNSIDE).map(industry_ret), &down);
                *value = up.zip(down).and_then(|(a, b)| clean(Some(a - b)));
            }
        });
        Ok(panel
            .column_from_values(values)?
            .to_factor_series(self.spec()))
    }
}

fn daily_return(close: Option<f64>, previous: Option<f64>) -> Option<f64> {
    let close = clean(close).filter(|v| *v > 0.0)?;
    let previous = clean(previous).filter(|v| *v > 0.0)?;
    clean(Some(close / previous - 1.0))
}

fn weights<const N: usize>() -> [f64; N] {
    std::array::from_fn(|rank| 2.0_f64.powf(-(rank as f64) / (N - 1) as f64))
}

fn weighted_sum(values: impl Iterator<Item = Option<f64>>, weights: &[f64]) -> Option<f64> {
    values
        .zip(weights)
        .try_fold(0.0, |total, (value, w)| Some(total + value? * w))
}
