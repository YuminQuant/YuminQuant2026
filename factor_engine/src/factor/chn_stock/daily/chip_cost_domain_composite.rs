use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::factor::common::chip::{daily_vwap, finite, percent_to_decimal};
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::Factor;
use crate::operators::{cs_regression_residual, cs_zscore};

const WINDOW: usize = 252;
const LARGE: &str = "000300.SH";
const MID: &str = "000905.SH";

struct DomainChip;
pub fn create() -> Box<dyn Factor> {
    Box::new(DomainChip)
}

// A block maps incoming [volume, notional] to survival * incoming + new lots.
// Composition keeps the correct age-specific survival even across a full turnover.
#[derive(Clone, Copy)]
struct Block {
    survival: f64,
    lots: [[f64; 2]; 2],
}
impl Block {
    const EMPTY: Self = Self {
        survival: 1.,
        lots: [[0.; 2]; 2],
    };

    fn day(turn: Option<f64>, price: Option<f64>, buys: [Option<f64>; 2]) -> Self {
        let survival = 1. - percent_to_decimal(turn).unwrap_or(0.).clamp(0., 1.);
        let lots = buys.map(|v| match (finite(v), price) {
            (Some(v), Some(p)) if v > 0. => [v, v * p],
            _ => [0., 0.],
        });
        Self { survival, lots }
    }

    fn then(self, new: Self) -> Self {
        let mut out = new;
        out.survival *= self.survival;
        for (dst, src) in out
            .lots
            .iter_mut()
            .flatten()
            .zip(self.lots.iter().flatten())
        {
            *dst += new.survival * src;
        }
        out
    }

    fn signals(self, close: f64) -> Option<(f64, f64)> {
        let [[iv, ip], [rv, rp]] = self.lots;
        if iv <= 0. || rv <= 0. || close <= 0. {
            return None;
        }
        let inst = ip / iv;
        let diff = (inst - rp / rv) / close;
        let cost = inst / close - 1.;
        (diff.is_finite() && cost.is_finite()).then_some((cost, diff))
    }
}

// Use the previous block's suffix and this block's prefix. No subtraction of
// expired lots, no division by a near-zero cumulative survival. O(1) amortized.
struct Window {
    prefix: Block,
    previous: Vec<Block>,
    current: Vec<Block>,
}
impl Window {
    fn new() -> Self {
        Self {
            prefix: Block::EMPTY,
            current: Vec::with_capacity(WINDOW),
            previous: Vec::with_capacity(WINDOW),
        }
    }
    fn push(&mut self, day: Block) -> Block {
        if self.current.len() == WINDOW {
            self.prefix = Block::EMPTY;
            let mut suffix = Block::EMPTY;
            for item in self.current.drain(..).rev() {
                suffix = item.then(suffix);
                self.previous.push(suffix);
            }
        }
        let history = self
            .previous
            .pop()
            .unwrap_or(Block::EMPTY)
            .then(self.prefix);
        self.prefix = self.prefix.then(day);
        self.current.push(day);
        history
    }
}

impl Factor for DomainChip {
    fn spec(&self) -> FactorSpec {
        let description="Prior 252 trading days of extra-large and small buy volume at adjusted VWAP, decayed by free-float turnover. Regress relative institutional-minus-retail cost on institutional cost premium. Equal z-scores of premium and residual; negate for historical CSI 300 or CSI 500 members. Exclude BJ.";
        FactorSpec {
            id: "chip_cost_domain_composite".into(),
            name: "Domain-adjusted Chip Cost Composite".into(),
            aliases: vec![],
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["SWHY", "price_volume", "moneyflow", "chip", "daily"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            description: description.into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["amount", "vol", "close"])
                    .with_panel_only(),
                DataRequest::new(DatasetId::StockDailyBasic, &["turnover_rate_f"])
                    .with_panel_only(),
                DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only(),
                DataRequest::new(DatasetId::StockMoneyflow, &["buy_elg_vol", "buy_sm_vol"])
                    .with_panel_only(),
                DataRequest::index_monthly_members(LARGE, 0),
                DataRequest::index_monthly_members(MID, 0),
            ],
            intraday_raw_dependencies: vec![],
            lookback: Lookback {
                trading_days: WINDOW,
            },
        }
    }

    fn compute(&self, ctx: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let target = panel.slice_dates(&ctx.target_dates);
        let amount = panel.column("amount")?;
        let vol = panel.column("vol")?;
        let close = panel.column("close")?;
        let align =
            |dataset, field: &str| panel.column_from_panel(data.daily_panel(dataset)?, field);
        let adj = align(DatasetId::StockAdjFactor, "adj_factor")?;
        let turn = align(DatasetId::StockDailyBasic, "turnover_rate_f")?;
        let inst = align(DatasetId::StockMoneyflow, "buy_elg_vol")?;
        let retail = align(DatasetId::StockMoneyflow, "buy_sm_vol")?;
        let large = data.index_monthly_members(LARGE)?;
        let mid = data.index_monthly_members(MID)?;
        let codes = panel.instruments();
        let n = codes.len();
        let mut premium = vec![None; target.shape_len()];
        let mut diff = vec![None; target.shape_len()];
        let target_days: Vec<_> = panel
            .dates()
            .iter()
            .map(|d| target.dates().binary_search(d).ok())
            .collect();
        for (i, code) in codes.iter().enumerate() {
            if is_bj_stock(code) {
                continue;
            }
            let mut window = Window::new();
            for (day, &out) in target_days.iter().enumerate() {
                let k = day * n + i;
                let factor = finite(adj.values()[k]).filter(|&v| v > 0.);
                let price = daily_vwap(amount.values()[k], vol.values()[k])
                    .zip(factor)
                    .map(|(p, a)| p * a)
                    .filter(|p| p.is_finite() && *p > 0.);
                let block = Block::day(
                    turn.values()[k],
                    price,
                    [inst.values()[k], retail.values()[k]],
                );
                let history = window.push(block);
                // Today's common decay cancels from both cost ratios unless it wipes all lots.
                let (Some(row), Some(a), Some(p)) = (out, factor, finite(close.values()[k])) else {
                    continue;
                };
                if !panel.is_present_offset(k) || block.survival == 0. {
                    continue;
                }
                if let Some((cost, spread)) = history.signals(p * a) {
                    premium[row * n + i] = Some(cost);
                    diff[row * n + i] = Some(spread);
                }
            }
        }
        let mut values = vec![None; target.shape_len()];
        for (day, &date) in target.dates().iter().enumerate() {
            let (Some((_, hs)), Some((_, zz))) = (
                large.range(..=date).next_back(),
                mid.range(..=date).next_back(),
            ) else {
                continue;
            };
            let range = day * n..(day + 1) * n;
            let x = &premium[range.clone()];
            let z = cs_zscore(x);
            let residual = cs_zscore(&cs_regression_residual(&diff[range], x));
            for (i, code) in codes.iter().enumerate() {
                if let (Some(a), Some(b)) = (z[i], residual[i]) {
                    let sign = if hs.contains(code) || zz.contains(code) {
                        -1.
                    } else {
                        1.
                    };
                    values[day * n + i] = Some(sign * (a + b) * 0.5);
                }
            }
        }
        Ok(target
            .column_from_values(values)?
            .to_factor_series(self.spec()))
    }
}
