use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::factor::Factor;
use crate::factor::common::stock_daily_ops::{is_bj_stock, neutralize_size_sector};
use crate::factor::common::vector::clean;
use crate::operators::cs_zscore;

const WINDOW: usize = 40;
const AMOUNT_FIELDS: [&str; 6] = [
    "buy_sm_amount",
    "sell_sm_amount",
    "buy_lg_amount",
    "sell_lg_amount",
    "buy_elg_amount",
    "sell_elg_amount",
];

struct StockDailyIrcfAmt;

pub fn create() -> Box<dyn Factor> {
    Box::new(StockDailyIrcfAmt)
}

impl Factor for StockDailyIrcfAmt {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: "ircf_amt".into(),
            aliases: vec!["IRCF_amt".into()],
            name: "Amount-based Institution Retail Contrarian Flow".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["CTZQ", "price_volume", "moneyflow", "neutralize", "daily"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            description: "Amount-based IRCF approximation. Over 40 trading dates, summarize down-day small sell/buy and up-day large-plus-extra-large buy/sell with mean, population std and interpolated P90. Exclude the highest third by 40-day average traded amount from the large-order legs before cross-sectional zscores. Average available scores, then neutralize SW L1 and Barra SIZE. Excludes BJ.".into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["pct_chg", "amount"]).with_panel_only(),
                DataRequest::new(DatasetId::StockMoneyflow, &AMOUNT_FIELDS).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]),
            ],
            intraday_raw_dependencies: vec![],
            lookback: Lookback { trading_days: WINDOW - 1 },
        }
    }

    fn compute(&self, _: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let pct = panel.column("pct_chg")?;
        let amount = panel.column("amount")?;
        let flow = data.daily_panel(DatasetId::StockMoneyflow)?;
        let [sm_buy, sm_sell, lg_buy, lg_sell, elg_buy, elg_sell] =
            AMOUNT_FIELDS.map(|field| panel.column_from_panel(flow, field));
        let (sm_buy, sm_sell, lg_buy, lg_sell, elg_buy, elg_sell) =
            (sm_buy?, sm_sell?, lg_buy?, lg_sell?, elg_buy?, elg_sell?);
        // Only one of the two regimes can contribute on a given stock-date.
        let daily = (0..panel.shape_len())
            .map(|k| match clean(pct.values()[k]) {
                Some(r) if r < 0.0 => ratio(sm_sell.values()[k], sm_buy.values()[k]),
                Some(r) if r > 0.0 => ratio(
                    order_sum(lg_buy.values()[k], elg_buy.values()[k]),
                    order_sum(lg_sell.values()[k], elg_sell.values()[k]),
                ),
                _ => None,
            })
            .collect::<Vec<_>>();
        let n = panel.instruments().len();
        let stocks = panel
            .instruments()
            .iter()
            .enumerate()
            .filter_map(|(i, code)| (!is_bj_stock(code)).then_some(i))
            .collect::<Vec<_>>();
        let mut output = vec![None; panel.shape_len()];
        let mut items = std::array::from_fn::<_, 6, _>(|_| vec![None; n]);
        let mut liquidity = Vec::with_capacity(n);
        let (mut small, mut large) = (Vec::with_capacity(WINDOW), Vec::with_capacity(WINDOW));
        for (day, &date) in panel.dates().iter().enumerate() {
            if !panel.is_target_date(date) {
                continue;
            }
            items.iter_mut().for_each(|col| col.fill(None));
            liquidity.clear();
            for &i in &stocks {
                if !panel.is_present_offset(day * n + i) {
                    continue;
                }
                small.clear();
                large.clear();
                let (mut sum, mut count) = (0.0, 0);
                for d in (day + 1).saturating_sub(WINDOW)..=day {
                    let k = d * n + i;
                    if !panel.is_present_offset(k) {
                        continue;
                    }
                    if let Some(v) = clean(amount.values()[k]).filter(|v| *v > 0.0) {
                        sum += v;
                        count += 1;
                    }
                    if let Some(v) = daily[k] {
                        if pct.values()[k].is_some_and(|r| r < 0.0) {
                            small.push(v);
                        } else {
                            large.push(v);
                        }
                    }
                }
                let small_stats = summarize(&mut small);
                let large_stats = if count > 0 {
                    liquidity.push((i, sum / count as f64));
                    summarize(&mut large)
                } else {
                    [None; 3]
                };
                for (col, value) in items
                    .iter_mut()
                    .zip(small_stats.into_iter().chain(large_stats))
                {
                    col[i] = value;
                }
            }
            liquidity.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            for &(i, _) in liquidity.iter().take(liquidity.len() / 3) {
                for col in &mut items[3..] {
                    col[i] = None;
                }
            }
            let scores = items.each_ref().map(|col| cs_zscore(col));
            for &i in &stocks {
                let (sum, count) = scores
                    .iter()
                    .filter_map(|col| col[i])
                    .fold((0.0, 0), |(sum, count), v| (sum + v, count + 1));
                if count > 0 {
                    output[day * n + i] = clean(Some(sum / count as f64));
                }
            }
        }
        let raw = panel.column_from_values(output)?;
        Ok(neutralize_size_sector(&raw, panel, data)?.to_factor_series(self.spec()))
    }
}

fn order_sum(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    clean(Some(clean(a)? + clean(b)?))
}

fn ratio(num: Option<f64>, denom: Option<f64>) -> Option<f64> {
    let num = clean(num).filter(|v| *v >= 0.0)?;
    let denom = clean(denom).filter(|v| *v > 0.0)?;
    clean(Some(num / denom))
}

fn summarize(values: &mut [f64]) -> [Option<f64>; 3] {
    let n = values.len();
    if n == 0 {
        return [None; 3];
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let std = (n >= 2)
        .then(|| (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt());
    values.sort_unstable_by(f64::total_cmp);
    let rank = 0.9 * (n - 1) as f64;
    let lower = rank.floor() as usize;
    let p90 = values[lower] + rank.fract() * (values[rank.ceil() as usize] - values[lower]);
    [clean(Some(mean)), clean(std), clean(Some(p90))]
}
