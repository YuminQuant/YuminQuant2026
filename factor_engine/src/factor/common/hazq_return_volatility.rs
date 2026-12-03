use std::collections::HashMap;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorRowKey, FactorSeries, FactorSpec,
    FactorValue, Frequency, IntradayDailyRawRequest, IntradayDailyRawSeries, IntradayDailyRawSpec,
    Lookback,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::factor::Factor;
use crate::factor::common::stock_daily_ops::{is_bj_stock, neutralize_size_sector};
use crate::factor::common::vector::clean;
use crate::factor::common::{RequestedRawIds, stock_minute_raw_spec};
use crate::operators::time_series::pearson_corr_finite;
use crate::operators::{cs_pctrank, ts_mean};

const VERSION: &str = "0.1.0";
const WINDOW: usize = 20;
const SESSION_PRICES: usize = 24;
const PRICES: usize = 2 * SESSION_PRICES;
const BARS: usize = PRICES - 1;
const PRIOR_BARS: usize = 12;
const MIN_PAIRS: usize = 12;
const CONCURRENT_RAW: &str = "hazq_hf_return_vol_concurrent_raw";
const FEEDBACK_RAW: &str = "hazq_hf_return_vol_feedback_raw";
const RAW_IDS: [&str; 2] = [CONCURRENT_RAW, FEEDBACK_RAW];

#[derive(Clone, Copy)]
pub enum ReturnVolatility {
    Concurrent,
    Feedback,
}

impl ReturnVolatility {
    fn raw_id(self) -> &'static str {
        match self {
            Self::Concurrent => CONCURRENT_RAW,
            Self::Feedback => FEEDBACK_RAW,
        }
    }
}

fn raw_spec(id: &str) -> IntradayDailyRawSpec {
    stock_minute_raw_spec(id, VERSION, &["close"], 1)
}

impl Factor for ReturnVolatility {
    fn spec(&self) -> FactorSpec {
        let (id, name, pairing) = match self {
            Self::Concurrent => (
                "hf_return_vol_concurrent",
                "Intraday Return-Volatility Concurrent Effect",
                "Pearson(5-minute return, same-bar squared return); low correlation ranks high",
            ),
            Self::Feedback => (
                "hf_return_vol_feedback",
                "Intraday Volatility Feedback Effect",
                "Pearson(5-minute return, mean squared return of the previous 12 complete trading-time bars); high correlation ranks high",
            ),
        };
        FactorSpec {
            id: id.into(),
            aliases: vec![],
            name: name.into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: VERSION.into(),
            tags: [
                "HAZQ",
                "price_volume",
                "intraday",
                "volatility",
                "neutralize",
                "daily",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            description: format!(
                "{pairing}. Fixed close-to-close endpoints starting at 09:31 and 13:01, giving 47 trading-time returns including the lunch transition, but no overnight return. Raw daily correlation requires at least 12 valid pairs. Daily cross-sectional percentile rank then 20-session mean (min_periods=1), SW L1 and Barra SIZE residual. Excludes BJ."
            ),
            dependencies: vec![
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![IntradayDailyRawRequest::new(
                self.raw_id(),
                WINDOW - 1,
            )],
            lookback: Lookback {
                trading_days: WINDOW - 1,
            },
        }
    }

    fn intraday_raw_specs(&self) -> Vec<IntradayDailyRawSpec> {
        vec![raw_spec(self.raw_id())]
    }

    fn intraday_raw_provider_key(&self, _: &str) -> String {
        "hazq_return_volatility".into()
    }

    fn minute_compute(
        &self,
        raw_id: &str,
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Option<IntradayDailyRawSeries>> {
        Ok(self
            .minute_compute_many(&[raw_id.to_owned()], context, data)?
            .pop())
    }

    fn minute_compute_many(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<IntradayDailyRawSeries>> {
        let requested = RequestedRawIds::new(ids, &RAW_IDS);
        let concurrent = requested.contains(CONCURRENT_RAW);
        let feedback = requested.contains(FEEDBACK_RAW);
        if requested.is_empty() {
            return Ok(vec![]);
        }
        let (mut current_values, mut feedback_values) = (Vec::new(), Vec::new());
        for &date in &context.target_dates {
            let Some(table) = data.minute(DatasetId::StockMinute1m, date) else {
                continue;
            };
            let symbols = table.required_utf8("ts_code")?;
            let times = table.required_utf8("trade_time")?;
            let closes = table.required_f64_cast("close")?;
            let mut prices = HashMap::<&str, [Option<f64>; PRICES]>::new();
            let mut slots = HashMap::new();
            for (i, (symbol, time)) in symbols.iter().zip(times).enumerate() {
                let (Some(symbol), Some(time)) = (symbol.as_deref(), time.as_deref()) else {
                    continue;
                };
                let Some(slot) = *slots.entry(time).or_insert_with(|| price_slot(time)) else {
                    continue;
                };
                let stock = prices.entry(symbol).or_insert([None; PRICES]);
                if let Some(close) = clean(closes[i]).filter(|v| *v > 0.0) {
                    stock[slot] = Some(close);
                }
            }
            for (symbol, stock) in prices {
                if is_bj_stock(symbol) {
                    continue;
                }
                let returns = five_minute_returns(&stock);
                let item = |value| FactorValue {
                    key: FactorRowKey::Daily {
                        trade_date: date,
                        ts_code: symbol.to_owned(),
                    },
                    value,
                };
                if concurrent {
                    current_values.push(item(concurrent_corr(&returns)));
                }
                if feedback {
                    feedback_values.push(item(feedback_corr(&returns)));
                }
            }
        }
        Ok([
            (CONCURRENT_RAW, current_values, concurrent),
            (FEEDBACK_RAW, feedback_values, feedback),
        ]
        .into_iter()
        .filter_map(|(id, values, enabled)| {
            enabled.then(|| IntradayDailyRawSeries {
                spec: raw_spec(id),
                values,
            })
        })
        .collect())
    }

    fn compute(&self, _: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.intraday_daily_raw_panel(self.raw_id())?;
        let raw = panel.column(self.raw_id())?;
        let ascending = matches!(self, Self::Feedback);
        let ranked = raw.cs(|values| cs_pctrank(values, ascending))?;
        let smooth = ranked.ts(|values| ts_mean(values, WINDOW, 1))?;
        Ok(neutralize_size_sector(&smooth, panel, data)?.to_factor_series(self.spec()))
    }
}

fn price_slot(time: &str) -> Option<usize> {
    let time = time.trim().rsplit([' ', 'T']).next()?;
    if time.as_bytes().get(2) != Some(&b':')
        || time
            .get(5..)
            .is_none_or(|suffix| !suffix.is_empty() && !suffix.starts_with(":00"))
    {
        return None;
    }
    let hour = time.get(..2)?.parse::<usize>().ok()?;
    let minute = time.get(3..5)?.parse::<usize>().ok()?;
    if hour >= 24 || minute >= 60 {
        return None;
    }
    let minute = hour * 60 + minute;
    for (session, start) in [9 * 60 + 31, 13 * 60 + 1].into_iter().enumerate() {
        let Some(offset) = minute.checked_sub(start) else {
            continue;
        };
        if offset % 5 == 0 && offset / 5 < SESSION_PRICES {
            return Some(session * SESSION_PRICES + offset / 5);
        }
    }
    None
}

fn five_minute_returns(prices: &[Option<f64>; PRICES]) -> [Option<f64>; BARS] {
    // Same-date adjustment cancels in each ratio. Use basis points for Pearson's numeric guard.
    std::array::from_fn(|i| clean(Some((prices[i + 1]? / prices[i]? - 1.0) * 10_000.0)))
}

fn concurrent_corr(returns: &[Option<f64>; BARS]) -> Option<f64> {
    correlation(returns.iter().flatten().map(|&r| (r, r * r)))
}

fn feedback_corr(returns: &[Option<f64>; BARS]) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut valid = 0;
    let pairs = returns.iter().enumerate().filter_map(|(i, &current)| {
        let pair = current
            .filter(|_| valid == PRIOR_BARS)
            .map(|r| (r, sum.max(0.0) / PRIOR_BARS as f64));
        if i >= PRIOR_BARS {
            if let Some(old) = returns[i - PRIOR_BARS] {
                sum -= old * old;
                valid -= 1;
            }
        }
        if let Some(r) = current {
            sum += r * r;
            valid += 1;
        }
        pair
    });
    correlation(pairs)
}

fn correlation(pairs: impl Iterator<Item = (f64, f64)>) -> Option<f64> {
    let (mut a, mut b) = ([0.0; BARS], [0.0; BARS]);
    let mut n = 0;
    for (r, v) in pairs {
        a[n] = r;
        b[n] = v;
        n += 1;
    }
    if n < MIN_PAIRS {
        return None;
    }
    clean(pearson_corr_finite(&a[..n], &b[..n])).map(|v| v.clamp(-1.0, 1.0))
}
