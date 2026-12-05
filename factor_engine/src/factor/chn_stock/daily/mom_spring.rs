use std::collections::HashMap;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorRowKey, FactorSeries, FactorSpec,
    FactorValue, Frequency, IntradayDailyRawRequest, IntradayDailyRawSeries, IntradayDailyRawSpec,
    Lookback,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::factor::common::price_volume::minute_vwap_from_amount_vol;
use crate::factor::common::stock_daily_ops::{is_bj_stock, neutralize_size_sector_with_inputs};
use crate::factor::common::{
    intraday_time_in_range, stock_minute_raw_spec, ClassificationLevel, ClassificationMap,
    PanelColumn,
};
use crate::factor::Factor;
use crate::operators::ts_sum;

const AM_RAW: &str = "gdzq_momentum_spring_morning_vwap";
const MID_RAW: &str = "gdzq_momentum_spring_midday_vwap";
const WINDOW: usize = 20;
const TAIL_WINDOW: usize = 5;

struct MomentumSpring;

pub fn create() -> Box<dyn Factor> {
    Box::new(MomentumSpring)
}

fn raw_spec(id: &str) -> IntradayDailyRawSpec {
    stock_minute_raw_spec(id, "0.1.0", &["amount", "vol"], 1)
}

impl Factor for MomentumSpring {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: "mom_spring".into(),
            aliases: vec!["MOM_SPRING".into()],
            name: "Momentum Spring".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["GDZQ", "price_volume", "intraday", "momentum", "reversal", "neutralize", "daily"]
                .into_iter().map(str::to_owned).collect(),
            description: "Equal-weight sum of two required legs, each separately neutralized by SW L1 and Barra SIZE. Mild morning return sums 20 sessions, reversing returns with absolute value above 2%; post-morning reversal negates the sum of 20-session midday returns and 5-session tail returns. Price changes use pre_close. Minute VWAP is sum(amount)/sum(vol), morning 09:31 through 10:30, midday 10:31 through 14:30 excluding lunch. Roll through the signal date with min_periods=1; excludes BJ.".into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["open", "close", "pre_close"]).with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![
                IntradayDailyRawRequest::new(AM_RAW, WINDOW - 1),
                IntradayDailyRawRequest::new(MID_RAW, WINDOW - 1),
            ],
            lookback: Lookback { trading_days: WINDOW - 1 },
        }
    }

    fn intraday_raw_specs(&self) -> Vec<IntradayDailyRawSpec> {
        vec![raw_spec(AM_RAW), raw_spec(MID_RAW)]
    }

    fn minute_compute_many(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<IntradayDailyRawSeries>> {
        let requested = [AM_RAW, MID_RAW].map(|id| ids.iter().any(|value| value == id));
        let mut values: [Vec<FactorValue>; 2] = std::array::from_fn(|_| Vec::new());
        for &date in &context.target_dates {
            let Some(table) = data.minute(DatasetId::StockMinute1m, date) else {
                continue;
            };
            let codes = table.required_utf8("ts_code")?;
            let times = table.required_utf8("trade_time")?;
            let amounts = table.required_f64_cast("amount")?;
            let volumes = table.required_f64_cast("vol")?;
            let mut slots = HashMap::new();
            let mut totals = HashMap::<&str, [(f64, f64); 2]>::new();
            for i in 0..table.len {
                let (Some(code), Some(time), Some(amount), Some(volume)) = (
                    codes[i].as_deref(),
                    times[i].as_deref(),
                    positive(amounts[i]),
                    positive(volumes[i]),
                ) else {
                    continue;
                };
                let Some(slot) = *slots.entry(time).or_insert_with(|| session(time)) else {
                    continue;
                };
                if !requested[slot] || is_bj_stock(code) {
                    continue;
                }
                let total = &mut totals.entry(code).or_default()[slot];
                total.0 += amount;
                total.1 += volume;
            }
            for (code, totals) in totals {
                for i in 0..2 {
                    if requested[i] {
                        let (amount, volume) = totals[i];
                        values[i].push(FactorValue {
                            key: FactorRowKey::Daily {
                                trade_date: date,
                                ts_code: code.to_owned(),
                            },
                            value: positive(minute_vwap_from_amount_vol(
                                Some(amount),
                                Some(volume),
                            )),
                        });
                    }
                }
            }
        }
        Ok([AM_RAW, MID_RAW]
            .into_iter()
            .zip(values)
            .zip(requested)
            .filter_map(|((id, values), enabled)| {
                enabled.then(|| IntradayDailyRawSeries {
                    spec: raw_spec(id),
                    values,
                })
            })
            .collect())
    }

    fn compute(&self, _: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.intraday_daily_raw_panel(AM_RAW)?;
        let pv = data.daily_panel(DatasetId::StockDailyPv)?;
        let morning_vwap = panel.column(AM_RAW)?;
        let pre_close = panel.column_from_panel(pv, "pre_close")?;
        let size =
            panel.column_from_panel(data.daily_panel(DatasetId::StockBarraDaily)?, "SIZE")?;
        let industry = ClassificationMap::from_table(
            data.daily(DatasetId::StockSwClassification)?,
            ClassificationLevel::Sector,
        )?;
        let neutralize =
            |raw: &PanelColumn| neutralize_size_sector_with_inputs(raw, panel, &size, &industry);
        let open = panel.column_from_panel(pv, "open")?;
        let morning = morning_vwap
            .zip_ternary(&open, &pre_close, |a, b, p| {
                Some(morning_direction(price_change(a, b, p)?))
            })?
            .ts(|values| ts_sum(values, WINDOW, 1))?;
        let midday = panel.column(MID_RAW)?;
        let close = panel.column_from_panel(pv, "close")?;
        let noon = midday
            .zip_ternary(&morning_vwap, &pre_close, price_change)?
            .ts(|values| ts_sum(values, WINDOW, 1))?;
        let tail = close
            .zip_ternary(&midday, &pre_close, price_change)?
            .ts(|values| ts_sum(values, TAIL_WINDOW, 1))?;
        let after = noon.zip_binary(&tail, |n, t| Some(-(n? + t?)))?;
        let signal =
            neutralize(&morning)?.zip_binary(&neutralize(&after)?, |m, a| Some(m? + a?))?;
        Ok(signal.to_factor_series(self.spec()))
    }
}

fn positive(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite() && *v > 0.0)
}

fn price_change(end: Option<f64>, start: Option<f64>, pre_close: Option<f64>) -> Option<f64> {
    Some((positive(end)? - positive(start)?) / positive(pre_close)?)
}

fn morning_direction(value: f64) -> f64 {
    if value.abs() > 0.02 {
        -value
    } else {
        value
    }
}

fn session(time: &str) -> Option<usize> {
    if intraday_time_in_range(time, "09:31:00", "10:30:00") {
        Some(0)
    } else if intraday_time_in_range(time, "10:31:00", "11:30:00")
        || intraday_time_in_range(time, "13:01:00", "14:30:00")
    {
        Some(1)
    } else {
        None
    }
}
