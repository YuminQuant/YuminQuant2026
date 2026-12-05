use std::collections::HashMap;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorRowKey, FactorSeries, FactorSpec,
    FactorValue, Frequency, IntradayDailyRawRequest, IntradayDailyRawSeries, IntradayDailyRawSpec,
    Lookback,
};
use crate::data::DataPool;
use crate::error::{err, Result};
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Output {
    Morning,
    After,
    Spring,
}

impl Output {
    fn id(self) -> &'static str {
        match self {
            Self::Morning => "morning_ret_filter_reversion",
            Self::After => "morning_close",
            Self::Spring => "mom_spring",
        }
    }
}

fn raw_spec(id: &str) -> IntradayDailyRawSpec {
    stock_minute_raw_spec(id, "0.1.0", &["amount", "vol"], 1)
}

impl Factor for Output {
    fn spec(&self) -> FactorSpec {
        let (name, description) = match self {
            Self::Morning => ("Mild Morning Return", "20-session sum of (morning VWAP minus open)/pre_close, reversing each day only when absolute return exceeds 2%."),
            Self::After => ("Post-Morning Reversal", "Negative 20-session sum of (midday VWAP minus morning VWAP)/pre_close, plus negative 5-session sum of (close minus midday VWAP)/pre_close. No rescaling of the two terms."),
            Self::Spring => ("Momentum Spring", "Equal-weight sum of the industry/SIZE-neutralized mild morning and post-morning reversal signals. Both signals must be finite."),
        };
        let pv: &[&str] = match self {
            Self::Morning => &["open", "pre_close"],
            Self::After => &["close", "pre_close"],
            Self::Spring => &["open", "close", "pre_close"],
        };
        let mut raw = vec![IntradayDailyRawRequest::new(AM_RAW, WINDOW - 1)];
        if *self != Self::Morning {
            raw.push(IntradayDailyRawRequest::new(MID_RAW, WINDOW - 1));
        }
        FactorSpec {
            id: self.id().into(),
            aliases: vec![self.id().to_ascii_uppercase()],
            name: name.into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["GDZQ", "price_volume", "intraday", "momentum", "reversal", "neutralize", "daily"]
                .into_iter().map(str::to_owned).collect(),
            description: format!("{description} Minute VWAP is sum(amount)/sum(vol), morning 09:31 through 10:30, midday from 10:31 through 14:30 excluding lunch. Roll through the signal date, min_periods=1. Excludes BJ; SW L1 and Barra SIZE neutralization, no extra clipping or imputation."),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, pv).with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: raw,
            lookback: Lookback { trading_days: WINDOW - 1 },
        }
    }

    fn compute_provider_key(&self) -> String {
        "gdzq_momentum_spring".into()
    }

    fn intraday_raw_specs(&self) -> Vec<IntradayDailyRawSpec> {
        match self {
            Self::Morning => vec![raw_spec(AM_RAW)],
            Self::After => vec![raw_spec(MID_RAW)],
            Self::Spring => vec![],
        }
    }

    fn intraday_raw_provider_key(&self, _: &str) -> String {
        "gdzq_momentum_spring".into()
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

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.compute_many(&[self.id().into()], context, data)?
            .pop()
            .ok_or_else(|| err("missing momentum spring output"))
    }

    fn compute_many(
        &self,
        ids: &[String],
        _: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<FactorSeries>> {
        let outputs: Vec<_> = [Self::Morning, Self::After, Self::Spring]
            .into_iter()
            .filter(|output| ids.iter().any(|id| id == output.id()))
            .collect();
        if outputs.is_empty() {
            return Ok(vec![]);
        }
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
        let morning = if outputs.contains(&Self::Morning) || outputs.contains(&Self::Spring) {
            let open = panel.column_from_panel(pv, "open")?;
            let daily = morning_vwap.zip_ternary(&open, &pre_close, |a, b, p| {
                Some(morning_direction(price_change(a, b, p)?))
            })?;
            Some(neutralize(&daily.ts(|values| ts_sum(values, WINDOW, 1))?)?)
        } else {
            None
        };
        let after = if outputs.contains(&Self::After) || outputs.contains(&Self::Spring) {
            let midday = panel.column(MID_RAW)?;
            let close = panel.column_from_panel(pv, "close")?;
            let noon = midday
                .zip_ternary(&morning_vwap, &pre_close, price_change)?
                .ts(|values| ts_sum(values, WINDOW, 1))?;
            let tail = close
                .zip_ternary(&midday, &pre_close, price_change)?
                .ts(|values| ts_sum(values, TAIL_WINDOW, 1))?;
            Some(neutralize(
                &noon.zip_binary(&tail, |n, t| Some(-(n? + t?)))?,
            )?)
        } else {
            None
        };
        outputs
            .into_iter()
            .map(|output| {
                let col = match output {
                    Self::Morning => morning.as_ref().unwrap().clone(),
                    Self::After => after.as_ref().unwrap().clone(),
                    Self::Spring => morning
                        .as_ref()
                        .unwrap()
                        .zip_binary(after.as_ref().unwrap(), |m, a| Some(m? + a?))?,
                };
                Ok(col.to_factor_series(output.spec()))
            })
            .collect()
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
