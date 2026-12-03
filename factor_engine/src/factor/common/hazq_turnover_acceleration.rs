use std::collections::HashMap;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::{Result, err};
use crate::factor::Factor;
use crate::factor::common::stock_daily_ops::{is_bj_stock, neutralize_size_sector_with_inputs};
use crate::factor::common::vector::clean;
use crate::factor::common::{ClassificationLevel, ClassificationMap};
use crate::operators::ts_sum;

const EVENT_LOOKBACK: usize = 3;
const SUM_WINDOW: usize = 20;
const MIN_INDUSTRY_COUNT: usize = 3;

#[derive(Clone, Copy)]
pub enum TurnoverAcceleration {
    VolumeUp,
    HighAmplitude,
}

impl TurnoverAcceleration {
    fn id(self) -> &'static str {
        match self {
            Self::VolumeUp => "volume_up_turnover_accel_mean_dev",
            Self::HighAmplitude => "high_amp_turnover_accel_mean_dev",
        }
    }
}

impl Factor for TurnoverAcceleration {
    fn spec(&self) -> FactorSpec {
        let (name, event, pv_columns) = match self {
            Self::VolumeUp => (
                "Volume-Up Turnover Acceleration Mean Deviation",
                "adjusted close and raw volume each exceed their prior 3-session averages",
                &["close", "vol"][..],
            ),
            Self::HighAmplitude => (
                "High-Amplitude Turnover Acceleration Mean Deviation",
                "(high-low)/pre_close exceeds its prior 3-session average",
                &["high", "low", "pre_close", "vol"][..],
            ),
        };
        let mut dependencies = vec![
            DataRequest::new(DatasetId::StockDailyPv, pv_columns).with_panel_only(),
            DataRequest::new(DatasetId::StockDailyBasic, &["turnover_rate_f"]).with_panel_only(),
            DataRequest::new(DatasetId::StockCiClassification, &["l2_code"]),
            DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
        ];
        if matches!(self, Self::VolumeUp) {
            dependencies.push(
                DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only(),
            );
        }
        FactorSpec {
            id: self.id().into(),
            aliases: vec![],
            name: name.into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["HAZQ", "price_volume", "turnover", "neutralize", "daily"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            description: format!(
                "Negative 20-session sum of event-day turnover_rate_f differences times their same-date CITIC L2 z-score. Event: {event}, strictly excluding today from the baseline. Require traded observations and at least three eligible industry members including the stock; use population std, exclude BJ, and leave windows without a valid event null. Output SW L1 and Barra SIZE residual."
            ),
            dependencies,
            intraday_raw_dependencies: vec![],
            lookback: Lookback {
                trading_days: SUM_WINDOW - 1 + EVENT_LOOKBACK,
            },
        }
    }

    fn compute_provider_key(&self) -> String {
        "stock|daily|hazq_turnover_acceleration".into()
    }

    fn compute(&self, _: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        compute_requested(&[self.id().to_owned()], data)?
            .pop()
            .ok_or_else(|| err("missing turnover acceleration output"))
    }

    fn compute_many(
        &self,
        ids: &[String],
        _: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<FactorSeries>> {
        compute_requested(ids, data)
    }
}

fn compute_requested(ids: &[String], data: &DataPool) -> Result<Vec<FactorSeries>> {
    let volume_up = ids
        .iter()
        .any(|id| id == TurnoverAcceleration::VolumeUp.id());
    let high_amp = ids
        .iter()
        .any(|id| id == TurnoverAcceleration::HighAmplitude.id());
    if !volume_up && !high_amp {
        return Ok(vec![]);
    }
    let panel = data.daily_panel(DatasetId::StockDailyPv)?;
    let volume = panel.column("vol")?;
    let turnover = panel.column_from_panel(
        data.daily_panel(DatasetId::StockDailyBasic)?,
        "turnover_rate_f",
    )?;
    let adjusted_close = if volume_up {
        let close = panel.column("close")?;
        let adj =
            panel.column_from_panel(data.daily_panel(DatasetId::StockAdjFactor)?, "adj_factor")?;
        Some(close.zip_binary(&adj, |c, a| positive(Some(positive(c)? * positive(a)?)))?)
    } else {
        None
    };
    let amplitude = if high_amp {
        let high = panel.column("high")?;
        let low = panel.column("low")?;
        let pre_close = panel.column("pre_close")?;
        Some(high.zip_ternary(&low, &pre_close, |h, l, p| {
            let (h, l) = (positive(h)?, positive(l)?);
            (h >= l).then_some(())?;
            clean(Some((h - l) / positive(p)?))
        })?)
    } else {
        None
    };
    let industry = ClassificationMap::from_table(
        data.daily(DatasetId::StockCiClassification)?,
        ClassificationLevel::Industry,
    )?;
    let size = panel.column_from_panel(data.daily_panel(DatasetId::StockBarraDaily)?, "SIZE")?;
    let sector = ClassificationMap::from_table(
        data.daily(DatasetId::StockSwClassification)?,
        ClassificationLevel::Sector,
    )?;
    let codes = panel.instruments();
    let n = codes.len();
    let stocks: Vec<_> = codes
        .iter()
        .enumerate()
        .filter_map(|(i, code)| (!is_bj_stock(code)).then_some(i))
        .collect();
    let mut volume_signal = volume_up.then(|| vec![None; panel.shape_len()]);
    let mut amplitude_signal = high_amp.then(|| vec![None; panel.shape_len()]);
    let mut moments = HashMap::<&str, IndustryMoments>::new();
    let mut members = Vec::with_capacity(n);
    let traded = |k| panel.is_present_offset(k) && positive(volume.values()[k]).is_some();
    let volume_values = volume.values();
    for (day, &date) in panel.dates().iter().enumerate().skip(EVENT_LOOKBACK) {
        let base = day * n;
        moments.clear();
        members.clear();
        for &i in &stocks {
            let k = base + i;
            if !traded(k) || !traded(k - n) {
                continue;
            }
            let turnover_at = |idx: usize| clean(turnover.values()[idx]).filter(|v| *v >= 0.0);
            if let (Some(group), Some(current), Some(previous)) = (
                industry.group_for(date, &codes[i]),
                turnover_at(k),
                turnover_at(k - n),
            ) {
                let delta = current - previous;
                moments.entry(group).or_default().push(delta);
                members.push((k, group, delta));
            }
        }
        // The industry reference uses all eligible peers, not only event hits.
        for (k, group, delta) in members.iter().copied() {
            let Some(weighted) = moments[group].weighted_delta(delta) else {
                continue;
            };
            if !(1..=EVENT_LOOKBACK).all(|lag| traded(k - lag * n)) {
                continue;
            }
            if let (Some(signal), Some(close)) = (&mut volume_signal, &adjusted_close) {
                if above_prior_mean(close.values(), k, n) && above_prior_mean(volume_values, k, n) {
                    signal[k] = Some(weighted);
                }
            }
            if let (Some(signal), Some(amp)) = (&mut amplitude_signal, &amplitude) {
                if above_prior_mean(amp.values(), k, n) {
                    signal[k] = Some(weighted);
                }
            }
        }
    }
    [
        (TurnoverAcceleration::VolumeUp, volume_signal),
        (TurnoverAcceleration::HighAmplitude, amplitude_signal),
    ]
    .into_iter()
    .filter_map(|(factor, signal)| signal.map(|signal| (factor, signal)))
    .map(|(factor, signal)| {
        let raw = panel
            .column_from_values(signal)?
            .ts(|values| ts_sum(values, SUM_WINDOW, 1))?;
        Ok(
            neutralize_size_sector_with_inputs(&raw, panel, &size, &sector)?
                .to_factor_series(factor.spec()),
        )
    })
    .collect()
}

fn positive(value: Option<f64>) -> Option<f64> {
    clean(value).filter(|v| *v > 0.0)
}

fn above_prior_mean(values: &[Option<f64>], offset: usize, width: usize) -> bool {
    let Some(current) = clean(values[offset]) else {
        return false;
    };
    // Center before summing so an unchanged series cannot be a rounding-induced event.
    let difference = (1..=EVENT_LOOKBACK).try_fold(0.0, |sum, lag| {
        Some(sum + (current - clean(values[offset - lag * width])?))
    });
    difference.is_some_and(|sum| sum > 0.0)
}

#[derive(Default)]
struct IndustryMoments {
    count: usize,
    mean: f64,
    m2: f64,
}

impl IndustryMoments {
    fn push(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (value - self.mean);
    }

    fn weighted_delta(&self, delta: f64) -> Option<f64> {
        if self.count < MIN_INDUSTRY_COUNT {
            return None;
        }
        let std = (self.m2 / self.count as f64).sqrt();
        // Reverse the research signal so larger scores are preferred.
        (std > f64::EPSILON)
            .then(|| -delta * ((delta - self.mean) / std))
            .and_then(|v| clean(Some(v)))
    }
}
