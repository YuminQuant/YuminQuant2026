use std::any::Any;
use std::collections::HashMap;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorRowKey, FactorSeries, FactorSpec,
    FactorValue, Frequency, IntradayDailyRawRequest, IntradayDailyRawSeries, IntradayDailyRawSpec,
    Lookback,
};
use crate::data::{ColumnData, DataPool, Table};
use crate::error::{err, Result};
use crate::factor::common::chip::adjusted_close;
use crate::factor::common::stock_daily_ops::{is_bj_stock, mask_bj, neutralize_size_sector};
use crate::factor::common::stock_minute_raw_spec;
use crate::factor::{Factor, IntradayRawMaterializeMode};
use crate::operators::{ts_covariance, ts_variance};

const ID: &str = "liquidity_recovery_dynamic";
const RAW_ID: &str = "swhy_liquidity_recovery_dynamic_cut_price";
const VERSION: &str = "0.1.0";
const VOLUME_DAYS: usize = 20;
const MORNING_MINUTES: usize = 60;
const TRIGGER_MULTIPLE: f64 = 3.0;
const RECOVERY_MULTIPLE: f64 = 1.5;
const RECOVERY_MINUTES: usize = 5;
const EVENT_DAYS: usize = 20;
const MIN_EVENTS: usize = 5;
const VARIANCE_DAYS: usize = 20;

struct LiquidityRecoveryDynamic;

pub fn create() -> Box<dyn Factor> {
    Box::new(LiquidityRecoveryDynamic)
}

impl Factor for LiquidityRecoveryDynamic {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: ID.into(),
            aliases: vec![],
            name: "Volume-Driven Liquidity Recovery".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: VERSION.into(),
            tags: ["SWHY", "price_volume", "intraday", "liquidity", "neutralize", "daily"]
                .into_iter().map(str::to_owned).collect(),
            description: "SWHY FactorRES variant with a volume-driven split in 09:31-10:30. First relative volume >3, then five consecutive minutes <1.5; use the fifth close. Relative volume uses the prior 20 sessions' same-minute median (positive median required). Population covariance of open-to-split and split-to-close returns over 20 sessions, requiring five event days, divided by 20-session adjusted daily return variance. SW L1 and Barra SIZE neutralized; excludes BJ.".into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["open", "close"]).with_panel_only(),
                DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![IntradayDailyRawRequest::new(RAW_ID, EVENT_DAYS - 1)],
            lookback: Lookback { trading_days: VARIANCE_DAYS.max(EVENT_DAYS - 1) },
        }
    }

    fn intraday_raw_specs(&self) -> Vec<IntradayDailyRawSpec> {
        vec![raw_spec()]
    }

    fn intraday_raw_materialize_mode(&self, _: &[String]) -> IntradayRawMaterializeMode {
        IntradayRawMaterializeMode::Stateful
    }

    fn initial_intraday_raw_state(&self, _: &[String]) -> Box<dyn Any + Send> {
        Box::new(VolumeState::default())
    }

    fn minute_compute_stateful_many(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
        state: &mut dyn Any,
    ) -> Result<Vec<IntradayDailyRawSeries>> {
        if !ids.iter().any(|id| id == RAW_ID) {
            return Ok(Vec::new());
        }
        let state = state
            .downcast_mut::<VolumeState>()
            .ok_or_else(|| err("liquidity recovery raw received incompatible state"))?;
        let date = *context
            .target_dates
            .first()
            .ok_or_else(|| err("liquidity recovery raw requires one target date"))?;
        let values = state.push_day(date, data.minute(DatasetId::StockMinute1m, date))?;
        Ok(vec![IntradayDailyRawSeries {
            spec: raw_spec(),
            values,
        }])
    }

    fn compute(&self, _: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let cut = panel.column_from_panel(data.intraday_daily_raw_panel(RAW_ID)?, RAW_ID)?;
        let open = panel.column("open")?;
        let close = panel.column("close")?;
        let early = cut.zip_binary(&open, price_return)?;
        let late = close.zip_binary(&cut, price_return)?;
        let covariance =
            early.ts_binary(&late, |a, b| ts_covariance(a, b, EVENT_DAYS, MIN_EVENTS))?;
        let adj =
            panel.column_from_panel(data.daily_panel(DatasetId::StockAdjFactor)?, "adj_factor")?;
        let variance = adjusted_close(&close, &adj)?.ts(|prices| {
            let returns = prices
                .iter()
                .copied()
                .zip(std::iter::once(None).chain(prices.iter().copied()))
                .map(|(current, previous)| price_return(current, previous))
                .collect::<Vec<_>>();
            ts_variance(&returns, VARIANCE_DAYS, 2)
        })?;
        let raw = covariance.zip_binary(&variance, |cov, var| {
            let value = cov? / positive(var)?;
            value.is_finite().then_some(value)
        })?;
        let factor = neutralize_size_sector(&mask_bj(&raw, panel)?, panel, data)?;
        Ok(factor.to_factor_series(self.spec()))
    }
}

fn raw_spec() -> IntradayDailyRawSpec {
    stock_minute_raw_spec(RAW_ID, VERSION, &["vol", "close"], VOLUME_DAYS + 1)
}

#[derive(Default)]
struct VolumeState {
    session: usize,
    histories: HashMap<String, VolumeHistory>,
}

struct VolumeHistory {
    volumes: [[f64; VOLUME_DAYS]; MORNING_MINUTES],
    sessions: [usize; VOLUME_DAYS],
}

impl Default for VolumeHistory {
    fn default() -> Self {
        Self {
            volumes: [[f64::NAN; VOLUME_DAYS]; MORNING_MINUTES],
            sessions: [0; VOLUME_DAYS],
        }
    }
}

struct Morning {
    volumes: [f64; MORNING_MINUTES],
    rows: [Option<usize>; MORNING_MINUTES],
}

impl Default for Morning {
    fn default() -> Self {
        Self {
            volumes: [f64::NAN; MORNING_MINUTES],
            rows: [None; MORNING_MINUTES],
        }
    }
}

impl VolumeState {
    fn push_day(&mut self, date: i32, table: Option<&Table>) -> Result<Vec<FactorValue>> {
        self.session += 1;
        let Some(table) = table else {
            return Ok(Vec::new());
        };
        let codes = table.required_utf8("ts_code")?;
        let times = table.required_utf8("trade_time")?;
        let volumes = numeric_column(table, "vol")?;
        let closes = numeric_column(table, "close")?;
        let mut time_slots = HashMap::new();
        let mut mornings = HashMap::<&str, Morning>::new();
        for (row, time) in times.iter().enumerate() {
            let Some(time) = time.as_deref() else {
                continue;
            };
            let Some(slot) = *time_slots.entry(time).or_insert_with(|| morning_slot(time)) else {
                continue;
            };
            let Some(code) = codes[row].as_deref() else {
                continue;
            };
            let morning = mornings.entry(code).or_default();
            morning.rows[slot] = Some(row);
            morning.volumes[slot] = volumes
                .numeric_at(row)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(f64::NAN);
        }
        let ring_slot = self.session % VOLUME_DAYS;
        let oldest = self.session.saturating_sub(VOLUME_DAYS).max(1);
        let mut values = Vec::with_capacity(mornings.len());
        for (code, morning) in mornings {
            if is_bj_stock(code) {
                continue;
            }
            let history = match self.histories.get_mut(code) {
                Some(history) => history,
                None => self.histories.entry(code.to_owned()).or_default(),
            };
            let split = recovery_slot((0..MORNING_MINUTES).map(|slot| {
                let volume = morning.volumes[slot];
                if !volume.is_finite() {
                    return None;
                }
                Some(volume / history.median(slot, oldest)?)
            }));
            let value = split
                .and_then(|slot| morning.rows[slot])
                .and_then(|row| positive(closes.numeric_at(row)));
            values.push(FactorValue {
                key: FactorRowKey::Daily {
                    trade_date: date,
                    ts_code: code.to_owned(),
                },
                value,
            });
            // Today only enters the baseline after the event has been evaluated.
            for (minute, volume) in morning.volumes.into_iter().enumerate() {
                history.volumes[minute][ring_slot] = volume;
            }
            history.sessions[ring_slot] = self.session;
        }
        Ok(values)
    }
}

impl VolumeHistory {
    fn median(&self, slot: usize, oldest: usize) -> Option<f64> {
        let mut sample = [0.0; VOLUME_DAYS];
        let mut len = 0;
        for (&day, &volume) in self.sessions.iter().zip(&self.volumes[slot]) {
            if day >= oldest && volume.is_finite() {
                sample[len] = volume;
                len += 1;
            }
        }
        if len == 0 {
            return None;
        }
        let (lower, middle, _) = sample[..len].select_nth_unstable_by(len / 2, f64::total_cmp);
        let median = if len % 2 == 0 {
            0.5 * *middle + 0.5 * lower.iter().copied().max_by(f64::total_cmp)?
        } else {
            *middle
        };
        positive(Some(median))
    }
}

fn recovery_slot(relative_volumes: impl IntoIterator<Item = Option<f64>>) -> Option<usize> {
    let mut triggered = false;
    let mut below = 0;
    for (slot, volume) in relative_volumes.into_iter().enumerate() {
        if !triggered {
            triggered = volume.is_some_and(|v| v > TRIGGER_MULTIPLE);
        } else if volume.is_some_and(|v| v < RECOVERY_MULTIPLE) {
            below += 1;
            if below == RECOVERY_MINUTES {
                return Some(slot);
            }
        } else {
            below = 0;
        }
    }
    None
}

fn morning_slot(time: &str) -> Option<usize> {
    let time = time.trim().rsplit([' ', 'T']).next()?;
    let (hour, minute) = time.get(..5)?.split_once(':')?;
    let hour = hour.parse::<usize>().ok()?;
    let minute = minute.parse::<usize>().ok()?;
    if hour >= 24 || minute >= 60 {
        return None;
    }
    (hour * 60 + minute)
        .checked_sub(9 * 60 + 31)
        .filter(|slot| *slot < MORNING_MINUTES)
}

fn numeric_column<'a>(table: &'a Table, name: &str) -> Result<&'a ColumnData> {
    match table.columns.get(name) {
        Some(
            col @ (ColumnData::F32(_)
            | ColumnData::F64(_)
            | ColumnData::I32(_)
            | ColumnData::I64(_)),
        ) => Ok(col),
        _ => Err(err(format!(
            "liquidity recovery requires numeric minute column {name}"
        ))),
    }
}

fn positive(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite() && *v > 0.0)
}

fn price_return(current: Option<f64>, previous: Option<f64>) -> Option<f64> {
    let value = positive(current)? / positive(previous)? - 1.0;
    value.is_finite().then_some(value)
}
