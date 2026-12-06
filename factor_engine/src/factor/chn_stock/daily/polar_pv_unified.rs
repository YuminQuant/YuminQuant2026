use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::f64::consts::{PI, TAU};

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::{err, Result};
use crate::factor::common::chip::adjusted_close;
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::vector::clean;
use crate::factor::Factor;
use crate::operators::cs_pctrank;

const ID: &str = "polar_pv_unified";
const HORIZONS: [usize; 4] = [20, 60, 120, 240];
const TRAIN_START: i32 = 20090101;
const REPLAY_BATCH: usize = 120;
const RING: usize = 241;
const LABEL_HORIZON: usize = 20;
const RADIUS_BINS: usize = 50;
const ANGLE_BINS: usize = 64;
const CELLS: usize = RADIUS_BINS * ANGLE_BINS;

struct PolarPvUnified;

pub fn create() -> Box<dyn Factor> {
    Box::new(PolarPvUnified)
}

impl Factor for PolarPvUnified {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: ID.into(),
            aliases: vec![],
            name: "Polar Price-Volume Unified Momentum and Reversal".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["HXZQ", "price_volume", "momentum", "reversal", "composite", "pit", "daily"]
                .into_iter().map(str::to_owned).collect(),
            description: "Daily HXZQ lookup factor. For each 20/60/120/240-session lag, use adjusted close and traded amount levels for Mahalanobis radius and their log endpoint changes for the angle. Bin each cross-section into 50 min-max radius bins and 64 equal angle bins. From the fixed 2009 replay origin, add an equally weighted cell mean per cohort when its adjusted close-to-close 20-session return ranks are realized. Score after the close with no future data, averaging available horizons only. Exclude BJ; no neutralization.".into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["close", "amount"]).with_panel_only(),
                DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only(),
            ],
            intraday_raw_dependencies: vec![],
            // The expanding history is replayed in bounded chunks, rather than loaded as warmup.
            lookback: Lookback { trading_days: 0 },
        }
    }

    fn initial_compute_state(&self, _: &[String]) -> Box<dyn Any + Send> {
        Box::<State>::default()
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.run(context, data, &mut State::default())
    }

    fn compute_many_stateful(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
        state: &mut (dyn Any + Send),
    ) -> Result<Vec<FactorSeries>> {
        if !ids.iter().any(|id| id == ID) {
            return Ok(Vec::new());
        }
        let state = state
            .downcast_mut()
            .ok_or_else(|| err("polar_pv_unified state mismatch"))?;
        Ok(vec![self.run(context, data, state)?])
    }
}

impl PolarPvUnified {
    fn run(
        &self,
        context: &FactorContext,
        data: &DataPool,
        state: &mut State,
    ) -> Result<FactorSeries> {
        let spec = self.spec();
        let from = state.last_date.map_or(TRAIN_START, |date| date + 1);
        if from < context.start_date {
            let calendar = data.trading_calendar()?;
            let warmup = calendar.open_dates_between(from, context.start_date - 1);
            for chunk in warmup.chunks(REPLAY_BATCH) {
                let replay_context = FactorContext {
                    start_date: chunk[0],
                    end_date: chunk[chunk.len() - 1],
                    load_start_date: chunk[0],
                    load_dates: chunk.to_vec(),
                    target_dates: chunk.to_vec(),
                    ..context.clone()
                };
                let replay = data.load_daily_replay(&spec.dependencies, &replay_context)?;
                state.consume(&replay_context, &replay, None)?;
            }
        } else if state
            .last_date
            .is_some_and(|date| date >= context.start_date)
        {
            return Err(err(
                "polar_pv_unified requires chronological target batches",
            ));
        }
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let mut output = vec![None; panel.shape_len()];
        state.consume(context, data, Some(&mut output))?;
        Ok(panel.column_from_values(output)?.to_factor_series(spec))
    }
}

type Bins = [Option<u16>; 4];
type Coords = [Option<(f64, f64)>; 4];
type Cohort = Vec<(usize, f64, Bins)>;

struct State {
    last_date: Option<i32>,
    session: usize,
    by_code: HashMap<String, usize>,
    stocks: Vec<Stock>,
    pending: VecDeque<Cohort>,
    tables: [Vec<Mean>; 4],
    scratch: [Vec<Mean>; 4],
    touched: [Vec<usize>; 4],
}

impl Default for State {
    fn default() -> Self {
        Self {
            last_date: None,
            session: 0,
            by_code: HashMap::new(),
            stocks: Vec::new(),
            pending: VecDeque::new(),
            tables: std::array::from_fn(|_| vec![Mean::default(); CELLS]),
            scratch: std::array::from_fn(|_| vec![Mean::default(); CELLS]),
            touched: Default::default(),
        }
    }
}

impl State {
    fn consume(
        &mut self,
        context: &FactorContext,
        data: &DataPool,
        mut output: Option<&mut [Option<f64>]>,
    ) -> Result<()> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let adj =
            panel.column_from_panel(data.daily_panel(DatasetId::StockAdjFactor)?, "adj_factor")?;
        let close = adjusted_close(&panel.column("close")?, &adj)?;
        let amount = panel.column("amount")?;
        let stocks = panel.instruments();
        let n = stocks.len();
        let ids: Vec<_> = stocks
            .iter()
            .map(|code| {
                if is_bj_stock(code) {
                    return None;
                }
                Some(*self.by_code.entry(code.clone()).or_insert_with(|| {
                    self.stocks.push(Stock::default());
                    self.stocks.len() - 1
                }))
            })
            .collect();

        for &date in &context.load_dates {
            if date < TRAIN_START || self.last_date.is_some_and(|last| date <= last) {
                continue;
            }
            let session = self.session;
            let offset = panel.dates().binary_search(&date).ok().map(|i| i * n);
            let mut observations = Vec::with_capacity(n);
            let mut ranges = [(f64::INFINITY, f64::NEG_INFINITY); 4];
            if let Some(offset) = offset {
                for (j, &id) in ids.iter().enumerate() {
                    let Some(id) = id else { continue };
                    let Some(price) = clean(close.values()[offset + j]).filter(|&v| v > 0.0) else {
                        continue;
                    };
                    let traded_amount = clean(amount.values()[offset + j])
                        .filter(|&v| v > 0.0)
                        .unwrap_or(0.0);
                    let coords = self.stocks[id].observe(session, [price, traded_amount]);
                    for (range, coord) in ranges.iter_mut().zip(coords) {
                        if let Some((radius, _)) = coord {
                            range.0 = range.0.min(radius);
                            range.1 = range.1.max(radius);
                        }
                    }
                    observations.push((j, id, price, coords));
                }
            }

            self.learn_matured(session);
            let mut cohort = Vec::with_capacity(observations.len());
            let row = match (offset, output.as_deref_mut()) {
                (Some(offset), Some(out)) if panel.is_target_date(date) => {
                    Some(&mut out[offset..offset + n])
                }
                _ => None,
            };
            let mut row = row;
            for (j, id, price, coords) in observations {
                let bins = std::array::from_fn(|k| {
                    let (radius, theta) = coords[k]?;
                    Some(cell_index(radius, theta, ranges[k]) as u16)
                });
                if let Some(row) = row.as_deref_mut() {
                    row[j] = self.score(bins);
                }
                cohort.push((id, price, bins));
            }
            self.pending.push_back(cohort);
            self.session += 1;
            self.last_date = Some(date);
        }
        Ok(())
    }

    fn learn_matured(&mut self, session: usize) {
        if self.pending.len() == LABEL_HORIZON {
            let cohort = self.pending.pop_front().expect("full maturity queue");
            self.learn(session, cohort);
        }
    }

    fn learn(&mut self, session: usize, cohort: Cohort) {
        let returns = cohort
            .iter()
            .map(|&(id, start, _)| {
                let stock = &self.stocks[id];
                (stock.last == Some(session))
                    .then(|| stock.ring[session % RING][0] / start - 1.0)
                    .and_then(|ret| clean(Some(ret)))
            })
            .collect::<Vec<_>>();
        let ranks = cs_pctrank(&returns, true);
        for ((_, _, bins), rank) in cohort.into_iter().zip(ranks) {
            let Some(rank) = rank else { continue };
            for (k, bin) in bins.into_iter().enumerate() {
                let Some(bin) = bin.map(usize::from) else {
                    continue;
                };
                let cell = &mut self.scratch[k][bin];
                if cell.count == 0 {
                    self.touched[k].push(bin);
                }
                cell.add(rank);
            }
        }
        // Each date contributes one mean per occupied cell, independent of its stock count.
        for k in 0..HORIZONS.len() {
            for index in self.touched[k].drain(..) {
                if let Some(mean) = std::mem::take(&mut self.scratch[k][index]).value() {
                    self.tables[k][index].add(mean);
                }
            }
        }
    }

    fn score(&self, bins: Bins) -> Option<f64> {
        let mut score = Mean::default();
        for (k, bin) in bins.into_iter().enumerate() {
            if let Some(value) = bin.and_then(|bin| self.tables[k][usize::from(bin)].value()) {
                score.add(value);
            }
        }
        score.value()
    }
}

#[derive(Clone, Copy, Default)]
struct Mean {
    sum: f64,
    count: usize,
}

impl Mean {
    fn add(&mut self, value: f64) {
        self.sum += value;
        self.count += 1;
    }

    fn value(self) -> Option<f64> {
        (self.count != 0).then(|| self.sum / self.count as f64)
    }
}

fn cell_index(radius: f64, theta: f64, (lo, hi): (f64, f64)) -> usize {
    let r = if hi > lo {
        ((radius - lo) / (hi - lo) * RADIUS_BINS as f64) as usize
    } else {
        0
    };
    let a = ((theta + PI).rem_euclid(TAU) / TAU * ANGLE_BINS as f64) as usize;
    r.min(RADIUS_BINS - 1) * ANGLE_BINS + a.min(ANGLE_BINS - 1)
}

struct Stock {
    last: Option<usize>,
    first: usize,
    ring: [[f64; 2]; RING],
    windows: [Covariance; 4],
}

impl Default for Stock {
    fn default() -> Self {
        Self {
            last: None,
            first: 0,
            ring: [[0.0; 2]; RING],
            windows: Default::default(),
        }
    }
}

impl Stock {
    fn observe(&mut self, session: usize, point: [f64; 2]) -> Coords {
        if self.last.is_none_or(|last| session - last >= RING) {
            *self = Self {
                first: session,
                ..Self::default()
            };
        } else if let Some(last) = self.last {
            for missing in last + 1..session {
                self.advance(missing, [0.0; 2]);
            }
        }
        self.advance(session, point);
        std::array::from_fn(|k| {
            let lag = HORIZONS[k];
            let old_session = session.checked_sub(lag).filter(|&day| day >= self.first)?;
            let old = self.ring[old_session % RING];
            if point[1] <= 0.0 || old[1] <= 0.0 {
                return None;
            }
            let (dp, dv) = (point[0] - old[0], point[1] - old[1]);
            let theta = (point[1].ln() - old[1].ln()).atan2(point[0].ln() - old[0].ln());
            Some((self.windows[k].radius(dp, dv)?, theta))
        })
    }

    fn advance(&mut self, session: usize, point: [f64; 2]) {
        for (i, window) in self.windows.iter_mut().enumerate() {
            if let Some(out) = session
                .checked_sub(HORIZONS[i] + 1)
                .filter(|&out| out >= self.first)
            {
                let old = self.ring[out % RING];
                if old[1] > 0.0 {
                    window.update(old, false);
                }
            }
            if point[1] > 0.0 {
                window.update(point, true);
            }
        }
        self.ring[session % RING] = point;
        self.last = Some(session);
    }
}

#[derive(Clone, Copy, Default)]
struct Covariance {
    n: usize,
    mean: [f64; 2],
    m2: [f64; 2],
    cross: f64,
}

impl Covariance {
    fn update(&mut self, point: [f64; 2], add: bool) {
        let count = if add { self.n + 1 } else { self.n - 1 };
        if count == 0 {
            *self = Self::default();
            return;
        }
        let sign = if add { 1.0 } else { -1.0 };
        let delta = std::array::from_fn::<_, 2, _>(|j| point[j] - self.mean[j]);
        for j in 0..2 {
            self.mean[j] += sign * delta[j] / count as f64;
            self.m2[j] += sign * delta[j] * (point[j] - self.mean[j]);
        }
        self.cross += sign * delta[0] * (point[1] - self.mean[1]);
        self.n = count;
        if count == 1 {
            self.m2 = [0.0; 2];
            self.cross = 0.0;
        }
    }

    fn radius(self, dp: f64, dv: f64) -> Option<f64> {
        if self.n < 3 || self.m2.iter().any(|&m| m <= 0.0 || !m.is_finite()) {
            return None;
        }
        let dof = (self.n - 1) as f64;
        let [sp, sv] = self.m2.map(|m| (m / dof).sqrt());
        let corr = self.cross / dof / sp / sv;
        let det = 1.0 - corr * corr;
        if det <= 1e-12 || !det.is_finite() {
            return None;
        }
        let zp = dp / sp;
        clean(Some(zp.hypot((dv / sv - corr * zp) / det.sqrt())))
    }
}
