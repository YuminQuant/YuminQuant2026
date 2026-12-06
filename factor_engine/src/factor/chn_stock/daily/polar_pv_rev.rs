use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::Result;
use crate::factor::common::chip::adjusted_close;
use crate::factor::common::stock_daily_ops::mask_bj;
use crate::factor::common::vector::clean;
use crate::factor::Factor;

const HORIZONS: [usize; 2] = [20, 240];
const MIN_PAIRS: usize = 3;
const MIN_CORRELATION_DETERMINANT: f64 = 1e-12;

struct PolarPvRev;

pub fn create() -> Box<dyn Factor> {
    Box::new(PolarPvRev)
}

impl Factor for PolarPvRev {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: "polar_pv_rev".into(),
            aliases: vec![],
            name: "Polar Price-Volume Reversal Composite".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["HXZQ", "price_volume", "reversal", "composite", "daily"]
                .into_iter().map(str::to_owned).collect(),
            description: "HXZQ polar price-volume reversal. Average the raw 20- and 240-session scores, requiring both. Radius is the Mahalanobis distance of the adjusted-close and raw-volume endpoint difference. Estimate the paired sample covariance within each inclusive endpoint window, omitting invalid prices and nonpositive volumes; require both endpoints, at least three valid pairs and nonsingular covariance. Apply quadrant weights [1, 0.5, -1, 0.75] and exp(-abs(atan2(delta_vol, delta_price) - pi/4)) with the signed angle shown in the paper. No neutralization. Exclude BJ; lower values have the paper's reversal direction.".into(),
            dependencies: vec![
                DataRequest::new(DatasetId::StockDailyPv, &["close", "vol"]).with_panel_only(),
                DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only(),
            ],
            intraday_raw_dependencies: vec![],
            lookback: Lookback { trading_days: HORIZONS[1] },
        }
    }

    fn compute(&self, _: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        let panel = data.daily_panel(DatasetId::StockDailyPv)?;
        let adj =
            panel.column_from_panel(data.daily_panel(DatasetId::StockAdjFactor)?, "adj_factor")?;
        let price = adjusted_close(&panel.column("close")?, &adj)?;
        let volume = panel.column("vol")?;
        let composite = price.ts_binary_parallel(&volume, rolling_composite)?;
        Ok(mask_bj(&composite, panel)?.to_factor_series(self.spec()))
    }
}

fn rolling_composite(price: &[Option<f64>], volume: &[Option<f64>]) -> Vec<Option<f64>> {
    let point = |i| -> Option<[f64; 2]> {
        let p = clean(price[i]).filter(|x| *x > 0.0)?;
        let v = clean(volume[i]).filter(|x| *x > 0.0)?;
        Some([p, v])
    };
    let mut windows = [Covariance::default(); 2];
    let mut output = vec![None; price.len()];
    for (i, value) in output.iter_mut().enumerate() {
        let current = point(i);
        let scores = std::array::from_fn::<_, 2, _>(|k| {
            let window = &mut windows[k];
            let lag = HORIZONS[k];
            if let Some(outgoing) = i.checked_sub(lag + 1).and_then(point) {
                window.remove(outgoing);
            }
            if let Some(current) = current {
                window.add(current);
            }
            let [p, v] = current?;
            let [old_p, old_v] = point(i.checked_sub(lag)?)?;
            polar_score(p - old_p, v - old_v, window)
        });
        if let [Some(short), Some(long)] = scores {
            *value = clean(Some((short + long) * 0.5));
        }
    }
    output
}

#[derive(Clone, Copy, Default)]
struct Covariance {
    n: usize,
    mean: [f64; 2],
    m2: [f64; 2],
    cross: f64,
}

impl Covariance {
    fn add(&mut self, point: [f64; 2]) {
        self.n += 1;
        let delta = std::array::from_fn::<_, 2, _>(|j| point[j] - self.mean[j]);
        for j in 0..2 {
            self.mean[j] += delta[j] / self.n as f64;
            self.m2[j] += delta[j] * (point[j] - self.mean[j]);
        }
        self.cross += delta[0] * (point[1] - self.mean[1]);
    }

    fn remove(&mut self, point: [f64; 2]) {
        if self.n <= 2 {
            *self = if self.n == 2 {
                Self {
                    n: 1,
                    mean: std::array::from_fn(|j| 2.0 * self.mean[j] - point[j]),
                    ..Self::default()
                }
            } else {
                Self::default()
            };
            return;
        }
        self.n -= 1;
        let delta = std::array::from_fn::<_, 2, _>(|j| point[j] - self.mean[j]);
        for j in 0..2 {
            self.mean[j] -= delta[j] / self.n as f64;
            self.m2[j] -= delta[j] * (point[j] - self.mean[j]);
        }
        self.cross -= delta[0] * (point[1] - self.mean[1]);
    }

    fn radius(&self, dp: f64, dv: f64) -> Option<f64> {
        if self.n < MIN_PAIRS
            || self
                .m2
                .iter()
                .any(|&moment| !moment.is_finite() || moment <= 0.0)
        {
            return None;
        }
        let dof = (self.n - 1) as f64;
        let [sp, sv] = self.m2.map(|m| (m / dof).sqrt());
        let corr = self.cross / dof / sp / sv;
        let det = 1.0 - corr * corr;
        if !det.is_finite() || det <= MIN_CORRELATION_DETERMINANT {
            return None;
        }
        let zp = dp / sp;
        let zv = dv / sv;
        // Evaluate the inverse covariance form as a sum of squares.
        clean(Some(zp.hypot((zv - corr * zp) / det.sqrt())))
    }
}

fn polar_score(dp: f64, dv: f64, window: &Covariance) -> Option<f64> {
    let radius = window.radius(dp, dv)?;
    let theta = dv.atan2(dp);
    let quadrant_angle = theta.rem_euclid(TAU);
    let weight = if quadrant_angle < FRAC_PI_2 {
        1.0
    } else if quadrant_angle < PI {
        0.5
    } else if quadrant_angle < PI + FRAC_PI_2 {
        -1.0
    } else {
        0.75
    };
    clean(Some(weight * radius * (-(theta - FRAC_PI_4).abs()).exp()))
}
