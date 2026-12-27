//! Finite volume-at-price proxies. Each traded minute contributes one price,
//! not a reconstruction of individual fills or outstanding positions.
use super::minute_input::{
    compute_future_minute_many, FutureMinuteField,
    FutureMinuteField::{ProfileNotional, Raw},
};
use super::windowed::WINDOWS;
use super::{rolling, windowed};
use crate::core::{AssetClass, FactorContext, FactorSeries, FactorSpec, Frequency, Lookback};
use crate::data::DataPool;
use crate::error::{err, Result};
use crate::factor::Factor;
use std::sync::Arc;

const FIRST_ID: usize = 285;

const FIELDS: &[FutureMinuteField] = &[
    Raw("close"),
    Raw("high"),
    Raw("low"),
    Raw("vol"),
    ProfileNotional,
    Raw("open"),
];
const FORMULAS: [(&str, &str); 20] = [
    ("cost_balance", "Soft cost balance relative to a symmetric profile formed by reflecting costs around VWAP."),
    ("local_support", "Excess near-close support under traded volume relative to equal time, using the same Laplace kernel."),
    ("poc_migration", "Signed displacement of the peak of volume density from the early to the recent segment."),
    ("cost_skew", "Bounded third standardized moment of the volume-weighted price distribution. Positive indicates a longer upper tail."),
    ("cost_kurtosis", "Bounded excess kurtosis of traded prices weighted by volume, relative to a Gaussian profile."),
    ("split_gap", "Largest gap between traded prices, discounted for unequal volume on its two sides. A proxy for separated cost clusters."),
    ("vacuum", "Upper versus lower local volume holes at one ATR, relative to the neighboring half and one-and-a-half ATR shoulders."),
    ("value_break", "Soft breakout pressure beyond the prior value area relative to a matched mean plus or minus one standard deviation band."),
    ("poc_retest", "Balance of approaches to the early volume peak after excursions, weighted by the side of the latest close. Positive denotes a pullback from above."),
    ("value_width_change", "Change in the width of the central 70 percent of traded volume between segments, scaled by ATR."),
    ("transport", "Bounded one-dimensional Wasserstein distance between early and recent traded-cost distributions in ATR units."),
    ("cost_dominance", "Excess of volume-weighted over equal-time signed cross-segment price dominance. Ties have zero sign."),
    ("poc_residence", "Share of traded minutes near the volume peak, irrespective of each minute's size."),
    ("poc_rejection", "Signed wick rejection near the prior cost density peak, positive for rejection of lower prices."),
    ("tail_extension", "Relative extension of upper versus lower traded-cost tails beyond the central value area."),
    ("edge_acceptance", "Recent acceptance above versus below the early value area in excess of equal-time acceptance."),
    ("side_rotation", "Change in signed body pressure weighted by traded volume near the pooled cost median. Flat bodies are neutral."),
    ("poc_crossing", "Excess consecutive crossings around the density peak relative to random ordering of the same traded prices."),
    ("cost_age", "Signed recency of volume near the current close relative to the age of all volume in the window."),
    ("cost_absorption", "Imbalance of volume near lower versus upper cost quartiles relative to time spent there."),
];

struct Output {
    n: usize,
    specs: Arc<Vec<FactorSpec>>,
    kind: usize,
}

pub(super) fn register(factors: &mut Vec<Box<dyn Factor>>) {
    for n in WINDOWS {
        let variant = windowed::WindowVariant {
            n,
            history_bars: n, // One prior close for the first true range.
            detail: format!("{n} bars including current, ATR({n}), split {}/{}. Minute VWAP with HLC3 fallback.", n/2, n-n/2),
        };
        let specs = Arc::new(
            FORMULAS
                .iter()
                .enumerate()
                .map(|(kind, &(alias, description))| {
                    let id = format!("yq_{:03}", FIRST_ID + kind);
                    let template = FactorSpec {
                        name: id.clone(),
                        id,
                        aliases: vec![format!("vp_{alias}")],
                        asset_class: AssetClass::Future,
                        frequency: Frequency::Minute1,
                        version: "0.1.0".into(),
                        tags: vec!["volume_profile".into()],
                        description: description.into(),
                        dependencies: Vec::new(),
                        intraday_raw_dependencies: Vec::new(),
                        lookback: Lookback::default(),
                    };
                    windowed::variant_spec(&template, FIELDS, &variant)
                })
                .collect::<Vec<_>>(),
        );
        for kind in 0..specs.len() {
            factors.push(Box::new(Output {
                n,
                specs: specs.clone(),
                kind,
            }));
        }
    }
}

impl Factor for Output {
    fn spec(&self) -> FactorSpec {
        self.specs[self.kind].clone()
    }

    // One sort and one pair of profile sweeps per bar and window across requested columns.
    fn compute_provider_key(&self) -> String {
        format!("future-volume-profile-{}", self.n)
    }
    fn can_split_provider_batch(&self) -> bool {
        true
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.compute_many(&[self.spec().id], context, data)?
            .pop()
            .ok_or_else(|| err("missing volume profile output"))
    }

    fn compute_many(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<FactorSeries>> {
        let kinds = ids
            .iter()
            .map(|id| {
                self.specs
                    .iter()
                    .position(|s| &s.id == id)
                    .ok_or_else(|| err(format!("unknown volume profile output {id}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let specs: Vec<_> = kinds.iter().map(|&k| self.specs[k].clone()).collect();
        compute_future_minute_many(&specs, context, data, FIELDS, self.n, |inputs| {
            evaluate(inputs, self.n, &kinds)
        })
    }
}

#[derive(Clone, Copy)]
struct Bar {
    price: f64,
    volume: f64,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
}

fn bar(inputs: &[Vec<Option<f64>>], i: usize) -> Option<Bar> {
    let [close, high, low, volume, notional, open] = inputs else {
        return None;
    };
    let (close, high, low, volume, open) = (close[i]?, high[i]?, low[i]?, volume[i]?, open[i]?);
    if ![close, high, low, volume, open]
        .iter()
        .all(|x| x.is_finite())
        || low <= 0.0
        || volume < 0.0
        || low > close.min(open)
        || high < close.max(open)
    {
        return None;
    }
    let price = notional[i]
        .filter(|_| volume > 0.0)
        .map(|a| a / volume)
        .filter(|p| *p >= low * (1.0 - 1e-12) && *p <= high * (1.0 + 1e-12))
        .map(|p| p.clamp(low, high))
        .unwrap_or((high + low + close) / 3.0);
    Some(Bar {
        price,
        volume,
        open,
        high,
        low,
        close,
    })
}

fn evaluate(inputs: &[Vec<Option<f64>>], n: usize, kinds: &[usize]) -> Vec<Vec<Option<f64>>> {
    let len = inputs[0].len();
    let atr = rolling::atr(&inputs[0], &inputs[1], &inputs[2], n);
    let bars: Vec<_> = (0..len).map(|i| bar(inputs, i)).collect();
    let mut out = vec![vec![None; len]; kinds.len()];
    let mut sorted = Vec::with_capacity(n);
    for t in n..len {
        let Some(scale) = atr[t].filter(|x| x.is_finite()) else {
            continue;
        };
        if !inputs[0][t - n].is_some_and(|x| x.is_finite() && x > 0.0) {
            continue;
        }
        let window = &bars[t + 1 - n..=t];
        let Some(values) = profile(window, scale, &mut sorted) else {
            continue;
        };
        for (column, &k) in out.iter_mut().zip(kinds) {
            column[t] = values[k].filter(|v| v.is_finite());
        }
    }
    out
}

// x is the signed distance above the current close in units of the same
// full-window ATR. Keep original positions for split profiles and path features.
#[derive(Clone, Copy)]
struct Point {
    x: f64,
    w: f64,
    i: usize,
    body: f64,
}

#[derive(Clone, Copy)]
struct Area {
    low: f64,
    high: f64,
    peak: f64,
}

impl Area {
    fn outside(self, x: f64) -> f64 {
        // Smooth positive part at a quarter ATR, keeping a gradient inside the area.
        let ramp = |z: f64| z.max(0.0) + 0.25 * (-4.0 * z.abs()).exp().ln_1p();
        (ramp(x - self.high) - ramp(self.low - x)).tanh()
    }
    fn width(self) -> f64 {
        self.high - self.low
    }
}

fn quantile(points: &[Point], range: std::ops::Range<usize>, target: f64) -> f64 {
    let mut cumulative = 0.0;
    let mut selected = points.iter().filter(|p| range.contains(&p.i)).peekable();
    while let Some(p) = selected.next() {
        cumulative += p.w;
        if (cumulative - target).abs() <= target * 1e-12 {
            return selected.peek().map_or(p.x, |q| (p.x + q.x) / 2.0);
        }
        if cumulative >= target {
            return p.x;
        }
    }
    unreachable!("quantiles use interior probabilities and positive mass")
}

// Exact Laplace KDE at each observed price. Left and right recurrences avoid
// a quadratic all-pairs calculation. Equal maxima prefer the latest observation.
fn area(points: &[Point], range: std::ops::Range<usize>, mass: f64) -> Option<Area> {
    if mass <= 0.0 {
        return None;
    }
    let mut left = [0.0; WINDOWS[WINDOWS.len() - 1]];
    let mut sum = 0.0;
    let mut last = points[0].x;
    for (i, p) in points.iter().enumerate() {
        if !range.contains(&p.i) {
            continue;
        }
        sum = sum * (last - p.x).exp() + p.w;
        left[i] = sum;
        last = p.x;
    }
    let (mut best, mut latest, mut peak) = (0.0, 0, 0.0);
    sum = 0.0;
    for (i, p) in points.iter().enumerate().rev() {
        if !range.contains(&p.i) {
            continue;
        }
        sum *= (p.x - last).exp();
        let density = left[i] + sum;
        if best == 0.0
            || density > best + mass * 1e-12
            || ((density - best).abs() <= mass * 1e-12 && p.i > latest)
        {
            (best, latest, peak) = (density, p.i, p.x);
        }
        sum += p.w;
        last = p.x;
    }
    Some(Area {
        low: quantile(points, range.clone(), 0.15 * mass),
        high: quantile(points, range, 0.85 * mass),
        peak,
    })
}

// Integrate absolute CDF differences, and count strict cross-segment pairs
// in price order. All identical prices enter the CDF together.
fn transport(points: &[Point], split: usize, early: f64, recent: f64) -> (f64, f64) {
    let (mut a, mut b, mut distance, mut dominance) = (0.0_f64, 0.0_f64, 0.0, 0.0);
    let mut time_pairs = 0.0;
    let (mut na, mut nb) = (0.0, 0.0);
    let mut prev = points[0].x;
    for group in points.chunk_by(|u, v| u.x == v.x) {
        let x = group[0].x;
        distance += (x - prev) * (a - b).abs();
        let (mut da, mut db) = (0.0, 0.0);
        let count_a = group.iter().filter(|p| p.i < split).count() as f64;
        let count_b = group.len() as f64 - count_a;
        time_pairs += count_b * na - count_a * nb;
        na += count_a;
        nb += count_b;
        for p in group {
            if p.i < split {
                da += p.w / early;
            } else {
                db += p.w / recent;
            }
        }
        dominance += db * a - da * b;
        a += da;
        b += db;
        prev = x;
    }
    (distance.tanh(), (dominance - time_pairs / (na * nb)) / 2.0)
}

type Scores = [Option<f64>; FORMULAS.len()];

fn profile(window: &[Option<Bar>], scale: f64, points: &mut Vec<Point>) -> Option<Scores> {
    let n = window.len();
    let split = n / 2;
    let now = window[n - 1]?;
    let mut scores = [None; FORMULAS.len()];
    let mut mass = [0.0; 2];
    points.clear();
    for (i, b) in window.iter().enumerate() {
        let b = (*b)?;
        if b.volume == 0.0 {
            continue;
        }
        mass[usize::from(i >= split)] += b.volume;
        points.push(Point {
            x: if scale > 0.0 {
                (b.price - now.close) / scale
            } else {
                0.0
            },
            w: b.volume,
            i,
            body: if b.high > b.low {
                (b.close - b.open) / (b.high - b.low)
            } else {
                0.0
            },
        });
    }
    let total = mass[0] + mass[1];
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    let early = mass[0] / total;
    let recent = mass[1] / total;
    for p in points.iter_mut() {
        p.w /= total;
    }
    points.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
    let all = area(points, 0..n, 1.0)?;
    let mean = points.iter().map(|p| p.w * p.x).sum::<f64>();
    let median = quantile(points, 0..n, 0.5);
    let q1 = quantile(points, 0..n, 0.25);
    let q3 = quantile(points, 0..n, 0.75);
    let mut balance = 0.0;
    let (mut support, mut local) = (0.0, 0.0);
    let (mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0);
    let (mut time_support, mut time_mass, mut vacuum) = (0.0, 0.0, 0.0);
    let (mut gap, mut cdf) = (0.0_f64, 0.0);
    let (mut age, mut local_age, mut residence, mut absorption) = (0.0, 0.0, 0.0, 0.0);
    let mut side = [0.0; 2];
    let mut previous = points[0].x;
    let count = points.len() as f64;
    for p in points.iter() {
        let x = p.x;
        let signed = -x.tanh();
        let near = (-x.abs()).exp();
        let weight = p.w * near;
        balance += p.w * (signed + (2.0 * mean - x).tanh());
        support += weight * signed;
        local += weight;
        let d = x - mean;
        m2 += p.w * d * d;
        m3 += p.w * d * d * d;
        m4 += p.w * d * d * d * d;
        gap = gap.max(4.0 * cdf * (1.0 - cdf) * (x - previous).tanh());
        previous = x;
        cdf += p.w;

        time_support += near * signed;
        time_mass += near;
        // A narrow density valley has less mass at the probe than on both shoulders.
        let kernel = |d: f64| (-8.0 * d * d).exp();
        let valley = |d: f64| 0.5 * (kernel(d - 0.5) + kernel(d + 0.5)) - kernel(d);
        vacuum += 0.5 * p.w * (valley(x - 1.0) - valley(x + 1.0));
        residence += (-(x - all.peak).abs()).exp() / count;
        let time = p.i as f64 / (n - 1) as f64;
        age += p.w * time;
        local_age += weight * time;
        side[usize::from(p.i >= split)] += p.w * p.body * (-(x - median).abs()).exp();
        absorption += (p.w - 1.0 / count) * ((-(x - q1).abs()).exp() - (-(x - q3).abs()).exp());
    }
    scores[0] = Some(balance / 2.0);
    scores[1] = (local > 0.0).then(|| (support / local - time_support / time_mass) / 2.0);
    // A point mass has no standardized moments.
    if m2 > 0.0 && points[0].x != points.last()?.x {
        scores[3] = Some((m3 / m2.powf(1.5)).tanh());
        scores[4] = Some(((m4 / (m2 * m2) - 3.0) / 3.0).tanh());
    }
    scores[5] = Some(gap);
    scores[6] = Some(vacuum);
    scores[12] = Some(residence);
    scores[14] = Some(((points.last()?.x - all.high) - (all.low - points[0].x)).tanh());
    scores[18] = (local > 0.0).then(|| local_age / local - age);
    scores[19] = Some(absorption / 2.0);

    let prior_mass = points.iter().filter(|p| p.i < n - 1).map(|p| p.w).sum();
    if let Some(prior) = area(points, 0..n - 1, prior_mass) {
        // Match the first two moments so a large one-bar return alone
        // cannot explain the entire breakout signal.
        let prior_points = points.iter().filter(|p| p.i < n - 1);
        let center = prior_points.clone().map(|p| p.w * p.x).sum::<f64>() / prior_mass;
        let sd = (prior_points
            .map(|p| p.w * (p.x - center).powi(2))
            .sum::<f64>()
            / prior_mass)
            .sqrt();
        let matched = Area {
            low: center - sd,
            high: center + sd,
            ..prior
        };
        scores[7] = Some((prior.outside(0.0) - matched.outside(0.0)) / 2.0);
        if scale > 0.0 {
            let lower = (now.open.min(now.close) - now.low) / scale;
            let upper = (now.high - now.open.max(now.close)) / scale;
            let proximity = |price: f64| (-((price - now.close) / scale - prior.peak).abs()).exp();
            scores[13] =
                Some(lower.tanh() * proximity(now.low) - upper.tanh() * proximity(now.high));
        } else {
            scores[13] = Some(0.0);
        }
    }
    if let (Some(old), Some(new)) = (
        area(points, 0..split, early),
        area(points, split..n, recent),
    ) {
        scores[2] = Some((new.peak - old.peak).tanh());
        scores[9] = Some((new.width() - old.width()).tanh());
        let (distance, dominance) = transport(points, split, early, recent);
        scores[10] = Some(distance);
        scores[11] = Some(dominance);
        let recent_count = points.iter().filter(|p| p.i >= split).count() as f64;
        scores[15] = Some(
            points
                .iter()
                .filter(|p| p.i >= split)
                .map(|p| (p.w / recent - 1.0 / recent_count) * old.outside(p.x))
                .sum::<f64>()
                / 2.0,
        );
        scores[16] = Some((side[1] / recent - side[0] / early) / 2.0);
        let (mut from_above, mut from_below) = (0.0_f64, 0.0_f64);
        if scale > 0.0 {
            for b in window[split..n - 1]
                .iter()
                .flatten()
                .filter(|b| b.volume > 0.0)
            {
                let delta = (b.close - now.close) / scale;
                from_above = from_above.max(delta);
                from_below = from_below.max(-delta);
            }
        }
        let up = 0.5 * (1.0 - (2.0 * old.peak).tanh());
        scores[8] = Some(
            (-old.peak.abs()).exp() * (up * from_above.tanh() - (1.0 - up) * from_below.tanh()),
        );
    }
    let mut crossing = 0.0;
    let mut sum = 0.0;
    let mut squares = 0.0;
    let mut last = None::<f64>;
    for b in window.iter().flatten().filter(|b| b.volume > 0.0) {
        let level = if scale > 0.0 {
            ((b.price - now.close) / scale - all.peak).tanh()
        } else {
            0.0
        };
        if let Some(prior) = last {
            crossing -= level * prior;
        }
        sum += level;
        squares += level * level;
        last = Some(level);
    }
    // Expected negative product for two draws without replacement.
    scores[17] = (count > 1.0).then(|| {
        let shuffled = (squares - sum * sum) / (count * (count - 1.0));
        (crossing / (count - 1.0) - shuffled) / 2.0
    });
    Some(scores)
}
