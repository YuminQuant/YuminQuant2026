//! Daily pooled statistics for futures family plots. NaN denotes a missing bar.
pub const HORIZONS: [usize; 6] = [1, 5, 10, 15, 30, 60];
pub const LAGS: usize = 120;

use super::future_minute::Mean;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub type Labels = [Vec<f64>; 6];
pub type Moments = [[f64; 6]; LAGS];

/// Pearson, cosine and the two label scales, on exactly the same pairs.
fn paired(x: &[f64], y: &[f64]) -> [f64; 4] {
    assert_eq!(x.len(), y.len());
    let (mut n, mut sx, mut sy, mut xx, mut yy, mut xy) = (0., 0., 0., 0., 0., 0.);
    for (&a, &b) in x.iter().zip(y) {
        if a.is_finite() && b.is_finite() {
            n += 1.;
            sx += a;
            sy += b;
            xx += a * a;
            yy += b * b;
            xy += a * b;
        }
    }
    if n < 2. {
        return [f64::NAN; 4];
    }
    let (mx, my) = (sx / n, sy / n);
    let (mut vx, mut vy, mut cov) = (0., 0., 0.);
    for (&a, &b) in x.iter().zip(y) {
        if a.is_finite() && b.is_finite() {
            vx += (a - mx).powi(2);
            vy += (b - my).powi(2);
            cov += (a - mx) * (b - my);
        }
    }
    let ic = if vx > 1e-24 * xx && vy > 1e-24 * yy {
        cov / (vx.sqrt() * vy.sqrt())
    } else {
        f64::NAN
    };
    [
        ic,
        xy / (xx.sqrt() * yy.sqrt()),
        (vy / n).sqrt(),
        (yy / n).sqrt(),
    ]
}

// Sum independent lanes so long continuous runs can use SIMD without fast-math.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sums = [0.; 8];
    let mut left = a.chunks_exact(8);
    let mut right = b.chunks_exact(8);
    for (x, y) in left.by_ref().zip(right.by_ref()) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    sums.iter().sum::<f64>()
        + left
            .remainder()
            .iter()
            .zip(right.remainder())
            .map(|(a, b)| a * b)
            .sum::<f64>()
}

/// Each segment ends at a contract change or a non-adjacent trading minute.
/// Pool moments across segments, never pairs across a boundary.
pub fn lag_moments(x: &[f64], ends: &[usize]) -> Moments {
    let mut moments = [[0.; 6]; LAGS];
    let mut start = 0;
    for &end in ends {
        let bars = &x[start..end];
        start = end;
        let len = bars.len();
        let complete = bars.iter().all(|v| v.is_finite());
        // Grow the prefix and suffix instead of subtracting large outliers
        // from a full-segment sum of squares at long lags.
        let limit = LAGS.min(len.saturating_sub(1));
        let warm = len.saturating_sub(limit + 1);
        let (first, last) = (&bars[..warm], &bars[len - warm..]);
        let (mut sx, mut sy) = (first.iter().sum::<f64>(), last.iter().sum::<f64>());
        let (mut xx, mut yy) = (dot(first, first), dot(last, last));
        for (i, m) in moments[..limit].iter_mut().enumerate().rev() {
            let k = len - i - 1;
            let (a, b) = (&bars[..k], &bars[i + 1..]);
            if complete {
                sx += bars[k - 1];
                sy += bars[i + 1];
                xx += bars[k - 1] * bars[k - 1];
                yy += bars[i + 1] * bars[i + 1];
                m[0] += k as f64;
                m[1] += sx;
                m[2] += sy;
                m[3] += xx;
                m[4] += yy;
                m[5] += dot(a, b);
            } else {
                for (&u, &v) in a.iter().zip(b) {
                    if u.is_finite() && v.is_finite() {
                        m[0] += 1.;
                        m[1] += u;
                        m[2] += v;
                        m[3] += u * u;
                        m[4] += v * v;
                        m[5] += u * v;
                    }
                }
            }
        }
    }
    assert_eq!(start, x.len());
    moments
}

fn autocorrelation(moments: &Moments) -> [f64; LAGS] {
    moments.map(|[n, sx, sy, xx, yy, xy]| {
        let (vx, vy) = (xx - sx * sx / n, yy - sy * sy / n);
        if n >= 2. && vx > 1e-12 * xx && vy > 1e-12 * yy {
            ((xy - sx * sy / n) / (vx.sqrt() * vy.sqrt())).clamp(-1., 1.)
        } else {
            f64::NAN
        }
    })
}

pub fn pool(total: &mut Moments, local: &Moments) {
    for (to, from) in total.iter_mut().zip(local) {
        for (a, b) in to.iter_mut().zip(from) {
            *a += b;
        }
    }
}

#[derive(Default)]
pub struct Review(BTreeMap<String, Scope>);

struct Scope {
    ic: [Mean; 6],
    cosine: [Mean; 6],
    acf: [Mean; LAGS],
    direction: Mean,
    ic_std: Mean,
    cosine_rms: Mean,
}

impl Default for Scope {
    fn default() -> Self {
        Self {
            ic: Default::default(),
            cosine: Default::default(),
            acf: std::array::from_fn(|_| Mean::default()),
            direction: Mean::default(),
            ic_std: Mean::default(),
            cosine_rms: Mean::default(),
        }
    }
}

impl Review {
    pub fn add(
        &mut self,
        code: &str,
        rows: &[usize],
        factor: &[Option<f64>],
        labels: &Labels,
        moments: &Moments,
    ) {
        let scope = self.0.entry(code.to_owned()).or_default();
        for (mean, v) in scope.acf.iter_mut().zip(autocorrelation(moments)) {
            mean.push(v.is_finite().then_some(v));
        }
        let x: Vec<_> = rows
            .iter()
            .map(|&i| factor[i].unwrap_or(f64::NAN))
            .collect();
        let mut y = Vec::with_capacity(rows.len());
        // Sector proxies use all available 5m pairs, independently of longer returns.
        y.extend(rows.iter().map(|&i| labels[1][i]));
        let [ic, cos, sd, rms] = paired(&x, &y);
        scope.direction.push(ic.is_finite().then_some(ic));
        scope.ic_std.push(ic.is_finite().then_some(ic * sd));
        scope.cosine_rms.push(cos.is_finite().then_some(cos * rms));
        // Use identical valid minutes for every horizon within a daily heatmap.
        let mut common = Vec::with_capacity(rows.len());
        let mut values = Vec::with_capacity(rows.len());
        for (&i, v) in rows.iter().zip(x) {
            if v.is_finite() && labels.iter().all(|col| col[i].is_finite()) {
                common.push(i);
                values.push(v);
            }
        }
        for (j, col) in labels.iter().enumerate() {
            y.clear();
            y.extend(common.iter().map(|&i| col[i]));
            let [ic, cos, ..] = paired(&values, &y);
            scope.ic[j].push(ic.is_finite().then_some(ic));
            scope.cosine[j].push(cos.is_finite().then_some(cos));
        }
    }

    pub fn metadata(&self) -> String {
        let scopes: BTreeMap<_, _> = self
            .0
            .iter()
            .map(|(code, s)| {
                let acf = s.acf.each_ref().map(Mean::value);
                let half = acf
                    .iter()
                    .position(|v| v.is_some_and(|r| r <= 0.5))
                    .map(|i| i + 1);
                let sign = s.direction.value().map(|v| if v < 0. { -1. } else { 1. });
                let orient = |m: &Mean| m.value().zip(sign).map(|(v, d)| v * d);
                let item: Value = json!({
                    "ic": s.ic.each_ref().map(Mean::value),
                    "cosic": s.cosine.each_ref().map(Mean::value),
                    "acf": acf.as_slice(), "half_life": half,
                    "ic_std": orient(&s.ic_std), "cosic_rms": orient(&s.cosine_rms)
                });
                (code, item)
            })
            .collect();
        json!({"horizons": HORIZONS, "scopes": scopes}).to_string()
    }
}
