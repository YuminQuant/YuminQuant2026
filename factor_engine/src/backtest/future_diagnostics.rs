//! Futures family diagnostics. NaN preserves the position of a missing value.
use super::future_minute::Mean;

pub const HORIZONS: [usize; 6] = [1, 5, 10, 15, 30, 60];
pub const LAGS: usize = 120;

pub type Labels = [Vec<f64>; 6];
type Moments = [[f64; 6]; LAGS];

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

/// One product-day, with one segment per actual contract. Breaks add no bars.
fn lag_moments(x: &[f64], ends: &[usize]) -> Moments {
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

/// Per-factor, per-scope accumulators. Each metric has its own valid-day count.
pub struct Period {
    pub ic: [Mean; 6],
    pub cosic: [Mean; 6],
    pub acf: [Mean; LAGS],
    pub proxy_ic: Mean,
    pub ic_std: Mean,
    pub cosic_rms: Mean,
}

impl Default for Period {
    fn default() -> Self {
        Self {
            ic: Default::default(),
            cosic: Default::default(),
            acf: std::array::from_fn(|_| Mean::default()),
            proxy_ic: Mean::default(),
            ic_std: Mean::default(),
            cosic_rms: Mean::default(),
        }
    }
}

impl Period {
    pub fn direction(&self) -> Option<f64> {
        self.proxy_ic
            .value()
            .map(|v| if v < 0.0 { -1.0 } else { 1.0 })
    }

    pub fn half_life(&self) -> Option<u16> {
        self.acf
            .iter()
            .position(|m| m.value().is_some_and(|v| v <= 0.5))
            .map(|i| (i + 1) as u16)
    }

    pub fn add_product_day_acf(&mut self, values: &[f64], contract_ends: &[usize]) {
        let moments = lag_moments(values, contract_ends);
        for (mean, v) in self.acf.iter_mut().zip(autocorrelation(&moments)) {
            mean.push(v.is_finite().then_some(v));
        }
    }

    pub fn add_product_acf(&mut self, product: &Self) {
        for (mean, lag) in self.acf.iter_mut().zip(&product.acf) {
            mean.push(lag.value());
        }
    }

    pub fn add_day(&mut self, rows: &[usize], factor: &[Option<f64>], labels: &Labels) {
        let finite = |v: f64| v.is_finite().then_some(v);
        let mut x = Vec::with_capacity(rows.len());
        let mut y = Vec::with_capacity(rows.len());
        let mut common = Vec::with_capacity(rows.len());
        for &i in rows {
            if let Some(v) = factor[i] {
                x.push(v);
                y.push(labels[1][i]);
                if labels.iter().all(|col| col[i].is_finite()) {
                    common.push(i);
                }
            }
        }
        // Five-minute proxies use all native pairs, even when another horizon is null.
        let [proxy_ic, cosine, sd, rms] = paired(&x, &y);
        x.clear();
        x.extend(common.iter().map(|&i| factor[i].unwrap()));
        self.proxy_ic.push(finite(proxy_ic));
        self.ic_std.push(finite(proxy_ic * sd));
        self.cosic_rms.push(finite(cosine * rms));
        for (j, col) in labels.iter().enumerate() {
            y.clear();
            y.extend(common.iter().map(|&i| col[i]));
            let [ic, cosic, ..] = paired(&x, &y);
            self.ic[j].push(finite(ic));
            self.cosic[j].push(finite(cosic));
        }
    }
}
