use std::collections::VecDeque;

use rayon::prelude::*;

use crate::operators::cross_sectional::cs_neutralize_regression::solve_linear_system;
use crate::operators::cs_neutralize_regression;

use super::{finite, Snapshot, MIN_MONTHS};

const MIN_ROWS: usize = 60;
const MIN_SIGNIFICANT_MONTHS: usize = 4;
// Conservative approximation of the two-sided 10% Student-t cutoff at our
// minimum cross-sectional sample size (at least 57 residual degrees of freedom).
const T_CRITICAL: f64 = 1.675;
const BASIS: usize = 7;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Method {
    Spline,
    Quadratic,
    Saw,
    Threshold,
}

type Quadratic = (f64, f64, bool);
type Threshold = (f64, f64, f64, bool);

pub(super) struct TrainingMonth {
    x: Vec<Vec<Option<f64>>>,
    y: Vec<Option<f64>>,
    groups: Vec<Option<String>>,
    size: Vec<Option<f64>>,
    quadratic: Vec<Option<Quadratic>>,
    threshold: Vec<Option<Threshold>>,
}

impl TrainingMonth {
    pub(super) fn new(
        snapshot: Snapshot,
        y: Vec<Option<f64>>,
        cache_methods: &[(bool, bool)],
    ) -> Self {
        let stats: Vec<_> = snapshot
            .features
            .par_iter()
            .zip(cache_methods)
            .map(|(x, &(q, t))| {
                let xy = || pairs(x, &y);
                (
                    q.then(|| quadratic(xy())).flatten(),
                    t.then(|| threshold(xy().collect())).flatten(),
                )
            })
            .collect();
        let (quadratic, threshold) = stats.into_iter().unzip();
        Self {
            x: snapshot.features,
            y,
            groups: snapshot.groups,
            size: snapshot.size,
            quadratic,
            threshold,
        }
    }
}

enum Curve {
    Quadratic(f64),
    Saw {
        vertex: f64,
        direction: f64,
    },
    Threshold {
        cut: f64,
        low: f64,
        high: f64,
    },
    Spline {
        basis: Spline,
        beta: Vec<f64>,
        direction: f64,
    },
}

pub(super) struct Fitted(Curve);

impl Fitted {
    pub(super) fn score(
        &self,
        x: &[Option<f64>],
        groups: &[Option<String>],
        size: &[Option<f64>],
    ) -> Vec<Option<f64>> {
        let raw: Vec<_> = match &self.0 {
            Curve::Saw { vertex, direction } => saw(x, *vertex, *direction),
            Curve::Quadratic(direction) => x
                .iter()
                .map(|&v| v.and_then(|v| finite(v * v * direction)))
                .collect(),
            Curve::Threshold { cut, low, high } => x
                .iter()
                .map(|&v| v.and_then(|v| finite(v * if v <= *cut { low } else { high })))
                .collect(),
            Curve::Spline {
                basis,
                beta,
                direction,
            } => x
                .iter()
                .map(|&v| v.and_then(|v| finite(dot(&basis.evaluate(v), beta) * direction)))
                .collect(),
        };
        cs_neutralize_regression(&raw, &[x, size], Some(groups), None)
    }
}

pub(super) fn fit(method: Method, col: usize, history: &VecDeque<TrainingMonth>) -> Option<Fitted> {
    let curve =
        match method {
            Method::Quadratic | Method::Saw => {
                let valid: Vec<_> = history.iter().filter_map(|m| m.quadratic[col]).collect();
                if valid.len() < MIN_MONTHS {
                    return None;
                }
                let significant = valid.iter().filter(|(_, _, ok)| *ok);
                let (positive, negative) = significant.clone().fold((0, 0), |(p, n), (_, c, _)| {
                    if *c > 0.0 {
                        (p + 1, n)
                    } else {
                        (p, n + 1)
                    }
                });
                if positive == negative || positive.max(negative) < MIN_SIGNIFICANT_MONTHS {
                    return None;
                }
                let direction = if positive > negative { 1.0 } else { -1.0 };
                if method == Method::Quadratic {
                    // The vertex and linear term cancel exactly in the final projection.
                    Curve::Quadratic(direction)
                } else {
                    let (b, c): (Vec<_>, Vec<_>) = significant
                        .filter(|(_, c, _)| c.signum() == direction)
                        .map(|&(b, c, _)| (b, c))
                        .unzip();
                    let vertex = finite(-median(b) / (2.0 * median(c)))?;
                    Curve::Saw { vertex, direction }
                }
            }
            Method::Threshold => {
                let valid: Vec<_> = history.iter().filter_map(|m| m.threshold[col]).collect();
                if valid.len() < MIN_MONTHS {
                    return None;
                }
                let significant: Vec<_> = valid.into_iter().filter(|v| v.3).collect();
                if significant.len() < MIN_SIGNIFICANT_MONTHS {
                    return None;
                }
                Curve::Threshold {
                    cut: median(significant.iter().map(|v| v.0).collect()),
                    low: median(significant.iter().map(|v| v.1).collect()),
                    high: median(significant.iter().map(|v| v.2).collect()),
                }
            }
            Method::Spline => return spline(col, history),
        };
    Some(Fitted(curve))
}

fn pairs<'a>(x: &'a [Option<f64>], y: &'a [Option<f64>]) -> impl Iterator<Item = (f64, f64)> + 'a {
    x.iter().zip(y).filter_map(|(&x, &y)| x.zip(y))
}

fn quadratic(pairs: impl Iterator<Item = (f64, f64)>) -> Option<Quadratic> {
    let mut moments = Ols::new(3);
    for (x, y) in pairs {
        moments.push(&[1.0, x, x * x], y);
    }
    let beta = moments.solve()?;
    let significant = moments.significant(&beta, &[0.0, 0.0, 1.0]);
    Some((beta[1], beta[2], significant))
}

#[derive(Clone, Copy, Default)]
struct Segment {
    x: f64,
    xx: f64,
    y: f64,
    xy: f64,
    yy: f64,
    n: usize,
}

impl Segment {
    fn add(&mut self, (x, y): (f64, f64)) {
        self.n += 1;
        self.x += x;
        self.xx += x * x;
        self.y += y;
        self.xy += x * y;
        self.yy += y * y;
    }

    fn subtract(self, other: Self) -> Self {
        Self {
            x: self.x - other.x,
            xx: self.xx - other.xx,
            y: self.y - other.y,
            xy: self.xy - other.xy,
            yy: self.yy - other.yy,
            n: self.n - other.n,
        }
    }
}

fn threshold(mut observations: Vec<(f64, f64)>) -> Option<Threshold> {
    let n = observations.len();
    if n < MIN_ROWS {
        return None;
    }
    observations.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut total = Segment::default();
    for &pair in &observations {
        total.add(pair);
    }
    let mut lo = Segment::default();
    let trim = n.div_ceil(10).max(12);
    let mut best: Option<(f64, f64, Ols, Vec<f64>)> = None;
    for i in 1..n {
        lo.add(observations[i - 1]);
        let (left, right) = (observations[i - 1].0, observations[i].0);
        if i < trim || n - i < trim || left == right {
            continue;
        }
        let hi = total.subtract(lo);
        let mut ols = Ols::new(3);
        ols.n = n;
        ols.yy = total.yy;
        ols.gram[0][0] = n as f64;
        ols.gram[0][1] = lo.x;
        ols.gram[1][0] = lo.x;
        ols.gram[1][1] = lo.xx;
        ols.gram[0][2] = hi.x;
        ols.gram[2][0] = hi.x;
        ols.gram[2][2] = hi.xx;
        ols.rhs[..3].copy_from_slice(&[total.y, lo.xy, hi.xy]);
        if let Some(beta) = ols.solve() {
            let sse = ols.sse(&beta);
            if best.as_ref().is_none_or(|b| sse < b.0) {
                best = Some((sse, left + (right - left) * 0.5, ols, beta));
            }
        }
    }
    let (_, cut, ols, beta) = best?;
    let significant = ols.significant(&beta, &[0.0, -1.0, 1.0]);
    Some((cut, beta[1], beta[2], significant))
}

#[derive(Clone)]
struct Spline {
    degree: usize,
    knots: Vec<f64>,
}

impl Spline {
    fn evaluate(&self, x: f64) -> [f64; BASIS] {
        let mut row = [0.0; BASIS];
        row[0] = 1.0;
        for i in 1..=self.degree {
            row[i] = row[i - 1] * x;
        }
        for (i, &knot) in self.knots.iter().enumerate() {
            row[i + self.degree + 1] = (x - knot).max(0.0).powi(self.degree as i32);
        }
        row
    }
    fn size(&self) -> usize {
        1 + self.degree + self.knots.len()
    }
}

fn spline(col: usize, history: &VecDeque<TrainingMonth>) -> Option<Fitted> {
    let mut pooled: Vec<_> = history
        .iter()
        .flat_map(|m| pairs(&m.x[col], &m.y).map(|v| v.0))
        .collect();
    if pooled.len() < MIN_ROWS * MIN_MONTHS {
        return None;
    }
    pooled.sort_by(f64::total_cmp);
    let mut best: Option<(f64, Fitted)> = None;
    for knot_count in 1..=3 {
        let knots: Vec<_> = (1..=knot_count)
            .map(|i| quantile(&pooled, i as f64 / (knot_count + 1) as f64))
            .collect();
        if knots.windows(2).any(|k| (k[1] - k[0]).abs() < 1e-8) {
            continue;
        }
        for degree in 2..=3 {
            let basis = Spline {
                degree,
                knots: knots.clone(),
            };
            let mut beta = vec![0.0; basis.size()];
            let mut used = 0;
            for m in history {
                let mut ols = Ols::new(basis.size());
                for (x, y) in pairs(&m.x[col], &m.y) {
                    ols.push(&basis.evaluate(x), y);
                }
                if let Some(month) = ols.solve() {
                    used += 1;
                    for (v, x) in beta.iter_mut().zip(month) {
                        *v += x;
                    }
                }
            }
            if used < MIN_MONTHS {
                continue;
            }
            for b in &mut beta {
                *b /= used as f64;
            }
            let mut candidate = Fitted(Curve::Spline {
                basis,
                beta,
                direction: 1.0,
            });
            let ic: Vec<_> = history
                .iter()
                .filter_map(|m| {
                    let score = candidate.score(&m.x[col], &m.groups, &m.size);
                    spearman(pairs(&score, &m.y).collect())
                })
                .collect();
            if ic.len() < MIN_MONTHS {
                continue;
            }
            let mean = ic.iter().sum::<f64>() / ic.len() as f64;
            let std = (ic.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ic.len() as f64).sqrt();
            if std <= 1e-10 {
                continue;
            }
            let merit = mean.abs() / std;
            if best.as_ref().is_none_or(|b| merit > b.0) {
                if let Curve::Spline { direction, .. } = &mut candidate.0 {
                    *direction = mean.signum();
                }
                best = Some((merit, candidate));
            }
        }
    }
    best.map(|(_, model)| model)
}

struct Ols {
    gram: [[f64; BASIS]; BASIS],
    rhs: [f64; BASIS],
    yy: f64,
    n: usize,
    p: usize,
}

impl Ols {
    fn new(p: usize) -> Self {
        Self {
            gram: [[0.0; BASIS]; BASIS],
            rhs: [0.0; BASIS],
            yy: 0.0,
            n: 0,
            p,
        }
    }
    fn push(&mut self, x: &[f64], y: f64) {
        self.n += 1;
        self.yy += y * y;
        for i in 0..self.p {
            self.rhs[i] += x[i] * y;
            for j in 0..=i {
                let v = x[i] * x[j];
                self.gram[i][j] += v;
                if j != i {
                    self.gram[j][i] += v;
                }
            }
        }
    }
    fn solve(&self) -> Option<Vec<f64>> {
        if self.n < MIN_ROWS {
            return None;
        }
        self.solve_rhs(&self.rhs)
    }
    fn solve_rhs(&self, rhs: &[f64]) -> Option<Vec<f64>> {
        let scale: Vec<_> = (0..self.p).map(|i| self.gram[i][i].sqrt()).collect();
        if scale.iter().any(|s| !s.is_finite() || *s <= 1e-12) {
            return None;
        }
        let a = (0..self.p)
            .map(|i| {
                (0..self.p)
                    .map(|j| self.gram[i][j] / (scale[i] * scale[j]))
                    .collect()
            })
            .collect();
        let b = (0..self.p).map(|i| rhs[i] / scale[i]).collect();
        solve_linear_system(a, b)?
            .into_iter()
            .zip(scale)
            .map(|(v, s)| finite(v / s))
            .collect()
    }
    fn sse(&self, beta: &[f64]) -> f64 {
        (self.yy - dot(beta, &self.rhs)).max(0.0)
    }
    fn significant(&self, beta: &[f64], contrast: &[f64]) -> bool {
        let Some(cov) = self.solve_rhs(contrast) else {
            return false;
        };
        let var = dot(contrast, &cov) * self.sse(beta) / (self.n - self.p) as f64;
        var >= 0.0 && dot(beta, contrast).abs() > T_CRITICAL * var.sqrt() + 1e-12
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn saw(x: &[Option<f64>], vertex: f64, direction: f64) -> Vec<Option<f64>> {
    let mut order: Vec<_> = x
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| Some((i, v?)))
        .collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1));
    let n = order.len();
    let mut result = vec![None; x.len()];
    if n < 10 {
        return result;
    }
    let mut groups: [Vec<(usize, f64)>; 10] = Default::default();
    let mut start = 0;
    while start < n {
        let end = start + order[start..].partition_point(|v| v.1 <= order[start].1);
        let group = ((start + end - 1) * 5 / n).min(9);
        groups[group].extend_from_slice(&order[start..end]);
        start = end;
    }
    for group in groups.iter().filter(|g| !g.is_empty()) {
        let mean = group.iter().map(|v| v.1).sum::<f64>() / group.len() as f64;
        let score = direction * (mean - vertex).powi(2);
        for &(i, v) in group {
            result[i] = finite(score + 1e-4 * v);
        }
    }
    result
}

fn spearman(pairs: Vec<(f64, f64)>) -> Option<f64> {
    if pairs.len() < MIN_ROWS {
        return None;
    }
    let ranks = |column: usize| {
        let mut sorted: Vec<_> = pairs
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| (i, if column == 0 { x } else { y }))
            .collect();
        sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut ranks = vec![0.0; sorted.len()];
        let mut i = 0;
        while i < sorted.len() {
            let end = i + sorted[i..].partition_point(|v| v.1 <= sorted[i].1);
            let r = ((i + end) as f64 - sorted.len() as f64) * 0.5;
            for v in &sorted[i..end] {
                ranks[v.0] = r;
            }
            i = end;
        }
        ranks
    };
    let a = ranks(0);
    let b = ranks(1);
    let denominator = (dot(&a, &a) * dot(&b, &b)).sqrt();
    (denominator > 0.0)
        .then(|| dot(&a, &b) / denominator)
        .and_then(finite)
}

pub(super) fn quantile(sorted: &[f64], q: f64) -> f64 {
    let i = q * (sorted.len() - 1) as f64;
    let k = i.floor() as usize;
    sorted[k] + (sorted[i.ceil() as usize] - sorted[k]) * (i - k as f64)
}

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    quantile(&x, 0.5)
}
