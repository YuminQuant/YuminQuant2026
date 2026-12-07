use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SolverStatus, SupportedConeT};
use nalgebra::DMatrix;

use crate::error::{err, Result};

use super::risk::SIZE;

pub(super) struct Stock {
    pub alpha: f64,
    pub benchmark: f64,
    pub previous: f64,
    pub lower: f64,
    pub upper: f64,
    pub industry: usize,
    pub exposure: Vec<f64>,
    pub variance: f64,
}

struct Constraints {
    rows: Vec<usize>,
    cols: Vec<usize>,
    values: Vec<f64>,
    bounds: Vec<f64>,
}

impl Constraints {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            cols: Vec::new(),
            values: Vec::new(),
            bounds: Vec::new(),
        }
    }

    fn row(&mut self, terms: impl IntoIterator<Item = (usize, f64)>, bound: f64) {
        let row = self.bounds.len();
        for (col, value) in terms {
            if value != 0.0 {
                self.rows.push(row);
                self.cols.push(col);
                self.values.push(value);
            }
        }
        self.bounds.push(bound);
    }
}

pub(super) struct Optimizer<'a> {
    pub stocks: &'a [Stock],
    pub covariance_root: &'a DMatrix<f64>,
    pub buy: f64,
    pub sell: f64,
    pub initial: bool,
    pub available_budget: f64,
}

pub(super) struct LotPosition {
    pub index: usize,
    pub current: f64,
    pub sellable: f64,
    pub share_weight: f64,
}

impl LotPosition {
    fn permits(&self, shares: f64, stock: &Stock) -> bool {
        let weight = shares * self.share_weight;
        shares >= (self.current - self.sellable).max(0.0) - 1e-8
            && weight >= stock.lower - 1e-8
            && weight <= stock.upper + 1e-8
    }
}

impl Optimizer<'_> {
    pub fn rounded_weights(
        &self,
        weights: &[f64],
        positions: &[LotPosition],
        lot: f64,
    ) -> Vec<f64> {
        // Work only on the names affected by rounding. Fixed benchmark offsets
        // remain in the full diagnostics and the cone constraint.
        let mut rounded = self.stocks.iter().map(|s| s.previous).collect::<Vec<_>>();
        let mut shares = Vec::with_capacity(positions.len());
        for p in positions {
            let target = weights[p.index] / p.share_weight;
            let lots = (target - p.current) / lot;
            let lower = p.current + lots.floor() * lot;
            let upper = p.current + lots.ceil() * lot;
            let qty = [lower, upper, 0.0, p.current - p.sellable, p.current]
                .into_iter()
                .filter(|&qty| {
                    let whole_lot = ((qty - p.current) / lot).fract().abs() < 1e-8;
                    (whole_lot || (qty == 0.0 && p.sellable == p.current))
                        && p.permits(qty, &self.stocks[p.index])
                })
                .min_by(|a, b| (a - target).abs().total_cmp(&(b - target).abs()))
                .unwrap_or(p.current);
            shares.push(qty);
            rounded[p.index] = qty * p.share_weight;
        }

        let score = |d: &Diagnostics| {
            [
                0.98 - d.invested,
                d.invested + d.cost - self.available_budget,
                0.80 - d.member,
                d.industry - 0.02,
                (d.size.abs() - 0.2) * 0.1,
                d.te - 0.05,
                if self.initial { 0.0 } else { d.turnover - 0.20 },
            ]
            .into_iter()
            .map(|v| v.max(0.0).powi(2))
            .sum::<f64>()
        };
        let mut state = self.diagnostic_state(&rounded);
        for _ in 0..positions.len() {
            let current_score = score(&state.report());
            if current_score <= 1e-14 {
                break;
            }
            let mut best = None;
            let mut best_score = current_score - 1e-14;
            for (i, p) in positions.iter().enumerate() {
                let stock = &self.stocks[p.index];
                for qty in [shares[i] - lot, shares[i] + lot] {
                    if !p.permits(qty, stock) {
                        continue;
                    }
                    let old = rounded[p.index];
                    let new = qty * p.share_weight;
                    state.adjust(self, p.index, old, new);
                    let value = score(&state.report());
                    state.adjust(self, p.index, new, old);
                    if value < best_score {
                        best = Some((i, qty, new));
                        best_score = value;
                    }
                }
            }
            let Some((i, qty, new)) = best else { break };
            let index = positions[i].index;
            state.adjust(self, index, rounded[index], new);
            rounded[index] = new;
            shares[i] = qty;
        }
        rounded
    }

    pub fn solve(&self) -> Result<Vec<f64>> {
        let first = self.solve_with_support(None)?;
        if first.iter().filter(|&&w| w > 1e-6).count() <= 300 {
            return Ok(first);
        }
        let mut indices = (0..first.len()).collect::<Vec<_>>();
        indices.sort_by(|&i, &j| first[j].total_cmp(&first[i]));
        let mut keep = vec![false; first.len()];
        for i in indices.into_iter().take(300) {
            keep[i] = true;
        }
        Ok(self.solve_with_support(Some(&keep)).unwrap_or(first))
    }

    fn solve_with_support(&self, keep: Option<&[bool]>) -> Result<Vec<f64>> {
        let s = self.stocks;
        let n = s.len();
        let k = self.covariance_root.ncols();
        let mut c = Constraints::new();
        for (i, stock) in s.iter().enumerate() {
            c.row([(i, 1.0), (i + n, -1.0), (i + 2 * n, 1.0)], stock.previous);
        }
        for (i, stock) in s.iter().enumerate() {
            let upper = if keep.is_some_and(|keep| !keep[i]) {
                0.0
            } else {
                stock.upper
            };
            c.row([(i, 1.0)], upper);
            c.row([(i, -1.0)], -stock.lower);
            c.row([(i + n, -1.0)], 0.0);
            c.row([(i + 2 * n, -1.0)], 0.0);
        }
        c.row((0..n).map(|i| (i, -1.0)), -0.98);
        c.row(
            (0..n)
                .map(|i| (i, 1.0))
                .chain((n..2 * n).map(|i| (i, self.buy)))
                .chain((2 * n..3 * n).map(|i| (i, self.sell))),
            self.available_budget,
        );
        c.row(
            s.iter()
                .enumerate()
                .filter(|(_, stock)| stock.benchmark > 0.0)
                .map(|(i, _)| (i, -1.0)),
            -0.80,
        );
        if !self.initial {
            c.row((n..3 * n).map(|i| (i, 1.0)), 0.40);
        }
        let industries = s.iter().map(|stock| stock.industry).max().unwrap_or(0);
        for industry in 0..=industries {
            let weight: f64 = s
                .iter()
                .filter(|stock| stock.industry == industry)
                .map(|stock| stock.benchmark)
                .sum();
            for sign in [1.0, -1.0] {
                c.row(
                    s.iter()
                        .enumerate()
                        .filter(|(_, stock)| stock.industry == industry)
                        .map(|(i, _)| (i, sign)),
                    0.02 + sign * weight,
                );
            }
        }
        let benchmark_size: f64 = s
            .iter()
            .map(|stock| stock.benchmark * stock.exposure[SIZE])
            .sum();
        for sign in [1.0, -1.0] {
            c.row(
                s.iter()
                    .enumerate()
                    .map(|(i, stock)| (i, sign * stock.exposure[SIZE])),
                0.2 + sign * benchmark_size,
            );
        }
        let inequalities = c.bounds.len() - n;
        c.row([], 0.05 / 252.0_f64.sqrt());
        // A x + slack = b. The cone slack contains the factor and specific risk exposures.
        for j in 0..k {
            let terms: Vec<_> = s
                .iter()
                .enumerate()
                .map(|(i, stock)| {
                    let exposure = self
                        .covariance_root
                        .column(j)
                        .iter()
                        .zip(&stock.exposure)
                        .map(|(loading, x)| loading * x)
                        .sum::<f64>();
                    (i, -exposure)
                })
                .collect();
            let baseline = terms.iter().map(|(i, x)| x * s[*i].benchmark).sum();
            c.row(terms, baseline);
        }
        for (i, stock) in s.iter().enumerate() {
            let risk = stock.variance.sqrt();
            c.row([(i, -risk)], -risk * stock.benchmark);
        }
        let a = CscMatrix::new_from_triplets(c.bounds.len(), 3 * n, c.rows, c.cols, c.values);
        let p = CscMatrix::zeros((3 * n, 3 * n));
        let mut objective = s.iter().map(|stock| -stock.alpha).collect::<Vec<_>>();
        objective.extend(std::iter::repeat_n(self.buy, n));
        objective.extend(std::iter::repeat_n(self.sell, n));
        let cones = [
            SupportedConeT::ZeroConeT(n),
            SupportedConeT::NonnegativeConeT(inequalities),
            SupportedConeT::SecondOrderConeT(1 + k + n),
        ];
        let settings = DefaultSettings {
            verbose: false,
            ..DefaultSettings::default()
        };
        let mut solver = DefaultSolver::new(&p, &objective, &a, &c.bounds, &cones, settings)?;
        solver.solve();
        let status = solver.solution.status;
        if !matches!(status, SolverStatus::Solved | SolverStatus::AlmostSolved) {
            return Err(err(format!("strategy002 optimization status: {status:?}")));
        }
        let weights = solver.solution.x[..n].to_vec();
        if weights.iter().any(|w| !w.is_finite()) || self.violation(&weights) > 1e-6 {
            return Err(err(format!(
                "strategy002 solver constraint residual {:.6e}",
                self.violation(&weights)
            )));
        }
        Ok(weights)
    }

    fn diagnostic_state(&self, weights: &[f64]) -> DiagnosticState {
        let mut state = DiagnosticState {
            report: Diagnostics::default(),
            factor: nalgebra::DVector::zeros(self.covariance_root.ncols()),
            industry: vec![0.0; self.stocks.iter().map(|s| s.industry).max().unwrap_or(0) + 1],
            specific: 0.0,
            projected: self
                .stocks
                .iter()
                .map(|stock| {
                    self.covariance_root.transpose()
                        * nalgebra::DVector::from_column_slice(&stock.exposure)
                })
                .collect(),
        };
        for (i, (stock, &weight)) in self.stocks.iter().zip(weights).enumerate() {
            let projected = &state.projected[i];
            state.factor -= projected * stock.benchmark;
            state.report.turnover += stock.previous * 0.5;
            state.report.cost += self.sell * stock.previous;
            state.report.size -= stock.benchmark * stock.exposure[SIZE];
            state.industry[stock.industry] -= stock.benchmark;
            state.specific += stock.benchmark.powi(2) * stock.variance;
            state.adjust(self, i, 0.0, weight);
        }
        state
    }

    pub fn diagnostics(&self, weights: &[f64]) -> Diagnostics {
        let mut report = self.diagnostic_state(weights).report();
        for (stock, &w) in self.stocks.iter().zip(weights) {
            report.stock_violation = report
                .stock_violation
                .max(w - stock.upper)
                .max(stock.lower - w);
        }
        report
    }

    fn violation(&self, weights: &[f64]) -> f64 {
        let d = self.diagnostics(weights);
        d.stock_violation
            .max(0.98 - d.invested)
            .max(d.invested + d.cost - self.available_budget)
            .max(0.8 - d.member)
            .max(d.industry - 0.02)
            .max(d.size.abs() - 0.2)
            .max(d.te - 0.05)
            .max(if self.initial { 0.0 } else { d.turnover - 0.20 })
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Diagnostics {
    pub positions: usize,
    pub invested: f64,
    pub member: f64,
    pub cost: f64,
    pub turnover: f64,
    pub industry: f64,
    pub size: f64,
    pub te: f64,
    pub stock_violation: f64,
}

struct DiagnosticState {
    report: Diagnostics,
    factor: nalgebra::DVector<f64>,
    industry: Vec<f64>,
    specific: f64,
    projected: Vec<nalgebra::DVector<f64>>,
}

impl DiagnosticState {
    fn adjust(&mut self, opt: &Optimizer<'_>, index: usize, from: f64, to: f64) {
        let stock = &opt.stocks[index];
        let change = to - from;
        let from_order = from - stock.previous;
        let to_order = to - stock.previous;
        self.report.positions = (self.report.positions as isize + isize::from(to > 1e-6)
            - isize::from(from > 1e-6)) as usize;
        self.report.invested += change;
        if stock.benchmark > 0.0 {
            self.report.member += change;
        }
        self.report.turnover += 0.5 * (to_order.abs() - from_order.abs());
        self.report.cost += opt.buy * (to_order.max(0.0) - from_order.max(0.0))
            + opt.sell * ((-to_order).max(0.0) - (-from_order).max(0.0));
        self.report.size += change * stock.exposure[SIZE];
        self.industry[stock.industry] += change;
        self.factor.axpy(change, &self.projected[index], 1.0);
        self.specific += change * (to + from - 2.0 * stock.benchmark) * stock.variance;
    }

    fn report(&self) -> Diagnostics {
        let mut report = self.report;
        report.te = (252.0 * (self.factor.norm_squared() + self.specific).max(0.0)).sqrt();
        report.industry = self.industry.iter().map(|v| v.abs()).fold(0.0, f64::max);
        report
    }
}
