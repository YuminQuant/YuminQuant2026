use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SolverStatus, SupportedConeT};
use nalgebra::DMatrix;

use crate::error::{err, Result};

use super::risk::{SIZE, STYLE_END};

const MEMBER_BANDS: [(f64, f64); 4] = [(0.30, 0.40), (0.10, 0.20), (0.0, 0.05), (0.0, 1.0)];

pub(super) struct Stock {
    pub alpha: f64,
    pub benchmark: f64,
    pub member1000: bool,
    pub member2000: bool,
    pub member500: bool,
    pub member300: bool,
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

#[derive(Clone, Copy)]
pub(super) struct RiskLimits {
    pub min_stock_weight: f64,
    pub style: f64,
    pub industry: f64,
    pub te: f64,
    pub stock_cap: f64,
    pub nonmember_cap: f64,
    pub stock_deviation: f64,
    pub min_member: f64,
    pub active_upper_only: bool,
    pub index_bands: bool,
    pub member_bands: [(f64, f64); 4],
    pub member_active_only: bool,
    pub exclude_st: bool,
    pub all_styles: bool,
}

impl RiskLimits {
    pub(super) fn from_name(name: &str) -> Result<Self> {
        let (style, industry, te, stock_cap, stock_deviation, all_styles) = match name {
            "baseline" => (0.2, 0.02, 0.05, 0.01, 0.005, false),
            "public_fund" => (0.2, 0.02, 0.07, 0.10, 0.01, true),
            "private_fund" => (0.3, 0.05, 0.05, 0.10, 0.01, true),
            "private_te7_fund" => (0.3, 0.05, 0.07, 0.10, 0.01, true),
            "member20" => (0.3, 0.05, 0.07, 0.10, 0.02, true),
            "public_50m" => (0.3, 0.05, 0.07, 0.02, 0.01, true),
            "unrestricted_members" | "index_bands" => {
                (0.3, 0.05, f64::INFINITY, 0.10, f64::INFINITY, true)
            }
            _ => return Err(err(format!("strategy003 invalid risk profile {name}"))),
        };
        Ok(Self {
            min_stock_weight: 0.98,
            style,
            industry,
            te,
            stock_cap,
            nonmember_cap: 1.0,
            stock_deviation,
            min_member: match name {
                "member20" => 0.20,
                "unrestricted_members" | "index_bands" => 0.0,
                _ => 0.80,
            },
            active_upper_only: false,
            index_bands: name == "index_bands",
            member_bands: MEMBER_BANDS,
            member_active_only: name == "public_50m",
            exclude_st: matches!(name, "index_bands" | "public_50m"),
            all_styles,
        })
    }

    pub(super) fn from_params(params: &std::collections::BTreeMap<String, String>) -> Result<Self> {
        let mut limits = Self::from_name(
            params
                .get("risk_profile")
                .map_or("baseline", String::as_str),
        )?;
        for (name, field, max, allow_infinity) in [
            ("min_stock_weight", &mut limits.min_stock_weight, 1.0, false),
            ("style_deviation_limit", &mut limits.style, f64::MAX, false),
            ("industry_deviation_limit", &mut limits.industry, 1.0, false),
            ("tracking_error_limit", &mut limits.te, f64::MAX, true),
            ("stock_weight_cap", &mut limits.stock_cap, 1.0, false),
            ("nonmember_weight_cap", &mut limits.nonmember_cap, 1.0, false),
            (
                "stock_active_weight_limit",
                &mut limits.stock_deviation,
                1.0,
                true,
            ),
            ("min_member_weight", &mut limits.min_member, 1.0, false),
        ] {
            if let Some(raw) = params.get(name) {
                let value = raw.parse::<f64>()?;
                if !(0.0..=max).contains(&value) && !(allow_infinity && value == f64::INFINITY) {
                    return Err(err(format!("strategy003 invalid {name}: {raw}")));
                }
                *field = value;
            }
        }
        for (name, field) in [
            ("all_style_constraints", &mut limits.all_styles),
            ("member_active_only", &mut limits.member_active_only),
            ("exclude_st", &mut limits.exclude_st),
            ("index_bands", &mut limits.index_bands),
            ("active_upper_only", &mut limits.active_upper_only),
        ] {
            if let Some(raw) = params.get(name) {
                *field = raw
                    .parse()
                    .map_err(|_| err(format!("strategy003 invalid {name}: {raw}")))?;
            }
        }
        for (index, prefix) in ["csi1000", "csi500", "csi300", "csi2000"].into_iter().enumerate() {
            let (mut lower, mut upper) = limits.member_bands[index];
            for (suffix, field) in [("min_weight", &mut lower), ("max_weight", &mut upper)] {
                let key = format!("{prefix}_{suffix}");
                if let Some(raw) = params.get(&key) {
                    *field = raw.parse()?;
                }
            }
            if !(0.0..=1.0).contains(&lower) || !(lower..=1.0).contains(&upper) {
                return Err(err(format!(
                    "strategy003 invalid {prefix} index weight band"
                )));
            }
            limits.member_bands[index] = (lower, upper);
        }
        Ok(limits)
    }

    fn styles(self) -> std::ops::Range<usize> {
        SIZE..if self.all_styles { STYLE_END } else { SIZE + 1 }
    }
}

pub(super) struct Optimizer<'a> {
    pub stocks: &'a [Stock],
    pub covariance_root: &'a DMatrix<f64>,
    pub buy: f64,
    pub sell: f64,
    pub cost_in_objective: bool,
    pub limits: RiskLimits,
    pub initial: bool,
    pub one_way_turnover_limit: f64,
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
                self.limits.min_stock_weight - d.invested,
                d.invested + d.cost - self.available_budget,
                self.limits.min_member - d.member,
                self.member_band_violation(d),
                d.industry - self.limits.industry,
                (d.max_style - self.limits.style) * 0.1,
                d.te - self.limits.te,
                if self.initial {
                    0.0
                } else {
                    d.turnover - self.one_way_turnover_limit
                },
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

    pub fn solve(&self) -> Result<Option<Vec<f64>>> {
        let Some(first) = self.solve_with_support(None)? else {
            return Ok(None);
        };
        if first.iter().filter(|&&w| w > 1e-6).count() <= 300 {
            return Ok(Some(first));
        }
        let mut indices = (0..first.len()).collect::<Vec<_>>();
        // Reserve support slots for frozen holdings before selecting by weight.
        let fixed = |i: usize| {
            let s = &self.stocks[i];
            s.previous > 0.0 && s.lower == s.previous && s.upper == s.previous
        };
        indices.sort_by(|&i, &j| {
            fixed(j)
                .cmp(&fixed(i))
                .then_with(|| first[j].total_cmp(&first[i]))
        });
        let mut keep = vec![false; first.len()];
        for i in indices.into_iter().take(300) {
            keep[i] = true;
        }
        let restricted = self.solve_with_support(Some(&keep)).ok().flatten();
        Ok(Some(restricted.unwrap_or(first)))
    }

    fn solve_with_support(&self, keep: Option<&[bool]>) -> Result<Option<Vec<f64>>> {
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
        c.row((0..n).map(|i| (i, -1.0)), -self.limits.min_stock_weight);
        c.row(
            (0..n)
                .map(|i| (i, 1.0))
                .chain((n..2 * n).map(|i| (i, self.buy)))
                .chain((2 * n..3 * n).map(|i| (i, self.sell))),
            self.available_budget,
        );
        if self.limits.index_bands {
            for (group, (lower, upper)) in self.limits.member_bands.into_iter().enumerate() {
                let members = s.iter().enumerate().filter(|(_, stock)| {
                    [stock.member1000, stock.member500, stock.member300, stock.member2000][group]
                });
                c.row(members.clone().map(|(i, _)| (i, 1.0)), upper);
                if lower > 0.0 {
                    c.row(members.map(|(i, _)| (i, -1.0)), -lower);
                }
            }
        } else if self.limits.min_member > 0.0 {
            c.row(
                s.iter()
                    .enumerate()
                    .filter(|(_, stock)| stock.benchmark > 0.0)
                    .map(|(i, _)| (i, -1.0)),
                -self.limits.min_member,
            );
        }
        if !self.initial {
            c.row(
                (n..3 * n).map(|i| (i, 1.0)),
                2.0 * self.one_way_turnover_limit,
            );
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
                    self.limits.industry + sign * weight,
                );
            }
        }
        for style in self.limits.styles() {
            let benchmark: f64 = s
                .iter()
                .map(|stock| stock.benchmark * stock.exposure[style])
                .sum();
            for sign in [1.0, -1.0] {
                c.row(
                    s.iter()
                        .enumerate()
                        .map(|(i, stock)| (i, sign * stock.exposure[style])),
                    self.limits.style + sign * benchmark,
                );
            }
        }
        let inequalities = c.bounds.len() - n;
        if self.limits.te.is_finite() {
            c.row([], self.limits.te / 252.0_f64.sqrt());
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
        }
        let a = CscMatrix::new_from_triplets(c.bounds.len(), 3 * n, c.rows, c.cols, c.values);
        let p = CscMatrix::zeros((3 * n, 3 * n));
        let mut objective = s.iter().map(|stock| -stock.alpha).collect::<Vec<_>>();
        let (buy_penalty, sell_penalty) = if self.cost_in_objective {
            (self.buy, self.sell)
        } else {
            (0.0, 0.0)
        };
        objective.extend(std::iter::repeat_n(buy_penalty, n));
        objective.extend(std::iter::repeat_n(sell_penalty, n));
        let mut cones = vec![
            SupportedConeT::ZeroConeT(n),
            SupportedConeT::NonnegativeConeT(inequalities),
        ];
        if self.limits.te.is_finite() {
            cones.push(SupportedConeT::SecondOrderConeT(1 + k + n));
        }
        let settings = DefaultSettings {
            verbose: false,
            ..DefaultSettings::default()
        };
        let mut solver = DefaultSolver::new(&p, &objective, &a, &c.bounds, &cones, settings)?;
        solver.solve();
        let status = solver.solution.status;
        if matches!(status, SolverStatus::PrimalInfeasible | SolverStatus::AlmostPrimalInfeasible) {
            return Ok(None);
        }
        if !matches!(status, SolverStatus::Solved | SolverStatus::AlmostSolved) {
            return Err(err(format!("strategy003 optimization status: {status:?}")));
        }
        let weights = solver.solution.x[..n].to_vec();
        if weights.iter().any(|w| !w.is_finite()) || self.violation(&weights) > 1e-6 {
            return Err(err(format!(
                "strategy003 solver constraint residual {:.6e}",
                self.violation(&weights)
            )));
        }
        Ok(Some(weights))
    }

    fn diagnostic_state(&self, weights: &[f64]) -> DiagnosticState {
        let mut state = DiagnosticState {
            report: Diagnostics::default(),
            factor: nalgebra::DVector::zeros(self.covariance_root.ncols()),
            industry: vec![0.0; self.stocks.iter().map(|s| s.industry).max().unwrap_or(0) + 1],
            specific: 0.0,
            styles: vec![0.0; self.limits.styles().len()],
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
            for (value, j) in state.styles.iter_mut().zip(self.limits.styles()) {
                *value -= stock.benchmark * stock.exposure[j];
            }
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

    fn member_band_violation(&self, d: &Diagnostics) -> f64 {
        if !self.limits.index_bands {
            return 0.0;
        }
        self.limits
            .member_bands
            .into_iter()
            .zip([d.member1000, d.member500, d.member300, d.member2000])
            .map(|((lower, upper), value)| (lower - value).max(value - upper))
            .fold(0.0, f64::max)
    }

    pub(super) fn violation(&self, weights: &[f64]) -> f64 {
        let d = self.diagnostics(weights);
        d.stock_violation
            .max(self.limits.min_stock_weight - d.invested)
            .max(d.invested + d.cost - self.available_budget)
            .max(self.limits.min_member - d.member)
            .max(self.member_band_violation(&d))
            .max(d.industry - self.limits.industry)
            .max(d.max_style - self.limits.style)
            .max(d.te - self.limits.te)
            .max(if self.initial {
                0.0
            } else {
                d.turnover - self.one_way_turnover_limit
            })
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Diagnostics {
    pub positions: usize,
    pub invested: f64,
    pub member: f64,
    pub member1000: f64,
    pub member2000: f64,
    pub member500: f64,
    pub member300: f64,
    pub cost: f64,
    pub turnover: f64,
    pub industry: f64,
    pub size: f64,
    pub max_style: f64,
    pub te: f64,
    pub stock_violation: f64,
}

struct DiagnosticState {
    report: Diagnostics,
    factor: nalgebra::DVector<f64>,
    industry: Vec<f64>,
    specific: f64,
    styles: Vec<f64>,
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
        if stock.member1000 {
            self.report.member1000 += change;
        }
        if stock.member2000 {
            self.report.member2000 += change;
        }
        if stock.member500 {
            self.report.member500 += change;
        }
        if stock.member300 {
            self.report.member300 += change;
        }
        self.report.turnover += 0.5 * (to_order.abs() - from_order.abs());
        self.report.cost += opt.buy * (to_order.max(0.0) - from_order.max(0.0))
            + opt.sell * ((-to_order).max(0.0) - (-from_order).max(0.0));
        self.report.size += change * stock.exposure[SIZE];
        for (value, j) in self.styles.iter_mut().zip(opt.limits.styles()) {
            *value += change * stock.exposure[j];
        }
        self.industry[stock.industry] += change;
        self.factor.axpy(change, &self.projected[index], 1.0);
        self.specific += change * (to + from - 2.0 * stock.benchmark) * stock.variance;
    }

    fn report(&self) -> Diagnostics {
        let mut report = self.report;
        report.te = (252.0 * (self.factor.norm_squared() + self.specific).max(0.0)).sqrt();
        report.industry = self.industry.iter().map(|v| v.abs()).fold(0.0, f64::max);
        report.max_style = self.styles.iter().map(|v| v.abs()).fold(0.0, f64::max);
        report
    }
}
