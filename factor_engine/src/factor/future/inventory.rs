//! Net additions are observable; their survival is a proportional depletion model.
//! Restart the model at each finite window. Never transfer lots across maturities.
use super::minute_input::FutureMinuteField::{ContractDiff, ContractLevel, ProfileNotional, Raw};
use super::soft_scoring::EventMemory;
use super::{
    rolling, volume_profile,
    windowed::{register_panel, Panel, WindowVariant},
};
use crate::factor::Factor;

const FORMULAS: [(&str, &str); 22] = [
    ("basis_premium", "Close displacement from net addition cost relative to displacement from traded VWAP, both bounded in ATR units."),
    ("migration", "Early to recent net addition cost migration in excess of the matching trade price migration."),
    ("replacement", "Net addition cost minus net reduction price, scaled by ATR. Positive values indicate replacement at higher prices."),
    ("survival_shift", "Displacement of estimated surviving entry cost from the original net addition cost after proportional reductions."),
    ("dispersion", "Relative spread of net addition costs versus traded prices, measured by weighted standard deviations."),
    ("skew", "Bounded standardized third moment of prices weighted by net position additions."),
    ("concentration", "Excess time concentration of net additions over traded volume, measured by the difference in Herfindahl indices."),
    ("age_gradient", "Difference between opening and trading weights in the association of cost with entry time."),
    ("renewal", "Estimated fraction of final open interest contributed by surviving additions from this window."),
    ("exit_age", "Mean normalized age of window additions when they are removed by proportional net reductions."),
    ("exit_basis", "Reduction price relative to the carrying cost of earlier window additions, weighted by their estimated released lots."),
    ("reentry", "Signed price reset on rebuilding after reductions, matching new lots against the pooled unmatched reduction price."),
    ("add_at_gain", "Excess opening participation above versus below the prior surviving entry basis relative to ordinary trading."),
    ("cut_at_loss", "Excess net reductions below versus above the prior surviving entry basis relative to ordinary trading."),
    ("overhang", "Relative concentration of estimated surviving lots just below versus above the current close, net of traded support."),
    ("age_balance", "Excess age of surviving lots near the current close relative to all surviving lots, net of the traded age premium."),
    ("giveback", "Signed excursion surrendered since entry by surviving cohorts in excess of the traded-volume benchmark."),
    ("reclaim", "Excess signed mass of surviving costs crossed by the latest close relative to all prior traded prices."),
    ("wick_entry", "Net addition premium in the location of traded cost relative to the minute range midpoint."),
    ("exit_response", "Subsequent price response to reductions near the carrying basis versus all trading near that basis."),
    ("cohort_turn", "Average shift in the surviving cost induced by new additions, signed by the preceding cost revision to measure persistence."),
    ("trapped", "Excess share of surviving entries that end across their entry price from the original candle direction."),
];

fn horizon(n: usize) -> usize {
    (n / 5).max(1)
}

// Sparse short windows only. Renewal (340) already has a defined no-addition value.
fn uses_memory(id: usize, n: usize) -> bool {
    match n {
        5 => id != 340,
        10 => matches!(id, 333 | 334 | 337 | 341..=345 | 349 | 351 | 352),
        15 => matches!(id, 333 | 337 | 341..=345 | 351 | 352),
        _ => false,
    }
}

pub(super) fn register(factors: &mut Vec<Box<dyn Factor>>) {
    register_panel(
        factors,
        &Panel {
            first_id: 332,
            tag: "inventory",
            alias_prefix: "inv",
            formulas: &FORMULAS,
            // ContractLevel forces all fields, including adjusted notional, onto the target contract.
            fields: &[
                Raw("close"),
                Raw("high"),
                Raw("low"),
                Raw("vol"),
                ProfileNotional,
                Raw("open"),
                ContractLevel("oi"),
                ContractDiff("oi"),
            ],
            variant: |n| {
                let mut detail = format!("{n} bars on the same contract, ATR({n}), split {}/{}, response {} bars. Minute VWAP with HLC3 fallback.",n/2,n-n/2,horizon(n));
                let history_bars = if (332..=353).any(|id| uses_memory(id, n)) {
                    detail.push_str(" Sparse event variants decay the last observation to zero over 15 bars.");
                    n + EventMemory::LIMIT - 1
                } else {
                    n
                };
                WindowVariant { n, history_bars, detail }
            },
            evaluate,
        },
    );
}

#[derive(Clone, Copy)]
struct Bar {
    price: f64,
    close: f64,
    volume: f64,
    oi: f64,
    add: f64,
    cut: f64,
    retention: f64,
    location: f64,
    body: f64,
}

fn bar(inputs: &[Vec<Option<f64>>], i: usize) -> Option<Bar> {
    let b = volume_profile::bar(&inputs[..6], i)?;
    let oi = inputs[6][i]?;
    let delta = inputs[7][i]?;
    let prior = oi - delta;
    if !oi.is_finite()
        || !delta.is_finite()
        || oi < 0.0
        || prior < 0.0
        || (b.volume == 0.0 && delta != 0.0)
    {
        return None;
    }
    let range = inputs[1][i]? - inputs[2][i]?;
    let (location, body) = if range > 0.0 {
        (
            (2.0 * b.price - inputs[1][i]? - inputs[2][i]?) / range,
            (inputs[0][i]? - inputs[5][i]?) / range,
        )
    } else {
        (0.0, 0.0)
    };
    Some(Bar {
        price: b.price,
        close: inputs[0][i]?,
        volume: b.volume,
        oi,
        add: delta.max(0.0),
        cut: (-delta).max(0.0),
        retention: if delta < 0.0 { oi / prior } else { 1.0 },
        location,
        body,
    })
}

fn evaluate(inputs: &[Vec<Option<f64>>], n: usize, kinds: &[usize]) -> Vec<Vec<Option<f64>>> {
    let len = inputs[0].len();
    let atr = rolling::atr(&inputs[0], &inputs[1], &inputs[2], n);
    let bars: Vec<_> = (0..len).map(|i| bar(inputs, i)).collect();
    let mut out = vec![vec![None; len]; kinds.len()];
    let mut memory = [EventMemory::default(); FORMULAS.len()];
    let mut sample = Vec::with_capacity(n);
    for t in n..len {
        let Some(scale) = atr[t].filter(|v| v.is_finite() && *v >= 0.0) else {
            continue;
        };
        if !inputs[0][t - n].is_some_and(|p| p.is_finite() && p > 0.0) {
            continue;
        }
        sample.clear();
        sample.extend(bars[t + 1 - n..=t].iter().flatten().copied());
        if sample.len() != n {
            continue;
        }
        let scores = score(&sample, scale);
        for (col, &k) in out.iter_mut().zip(kinds) {
            col[t] = if uses_memory(332 + k, n) && sample[n - 1].oi > 0.0 {
                memory[k].update(t, scores[k])
            } else {
                scores[k].filter(|v| v.is_finite())
            };
        }
    }
    out
}

type Scores = [Option<f64>; FORMULAS.len()];

#[derive(Default, Clone, Copy)]
struct Mean {
    sum: f64,
    mass: f64,
}
impl Mean {
    fn push(&mut self, w: f64, x: f64) {
        self.sum += w * x;
        self.mass += w;
    }
    fn value(self) -> Option<f64> {
        (self.mass > 0.0).then(|| self.sum / self.mass)
    }
    fn retain(&mut self, fraction: f64) {
        self.sum *= fraction;
        self.mass *= fraction;
    }
}

#[derive(Default, Clone, Copy)]
struct Pair(Mean, Mean);
impl Pair {
    fn push(&mut self, w: f64, reference: f64, x: f64) {
        self.0.push(w, x);
        self.1.push(reference, x);
    }
    fn premium(self) -> Option<f64> {
        Some((self.0.value()? - self.1.value()?) / 2.0)
    }
}

fn score(bars: &[Bar], scale: f64) -> Scores {
    let mut out = [None; FORMULAS.len()];
    let n = bars.len();
    let close = bars[n - 1].close;
    let x = |price: f64| {
        if scale > 0.0 {
            (price - close) / scale
        } else {
            0.0
        }
    };
    let mut basis = Pair::default();
    let mut halves = [Pair::default(); 2];
    let mut reductions = Mean::default();
    let mut location = Pair::default();
    let mut add_sq = 0.0;
    let mut vol_sq = 0.0;
    for (i, b) in bars.iter().enumerate() {
        basis.push(b.add, b.volume, x(b.price));
        halves[usize::from(i >= n / 2)].push(b.add, b.volume, x(b.price));
        reductions.push(b.cut, x(b.price));
        location.push(b.add, b.volume, b.location);
        add_sq += b.add * b.add;
        vol_sq += b.volume * b.volume;
    }
    if basis.0.mass == 0.0 {
        // No new lots means zero renewal, but no observable entry basis.
        if bars[n - 1].oi > 0.0 {
            out[8] = Some(0.0);
        }
        return out;
    }
    let opening = basis.0.value().unwrap();
    let traded = basis.1.value().unwrap();
    out[0] = Some((traded.tanh() - opening.tanh()) / 2.0);
    if let (Some(old), Some(new)) = (halves[0].premium(), halves[1].premium()) {
        out[1] = Some((2.0 * (new - old)).tanh());
    }
    out[2] = reductions.value().map(|cut| (opening - cut).tanh());
    out[6] = Some(add_sq / basis.0.mass.powi(2) - vol_sq / basis.1.mass.powi(2));
    out[18] = location.premium();

    // Backward pass: at entry i the product contains reductions strictly after i.
    let mut survival = 1.0;
    let mut alive = Mean::default();
    let mut dispersion = Pair::default();
    let mut third = Mean::default();
    let mut gradient = Pair::default();
    let mut support = Pair::default();
    let mut ages = Pair::default();
    let mut trade_ages = Pair::default();
    let mut giveback = Pair::default();
    let mut reclaim = Pair::default();
    let mut trapped = Pair::default();
    let (mut high, mut low) = (0.0_f64, 0.0_f64);
    let prev = x(bars[n - 2].close);
    for (i, b) in bars.iter().enumerate().rev() {
        let price = x(b.price);
        let t = i as f64 / (n - 1) as f64;
        let weight = b.add * survival;
        alive.push(weight, price);
        dispersion.0.push(b.add, (price - opening).powi(2));
        dispersion.1.push(b.volume, (price - traded).powi(2));
        third.push(b.add, (price - opening).powi(3));
        gradient.0.push(b.add, t * (price - opening));
        gradient.1.push(b.volume, t * (price - traded));
        let side = (-price).tanh();
        support.push(weight, b.volume, side * (-price.abs()).exp());
        let near = (-price.abs()).exp();
        ages.push(weight * near, weight, 1.0 - t);
        trade_ages.push(b.volume * near, b.volume, 1.0 - t);
        high = high.max(x(b.close));
        low = low.min(x(b.close));
        let surrendered = ((high - price).max(0.0) - (-price).max(0.0)).tanh()
            - ((price - low).max(0.0) - price.max(0.0)).tanh();
        giveback.push(weight, b.volume, surrendered);
        if i < n - 1 {
            reclaim.push(weight, b.volume, (side - (prev - price).tanh()) / 2.0);
        }
        trapped.push(weight, b.volume, -b.body * side);
        survival *= b.retention;
    }
    out[3] = alive.value().map(|cost| {
        if survival == 1.0 {
            0.0
        } else {
            (cost - opening).tanh()
        }
    });
    let a = dispersion.0.value().unwrap().sqrt();
    let v = dispersion.1.value().unwrap().sqrt();
    if a + v > 0.0 {
        out[4] = Some((a - v) / (a + v));
    }
    if a > 1e-10 {
        out[5] = third.value().map(|m| (m / a.powi(3)).tanh());
    }
    out[7] = gradient.premium().map(|g| (2.0 * g).tanh());
    if bars[n - 1].oi > 0.0 {
        out[8] = Some((alive.mass / bars[n - 1].oi).clamp(0.0, 1.0));
    }
    out[14] = support.premium();
    out[15] = ages.premium().zip(trade_ages.premium()).map(|(a, b)| a - b);
    out[16] = giveback.premium();
    out[17] = reclaim.premium();
    out[21] = trapped.premium();
    transitions(bars, x, &mut out);
    out
}

// Forward pass: the carrying basis always precedes the bar being evaluated.
// Unobserved inventory at the start has no assigned cost or vintage.
fn transitions(bars: &[Bar], x: impl Fn(f64) -> f64, out: &mut Scores) {
    let n = bars.len();
    let k = horizon(n);
    let mut cost = Mean::default();
    let mut vintage = Mean::default();
    let mut unmatched = Mean::default();
    let mut reset = Mean::default();
    let mut exit_age = Mean::default();
    let mut exit_basis = Mean::default();
    let mut add_gain = Pair::default();
    let mut cut_loss = Pair::default();
    let mut response = Pair::default();
    let mut turn = Mean::default();
    let mut previous = None;
    for (i, b) in bars.iter().enumerate() {
        let t = i as f64 / (n - 1) as f64;
        let price = x(b.price);
        let before = cost.value();
        if let Some(anchor) = before {
            let gap = price - anchor;
            let released = cost.mass * (1.0 - b.retention);
            exit_age.push(released, t - vintage.value().unwrap());
            exit_basis.push(released, gap.tanh());
            add_gain.push(b.add, b.volume, gap.tanh());
            cut_loss.push(b.cut, b.volume, -gap.tanh());
            if i + k < n && bars[i + k].volume > 0.0 {
                let move_after = (x(bars[i + k].close) - x(b.close)).tanh();
                let near = (-gap.abs()).exp();
                response.push(b.cut * near, b.volume * near, move_after);
            }
        }
        if b.cut > 0.0 {
            unmatched.push(b.cut, price);
            cost.retain(b.retention);
            vintage.retain(b.retention);
            if b.oi == 0.0 {
                previous = None;
            }
        }
        if b.add > 0.0 {
            if let Some(level) = unmatched.value() {
                let matched = b.add.min(unmatched.mass);
                reset.push(matched, (price - level).tanh());
                unmatched.retain(1.0 - matched / unmatched.mass);
            }
            cost.push(b.add, price);
            vintage.push(b.add, t);
            if let Some(anchor) = before {
                let revision = (cost.value().unwrap() - anchor).tanh();
                if let Some(last) = previous {
                    turn.push(b.add, revision * last);
                }
                previous = Some(revision);
            }
        }
    }
    out[9] = exit_age.value();
    out[10] = exit_basis.value();
    out[11] = reset.value();
    out[12] = add_gain.premium();
    out[13] = cut_loss.premium();
    out[19] = response.premium();
    out[20] = turn.value();
}
