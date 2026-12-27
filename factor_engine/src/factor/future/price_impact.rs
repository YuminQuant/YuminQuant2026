//! Price impact proxies from completed minute bars. Return signs proxy direction;
//! no aggressor flags, order book depth or actual liquidity quotes are assumed.
use super::minute_input::FutureMinuteField::{ContractDiff, Raw};
use super::soft_scoring::EventMemory;
use super::windowed::{register_panel, Panel, WindowVariant};
use crate::factor::Factor;

const FORMULAS: [(&str, &str); 27] = [
    ("side_cost", "Relative upside versus downside return per lot with one pooled average trade-minute of shrinkage on each side."),
    ("unexpected", "Signed absolute-return surprise versus a log-volume regression fitted strictly before the current minute."),
    ("elasticity", "Difference in regularized log-volume slopes of scaled absolute returns between up and down minutes."),
    ("curvature", "Curvature of the absolute-return response to log volume after removing the fitted linear component."),
    ("excursion", "Excess high versus low excursion asymmetry after square-root volume adjustment relative to unadjusted excursions."),
    ("wick_absorption", "Excess lower versus upper wick rejection on busy minutes relative to equal time."),
    ("thin_penetration", "Excess signed share of range retained in candle bodies under inverse participation weighting."),
    ("stall_release", "Next-minute return pressure after heavy trading with little displacement versus unconditional next-minute pressure."),
    ("marginal_decay", "Signed marginal impact decay weighted by soft directional continuation."),
    ("reversal_toll", "Relative trading intensity on soft reversals versus continuations of comparable displacement."),
    ("activity_lead", "Time asymmetry of the association between trading intensity and absolute price displacement."),
    ("retention", "Upside minus downside retention premium from impact weighting relative to size-only weighting."),
    ("persistence", "Shock-weighted fraction of initial displacement retained after the response horizon. Overshoots and reversals are bounded."),
    ("delayed_drift", "Directional difference in late versus immediate price propagation after completed shocks."),
    ("counterflow", "Signed resilience of shocks facing high subsequent turnover without an offsetting price move."),
    ("replenishment", "Relative contraction in range per square-root lot after upward versus downward shocks."),
    ("half_recovery", "Signed soft survival time above half the initial displacement following the strongest completed impact."),
    ("recovery_bend", "Curvature of the recovery path relative to straight interpolation after the strongest completed impact."),
    ("adverse_excursion", "Signed worst opposing excursion from the dominant shock close, scaled by initial displacement and normal motion."),
    ("volume_clock", "Difference between volume-time and clock-time retention along the dominant shock response path."),
    ("refill_speed", "Signed front-loading of volume replenishment averaged across completed shocks."),
    ("liquidity_relapse", "Signed re-expansion in range impact from the first to the second half of the dominant shock response."),
    ("opening_cost", "Impact asymmetry attributable to net position creation versus net position reduction."),
    ("inventory_surprise", "Signed residual association between net inventory creation and price movement after controlling for volume."),
    ("unwind_recovery", "Excess giveback when tilting completed shock weights toward inventory reductions."),
    ("inventory_rebuild", "Signed shift in net inventory participation from shock to response, emphasizing retained shocks."),
    ("churn_release", "Directional follow-through after large turnover with little net position change, relative to ordinary high turnover."),
];

fn horizon(n: usize) -> usize {
    (n / 5).max(2)
}

pub(super) fn register(factors: &mut Vec<Box<dyn Factor>>) {
    register_panel(
        factors,
        &Panel {
            first_id: 305,
            tag: "price_impact",
            alias_prefix: "impact",
            formulas: &FORMULAS,
            fields: &[
                Raw("open"),
                Raw("high"),
                Raw("low"),
                Raw("close"),
                Raw("vol"),
                ContractDiff("oi"),
            ],
            variant: |n| {
                let mut detail = format!("{n} completed minutes plus prior close; response horizon {} bars within the window.", horizon(n));
                let history_bars = if n == 5 {
                    detail.push_str(" Only elasticity decays an unavailable slope contrast to zero over 15 bars.");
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
    r: f64,
    close: f64,
    up: f64,
    down: f64,
    body: f64,
    vol: f64,
    log_vol: f64,
    oi: Option<f64>,
}

impl Bar {
    fn read(inputs: &[Vec<Option<f64>>], i: usize) -> Option<Self> {
        let [o, h, l, c, v, oi] = inputs else {
            return None;
        };
        let (o, h, l, c0, c, v) = (o[i]?, h[i]?, l[i]?, c[i - 1]?, c[i]?, v[i]?);
        if ![o, h, l, c0, c, v].iter().all(|x| x.is_finite())
            || l <= 0.0
            || c0 <= 0.0
            || v < 0.0
            || l > o.min(c)
            || h < o.max(c)
        {
            return None;
        }
        Some(Self {
            r: (c / c0).ln(),
            close: c.ln(),
            up: (h / o).ln(),
            down: (o / l).ln(),
            body: (c / o).ln(),
            vol: v,
            log_vol: v.ln_1p(),
            oi: oi[i]
                .filter(|x| x.is_finite() && v > 0.0)
                .map(|x| (x / v).tanh()),
        })
    }
    fn range(self) -> f64 {
        self.up + self.down
    }
}

type Scores = [Option<f64>; FORMULAS.len()];

fn evaluate(inputs: &[Vec<Option<f64>>], n: usize, kinds: &[usize]) -> Vec<Vec<Option<f64>>> {
    let len = inputs[0].len();
    let bars: Vec<_> = (1..len).map(|i| Bar::read(inputs, i)).collect();
    let mut out = vec![vec![None; len]; kinds.len()];
    let mut sample = Vec::with_capacity(n);
    let mut scaled = Vec::with_capacity(n);
    let mut elasticity = EventMemory::default();
    for (t, window) in bars.windows(n).enumerate() {
        sample.clear();
        sample.extend(window.iter().flatten().copied());
        if sample.len() != n {
            continue;
        }
        let values = score(&sample, &mut scaled);
        for (col, &kind) in out.iter_mut().zip(kinds) {
            col[t + n] = if n == 5 && kind == 2 {
                elasticity.update(t + n, values[kind])
            } else {
                values[kind].filter(|x| x.is_finite())
            };
        }
    }
    out
}

// Weighted averages retain their own sample mass. A missing condition never
// silently turns into a zero-valued observation.
#[derive(Default, Clone, Copy)]
struct Mean {
    sum: f64,
    mass: f64,
}
impl Mean {
    fn add(&mut self, w: f64, x: f64) {
        self.sum += w * x;
        self.mass += w;
    }
    fn get(self) -> Option<f64> {
        (self.mass > 0.0).then(|| self.sum / self.mass)
    }
    fn shrink(self, prior: f64) -> f64 {
        (self.sum + prior) / (self.mass + 1.0)
    }
}
fn contrast(a: f64, b: f64) -> f64 {
    if a + b > 0.0 {
        (a - b) / (a + b)
    } else {
        0.0
    }
}
fn sign(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x.signum()
    }
}

#[derive(Default, Clone, Copy)]
struct Fit {
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
    yy: f64,
}
impl Fit {
    fn add(&mut self, x: f64, y: f64) {
        self.n += 1.0;
        let dx = x - self.x;
        self.x += dx / self.n;
        let dy = y - self.y;
        self.y += dy / self.n;
        self.xx += dx * (x - self.x);
        self.xy += dx * (y - self.y);
        self.yy += dy * (y - self.y);
    }
    fn residual(self, x: f64, y: f64) -> f64 {
        let slope = if self.xx > 0.0 {
            self.xy / self.xx
        } else {
            0.0
        };
        y - self.y - slope * (x - self.x)
    }
    fn surprise(self, b: Bar) -> Option<f64> {
        if self.n < 3.0 || b.vol == 0.0 {
            return None;
        }
        let explained = if self.xx > 0.0 {
            self.xy * self.xy / self.xx
        } else {
            0.0
        };
        let variance = (self.yy - explained) / self.n;
        if variance <= self.yy * 1e-12 {
            return None;
        }
        Some(sign(b.r) * (self.residual(b.log_vol, b.r.abs()) / variance.sqrt()).tanh())
    }
}

#[derive(Clone, Copy, Default)]
struct Scaled {
    pressure: f64,
    activity: f64,
    impact: f64,
    range_cost: f64,
    strength: f64,
}

fn score(bars: &[Bar], scaled: &mut Vec<Scaled>) -> Scores {
    let mut out = [None; FORMULAS.len()];
    let n = bars.len();
    let mut fit = Fit::default();
    let (mut volume, mut motion, mut range) = (0.0, 0.0, 0.0);
    for (i, b) in bars.iter().enumerate() {
        if i == n - 1 {
            out[1] = fit.surprise(*b);
        }
        if b.vol > 0.0 {
            fit.add(b.log_vol, b.r.abs());
            volume += b.vol;
            motion += b.r * b.r;
            range += b.range();
        }
    }
    if fit.n < 2.0 {
        return out;
    }
    let avg = volume / fit.n;
    let rms = (motion / fit.n).sqrt();
    let span = range / fit.n;
    let scale = rms.max(span);
    if scale == 0.0 {
        return out;
    }
    let mut cost = [Mean::default(); 2];
    let mut elastic = [Fit::default(); 2];
    let mut reach = [Mean::default(); 2];
    let mut raw_reach = [Mean::default(); 2];

    let (mut curvature, mut denom) = (0.0, 0.0);
    let mut wick = [Mean::default(); 2];
    let mut thin = [Mean::default(); 2];
    let mut inventory = [Mean::default(); 2];
    let mut oi_fit = Fit::default();
    let mut return_fit = Fit::default();
    scaled.clear();
    for b in bars {
        if b.vol == 0.0 {
            scaled.push(Scaled::default());
            continue;
        }
        let v = b.vol / avg;
        let root = v.sqrt();
        let magnitude = b.r.abs() / scale;
        let pressure = (b.r / scale).tanh();
        let activity = contrast(v, 1.0);
        let impact = magnitude / (root + magnitude);
        let range_cost = contrast(b.range(), scale * root);
        scaled.push(Scaled {
            pressure,
            activity,
            impact,
            range_cost,
            strength: impact * pressure.abs(),
        });
        if b.r != 0.0 {
            let side = usize::from(b.r < 0.0);
            cost[side].add(v, magnitude / v);
            elastic[side].add(b.log_vol, magnitude);
        }
        for (j, leg) in [b.up, b.down].into_iter().enumerate() {
            if leg > 0.0 {
                reach[j].add(root, leg / (scale * root));
                raw_reach[j].add(1.0, leg / scale);
            }
        }
        let dx = b.log_vol - fit.x;
        let residual = fit.residual(b.log_vol, b.r.abs());
        curvature += dx * dx * residual;
        denom += dx * dx * residual.abs();
        if b.range() > 0.0 {
            let rejection = (b.down + b.body.min(0.0) - b.up + b.body.max(0.0)) / b.range();
            let body = b.body / b.range();
            wick[0].add(v, rejection);
            wick[1].add(1.0, rejection);
            thin[0].add(1.0 / (1.0 + v), body);
            thin[1].add(1.0, body);
        }
        if let Some(q) = b.oi {
            // Positive/negative weights refer to net opening/closing, not buy/sell.
            for (j, w) in [q.max(0.0), (-q).max(0.0)].into_iter().enumerate() {
                inventory[j].add(w, sign(pressure) * impact);
            }
            oi_fit.add(b.log_vol, q);
            return_fit.add(b.log_vol, b.r);
        }
    }
    let prior = fit.y / scale;
    if motion > 0.0 {
        out[0] = Some(contrast(cost[0].shrink(prior), cost[1].shrink(prior)));
    }
    let pooled = fit.xy / (scale * (fit.xx + 1.0));
    let slopes = elastic.map(|f| (f.xy + pooled) / (f.xx + 1.0));
    if elastic.iter().any(|f| f.xx > 0.0) {
        out[2] = Some((slopes[0] - slopes[1]).tanh());
    }
    if denom > 1e-12 * scale * fit.xx {
        out[3] = Some(curvature / denom);
    }
    let prior_range = span / (2.0 * scale);
    if span > 0.0 {
        let asymmetry =
            |legs: [Mean; 2]| contrast(legs[0].shrink(prior_range), legs[1].shrink(prior_range));
        out[4] = Some((asymmetry(reach) - asymmetry(raw_reach)) / 2.0);
    }
    out[5] = difference(wick);
    out[6] = difference(thin);
    if inventory[0].mass + inventory[1].mass > 0.0 {
        out[22] = Some((inventory[0].shrink(0.0) - inventory[1].shrink(0.0)) / 2.0);
    }
    if oi_fit.n >= 3.0 {
        let mut residuals = Fit::default();
        for b in bars {
            if let Some(q) = b.oi {
                residuals.add(
                    oi_fit.residual(b.log_vol, q),
                    return_fit.residual(b.log_vol, b.r),
                );
            }
        }
        let norm = (residuals.xx * residuals.yy).sqrt();
        if norm > 1e-12 * (oi_fit.yy * return_fit.yy).sqrt() {
            out[23] = Some((residuals.xy / norm).clamp(-1.0, 1.0));
        }
    }
    adjacent(bars, scaled, &mut out);
    responses(bars, scaled, scale, &mut out);
    out
}

fn difference(pair: [Mean; 2]) -> Option<f64> {
    Some((pair[0].get()? - pair[1].get()?) / 2.0)
}

fn adjacent(bars: &[Bar], s: &[Scaled], out: &mut Scores) {
    let mut stall = [Mean::default(); 2];
    let mut churn = [Mean::default(); 2];
    let mut toll = [Mean::default(); 2];
    let mut decay = Mean::default();
    let mut lead = Mean::default();
    for i in 1..bars.len() {
        if bars[i - 1].vol == 0.0 || bars[i].vol == 0.0 {
            continue;
        }
        let (a, b) = (s[i - 1], s[i]);
        let busy = (1.0 + a.activity) / 2.0;
        stall[0].add(busy * (1.0 - a.pressure.abs()), b.pressure);
        stall[1].add(1.0, b.pressure);
        if let Some(q) = bars[i - 1].oi {
            churn[0].add(busy * (1.0 - q.abs()), b.pressure);
            churn[1].add(busy, b.pressure);
        }
        let alignment = a.pressure * b.pressure;
        // Soft continuation probability keeps alternating short paths informative.
        let same = 0.5 + 0.5 * (3.0 * alignment).tanh();
        decay.add(
            same * a.pressure.abs(),
            sign(a.pressure) * (a.impact - b.impact),
        );
        let comparable = 1.0 - (b.pressure.abs() - a.pressure.abs()).abs();
        toll[0].add(comparable * (1.0 - same), b.activity);
        toll[1].add(comparable * same, b.activity);
        lead.add(
            1.0,
            (a.activity * b.pressure.abs() - b.activity * a.pressure.abs()) / 2.0,
        );
    }
    out[7] = difference(stall);
    out[8] = decay.get();
    out[9] = difference(toll);
    out[10] = lead.get();
    out[26] = difference(churn);
}

// For each shock i, only use i+1..=i+k inside this window. Rolling sums
// keep the aggregate response pass linear even at a 360-minute horizon.
fn responses(bars: &[Bar], s: &[Scaled], scale: f64, out: &mut Scores) {
    let k = horizon(bars.len());
    let mut keep = [Mean::default(); 2];
    let mut baseline = [Mean::default(); 2];
    let mut persistence = Mean::default();
    let mut drift = Mean::default();
    let mut counter = Mean::default();
    let mut refill = [Mean::default(); 2];
    let mut unwind = [Mean::default(); 2];
    let mut rebuild = Mean::default();
    let mut speed = Mean::default();
    let mut timed_volume = 0.0;
    let mut strongest = None;
    let mut best = 0.0;
    let (mut volume, mut cost, mut inventory) = (0.0, 0.0, 0.0);
    let (mut traded, mut known) = (0usize, 0usize);
    for j in 1..bars.len() {
        if bars[j].vol > 0.0 {
            volume += bars[j].vol;
            timed_volume += j as f64 * bars[j].vol;
            cost += s[j].range_cost;
            traded += 1;
            if let Some(q) = bars[j].oi {
                inventory += q;
                known += 1;
            }
        }
        if j < k {
            continue;
        }
        let i = j - k;
        let a = bars[i];
        if i > 0 && a.vol > 0.0 {
            volume -= a.vol;
            timed_volume -= i as f64 * a.vol;
            cost -= s[i].range_cost;
            traded -= 1;
            if let Some(q) = a.oi {
                inventory -= q;
                known -= 1;
            }
        }
        if s[i].strength == 0.0 || traded != k {
            continue;
        }
        let direction = sign(a.r);
        let side = usize::from(a.r < 0.0);
        let w = s[i].strength;
        let follow = bars[j].close - a.close;
        let size = a.r.abs() + 0.25 * scale;
        let retained = ((a.r.abs() + direction * follow) / size).tanh();
        keep[side].add(w, retained);
        baseline[side].add(s[i].pressure.abs(), retained);
        persistence.add(w, retained);
        drift.add(
            w,
            (((follow - bars[i + 1].r) / (k - 1) as f64 - bars[i + 1].r) / size).tanh(),
        );
        let center = (timed_volume / volume - (i + 1) as f64) / (k - 1) as f64;
        speed.add(w, direction * (1.0 - 2.0 * center));
        let participation = volume / (volume + k as f64 * a.vol);
        counter.add(
            w,
            direction * participation * (-(follow / size).abs()).exp(),
        );
        refill[side].add(w, (s[i].range_cost - cost / k as f64) / 2.0);
        if let Some(q) = a.oi {
            unwind[0].add(w * (1.0 - q), -(direction * follow / size).tanh());
            unwind[1].add(w, -(direction * follow / size).tanh());
            if known == k {
                rebuild.add(
                    w,
                    direction * (inventory / k as f64 - q) * (1.0 + retained) / 4.0,
                );
            }
        }
        if w >= best {
            best = w;
            strongest = Some(i);
        }
    }
    // Remove the retention already explained by price direction and size.
    // The half-weight prior shrinks a thin side toward its own baseline.
    let premium = |side: usize| {
        let m = keep[side];
        baseline[side]
            .get()
            .map_or(0.0, |base| (m.sum - base * m.mass) / (0.5 + m.mass))
    };
    out[11] = (best > 0.0).then(|| (premium(0) - premium(1)) / 4.0);
    out[20] = speed.get();
    out[12] = persistence.get();
    out[13] = drift.get();
    out[14] = counter.get();
    out[15] = Some((refill[0].shrink(0.0) - refill[1].shrink(0.0)) / 2.0).filter(|_| best > 0.0);
    out[24] = difference(unwind);
    out[25] = rebuild.get();
    if let Some(i) = strongest {
        recovery(bars[i], &bars[i + 1..=i + k], &s[i + 1..=i + k], scale, out);
    }
}

fn recovery(shock: Bar, path: &[Bar], s: &[Scaled], scale: f64, out: &mut Scores) {
    let direction = sign(shock.r);
    let size = shock.r.abs() + 0.25 * scale;
    let end = path[path.len() - 1].close - shock.close;
    let mut survival = 1.0_f64;
    let mut duration = 0.0;
    let mut bend = 0.0;
    let mut adverse = 0.0_f64;
    let mut clock = [Mean::default(); 2];
    let mut relapse = [Mean::default(); 2];
    for (j, b) in path.iter().enumerate() {
        let t = (j + 1) as f64 / path.len() as f64;
        let change = b.close - shock.close;
        let margin = (0.5 * shock.r.abs() + direction * change) / size;
        survival = survival.min(0.5 + 0.5 * (3.0 * margin).tanh());
        duration += survival;
        bend += ((change - t * end) / size).tanh();
        adverse = adverse.max(-direction * change);
        let displacement = (change / size).tanh();
        clock[0].add(b.vol, displacement);
        clock[1].add(1.0, displacement);

        relapse[usize::from(j < path.len() / 2)].add(1.0, s[j].range_cost);
    }
    out[16] = Some(direction * duration / path.len() as f64);
    out[17] = Some(bend / (path.len() - 1) as f64);
    out[18] = Some(-direction * (adverse / size).tanh());
    out[19] = difference(clock);

    out[21] = difference(relapse).map(|v| direction * v);
}
