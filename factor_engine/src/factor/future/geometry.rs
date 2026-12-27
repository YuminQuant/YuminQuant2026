//! Geometry of completed minute paths. One anchor close plus n observations.
use super::minute_input::FutureMinuteField::{ContractDiff, Raw};
use super::windowed::{register_panel, Panel, WindowVariant};
use crate::factor::Factor;

const FORMULAS: [(&str, &str); 21] = [
    ("bow", "Signed close area above the endpoint chord in diffusion units."),
    ("twist", "Late minus early signed chord deviation using a linear time contrast."),
    ("waist", "Middle versus shoulder bending after removing the parabolic component."),
    ("apex", "Drift confirmed by late rather than early concentration of squared chord deviation."),
    ("envelope", "Absolute candle-body tilt in signed displacement from the midpoint of the two hull envelopes."),
    ("bend", "Excess squared upward versus downward turning angle per interior vertex."),
    ("hinge", "Signed coincidence of adjacent turns, emphasizing sustained bends."),
    ("exit", "Outgoing minus incoming speed at corners, signed by outgoing direction and weighted by turning angle."),
    ("pivot", "Drift weighted by excess absolute turning near the endpoint price versus the anchor price."),
    ("detour", "Directional bias of excess arc length relative to absolute vertical travel."),
    ("arc_clock", "Signed co-movement between chord deviations and accumulated arc-time distortion."),
    ("volume_clock", "Tilt of signed chord deviation under volume weighting versus equal time."),
    ("position_clock", "Tilt of signed chord deviation under absolute position-change weighting versus equal time."),
    ("range_clock", "Difference in range-weighted and evenly sampled local turning angle."),
    ("channel", "Excess curvature of the high-low centerline relative to the close chord residual."),
    ("fan", "Orientation of the widening or narrowing range channel along the detrended price path."),
    ("volume_orbit", "Oriented area of the closed price and log-volume trajectory."),
    ("position_orbit", "Oriented area of the closed price and net position-change trajectory."),
    ("range_orbit", "Oriented area of the closed price and intrabar range trajectory."),
    ("flow_orbit", "Oriented log-volume and position-change area signed by window drift."),
    ("body_orbit", "Oriented candle-body and range trajectory measuring rotation of directional pressure."),
];

pub(super) fn register(factors: &mut Vec<Box<dyn Factor>>) {
    register_panel(
        factors,
        &Panel {
            first_id: 354,
            tag: "geometry",
            alias_prefix: "geo",
            formulas: &FORMULAS,
            fields: &[
                Raw("close"),
                Raw("high"),
                Raw("low"),
                Raw("vol"),
                ContractDiff("oi"),
                Raw("open"),
            ],
            variant: |n| WindowVariant {
                n,
                history_bars: n,
                detail: format!("{n} completed minutes plus the anchor close."),
            },
            evaluate,
        },
    );
}

fn ratio(a: f64, b: f64) -> f64 {
    if b > 0.0 {
        a / b
    } else {
        0.0
    }
}

// Translation-invariant shoelace area divided by both centered axis norms.
fn orbit(x: &[f64], y: &[f64]) -> f64 {
    let m = x.len() as f64;
    let mx = x.iter().sum::<f64>() / m;
    let my = y.iter().sum::<f64>() / m;
    let (mut area, mut xx, mut yy) = (0., 0., 0.);
    let (mut a, mut b) = (x[x.len() - 1] - mx, y[y.len() - 1] - my);
    for (&u, &v) in x.iter().zip(y) {
        let (c, d) = (u - mx, v - my);
        area += a * d - b * c;
        xx += c * c;
        yy += d * d;
        (a, b) = (c, d);
    }
    // Proportional adjustments can introduce tiny spreads on constant ranges.
    if xx <= m * 1e-20 || yy <= m * 1e-20 {
        return 0.;
    }
    ratio(area, 2.0 * (xx * yy).sqrt())
}

fn envelope(x: &[f64], side: f64, stack: &mut Vec<usize>, mid: &mut [f64]) {
    stack.clear();
    for i in 0..x.len() {
        while stack.len() >= 2 {
            let b = stack[stack.len() - 1];
            let a = stack[stack.len() - 2];
            let cross = (x[i] - x[b]) * (b - a) as f64 - (x[b] - x[a]) * (i - b) as f64;
            if side * cross < -1e-10 {
                break;
            }
            stack.pop();
        }
        stack.push(i);
    }

    for pair in stack.windows(2) {
        let (i, j) = (pair[0], pair[1]);
        let width = (j - i) as f64;

        let slope = (x[j] - x[i]) / width;

        for k in i..j {
            let line = x[i] + (k - i) as f64 * slope;
            mid[k] += 0.5 * line;
        }
    }
}

fn evaluate(inputs: &[Vec<Option<f64>>], n: usize, kinds: &[usize]) -> Vec<Vec<Option<f64>>> {
    let [close, high, low, vol, oi, open] = inputs else {
        unreachable!()
    };
    let atr = super::rolling::atr(close, high, low, n);
    let mut output = vec![vec![None; close.len()]; kinds.len()];
    let mut stack = Vec::with_capacity(n + 1);
    let mut x = vec![0.; n + 1];
    let mut mid = vec![0.; n + 1];
    let mut d = vec![0.; n + 1];
    let mut range = vec![0.; n];

    let mut logvol = vec![0.; n];
    let mut change = vec![0.; n];
    let mut body = vec![0.; n];
    let m = n as f64;
    let scale = m.sqrt();
    // Discrete projection on the symmetric parabola, avoiding a second copy of bow.
    let mut base = 0.;
    let mut moment = 0.;
    for i in 1..n {
        let z = 2. * i as f64 / m - 1.;
        base += 1. - z * z;
        moment += z * z * (1. - z * z);
    }
    let projection = moment / base;
    'end: for t in n..close.len() {
        let s = t - n;
        let (Some(anchor), Some(last), Some(unit)) = (close[s], close[t], atr[t]) else {
            continue;
        };
        if !unit.is_finite() || unit < 0. || anchor <= 0. || last <= 0. {
            continue;
        }
        let unit = if unit > 0. { unit } else { 1. };
        let drift = (last - anchor) / unit;
        let (mut has_vol, mut has_oi, mut has_open) = (true, true, true);
        let (mut bow, mut twist, mut waist, mut apex, mut energy) = (0., 0., 0., 0., 0.);
        let (mut arc, mut signed_arc, mut travel, mut arc_clock) = (0., 0., 0., 0.);
        let (mut vs, mut os, mut vd, mut od) = (0., 0., 0., 0.);
        let (mut bend, mut hinge, mut exit, mut pivot, mut mass, mut turns) =
            (0., 0., 0., 0., 0., 0.);
        let (mut rd, mut rs, mut channel, mut fan) = (0., 0., 0., 0.);
        let (mut angle, mut step, mut turn) = (0., 0., 0.);
        let mut center0 = 0.;
        for j in 0..n {
            let i = j + 1;
            let k = s + i;
            let (Some(c), Some(h), Some(l)) = (close[k], high[k], low[k]) else {
                continue 'end;
            };
            if !(c.is_finite() && h.is_finite() && l.is_finite() && c > 0. && l > 0. && h >= l) {
                continue 'end;
            }
            let u = i as f64 / m;
            let z = 2. * u - 1.;
            x[i] = (c - anchor) / unit;
            d[i] = x[i] - u * drift;
            let a = d[i];
            bow += a;
            twist += z * a;
            waist += (projection - z * z) * a;
            apex += z * a * a;
            energy += a * a;
            range[j] = (h - l) / unit;
            let gap = ((h - c) + (l - c)) * 0.5 / unit;
            if j == 0 {
                center0 = gap;
            }
            channel += gap;
            if j == n - 1 {
                channel -= m * (center0 + gap) * 0.5;
            }
            if j > 0 {
                fan += (range[j] - range[j - 1]) * (a + d[j]) * 0.5;
            }
            let v = vol[k].filter(|v| v.is_finite() && *v >= 0.);
            let o = oi[k].filter(|v| v.is_finite());
            let p = open[k].filter(|v| v.is_finite() && *v > 0.);
            has_vol &= v.is_some();
            has_oi &= o.is_some();
            has_open &= p.is_some();
            let lots = v.unwrap_or_default();
            logvol[j] = lots.ln_1p();
            change[j] = o.unwrap_or_default();
            body[j] = (c - p.unwrap_or(c)) / unit;
            vs += lots;
            vd += lots * a;
            os += change[j].abs();
            od += change[j].abs() * a;
            let dx = x[i] - x[j];
            let length = (1. + dx * dx).sqrt() - 1.;
            arc += length;
            signed_arc += length * dx.signum();
            travel += dx.abs();
            arc_clock += a * arc;
            let theta = dx.atan() / std::f64::consts::PI;
            if j > 0 {
                let b = theta - angle;
                bend += b * b.abs();
                hinge += turn * b * (turn + b) * 0.5;
                exit += dx.signum() * b.abs() * (dx.abs() - step);
                let w = 1. / (1. + (drift - x[j]).powi(2));
                let prior = 1. / (1. + x[j].powi(2));
                pivot += (w - prior) * b.abs();
                mass += w + prior;
                turns += b;
                rd += range[j - 1] * b;
                rs += range[j - 1];
                turn = b;
            }
            angle = theta;
            step = dx.abs();
        }
        mid.fill(0.);
        envelope(&d, 1., &mut stack, &mut mid);
        envelope(&d, -1., &mut stack, &mut mid);
        let (mut gap_sum, mut gap_body, mut body_sum) = (0., 0., 0.);
        for i in 1..=n {
            let gap = d[i] - mid[i];
            gap_sum += gap;
            gap_body += gap * body[i - 1].abs();
            body_sum += body[i - 1].abs();
        }
        let avg = bow / m;
        let mean_turn = turns / (m - 1.);
        let tilt = |sum: f64, weight: f64| {
            if weight > 0. {
                ((sum / weight - avg) / scale).tanh()
            } else {
                0.
            }
        };
        let scores = [
            Some((avg / scale).tanh()),
            Some((twist / m / scale).tanh()),
            Some((waist / m / scale).tanh()),
            Some(ratio(apex, energy) * (drift / scale).tanh()),
            has_open.then(|| {
                if body_sum > 0. {
                    ((gap_body / body_sum - gap_sum / m) / scale).tanh()
                } else {
                    0.
                }
            }),
            Some(bend / (m - 1.)),
            Some(hinge / (m - 2.)),
            Some(exit / (m + travel * 2.)),
            Some(ratio(pivot, mass) * (drift / scale).tanh()),
            Some((ratio(signed_arc, arc) - ratio(drift, travel)) * 0.5),
            Some(((ratio(arc_clock, arc) - (bow + twist) * 0.5) / m / scale).tanh()),
            has_vol.then(|| tilt(vd, vs)),
            has_oi.then(|| tilt(od, os)),
            Some(if rs > 0. {
                (rd / rs - mean_turn) * 0.5
            } else {
                0.
            }),
            Some((channel / m).tanh()),
            Some((fan / m / scale).tanh()),
            has_vol.then(|| orbit(&x[1..], &logvol)),
            has_oi.then(|| orbit(&x[1..], &change)),
            Some(orbit(&x[1..], &range)),
            (has_vol && has_oi).then(|| orbit(&logvol, &change) * (drift / scale).tanh()),
            has_open.then(|| orbit(&body, &range)),
        ];
        for (col, &kind) in output.iter_mut().zip(kinds) {
            col[t] = scores[kind]
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(-1., 1.));
        }
    }
    output
}
