//! Finite, causal scoring primitives for soft participation and event weights.

pub(super) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub(super) fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// A relative floor supplied by the observation, never an absolute unit-dependent epsilon.
/// Complete flat data is neutral; an observation after a flat baseline remains finite.
pub(super) fn scaled(value: f64, baseline: f64) -> Option<f64> {
    if !value.is_finite() || !baseline.is_finite() || baseline < 0.0 {
        return None;
    }
    let scale = baseline.hypot(0.1 * value);
    Some(if scale == 0.0 { 0.0 } else { value / scale })
}

/// Smooth relative expansion: 1/2 at equal scales, zero for a completely flat pair.
pub(super) fn expansion(current: f64, baseline: f64) -> Option<f64> {
    if current < 0.0 || baseline < 0.0 || !current.is_finite() || !baseline.is_finite() {
        return None;
    }
    let total = current + baseline;
    Some(if total == 0.0 {
        0.0
    } else {
        sigmoid(4.0 * (current - baseline) / total)
    })
}

fn taper(value: f64, age: f64) -> f64 {
    value * (-3.0 * age).exp() * (1.0 - age)
}

/// Only complete windows may call this. Skipped indices (invalid data) break
/// continuity. A decayed value is never stored as a new observation.
#[derive(Clone, Copy, Default)]
pub(super) struct EventMemory {
    previous: Option<usize>,
    observed: Option<(usize, f64)>,
}

impl EventMemory {
    pub(super) const LIMIT: usize = 15;

    pub(super) fn update(&mut self, t: usize, score: Option<f64>) -> Option<f64> {
        if self.previous != t.checked_sub(1) {
            self.observed = None;
        }
        self.previous = Some(t);
        if let Some(value) = score {
            self.observed = value.is_finite().then_some((t, value));
            return value.is_finite().then_some(value);
        }
        if let Some((at, value)) = self.observed {
            let age = t - at;
            if age < Self::LIMIT {
                return Some(taper(value, age as f64 / Self::LIMIT as f64));
            }
            self.observed = None;
        }
        Some(0.0)
    }
}

/// Retain the latest single event inside a finite horizon, with age in trading bars.
/// New events replace the score; absent events use the continuous background score.
/// The linear taper makes the exponential memory vanish at the horizon boundary.
pub(super) fn event_decay(
    scores: &[Option<f64>],
    events: &[Option<bool>],
    horizon: usize,
) -> Vec<Option<f64>> {
    (0..scores.len())
        .map(|t| {
            let background = scores[t]?;
            let start = (t + 1).checked_sub(horizon)?;
            for i in (start..=t).rev() {
                if events[i]? {
                    let age = (t - i) as f64 / horizon as f64;
                    return Some(taper(scores[i]?, age));
                }
            }
            Some(background)
        })
        .collect()
}
