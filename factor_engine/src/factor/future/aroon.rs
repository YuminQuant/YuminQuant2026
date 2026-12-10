use super::windowed::{self, WindowVariant, WINDOWS};
use crate::core::{AssetClass, FactorSpec, Frequency, Lookback};
use crate::factor::future::minute_input::{FutureMinuteField, FutureMinuteField::Raw};
use crate::factor::future::rolling::{atr, rolling_ema, with_atr};
use crate::factor::future::trend::efficiency_ratio;
use crate::factor::Factor;
use crate::operators::{ts_delay, ts_diff, ts_max, ts_mean, ts_min};

const FIRST_ID: usize = 38;

#[derive(Clone, Copy)]
enum Signal {
    Oscillator,
    Clarity,
    Slope,
    Persistence,
    Efficiency,
    Renewal,
    Breakout,
    Spread,
    Agreement,
    PriceEfficiency,
    Location,
    Pullback,
}

use Signal::*;

const SIGNALS: [(Signal, &str, &str); 12] = [
    (
        Oscillator,
        "aroon_oscillator",
        "Normalized Aroon oscillator from the recency of the latest high and low.",
    ),
    (
        Clarity,
        "aroon_clarity",
        "Aroon oscillator discounted when both extremes are recent.",
    ),
    (
        Slope,
        "aroon_slope",
        "Lagged slope of the finite-window EMA of normalized Aroon.",
    ),
    (
        Persistence,
        "aroon_persistence",
        "Rolling mean of the normalized Aroon oscillator.",
    ),
    (
        Efficiency,
        "aroon_efficiency",
        "Signed net oscillator change divided by cumulative absolute change.",
    ),
    (
        Renewal,
        "aroon_renewal",
        "Rolling imbalance of strict high and low renewal events.",
    ),
    (
        Breakout,
        "aroon_breakout",
        "Tanh of net breakout magnitude scaled by ATR.",
    ),
    (
        Spread,
        "aroon_spread",
        "Half the difference between fast and slow Aroon oscillators.",
    ),
    (
        Agreement,
        "aroon_agreement",
        "Slow Aroon oscillator weighted by agreement with fast Aroon.",
    ),
    (
        PriceEfficiency,
        "aroon_price_efficiency",
        "Aroon oscillator weighted by unsigned Kaufman price efficiency.",
    ),
    (
        Location,
        "aroon_location",
        "Aroon oscillator weighted by agreement with close location.",
    ),
    (
        Pullback,
        "aroon_pullback",
        "Aroon oscillator weighted by the strength of opposing close location.",
    ),
];

impl Signal {
    fn fields(self) -> &'static [FutureMinuteField] {
        match self {
            Breakout | PriceEfficiency | Location | Pullback => {
                &[Raw("high"), Raw("low"), Raw("close")]
            }
            _ => &[Raw("high"), Raw("low")],
        }
    }

    fn variant(self, n: usize) -> WindowVariant {
        let lag = n.div_ceil(3);
        let outer = (2 * n).min(540);
        let slow = (6 * n).min(720);
        let (history_bars, detail) = match self {
            Slope => (n + 2 * lag - 1, format!("Aroon {n}; smoothing and slope lag both ceil(main / 3) = {lag}.")),
            Persistence | Renewal => (n + outer - 1, format!("Aroon or prior-extreme window {n}; outer mean window min(2 × main, 540) = {outer}.")),
            Efficiency => (n + outer, format!("Aroon {n}; efficiency window min(2 × main, 540) = {outer}.")),
            Breakout => (n, format!("Prior-extreme window and ATR both {n}.")),
            Spread | Agreement => (slow, format!("Fast Aroon {n}; slow Aroon min(6 × main, 720) = {slow}.")),
            PriceEfficiency => (n, format!("Aroon and price efficiency both {n}.")),
            _ => (n, format!("Aroon {n} plus a base observation, using latest tied extremes.")),
        };
        WindowVariant {
            n,
            history_bars,
            detail,
        }
    }
}

pub(super) fn register(factors: &mut Vec<Box<dyn Factor>>) {
    for (offset, (signal, alias, description)) in SIGNALS.into_iter().enumerate() {
        let id = format!("yq_{:03}", FIRST_ID + offset);
        let template = FactorSpec {
            name: id.clone(),
            id,
            aliases: vec![alias.to_owned()],
            asset_class: AssetClass::Future,
            frequency: Frequency::Minute1,
            version: "0.2.0".into(),
            tags: vec!["AROON".into()],
            description: description.into(),
            dependencies: Vec::new(),
            intraday_raw_dependencies: Vec::new(),
            lookback: Lookback::default(),
        };
        let variants = WINDOWS.into_iter().map(|n| signal.variant(n)).collect();
        windowed::register(
            factors,
            template,
            signal.fields(),
            variants,
            move |inputs, windows| {
                windows
                    .iter()
                    .map(|&n| evaluate(signal, n, inputs))
                    .collect()
            },
        );
    }
}

struct Extremes {
    up: f64,
    down: f64,
    high: f64,
    low: f64,
}

impl Extremes {
    fn oscillator(&self) -> f64 {
        self.up - self.down
    }

    fn location(&self, close: f64) -> f64 {
        let range = self.high - self.low;
        if range == 0.0 {
            0.0
        } else {
            2.0 * (close - self.low) / range - 1.0
        }
    }
}

fn extremes(high: &[Option<f64>], low: &[Option<f64>], period: usize) -> Option<Extremes> {
    let (mut high_value, mut low_value) = (high[0]?, low[0]?);
    let (mut high_index, mut low_index) = (0, 0);
    // Equal extremes use the latest bar. Indices run from t-N (0) to t (N).
    for (index, (&h, &l)) in high.iter().zip(low).enumerate().skip(1) {
        let (h, l) = (h?, l?);
        if h >= high_value {
            (high_value, high_index) = (h, index);
        }
        if l <= low_value {
            (low_value, low_index) = (l, index);
        }
    }
    Some(Extremes {
        up: high_index as f64 / period as f64,
        down: low_index as f64 / period as f64,
        high: high_value,
        low: low_value,
    })
}

fn rolling_aroon(
    high: &[Option<f64>],
    low: &[Option<f64>],
    period: usize,
    operation: impl Fn(usize, Extremes) -> Option<f64>,
) -> Vec<Option<f64>> {
    let mut output = vec![None; high.len()];
    for (offset, (h, l)) in high
        .windows(period + 1)
        .zip(low.windows(period + 1))
        .enumerate()
    {
        let index = offset + period;
        output[index] = extremes(h, l, period).and_then(|state| operation(index, state));
    }
    output
}

fn oscillator(high: &[Option<f64>], low: &[Option<f64>], period: usize) -> Vec<Option<f64>> {
    rolling_aroon(high, low, period, |_, state| Some(state.oscillator()))
}

fn previous_breaks(
    high: &[Option<f64>],
    low: &[Option<f64>],
    n: usize,
) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
    let previous_high = ts_delay(&ts_max(high, n, n), 1);
    let previous_low = ts_delay(&ts_min(low, n, n), 1);
    let up = high
        .iter()
        .zip(previous_high)
        .map(|(&h, prior)| Some((h? - prior?).max(0.0)))
        .collect();
    let down = low
        .iter()
        .zip(previous_low)
        .map(|(&l, prior)| Some((prior? - l?).max(0.0)))
        .collect();
    (up, down)
}

fn combine(
    left: &[Option<f64>],
    right: &[Option<f64>],
    operation: impl Fn(f64, f64) -> f64,
) -> Vec<Option<f64>> {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| Some(operation(a?, b?)))
        .collect()
}

fn evaluate(signal: Signal, n: usize, inputs: &[Vec<Option<f64>>]) -> Vec<Option<f64>> {
    let lag = n.div_ceil(3);
    let outer = (2 * n).min(540);
    let slow = (6 * n).min(720);
    let (high, low) = (&inputs[0], &inputs[1]);
    match signal {
        Oscillator => oscillator(high, low, n),
        Clarity => rolling_aroon(high, low, n, |_, state| {
            Some(state.oscillator() * (1.0 - state.up.min(state.down)))
        }),
        Slope => ts_diff(&rolling_ema(&oscillator(high, low, n), lag), lag)
            .into_iter()
            .map(|value| value.map(|d| d / lag as f64))
            .collect(),
        Persistence => ts_mean(&oscillator(high, low, n), outer, outer),
        Efficiency => {
            let osc = oscillator(high, low, n);
            combine(
                &ts_diff(&osc, outer),
                &efficiency_ratio(&osc, outer),
                |d, er| d.signum() * er,
            )
        }
        Renewal => {
            let (up, down) = previous_breaks(high, low, n);
            let events = combine(&up, &down, |u, d| {
                f64::from(u8::from(u > 0.0)) - f64::from(u8::from(d > 0.0))
            });
            ts_mean(&events, outer, outer)
        }
        Breakout => {
            let (up, down) = previous_breaks(high, low, n);
            let ranges = atr(&inputs[2], high, low, n);
            up.into_iter()
                .zip(down)
                .zip(ranges)
                .map(|((u, d), atr)| {
                    let change = u? - d?;
                    with_atr(atr, |atr| Some((change / atr).tanh()))
                })
                .collect()
        }
        Spread | Agreement => combine(
            &oscillator(high, low, n),
            &oscillator(high, low, slow),
            |fast, slow| match signal {
                Spread => (fast - slow) / 2.0,
                _ => slow * (1.0 + slow * fast) / 2.0,
            },
        ),
        PriceEfficiency => combine(
            &oscillator(high, low, n),
            &efficiency_ratio(&inputs[2], n),
            |o, er| o * er,
        ),
        Location | Pullback => rolling_aroon(high, low, n, |index, state| {
            let o = state.oscillator();
            let q = state.location(inputs[2][index]?);
            Some(match signal {
                Location => o * (1.0 + o * q) / 2.0,
                _ => o * (-o * q).max(0.0),
            })
        }),
    }
}
