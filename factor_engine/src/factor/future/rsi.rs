use super::windowed::{self, WindowVariant, WINDOWS};
use crate::core::{AssetClass, FactorSpec, Frequency, Lookback};
use crate::factor::future::minute_input::{FutureMinuteField, FutureMinuteField::Raw};
use crate::factor::future::rolling::{atr, rolling_ema, rolling_exponential_mean, with_atr};
use crate::factor::future::trend::efficiency_ratio;
use crate::factor::Factor;
use crate::operators::{ts_diff, ts_mean, ts_std_dev};

const FIRST_ID: usize = 22;
const TAU: f64 = 8.0;
const EPSILON: f64 = 1e-8;

#[derive(Clone, Copy)]
enum Signal {
    Level,
    Slope,
    Acceleration,
    Spread,
    Residual,
    Shock,
    ZScore,
    Persistence,
    Efficiency,
    Extreme,
    Boundary,
    Recovery,
    Agreement,
    Pullback,
    Divergence,
    PriceEfficiency,
}

use Signal::*;

const SIGNALS: [(Signal, &str, &str); 16] = [
    (
        Level,
        "rsi_level",
        "Centered finite-window Wilder RSI scaled to [-1, 1].",
    ),
    (Slope, "rsi_slope", "Lagged change in RSI scaled by 50."),
    (
        Acceleration,
        "rsi_acceleration",
        "Second lagged difference of RSI scaled by 50.",
    ),
    (Spread, "rsi_spread", "Fast minus slow RSI scaled by 50."),
    (
        Residual,
        "rsi_residual",
        "RSI less its finite-window EMA, scaled by 50.",
    ),
    (
        Shock,
        "rsi_shock",
        "One-bar RSI change divided by its rolling standard deviation plus epsilon.",
    ),
    (ZScore, "rsi_zscore", "Rolling z-score of RSI."),
    (
        Persistence,
        "rsi_persistence",
        "Rolling mean of centered RSI.",
    ),
    (
        Efficiency,
        "rsi_efficiency",
        "Signed net RSI change divided by cumulative absolute change.",
    ),
    (
        Extreme,
        "rsi_extreme",
        "Signed RSI excursion outside 30/70 with tanh saturation.",
    ),
    (
        Boundary,
        "rsi_boundary",
        "Difference of exponential proximity to RSI 70 and 30.",
    ),
    (
        Recovery,
        "rsi_recovery",
        "Lagged RSI recovery weighted by oversold and overbought proximity.",
    ),
    (
        Agreement,
        "rsi_agreement",
        "Average centered fast and slow RSI discounted by their disagreement.",
    ),
    (
        Pullback,
        "rsi_pullback",
        "Slow RSI strength weighted by opposing fast RSI.",
    ),
    (
        Divergence,
        "rsi_divergence",
        "Opposing changes in close and RSI scaled by ATR and RSI points.",
    ),
    (
        PriceEfficiency,
        "rsi_price_efficiency",
        "Centered RSI weighted by unsigned Kaufman price efficiency.",
    ),
];

impl Signal {
    fn fields(self) -> &'static [FutureMinuteField] {
        match self {
            Divergence => &[Raw("close"), Raw("high"), Raw("low")],
            _ => &[Raw("close")],
        }
    }

    fn variant(self, n: usize) -> WindowVariant {
        let lag = n.div_ceil(3);
        let outer = (2 * n).min(540);
        let slow = (6 * n).min(720);
        let (history_bars, detail) = match self {
            Level | Extreme | Boundary => (n, format!("RSI period {n}.")),
            Slope | Recovery => (n + lag, format!("RSI {n}; lag ceil(main / 3) = {lag}.")),
            Divergence => (
                n + lag,
                format!("RSI and ATR {n}; price and RSI lag ceil(main / 3) = {lag}."),
            ),
            Acceleration => (
                n + 2 * lag,
                format!("RSI {n}; both differences lag ceil(main / 3) = {lag}."),
            ),
            Spread | Agreement | Pullback => (
                slow,
                format!("Fast RSI {n}; slow RSI min(6 × main, 720) = {slow}."),
            ),
            Residual => (n + lag - 1, format!("RSI {n}; EMA ceil(main / 3) = {lag}.")),
            Shock => (
                n + outer,
                format!(
                    "RSI {n}; scale window min(2 × main, 540) = {outer}; change lag fixed at 1."
                ),
            ),
            Efficiency => (
                n + outer,
                format!("RSI {n}; efficiency window min(2 × main, 540) = {outer}."),
            ),
            ZScore | Persistence => (
                n + outer - 1,
                format!("RSI {n}; outer rolling window min(2 × main, 540) = {outer}."),
            ),
            PriceEfficiency => (
                n.max(outer),
                format!("RSI {n}; price efficiency min(2 × main, 540) = {outer}."),
            ),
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
            tags: vec!["RSI".into()],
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

fn rolling_rsi(close: &[Option<f64>], period: usize) -> Vec<Option<f64>> {
    let changes = ts_diff(close, 1);
    let gains = changes
        .iter()
        .map(|change| change.map(positive))
        .collect::<Vec<_>>();
    let losses = changes
        .iter()
        .map(|change| change.map(|value| positive(-value)))
        .collect::<Vec<_>>();
    let decay = 1.0 - 1.0 / period as f64;
    let up = rolling_exponential_mean(&gains, period, decay);
    let down = rolling_exponential_mean(&losses, period, decay);
    combine(&up, &down, |up, down| {
        if up + down == 0.0 {
            50.0
        } else {
            100.0 * (up / (up + down))
        }
    })
}

fn positive(value: f64) -> f64 {
    value.max(0.0)
}

fn centered(value: f64) -> f64 {
    (value - 50.0) / 50.0
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn combine(
    left: &[Option<f64>],
    right: &[Option<f64>],
    operation: impl Fn(f64, f64) -> f64,
) -> Vec<Option<f64>> {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| Some(operation(a?, b?)).filter(|value| value.is_finite()))
        .collect()
}

fn map(values: &[Option<f64>], operation: impl Fn(f64) -> f64) -> Vec<Option<f64>> {
    values.iter().map(|value| value.map(&operation)).collect()
}

fn evaluate(signal: Signal, n: usize, inputs: &[Vec<Option<f64>>]) -> Vec<Option<f64>> {
    let lag = n.div_ceil(3);
    let outer = (2 * n).min(540);
    let slow = (6 * n).min(720);
    let close = &inputs[0];
    if matches!(signal, Spread | Agreement | Pullback) {
        return combine(
            &rolling_rsi(close, n),
            &rolling_rsi(close, slow),
            |fast, slow| match signal {
                Spread => (fast - slow) / 50.0,
                Agreement => {
                    let (fast, slow) = (centered(fast), centered(slow));
                    (fast + slow) / 2.0 * (1.0 - (fast - slow).abs() / 2.0)
                }
                Pullback => {
                    let long = ((slow - 50.0) / 15.0).tanh();
                    let short = ((fast - 50.0) / 15.0).tanh();
                    long * positive(-long * short)
                }
                _ => unreachable!(),
            },
        );
    }
    let rsi = rolling_rsi(close, n);
    match signal {
        Level => map(&rsi, centered),
        Slope => map(&ts_diff(&rsi, lag), |change| change / 50.0),
        Acceleration => map(&ts_diff(&ts_diff(&rsi, lag), lag), |change| change / 50.0),
        Residual => combine(&rsi, &rolling_ema(&rsi, lag), |r, ema| (r - ema) / 50.0),
        Shock => {
            let change = ts_diff(&rsi, 1);
            combine(&change, &ts_std_dev(&change, outer, outer), |d, sd| {
                d / (sd + EPSILON)
            })
        }
        ZScore => {
            let deviation = combine(&rsi, &ts_mean(&rsi, outer, outer), |r, mean| r - mean);
            combine(&deviation, &ts_std_dev(&rsi, outer, outer), |d, sd| {
                d / (sd + EPSILON)
            })
        }
        Persistence => ts_mean(&map(&rsi, centered), outer, outer),
        Efficiency => combine(
            &ts_diff(&rsi, outer),
            &efficiency_ratio(&rsi, outer),
            |d, er| d.signum() * er,
        ),
        Extreme => map(&rsi, |r| {
            ((positive(r - 70.0) - positive(30.0 - r)) / TAU).tanh()
        }),
        Boundary => map(&rsi, |r| {
            (-(r - 70.0).abs() / TAU).exp() - (-(r - 30.0).abs() / TAU).exp()
        }),
        Recovery => rsi
            .iter()
            .enumerate()
            .map(|(i, &current)| {
                let previous = rsi[i.checked_sub(lag)?]?;
                let recovery = ((current? - previous) / TAU).tanh();
                Some(
                    sigmoid((30.0 - previous) / TAU) * positive(recovery)
                        - sigmoid((previous - 70.0) / TAU) * positive(-recovery),
                )
            })
            .collect(),
        Divergence => {
            let price_change = ts_diff(close, lag);
            let price = price_change
                .iter()
                .zip(atr(close, &inputs[1], &inputs[2], n))
                .map(|(&change, atr)| {
                    let change = change?;
                    with_atr(atr, |atr| Some((change / (lag as f64 * atr)).tanh()))
                })
                .collect::<Vec<_>>();
            combine(&price, &ts_diff(&rsi, lag), |p, change| {
                let q = (change / TAU).tanh();
                positive(-p) * positive(q) - positive(p) * positive(-q)
            })
        }
        PriceEfficiency => combine(&rsi, &efficiency_ratio(close, outer), |r, er| {
            centered(r) * er
        }),
        Spread | Agreement | Pullback => unreachable!(),
    }
}
