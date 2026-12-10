use super::windowed::{self, WindowVariant, WINDOWS};
use crate::core::{AssetClass, FactorSpec, Frequency, Lookback};
use crate::factor::future::minute_input::{
    FutureMinuteField,
    FutureMinuteField::{ContractDiff, Raw},
};
use crate::factor::future::rolling::{atr, rolling_ema, with_atr};
use crate::factor::Factor;
use crate::operators::{ts_mean, ts_pctchg, ts_sum, ts_zscore};

#[derive(Clone, Copy)]
enum Average {
    Ema,
    Trima,
    Dema,
}

#[derive(Clone, Copy)]
enum Signal {
    MaRatio(usize, usize),
    CloseMa(usize),
    Return(usize),
    AtrSpread(Average, usize, usize),
    EmaZscore(usize),
    VolumeEmaRatio(usize, usize),
    InterestEmaRatio(usize, usize),
    VolumeInterestMean(usize),
    VolumeNetInterest(usize),
}

use Average::{Dema, Ema, Trima};
use Signal::*;

const EMA_ZSCORE_WINDOW: usize = 30;

const FORMULAS: [(usize, &str, Signal, &str, &str); 11] = [
    (
        1,
        "ma",
        MaRatio(0, 0),
        "MA",
        "Symmetric relative spread of fast and slow simple moving averages of close.",
    ),
    (
        2,
        "close_ma",
        CloseMa(0),
        "MA",
        "Symmetric relative spread of the current close and its moving average.",
    ),
    (
        3,
        "close_return",
        Return(0),
        "momentum",
        "Close-to-close return over the main window.",
    ),
    (
        4,
        "ema_atr_spread",
        AtrSpread(Ema, 0, 0),
        "MA",
        "Fast minus slow finite-window close EMA scaled by slow-window ATR.",
    ),
    (
        5,
        "ema_zscore",
        EmaZscore(0),
        "MA",
        "Rolling z-score of the finite-window close EMA.",
    ),
    (
        6,
        "trima_atr_spread",
        AtrSpread(Trima, 0, 0),
        "MA",
        "Fast minus slow triangular moving average scaled by slow-window ATR.",
    ),
    (
        7,
        "dema_atr_spread",
        AtrSpread(Dema, 0, 0),
        "MA",
        "Fast minus slow finite-window double EMA scaled by slow-window ATR.",
    ),
    (
        8,
        "volume_ema_ratio",
        VolumeEmaRatio(0, 0),
        "volume",
        "Symmetric relative spread of fast and slow volume EMAs.",
    ),
    (
        9,
        "oi_ema_ratio",
        InterestEmaRatio(0, 0),
        "open_interest",
        "Signed symmetric spread of fast and slow EMAs of same-contract open-interest changes.",
    ),
    (
        10,
        "volume_oi_mean",
        VolumeInterestMean(0),
        "volume_open_interest",
        "Rolling mean of volume divided by open interest.",
    ),
    (
        11,
        "volume_net_oi",
        VolumeNetInterest(0),
        "volume_open_interest",
        "Total volume divided by signed net open-interest change over the same window.",
    ),
];

impl Signal {
    fn parameters(self, n: usize) -> Self {
        let slow = if n == 5 { 3 * n } else { 2 * n };
        match self {
            MaRatio(..) => MaRatio(n, slow),
            CloseMa(_) => CloseMa(n),
            Return(_) => Return(n),
            AtrSpread(Dema, ..) => AtrSpread(Dema, n, slow.min(450)),
            AtrSpread(kind, ..) => AtrSpread(kind, n, slow),
            EmaZscore(_) => EmaZscore(n),
            VolumeEmaRatio(..) => VolumeEmaRatio(n, slow),
            InterestEmaRatio(..) => InterestEmaRatio(n, slow),
            VolumeInterestMean(_) => VolumeInterestMean(n),
            VolumeNetInterest(_) => VolumeNetInterest(n),
        }
    }

    fn fields(self) -> &'static [FutureMinuteField] {
        match self {
            MaRatio(..) | CloseMa(_) | Return(_) | EmaZscore(_) => &[Raw("close")],
            AtrSpread(..) => &[Raw("close"), Raw("high"), Raw("low")],
            VolumeEmaRatio(..) => &[Raw("vol")],
            InterestEmaRatio(..) => &[ContractDiff("oi")],
            VolumeInterestMean(_) => &[Raw("vol"), Raw("oi")],
            VolumeNetInterest(_) => &[Raw("vol"), ContractDiff("oi")],
        }
    }

    fn window_detail(self) -> (usize, String) {
        let pair_rule = "Slow = 3 × main at 5, otherwise 2 × main";
        match self {
            MaRatio(fast, slow) | VolumeEmaRatio(fast, slow) =>
                (slow - 1, format!("{pair_rule}: fast {fast}, slow {slow} bars.")),
            InterestEmaRatio(fast, slow) =>
                (slow, format!("{pair_rule}: fast {fast}, slow {slow} bars; same-contract OI difference needs an anchor.")),
            AtrSpread(Dema, fast, slow) =>
                (2 * slow - 2, format!("{pair_rule}, capped at 450 for nested DEMA: fast {fast}, slow {slow}, ATR {slow} bars.")),
            AtrSpread(_, fast, slow) =>
                (slow, format!("{pair_rule}: fast {fast}, slow {slow}, ATR {slow} bars.")),
            EmaZscore(n) =>
                (n + EMA_ZSCORE_WINDOW - 2, format!("EMA {n} bars; fixed z-score window {EMA_ZSCORE_WINDOW}.")),
            CloseMa(n) | VolumeInterestMean(n) => (n - 1, format!("Primary rolling window {n} bars.")),
            Return(n) => (n, format!("Close lag {n}; one base quote plus {n} return steps.")),
            VolumeNetInterest(n) => (n, format!("Volume and OI-change aggregation {n} bars; same-contract OI anchor.")),
        }
    }
}

pub(super) fn register(factors: &mut Vec<Box<dyn Factor>>) {
    for (number, alias, formula, tag, description) in FORMULAS {
        let variants = WINDOWS
            .into_iter()
            .map(|n| {
                let (history_bars, detail) = formula.parameters(n).window_detail();
                WindowVariant {
                    n,
                    history_bars,
                    detail,
                }
            })
            .collect();
        let id = format!("yq_{number:03}");
        let template = FactorSpec {
            name: id.clone(),
            id,
            aliases: vec![alias.to_owned()],
            asset_class: AssetClass::Future,
            frequency: Frequency::Minute1,
            version: "0.2.0".into(),
            tags: vec![tag.to_owned()],
            description: description.to_owned(),
            dependencies: Vec::new(),
            intraday_raw_dependencies: Vec::new(),
            lookback: Lookback::default(),
        };
        windowed::register(
            factors,
            template,
            formula.fields(),
            variants,
            move |inputs, windows| {
                windows
                    .iter()
                    .map(|&n| compute_signal(formula.parameters(n), inputs))
                    .collect()
            },
        );
    }
}

fn compute_signal(signal: Signal, inputs: &[Vec<Option<f64>>]) -> Vec<Option<f64>> {
    let first = &inputs[0];
    match signal {
        MaRatio(fast, slow) => combine(
            &ts_mean(first, fast, fast),
            &ts_mean(first, slow, slow),
            symmetric,
        ),
        CloseMa(window) => combine(first, &ts_mean(first, window, window), symmetric),
        Return(window) => ts_pctchg(first, window),
        AtrSpread(kind, fast, slow) => {
            let spread = combine(
                &smooth(first, fast, kind),
                &smooth(first, slow, kind),
                |a, b| Some(a - b),
            );
            spread
                .into_iter()
                .zip(atr(first, &inputs[1], &inputs[2], slow))
                .map(|(spread, range)| with_atr(range, |range| Some(spread? / range)))
                .collect()
        }
        EmaZscore(window) => ts_zscore(
            &rolling_ema(first, window),
            EMA_ZSCORE_WINDOW,
            EMA_ZSCORE_WINDOW,
        ),
        VolumeEmaRatio(fast, slow) => combine(
            &rolling_ema(first, fast),
            &rolling_ema(first, slow),
            symmetric,
        ),
        InterestEmaRatio(fast, slow) => combine(
            &rolling_ema(first, fast),
            &rolling_ema(first, slow),
            signed_symmetric,
        ),
        VolumeInterestMean(window) => ts_mean(&combine(first, &inputs[1], divide), window, window),
        VolumeNetInterest(window) => combine(
            &ts_sum(first, window, window),
            &ts_sum(&inputs[1], window, window),
            divide,
        ),
    }
}

fn combine(
    left: &[Option<f64>],
    right: &[Option<f64>],
    operation: impl Fn(f64, f64) -> Option<f64>,
) -> Vec<Option<f64>> {
    left.iter()
        .zip(right)
        .map(|(&left, &right)| operation(left?, right?).filter(|value| value.is_finite()))
        .collect()
}

fn divide(a: f64, b: f64) -> Option<f64> {
    (b != 0.0).then(|| a / b)
}

fn symmetric(a: f64, b: f64) -> Option<f64> {
    (a > 0.0 && b > 0.0).then(|| (a - b) / a.min(b))
}

fn signed_symmetric(a: f64, b: f64) -> Option<f64> {
    Some(if b == 0.0 {
        if a == 0.0 {
            0.0
        } else {
            1.0
        }
    } else if a == 0.0 {
        -b.signum()
    } else {
        (a - b) / a.abs().min(b.abs())
    })
}

fn smooth(values: &[Option<f64>], window: usize, kind: Average) -> Vec<Option<f64>> {
    match kind {
        Ema => rolling_ema(values, window),
        Trima => {
            let first = window.div_ceil(2);
            let second = window / 2 + 1;
            ts_mean(&ts_mean(values, first, first), second, second)
        }
        Dema => {
            let ema = rolling_ema(values, window);
            combine(&ema, &rolling_ema(&ema, window), |a, b| Some(2.0 * a - b))
        }
    }
}
