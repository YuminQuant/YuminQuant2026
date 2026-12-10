use super::windowed::{self, WindowVariant, WINDOWS};
use crate::core::{AssetClass, FactorSpec, Frequency, Lookback};
use crate::factor::future::minute_input::{
    FutureMinuteField,
    FutureMinuteField::{ContractDiff, Raw},
};
use crate::factor::future::rolling::{atr, rolling_ema, with_atr};
use crate::factor::Factor;
use crate::operators::{ts_delay, ts_max, ts_mean, ts_min, ts_pctchg, ts_std_dev, ts_sum};

#[derive(Clone, Copy)]
enum BandSignal {
    Sigmoid,
    Proximity,
    Breakout,
    UpperSlope,
    LowerSlope,
}

#[derive(Clone, Copy)]
enum Signal {
    KamaSpread(usize),
    SignedEfficiency(usize),
    Band(BandSignal, usize),
    PriorRange(usize),
    VolumeOiEfficiency(usize, usize),
    MacdMomentum(usize, usize, usize),
}

use BandSignal::*;
use Signal::*;

const FORMULAS: [(usize, &str, Signal, &str, &str); 10] = [
    (12, "kama_atr_spread", KamaSpread(0), "MA", "Finite-window KAMA minus EMA, scaled by ATR."),
    (13, "signed_efficiency", SignedEfficiency(0), "efficiency", "Signed Kaufman price efficiency."),
    (14, "band_sigmoid", Band(Sigmoid, 0), "MA", "Difference of sigmoid distances to upper and lower Bollinger bands."),
    (15, "band_proximity", Band(Proximity, 0), "MA", "Difference of exponential proximity to upper and lower Bollinger bands."),
    (16, "band_breakout", Band(Breakout, 0), "MA", "Difference of tanh upper and lower Bollinger breakout distances."),
    (17, "upper_band_slope", Band(UpperSlope, 0), "MA", "Upper-band proximity weighted by the ATR-scaled slope of the upper band."),
    (18, "lower_band_slope", Band(LowerSlope, 0), "MA", "Lower-band proximity weighted by the ATR-scaled slope of the lower band."),
    (19, "prior_range_position", PriorRange(0), "price_location", "Close position relative to the preceding high-low range, excluding the current bar."),
    (20, "volume_oi_efficiency", VolumeOiEfficiency(0, 0), "price_volume", "Kaufman efficiency weighted by price direction, volume ratio and directional open interest."),
    (21, "macd_momentum", MacdMomentum(0, 0, 0), "MACD", "ATR-scaled tanh MACD momentum with histogram confirmation."),
];
const OHLC: &[FutureMinuteField] = &[Raw("close"), Raw("high"), Raw("low")];
const CLOSE: &[FutureMinuteField] = &[Raw("close")];
const CLOSE_VOLUME_OI_CHANGE: &[FutureMinuteField] =
    &[Raw("close"), Raw("vol"), ContractDiff("oi")];

impl Signal {
    fn parameters(self, n: usize) -> Self {
        match self {
            KamaSpread(_) => KamaSpread(n),
            SignedEfficiency(_) => SignedEfficiency(n),
            Band(kind, _) => Band(kind, n),
            PriorRange(_) => PriorRange(n),
            VolumeOiEfficiency(..) => VolumeOiEfficiency(n, if n == 5 { 3 * n } else { 2 * n }),
            MacdMomentum(..) => MacdMomentum(n, 2 * n, n.div_ceil(3)),
        }
    }

    fn fields(self) -> &'static [FutureMinuteField] {
        match self {
            SignedEfficiency(_) => CLOSE,
            VolumeOiEfficiency(..) => CLOSE_VOLUME_OI_CHANGE,
            _ => OHLC,
        }
    }

    fn window_detail(self) -> (usize, String) {
        match self {
            KamaSpread(n) => (2 * n - 1, format!("KAMA seed and update stages each {n}; ER, EMA and ATR each {n} bars. KAMA fast/slow smoothing endpoints fixed at 2/30.")),
            SignedEfficiency(n) => (n, format!("Return lag and efficiency window both {n} bars.")),
            Band(UpperSlope | LowerSlope, n) => (2 * n - 1, format!("Bollinger statistics, ATR and band lag each {n} bars. Band width 1.5 population standard deviations.")),
            Band(_, n) => (n, format!("Bollinger statistics and ATR each {n} bars. Band width 1.5 population standard deviations.")),
            PriorRange(n) => (n, format!("The preceding {n} high-low observations, excluding the evaluation bar.")),
            VolumeOiEfficiency(fast, slow) => (slow, format!("Fast price and volume {fast}; slow ER, volume and OI {slow}. Slow = 3 × main at 5, otherwise 2 × main.")),
            MacdMomentum(fast, slow, signal) => (slow + signal - 2, format!("Fast EMA {fast}; slow EMA and ATR 2 × main = {slow}; signal EMA ceil(main / 3) = {signal}.")),
        }
    }

    fn evaluate(self, inputs: &[Vec<Option<f64>>]) -> Vec<Option<f64>> {
        let close = &inputs[0];
        match self {
            KamaSpread(n) => kama_spread(close, &inputs[1], &inputs[2], n),
            SignedEfficiency(n) => signed_efficiency(close, n),
            Band(kind, n) => BandInputs::new(close, &inputs[1], &inputs[2], n).evaluate(kind),
            PriorRange(n) => prior_range(close, &inputs[1], &inputs[2], n),
            VolumeOiEfficiency(fast, slow) => {
                volume_oi_efficiency(close, &inputs[1], &inputs[2], fast, slow)
            }
            MacdMomentum(fast, slow, signal) => {
                macd_momentum(close, &inputs[1], &inputs[2], fast, slow, signal)
            }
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
                    .map(|&n| formula.parameters(n).evaluate(inputs))
                    .collect()
            },
        );
    }
}

pub(super) fn efficiency_ratio(close: &[Option<f64>], n: usize) -> Vec<Option<f64>> {
    let mut output = vec![None; close.len()];
    if let Some(tail) = output.get_mut(n..) {
        for (slot, sample) in tail.iter_mut().zip(close.windows(n + 1)) {
            *slot = efficiency_window(sample);
        }
    }
    output
}

fn efficiency_window(sample: &[Option<f64>]) -> Option<f64> {
    let change = (sample[sample.len() - 1]? - sample[0]?).abs();
    let path = sample
        .windows(2)
        .try_fold(0.0, |sum, pair| Some(sum + (pair[1]? - pair[0]?).abs()))?;
    let value = if path == 0.0 { 0.0 } else { change / path };
    value.is_finite().then(|| value.min(1.0))
}

fn signed_efficiency(close: &[Option<f64>], n: usize) -> Vec<Option<f64>> {
    ts_pctchg(close, n)
        .into_iter()
        .zip(efficiency_ratio(close, n))
        .map(|(momentum, ratio)| Some(momentum?.signum() * ratio?))
        .collect()
}

fn volume_oi_efficiency(
    close: &[Option<f64>],
    volume: &[Option<f64>],
    oi_change: &[Option<f64>],
    fast: usize,
    slow: usize,
) -> Vec<Option<f64>> {
    let prior_close = ts_delay(close, fast);
    let fast_volume = ts_sum(volume, fast, fast);
    let slow_volume = ts_sum(volume, slow, slow);
    let oi_change = ts_sum(oi_change, slow, slow);
    let efficiency = efficiency_ratio(close, slow);

    (0..close.len())
        .map(|i| {
            let direction = sign(close[i]? - prior_close[i]?);
            let (fast_volume, slow_volume) = (fast_volume[i]?, slow_volume[i]?);
            let volume_sign = if slow_volume == 0.0 {
                0.0
            } else {
                sign(fast_volume / slow_volume)
            };
            let oi_sign = sign(direction * oi_change[i]?);
            Some(efficiency[i]? * direction * (1.0 + volume_sign + oi_sign))
        })
        .collect()
}

fn sign(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value.signum()
    }
}

fn rolling_kama(close: &[Option<f64>], n: usize) -> Vec<Option<f64>> {
    let mut output = vec![None; close.len()];
    let er = efficiency_ratio(close, n);
    if let Some(tail) = output.get_mut(2 * n - 1..) {
        for (start, (slot, sample)) in tail.iter_mut().zip(close.windows(2 * n)).enumerate() {
            // Reset to the mean of the first n closes, then apply n adaptive updates.
            let seed = sample[..n]
                .iter()
                .try_fold(0.0, |sum, value| Some(sum + (*value)?));
            let fast = 2.0 / 3.0;
            let slow = 2.0 / 31.0;
            *slot = seed.and_then(|seed| {
                sample[n..]
                    .iter()
                    .zip(&er[start + n..start + 2 * n])
                    .try_fold(seed / n as f64, |previous, (&value, &er)| {
                        let smoothing = (slow + er? * (fast - slow)).powi(2);
                        Some(previous + smoothing * (value? - previous))
                    })
                    .filter(|value| value.is_finite())
            });
        }
    }
    output
}

fn kama_spread(
    close: &[Option<f64>],
    high: &[Option<f64>],
    low: &[Option<f64>],
    n: usize,
) -> Vec<Option<f64>> {
    rolling_kama(close, n)
        .into_iter()
        .zip(rolling_ema(close, n))
        .zip(atr(close, high, low, n))
        .map(|((kama, ema), range)| with_atr(range, |range| Some((kama? - ema?) / range)))
        .collect()
}

fn macd_momentum(
    close: &[Option<f64>],
    high: &[Option<f64>],
    low: &[Option<f64>],
    fast: usize,
    slow: usize,
    signal: usize,
) -> Vec<Option<f64>> {
    let dif: Vec<_> = rolling_ema(close, fast)
        .into_iter()
        .zip(rolling_ema(close, slow))
        .map(|(fast, slow)| Some(fast? - slow?))
        .collect();
    let dea = rolling_ema(&dif, signal);

    dif.into_iter()
        .zip(dea)
        .zip(atr(close, high, low, slow))
        .map(|((dif, dea), range)| {
            with_atr(range, |range| {
                let dif = dif?;
                let momentum = (dif / range).tanh();
                let acceleration = ((dif - dea?) / range).tanh();
                Some(momentum * (1.0 + 0.5 * momentum * acceleration))
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Bands {
    upper: f64,
    lower: f64,
}

struct BandInputs<'a> {
    close: &'a [Option<f64>],
    bands: Vec<Option<Bands>>,
    atr: Vec<Option<f64>>,
    lag: usize,
}

impl<'a> BandInputs<'a> {
    fn new(close: &'a [Option<f64>], high: &[Option<f64>], low: &[Option<f64>], n: usize) -> Self {
        let bands = ts_mean(close, n, n)
            .into_iter()
            .zip(ts_std_dev(close, n, n))
            .map(|(mean, std)| {
                let (mean, width) = (mean?, 1.5 * std?);
                Some(Bands {
                    upper: mean + width,
                    lower: mean - width,
                })
            })
            .collect();
        Self {
            close,
            bands,
            atr: atr(close, high, low, n),
            lag: n,
        }
    }

    fn evaluate(&self, kind: BandSignal) -> Vec<Option<f64>> {
        (0..self.close.len())
            .map(|i| {
                with_atr(self.atr[i], |range| {
                    let Bands { upper, lower } = self.bands[i]?;
                    let close = self.close[i]?;
                    let upper_gap = (upper - close) / range;
                    let lower_gap = (close - lower) / range;
                    let previous = || i.checked_sub(self.lag).and_then(|i| self.bands[i]);
                    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
                    Some(match kind {
                        Sigmoid => sigmoid(upper_gap) - sigmoid(lower_gap),
                        Proximity => (-upper_gap.abs()).exp() - (-lower_gap.abs()).exp(),
                        Breakout => (-upper_gap).max(0.0).tanh() - (-lower_gap).max(0.0).tanh(),
                        UpperSlope => {
                            (-upper_gap.abs()).exp() * ((upper - previous()?.upper) / range).tanh()
                        }
                        LowerSlope => {
                            (-lower_gap.abs()).exp() * ((lower - previous()?.lower) / range).tanh()
                        }
                    })
                })
            })
            .collect()
    }
}

fn prior_range(
    close: &[Option<f64>],
    high: &[Option<f64>],
    low: &[Option<f64>],
    n: usize,
) -> Vec<Option<f64>> {
    let high = ts_delay(&ts_max(high, n, n), 1);
    let low = ts_delay(&ts_min(low, n, n), 1);
    close
        .iter()
        .zip(high)
        .zip(low)
        .map(|((&close, high), low)| {
            let (close, low) = (close?, low?);
            let range = high? - low;
            (range != 0.0)
                .then(|| (close - low) / range)
                .filter(|value| value.is_finite())
        })
        .collect()
}
