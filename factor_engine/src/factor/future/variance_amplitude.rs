use super::windowed::{self, WindowVariant, WINDOWS};
use crate::core::{AssetClass, FactorSpec, Frequency, Lookback};
use crate::factor::future::minute_input::{
    future_minute_request, FutureMinuteField,
    FutureMinuteField::{ContractDiff, ContractLevel},
};
use crate::factor::future::multiscale_volatility::{
    divide, log_return, map, sample_std, zip, Series, Values,
};
use crate::factor::Factor;
use crate::operators::cross_sectional::cs_neutralize_regression::solve_linear_system;
use crate::operators::{ts_delay, ts_mean, ts_median, ts_sum};

const SHORT_VR: usize = 5;
const ARCH_LAGS: usize = 5;
const VOLUME_BASE: usize = 5;
const MAX_WINDOW: usize = WINDOWS[WINDOWS.len() - 1];

const CLOSE: &[FutureMinuteField] = &[ContractLevel("close")];
const CLOSE_OPEN: &[FutureMinuteField] = &[ContractLevel("close"), ContractLevel("open")];
const OHLC: &[FutureMinuteField] = &[
    ContractLevel("close"),
    ContractLevel("open"),
    ContractLevel("high"),
    ContractLevel("low"),
];
const OHLC_VOLUME: &[FutureMinuteField] =
    &[OHLC[0], OHLC[1], OHLC[2], OHLC[3], ContractLevel("vol")];
const OHLC_OI: &[FutureMinuteField] = &[OHLC[0], OHLC[1], OHLC[2], OHLC[3], ContractDiff("oi")];
const CLOSE_OPEN_VOLUME: &[FutureMinuteField] =
    &[CLOSE_OPEN[0], CLOSE_OPEN[1], ContractLevel("vol")];
const CLOSE_OPEN_OI: &[FutureMinuteField] = &[CLOSE_OPEN[0], CLOSE_OPEN[1], ContractDiff("oi")];
const OHLC_VOLUME_OI: &[FutureMinuteField] = &[
    OHLC[0],
    OHLC[1],
    OHLC[2],
    OHLC[3],
    ContractLevel("vol"),
    ContractDiff("oi"),
];

const FACTORS: [(&str, &str); 12] = [
    ("vr_v01_robust_direction_switch", "Candle-body direction weighted by the heteroskedasticity-robust variance ratio statistic."),
    ("vr_v02_multihorizon_divergence", "Candle-body direction weighted by opposite signs in short and long robust variance ratio statistics."),
    ("vr_v03_positive_negative_asymmetry", "Log variance ratio difference between positive and negative return magnitudes."),
    ("vr_v04_volume_conditioned_premium", "Candle-body direction weighted by the variance ratio premium of volume-weighted returns."),
    ("vr_v05_open_interest_conditioned_premium", "Candle-body direction weighted by the variance ratio premium of returns weighted by positive changes in open interest."),
    ("vr_v06_arch_closing_direction", "Close location within the candle multiplied by ARCH LM strength from a lagged regression."),
    ("amp_a01_open_anchored_asymmetry", "Normalized imbalance of squared log amplitudes above and below the candle open."),
    ("amp_a02_volume_wick_rejection", "Normalized lower versus upper wick energy, weighted by relative volume capped at three."),
    ("amp_a03_volume_adjusted_range_impact", "Candle-body direction weighted by expansion in log range divided by the square root of relative volume."),
    ("amp_a04_oi_weighted_range_pressure", "Normalized imbalance of open-anchored amplitudes weighted by positive changes in the same contract's open interest."),
    ("amp_a05_rogers_satchell_disagreement", "Candle-body direction weighted by the normalized difference between squared body return and Rogers–Satchell variance."),
    ("amp_a06_participation_range_compression", "Candle-body direction weighted by relative volume, the fraction of volume that adds open interest, and compressed price range."),
];

fn fields(index: usize) -> &'static [FutureMinuteField] {
    match index {
        0 | 1 => CLOSE_OPEN,
        2 => CLOSE,
        3 => CLOSE_OPEN_VOLUME,
        4 => CLOSE_OPEN_OI,
        5 | 6 | 10 => OHLC,
        7 | 8 => OHLC_VOLUME,
        9 => OHLC_OI,
        11 => OHLC_VOLUME_OI,
        _ => unreachable!("variance or amplitude factor index"),
    }
}

pub(super) fn register(factors: &mut Vec<Box<dyn Factor>>) {
    for (index, &(alias, description)) in FACTORS.iter().enumerate() {
        let id = format!("yq_{:03}", 100 + index);
        let fields = fields(index);
        let template = FactorSpec {
            name: id.clone(),
            id,
            aliases: vec![alias.into()],
            asset_class: AssetClass::Future,
            frequency: Frequency::Minute1,
            version: "1.0.0".into(),
            tags: vec![match index {
                0..=4 => "variance_ratio",
                5 => "ARCH",
                _ => "amplitude",
            }
            .into()],
            description: description.into(),
            dependencies: vec![future_minute_request(fields)],
            intraday_raw_dependencies: Vec::new(),
            lookback: Lookback::default(),
        };
        let variants = WINDOWS.into_iter().map(|n| variant(index, n)).collect();
        windowed::register(
            factors,
            template,
            fields,
            variants,
            move |inputs, windows| {
                windows
                    .iter()
                    .map(|&n| evaluate(index, n, inputs))
                    .collect()
            },
        );
    }
}

fn short_order(n: usize) -> usize {
    (n / 3).clamp(2, SHORT_VR)
}

fn long_order(n: usize) -> usize {
    n.div_ceil(2).clamp(short_order(n) + 1, 15).min(n - 1)
}

fn arch_lags(n: usize) -> usize {
    ARCH_LAGS.min((n - 2) / 2)
}

fn variant(index: usize, n: usize) -> WindowVariant {
    let short = short_order(n);
    let direction = format!("Candle direction uses a prior {n}-bar return scale.");
    let volume = format!("Relative volume uses the prior {VOLUME_BASE} bars.");
    let (history_bars, detail) = match index {
        0 => (n + 1, format!("Variance-ratio sample {n}, order clamp(floor(n/3), 2, 5) = {short}. {direction}")),
        1 => (n + 1, format!("Variance-ratio sample {n}; short order {short}, long order ceil(n/2) bounded by short+1, 15, and n-1 = {}. {direction}", long_order(n))),
        2 => (n, format!("Both positive and negative variance ratios use {n} returns and order {short}.")),
        3 => (n + 2 * VOLUME_BASE + 1, format!("Variance-ratio sample {n}, order {short}; log relative volume is scaled by its prior {VOLUME_BASE}-bar median. {volume} {direction}")),
        4 => (n + VOLUME_BASE + 1, format!("Variance-ratio sample {n}, order {short}; OI changes use a prior {VOLUME_BASE}-bar mean absolute scale. {direction}")),
        5 => (n, format!("ARCH regression uses {n} returns and min(5, floor((n-2)/2)) = {} lags.", arch_lags(n))),
        6 => (n - 1, format!("Both open-anchored amplitude sums use {n} bars.")),
        7 => (n + VOLUME_BASE - 1, format!("Both wick energy sums use {n} bars. {volume}")),
        8 => (n + VOLUME_BASE + 1, format!("The adjusted range median uses the prior {n} bars. {volume} {direction}")),
        9 => (n, format!("Both OI-weighted amplitude sums use {n} bars.")),
        10 => (n + 1, format!("Rogers–Satchell variance and body variance use the current candle. {direction}")),
        11 => (n + 1, format!("The range reference uses the prior {n} bars; volume and OI participation are evaluated on the current bar. {volume} {direction}")),
        _ => unreachable!("variance or amplitude factor index"),
    };
    WindowVariant {
        n,
        history_bars,
        detail,
    }
}

fn with_windows(values: &Values, n: usize, f: impl Fn(&[f64]) -> Option<f64>) -> Series {
    let mut output = vec![None; values.len()];
    if let Some(tail) = output.get_mut(n - 1..) {
        for (result, window) in tail.iter_mut().zip(values.windows(n)) {
            let mut sample = [0.0; MAX_WINDOW];
            let sample = &mut sample[..n];
            if window.iter().zip(sample.iter_mut()).all(|(value, slot)| {
                value.is_some_and(|v| {
                    *slot = v;
                    v.is_finite()
                })
            }) {
                *result = f(sample).filter(|value| value.is_finite());
            }
        }
    }
    output
}

fn previous_median(values: &Values, n: usize) -> Series {
    ts_delay(&ts_median(values, n, n), 1)
}

fn previous_mean(values: &Values, n: usize) -> Series {
    ts_delay(&ts_mean(values, n, n), 1)
}

pub(super) fn relative_volume(volume: &Values) -> Series {
    let volume = volume
        .iter()
        .map(|v| v.filter(|x| *x >= 0.0))
        .collect::<Series>();
    zip(&volume, &previous_mean(&volume, VOLUME_BASE), divide)
}

fn ratio_stats(sample: &[f64], q: usize, robust: bool) -> Option<f64> {
    let n = sample.len();
    let mean = sample.iter().sum::<f64>() / n as f64;
    let total_sq = sample.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    if total_sq <= 0.0 {
        return None;
    }
    let mut sum = sample[..q].iter().sum::<f64>() - q as f64 * mean;
    let mut squares = sum * sum;
    for i in q..n {
        sum += sample[i] - sample[i - q];
        squares += sum * sum;
    }
    let normalization = (q * (n - q + 1)) as f64 * (1.0 - q as f64 / n as f64);
    let ratio = (squares / normalization) / (total_sq / (n - 1) as f64);
    if !robust {
        return Some(ratio);
    }
    let mut leverage = [0.0; MAX_WINDOW];
    for (slot, value) in leverage.iter_mut().zip(sample) {
        *slot = (value - mean).powi(2) / total_sq;
    }
    let theta = (1..q)
        .map(|lag| {
            let paired = leverage[lag..n]
                .iter()
                .zip(&leverage[..n - lag])
                .map(|(a, b)| a * b)
                .sum::<f64>();
            4.0 * (1.0 - lag as f64 / q as f64).powi(2) * n as f64 * paired
        })
        .sum::<f64>();
    divide((n as f64).sqrt() * (ratio - 1.0), theta.sqrt())
}

fn variance_ratio(values: &Values, n: usize, q: usize) -> Series {
    with_windows(values, n, |sample| ratio_stats(sample, q, false))
}

fn robust_vr_z(values: &Values, n: usize, q: usize) -> Series {
    with_windows(values, n, |sample| ratio_stats(sample, q, true))
}

fn arch_lm(returns: &[f64]) -> Option<f64> {
    let n = returns.len();
    let lags = arch_lags(n);
    let mean = returns.iter().sum::<f64>() / n as f64;
    let mut squared = [0.0; MAX_WINDOW];
    let squared = &mut squared[..n];
    for (slot, value) in squared.iter_mut().zip(returns) {
        *slot = (value - mean).powi(2);
    }
    // OLS R² is unchanged by scaling all squared residuals. Use a common
    // scale so very small minute returns do not cause spurious zero pivots.
    let scale = squared.iter().copied().fold(0.0, f64::max);
    if scale == 0.0 {
        return None;
    }
    squared.iter_mut().for_each(|value| *value /= scale);
    let columns = lags + 1;
    let count = n - lags;
    let mut xtx = vec![vec![0.0; columns]; columns];
    let mut xty = vec![0.0; columns];
    let mut y_sum = 0.0;
    let mut y_sq = 0.0;
    for window in squared.windows(columns) {
        let (lagged, target) = window.split_at(lags);
        let mut row = [1.0; ARCH_LAGS + 1];
        row[1..columns].copy_from_slice(lagged);
        let y = target[0];
        y_sum += y;
        y_sq += y * y;
        for i in 0..columns {
            xty[i] += row[i] * y;
            for j in 0..columns {
                xtx[i][j] += row[i] * row[j];
            }
        }
    }
    let coefficients = solve_linear_system(xtx, xty.clone())?;
    let explained = coefficients
        .iter()
        .zip(xty)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let centered_mean = y_sum * y_sum / count as f64;
    let r2 = divide(explained - centered_mean, y_sq - centered_mean)?;
    Some(count as f64 * r2.clamp(0.0, 1.0))
}

fn evaluate(index: usize, n: usize, inputs: &[Series]) -> Series {
    if index >= 6 {
        return amplitude(index - 6, n, inputs);
    }
    let close = &inputs[0];
    let returns = zip(close, &ts_delay(close, 1), log_return);
    let positive = |v: f64| v.max(0.0).tanh();
    if index == 2 {
        let up = variance_ratio(&map(&returns, |r| r.max(0.0)), n, short_order(n));
        let down = variance_ratio(&map(&returns, |r| (-r).max(0.0)), n, short_order(n));
        return zip(&up, &down, |up, down| log_return(up, down).map(f64::tanh));
    }
    if index == 5 {
        let lm = with_windows(&returns, n, arch_lm);
        return (0..close.len())
            .map(|i| {
                let (c, h, l) = (close[i]?, inputs[2][i]?, inputs[3][i]?);
                if !(l > 0.0 && l <= c && c <= h) {
                    return None;
                }
                let clv = divide((c - l) - (h - c), h - l)?;
                Some(clv * -(-lm[i]? / 5.0).exp_m1())
            })
            .collect();
    }
    let direction = direction(close, &inputs[1], &returns, n);
    let score = match index {
        0 => map(&robust_vr_z(&returns, n, short_order(n)), f64::tanh),
        1 => {
            zip(
                &robust_vr_z(&returns, n, short_order(n)),
                &robust_vr_z(&returns, n, long_order(n)),
                |s, l| Some(positive(s) * positive(-l) - positive(-s) * positive(l)),
            )
        }
        3 | 4 => {
            let weights = if index == 3 {
                let log_volume = map(&relative_volume(&inputs[2]), f64::ln_1p);
                zip(&log_volume, &previous_median(&log_volume, 5), divide)
            } else {
                let change = &inputs[2];
                zip(
                    change,
                    &previous_mean(&map(change, f64::abs), 5),
                    |change, scale| divide(change.max(0.0), scale).map(f64::tanh),
                )
            };
            let adjusted = zip(&returns, &weights, |r, w| Some(r * w));
            zip(
                &variance_ratio(&adjusted, n, short_order(n)),
                &variance_ratio(&returns, n, short_order(n)),
                |a, b| Some((a - b).tanh()),
            )
        }
        _ => unreachable!(),
    };
    zip(&direction, &score, |d, s| Some(d * s))
}

fn direction(close: &Values, open: &Values, returns: &Values, n: usize) -> Series {
    zip(
        &zip(close, open, log_return),
        &ts_delay(&sample_std(returns, n), 1),
        |body, scale| divide(body, scale).map(f64::tanh),
    )
}

struct Candle {
    upper: f64,
    lower: f64,
    body: f64,
}

fn amplitude(index: usize, n: usize, inputs: &[Series]) -> Series {
    let (close, open, high, low) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3]);
    let candle = (0..close.len())
        .map(|i| {
            let (c, o, h, l) = (close[i]?, open[i]?, high[i]?, low[i]?);
            if l > o.min(c) || h < o.max(c) {
                return None;
            }
            Some(Candle {
                upper: log_return(h, o)?,
                lower: log_return(o, l)?,
                body: log_return(c, o)?,
            })
        })
        .collect::<Vec<_>>();
    let part = |f: fn(&Candle) -> f64| candle.iter().map(|c| c.as_ref().map(f)).collect::<Series>();
    let relative = || relative_volume(&inputs[4]);
    let imbalance = |up: &Values, down: &Values, width| {
        zip(
            &ts_sum(up, width, width),
            &ts_sum(down, width, width),
            |u, d| divide(u - d, u + d),
        )
    };
    match index {
        0 => return imbalance(&part(|c| c.upper.powi(2)), &part(|c| c.lower.powi(2)), n),
        1 => {
            let volume = relative();
            let weight = |wick: &Values| zip(wick, &volume, |w, v| Some(v.min(3.0) * w.powi(2)));
            let upper = weight(&part(|c| c.upper - c.body.max(0.0)));
            let lower = weight(&part(|c| c.lower + c.body.min(0.0)));
            return imbalance(&lower, &upper, n);
        }
        3 => {
            let weight =
                |amplitude: &Values| zip(amplitude, &inputs[4], |a, oi| Some(oi.max(0.0) * a));
            return imbalance(&weight(&part(|c| c.upper)), &weight(&part(|c| c.lower)), n);
        }
        _ => {}
    }
    let range = part(|c| c.upper + c.lower);
    let returns = zip(close, &ts_delay(close, 1), log_return);
    let direction = direction(close, open, &returns, n);
    let score = match index {
        2 => {
            let adjusted = zip(&range, &relative(), |a, v| divide(a, v.sqrt()));
            zip(&adjusted, &previous_median(&adjusted, n), |a, base| {
                if a == 0.0 && base > 0.0 {
                    Some(0.0)
                } else {
                    log_return(a, base).map(|change| change.max(0.0).tanh())
                }
            })
        }
        4 => candle
            .iter()
            .map(|c| {
                let c = c.as_ref()?;
                let body_sq = c.body.powi(2);
                let rs = c.upper * (c.upper - c.body) + c.lower * (c.lower + c.body);
                divide(body_sq - rs, body_sq + rs)
            })
            .collect(),
        5 => {
            let participation = zip(&inputs[5], &inputs[4], |oi, volume| {
                divide(oi.max(0.0), volume)
            });
            let compression = zip(&range, &previous_median(&range, n), |a, base| {
                divide(a, base).map(|x| (-x).exp())
            });
            let volume = map(&relative(), f64::ln);
            let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
            (0..close.len())
                .map(|i| {
                    Some(sigmoid(volume[i]?) * sigmoid(participation[i]? - 0.1) * compression[i]?)
                })
                .collect()
        }
        _ => unreachable!(),
    };
    zip(&direction, &score, |d, s| Some(d * s))
}
