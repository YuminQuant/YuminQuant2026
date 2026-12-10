use crate::core::{AssetClass, FactorSpec, Frequency, Lookback};
use crate::factor::future::minute_input::{
    FutureMinuteField,
    FutureMinuteField::{ContinuousMinute, ContractDiff, ContractLevel},
};
use crate::factor::future::multiscale_volatility::{log_return, Series, Values};
use crate::factor::future::variance_timing::close_returns;
use crate::factor::Factor;

use super::windowed::{self, WindowVariant, WINDOWS};

const FIRST_ID: usize = 182;
const RECENT: usize = 5;
// One extra bar for differencing, a five-bar feature and the five-bar holdout.
const WARMUP_MARGIN: usize = 2 * RECENT + 1;

const CLOSE: FutureMinuteField = ContractLevel("close");
const OPEN: FutureMinuteField = ContractLevel("open");
const HIGH: FutureMinuteField = ContractLevel("high");
const LOW: FutureMinuteField = ContractLevel("low");
const VOL: FutureMinuteField = ContractLevel("vol");
const OI: FutureMinuteField = ContractLevel("oi");
const OI_CHANGE: FutureMinuteField = ContractDiff("oi");
const AMOUNT: FutureMinuteField = ContractLevel("amount");

const PRICE: &[FutureMinuteField] = &[CLOSE, ContinuousMinute];
const CANDLE: &[FutureMinuteField] = &[CLOSE, ContinuousMinute, OPEN, HIGH, LOW];
const BODY: &[FutureMinuteField] = &[CLOSE, ContinuousMinute, OPEN];
const VOLUME: &[FutureMinuteField] = &[CLOSE, ContinuousMinute, OPEN, VOL];
const CANDLE_VOLUME: &[FutureMinuteField] = &[CLOSE, ContinuousMinute, OPEN, HIGH, LOW, VOL];
const TURNOVER: &[FutureMinuteField] = &[CLOSE, ContinuousMinute, VOL, OI];
const POSITION: &[FutureMinuteField] = &[CLOSE, ContinuousMinute, OI, OI_CHANGE];
const PARTICIPATION: &[FutureMinuteField] = &[CLOSE, ContinuousMinute, VOL, OI, OI_CHANGE];
const NOTIONAL: &[FutureMinuteField] = &[CLOSE, ContinuousMinute, OPEN, AMOUNT];
const EXECUTION_PRICE: &[FutureMinuteField] = &[CLOSE, ContinuousMinute, VOL, AMOUNT];

const FACTORS: [(&str, &str); 27] = [
    ("return_persistence", "Recent signed price displacement weighted by the bias-adjusted rescaled-range slope of minute returns."),
    ("return_sign_excess", "Directional breadth weighted by the excess persistence of return signs over return amplitudes."),
    ("semivariance_asymmetry", "Upside versus downside realized power, each weighted by the persistence of its own positive or negative semivariance series."),
    ("short_dependence_adjusted", "Current return relative to recent RMS, weighted by rescaled-range persistence using a two-lag Bartlett variance adjustment."),
    ("scaling_curvature", "Recent price drift weighted by the change in return scaling from small to large subwindows."),
    ("persistence_transition", "Recent price drift weighted by the change in the return scaling slope between two disjoint historical halves."),
    ("range_expansion_fade", "Fade the candle direction on unusual intrabar range expansion in a persistent high-low range regime."),
    ("volatility_release", "Candle direction confirmed by a decline between non-overlapping realized volatility observations when volatility is persistent."),
    ("true_range_gap_memory", "Signed opening gap as a fraction of log true range, extended or faded according to the scaling of normalized historical gaps."),
    ("body_efficiency", "Signed candle body as a share of range, weighted by its own scaling persistence or antipersistence."),
    ("wick_asymmetry", "Lower wick support versus upper wick rejection, each weighted by the persistence of its own normalized wick series."),
    ("close_location_innovation", "Current close location relative to its recent reference, weighted by the persistence of close location within the candle."),
    ("volume_innovation", "Candle direction on a positive participation surprise, extended or faded according to the scaling of minute log-volume innovations."),
    ("volume_absorption", "Fade recent price displacement when persistent heavy volume produces a small candle body relative to its range."),
    ("turnover_dry_up", "Fade recent price displacement when lots traded per prior outstanding lot fall in a persistent turnover regime."),
    ("volume_position_correlation", "Price direction weighted by the current volume and net-position correlation and its persistence across non-overlapping blocks."),
    ("position_expansion_contraction", "Follow price on net position expansion and fade it on contraction, weighted by each side's own persistence."),
    ("price_position_concordance", "Recent price direction conditioned on price and net-position concordance and the scaling slope of that concordance."),
    ("position_churn", "Fade recent price displacement when persistent intermediation coincides with low absolute net open interest change per traded lot."),
    ("amihud_liquidity_recovery", "Candle direction confirmed by a decline in return impact per unit of traded amount when that impact persists."),
    ("vwap_acceptance", "Recent displacement of the close-to-minute-VWAP log basis weighted by its persistence. The constant contract multiplier cancels."),
    ("vwap_return_leadership", "Recent VWAP displacement weighted by its scaling advantage over close-to-close returns."),
    ("notional_concentration_fade", "Fade recent drift when traded amount is concentrated in one minute and concentration persists across disjoint blocks."),
    ("range_per_lot_fragility", "Fade the candle direction when high-low movement per lot is elevated in a persistent range-impact regime."),
    ("two_bar_alignment", "Two-bar return direction conditioned on within-pair alignment and its persistence across disjoint pairs."),
    ("tail_robustness", "Recent price drift weighted by the scaling difference between locally clipped and raw returns."),
    ("extreme_extension_balance", "Upper versus lower five-bar extreme extensions, weighted by the persistence of breakouts on each side."),
];

fn fields(kind: usize) -> &'static [FutureMinuteField] {
    match kind {
        6 | 8..=11 | 26 => CANDLE,
        7 => BODY,
        12 => VOLUME,
        13 | 23 => CANDLE_VOLUME,
        14 => TURNOVER,
        15 | 18 => PARTICIPATION,
        16 | 17 => POSITION,
        19 | 22 => NOTIONAL,
        20 | 21 => EXECUTION_PRICE,
        _ => PRICE,
    }
}

fn sampling_stride(kind: usize, n: usize) -> usize {
    match kind {
        7 | 15 | 22 => (n / 4).clamp(2, RECENT),
        24 => 2,
        _ => 1,
    }
}

fn estimation_width(kind: usize, n: usize) -> usize {
    if kind == 5 {
        n.max(8)
    } else {
        n.max(4 * sampling_stride(kind, n))
    }
}

fn scale_sizes(width: usize, stride: usize) -> [usize; 3] {
    let points = width / stride;
    let defaults = match stride {
        1 => [5, 15, 30],
        2 => [5, 10, 15],
        _ => [3, 6, 12],
    };
    if points >= 2 * defaults[2] {
        defaults
    } else {
        let longest = (points / 2).max(4).min(defaults[2]);
        [2, (longest / 2).max(3), longest]
    }
}

fn estimate_plan(kind: usize, n: usize) -> (usize, [usize; 3]) {
    let stride = sampling_stride(kind, n);
    let width = estimation_width(kind, n);
    let fit = if kind == 5 { width / 2 } else { width };
    (stride, scale_sizes(fit, stride))
}

pub(super) fn register(factors: &mut Vec<Box<dyn Factor>>) {
    for (kind, &(alias, description)) in FACTORS.iter().enumerate() {
        let id = format!("yq_{:03}", FIRST_ID + kind);
        let template = FactorSpec {
            name: id.clone(),
            id,
            aliases: vec![format!("hurst_{alias}")],
            asset_class: AssetClass::Future,
            frequency: Frequency::Minute1,
            version: "0.2.0".into(),
            tags: vec!["hurst".into()],
            description: description.into(),
            dependencies: Vec::new(),
            intraday_raw_dependencies: Vec::new(),
            lookback: Lookback::default(),
        };
        let variants = WINDOWS.into_iter().map(|n| {
            let width = estimation_width(kind, n);
            let (stride, [short, middle, long]) = estimate_plan(kind, n);
            let fit = if kind == 5 { format!("Two disjoint {}-bar estimates", width / 2) } else { format!("One {width}-bar estimate") };
            let detail = format!("{fit}; scale sizes {short}/{middle}/{long} observations at a {stride}-bar stride; recent features and holdout use {RECENT} bars where applicable.");
            WindowVariant { n, history_bars: width + WARMUP_MARGIN, detail }
        }).collect();
        windowed::register(
            factors,
            template,
            fields(kind),
            variants,
            move |inputs, widths| {
                let returns = close_returns(&inputs[0], &inputs[1]);
                let estimates = widths
                    .iter()
                    .map(|&n| estimation_width(kind, n))
                    .collect::<Vec<_>>();
                let mut output = Vec::with_capacity(widths.len());
                let mut start = 0;
                while start < widths.len() {
                    let (stride, scales) = estimate_plan(kind, widths[start]);
                    let end = start
                        + widths[start..]
                            .partition_point(|&n| estimate_plan(kind, n) == (stride, scales));
                    let market = Market {
                        kind,
                        inputs,
                        returns: &returns,
                        stride,
                        scales,
                    };
                    output.extend(market.compute(&estimates[start..end]));
                    start = end;
                }
                output
            },
        );
    }
}

// E[R/S] for independent Gaussian observations with population S. For
// m observations the gamma ratio is Gamma((m-1)/2)/(sqrt(pi) Gamma(m/2)).
fn iid_range(samples: usize) -> f64 {
    let (first, mut ratio) = if samples % 2 == 0 {
        (2, 1.0)
    } else {
        (3, 2.0 / std::f64::consts::PI)
    };
    for n in (first..samples).step_by(2) {
        ratio *= (n - 1) as f64 / n as f64;
    }
    ratio
        * (1..samples)
            .map(|n| ((samples - n) as f64 / n as f64).sqrt())
            .sum::<f64>()
}

fn rescaled_range(
    values: &Values,
    end: usize,
    scale: usize,
    stride: usize,
    hac: bool,
) -> Option<f64> {
    let start = (end + stride).checked_sub(scale * stride)?;
    let mut sample = [0.0; 30];
    let sample = &mut sample[..scale];
    let reference = values[start]?;
    let mut sum = 0.0;
    for (slot, &value) in sample
        .iter_mut()
        .zip(values[start..=end].iter().step_by(stride))
    {
        *slot = value? - reference;
        sum += *slot;
    }
    let mean = sum / scale as f64;
    let (mut path, mut low, mut high, mut energy) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0);
    for value in sample.iter_mut() {
        *value -= mean;
        path += *value;
        low = low.min(path);
        high = high.max(path);
        energy += value.powi(2);
    }
    if hac {
        // Bartlett weights are 2/3 at lag one and 1/3 at lag two.
        for lag in 1..=2 {
            let covariance = sample
                .iter()
                .zip(&sample[lag..])
                .map(|(a, b)| a * b)
                .sum::<f64>();
            energy += 2.0 * (1.0 - lag as f64 / 3.0) * covariance;
        }
    }
    (energy.is_finite() && energy > 0.0 && high > low)
        .then(|| (high - low) / (energy / scale as f64).sqrt())
}

struct Memory {
    blocks: [Series; 3],
    log_sizes: [f64; 3],
    scales: [usize; 3],
    iid: [f64; 3],
    stride: usize,
}

impl Memory {
    fn new(source: &Values, stride: usize, hac: bool, scales: [usize; 3]) -> Self {
        let blocks = scales.map(|scale| {
            (0..source.len())
                .map(|end| rescaled_range(source, end, scale, stride, hac))
                .collect()
        });
        Self {
            blocks,
            log_sizes: scales.map(|scale| (scale as f64).ln()),
            scales,
            iid: scales.map(iid_range),
            stride,
        }
    }

    fn scaling(&self, width: usize, end: usize) -> Option<[f64; 3]> {
        end.checked_sub(width)?;
        let mut normalized = [0.0; 3];
        for (i, (values, scale)) in self.blocks.iter().zip(self.scales).enumerate() {
            let span = scale * self.stride;
            let blocks = width / span;
            let mut sum = 0.0;
            let mut valid = 0;
            for offset in (0..blocks).map(|j| j * span) {
                if let Some(value) = values[end - 1 - offset] {
                    sum += value;
                    valid += 1;
                }
            }
            if blocks == 0 || valid < blocks.min(2) || 2 * valid < blocks {
                return None;
            }
            // Exact expected R/S for independent Gaussian samples with
            // population S. Removing it centers each scale's finite-sample bias.
            normalized[i] = (sum / valid as f64 / self.iid[i]).ln();
        }
        Some(normalized)
    }

    fn slope(&self, width: usize, end: usize) -> Option<f64> {
        let y = self.scaling(width, end)?;
        let x = self.log_sizes;
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let weighted = x.iter().zip(y).map(|(x, y)| (x - mean) * y).sum::<f64>();
        let variance = x.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
        Some(weighted / variance)
    }

    fn score(&self, width: usize, end: usize) -> Option<f64> {
        Some((2.0 * self.slope(width, end)?).tanh())
    }
}

struct Market<'a> {
    kind: usize,
    inputs: &'a [Series],
    returns: &'a Values,
    stride: usize,
    scales: [usize; 3],
}

impl Market<'_> {
    fn linked(&self, i: usize) -> bool {
        self.inputs[1][i] == Some(1.0)
    }

    fn build(&self, value: impl Fn(usize) -> Option<f64>) -> Series {
        (0..self.returns.len())
            .map(|i| {
                if self.linked(i) {
                    value(i).filter(|x| x.is_finite())
                } else {
                    None
                }
            })
            .collect()
    }

    fn column(&self, name: &str) -> &Values {
        let index = fields(self.kind).iter().position(|field| match field {
            ContractLevel(column) => *column == name,
            ContractDiff("oi") => name == "delta_oi",
            _ => false,
        });
        &self.inputs[index.expect("factor input declared")]
    }

    fn body(&self, i: usize) -> Option<f64> {
        log_return(self.inputs[0][i]?, self.column("open")[i]?)
    }

    fn ohlc(&self, i: usize) -> Option<Candle> {
        let (c, o, h, l) = (
            self.inputs[0][i]?,
            self.column("open")[i]?,
            self.column("high")[i]?,
            self.column("low")[i]?,
        );
        (l > 0.0 && o >= l && c >= l && o <= h && c <= h).then_some(Candle { c, o, h, l })
    }

    fn flow(&self, i: usize) -> Option<f64> {
        let previous_oi = self.column("oi")[i.checked_sub(1)?]?;
        (previous_oi > 0.0).then_some(())?;
        Some(self.column("delta_oi")[i]? / previous_oi)
    }

    fn impulse(&self, i: usize) -> Option<f64> {
        impulse(&self.returns, i)
    }

    fn series(
        &self,
        widths: &[usize],
        signal: impl Fn(usize, usize, usize) -> Option<f64>,
    ) -> Vec<Series> {
        widths
            .iter()
            .map(|&width| {
                self.build(|i| {
                    let end = (i + 1).checked_sub(RECENT)?;
                    signal(i, width, end)
                })
            })
            .collect()
    }

    fn compute(&self, widths: &[usize]) -> Vec<Series> {
        let ret = self.returns;
        match self.kind {
            0 => {
                let m = Memory::new(ret, self.stride, false, self.scales);
                self.series(widths, |i, n, end| {
                    Some(self.impulse(i)? * m.score(n, end)?)
                })
            }
            1 => {
                let signs = self.build(|i| Some(sign(ret[i]?)));
                let a = Memory::new(&signs, self.stride, false, self.scales);
                let b = Memory::new(ret, self.stride, false, self.scales);
                self.series(widths, |i, n, end| {
                    Some(prior_mean(&signs, i + 1)? * (a.slope(n, end)? - b.slope(n, end)?).tanh())
                })
            }
            2 => {
                let up = self.build(|i| Some(ret[i]?.max(0.0).powi(2)));
                let down = self.build(|i| Some((-ret[i]?).max(0.0).powi(2)));
                let a = Memory::new(&up, self.stride, false, self.scales);
                let b = Memory::new(&down, self.stride, false, self.scales);
                self.series(widths, |i, n, end| {
                    let u = prior_mean(&up, i + 1)?;
                    let d = prior_mean(&down, i + 1)?;
                    if u + d == 0.0 {
                        return Some(0.0);
                    }
                    Some(
                        (u * positive(a.score(n, end)?) - d * positive(b.score(n, end)?)) / (u + d),
                    )
                })
            }
            3 => {
                let m = Memory::new(ret, self.stride, true, self.scales);
                self.series(widths, |i, n, end| {
                    Some(return_surprise(ret, i)? * m.score(n, end)?)
                })
            }
            4 => {
                let m = Memory::new(ret, self.stride, false, self.scales);
                self.series(widths, |i, n, end| {
                    let [a, b, c] = m.scaling(n, end)?;
                    let [x, y, z] = m.log_sizes;
                    Some(self.impulse(i)? * ((c - b) / (z - y) - (b - a) / (y - x)).tanh())
                })
            }
            5 => {
                let m = Memory::new(ret, self.stride, false, self.scales);
                self.series(widths, |i, n, end| {
                    let half = n / 2;
                    let old_end = end.checked_sub(half)?;
                    let change = m.slope(half, end)? - m.slope(half, old_end)?;
                    Some(self.impulse(i)? * change.tanh())
                })
            }
            6 => {
                let range = self.build(|i| self.ohlc(i)?.log_range());
                self.weighted(widths, &range, |i| {
                    Some(-sign(self.body(i)?) * positive(relative(&range, i)?))
                })
            }
            7 => {
                let rv = self.build(|i| {
                    let range = &ret[(i + 1).checked_sub(self.stride)?..=i];
                    let energy = range
                        .iter()
                        .try_fold(0.0, |sum, &r| Some(sum + r?.powi(2)))?;
                    Some((energy / self.stride as f64).sqrt())
                });
                self.weighted(widths, &rv, |i| {
                    Some(
                        sign(self.body(i)?)
                            * positive(balance(rv[i.checked_sub(self.stride)?]?, rv[i]?)?),
                    )
                })
            }
            8 => {
                let gap = self.build(|i| {
                    let p = self.inputs[0][i.checked_sub(1)?]?;
                    let bar = self.ohlc(i)?;
                    let tr = log_return(bar.h.max(p), bar.l.min(p))?;
                    let opening_gap = log_return(bar.o, p)?;
                    if tr == 0.0 {
                        Some(0.0)
                    } else {
                        ratio(opening_gap, tr)
                    }
                });
                let m = Memory::new(&gap, self.stride, false, self.scales);
                self.series(widths, |i, n, end| Some(gap[i]? * m.score(n, end)?))
            }
            9 => {
                let body = self.build(|i| self.ohlc(i)?.body_fraction());
                let m = Memory::new(&body, self.stride, false, self.scales);
                self.series(widths, |i, n, end| Some(body[i]? * m.score(n, end)?))
            }
            10 => {
                let lower = self.build(|i| self.ohlc(i)?.wick(false));
                let upper = self.build(|i| self.ohlc(i)?.wick(true));
                self.two_sided(widths, &lower, &upper, |i| Some((lower[i]?, upper[i]?)))
            }
            11 => {
                let clv = self.build(|i| self.ohlc(i)?.location());
                self.weighted(widths, &clv, |i| {
                    Some((clv[i]? - prior_mean(&clv, i)?) / 2.0)
                })
            }
            12 => {
                let volume = self.column("vol");
                let innovation = self.build(|i| {
                    let current = nonnegative(volume[i]?)?;
                    let prior = nonnegative(volume[i.checked_sub(1)?]?)?;
                    Some(current.ln_1p() - prior.ln_1p())
                });
                let m = Memory::new(&innovation, self.stride, false, self.scales);
                self.series(widths, |i, n, end| {
                    Some(sign(self.body(i)?) * positive(innovation[i]?.tanh()) * m.score(n, end)?)
                })
            }
            13 => {
                let volume = self.build(|i| nonnegative(self.column("vol")[i]?));
                let log_volume = self.build(|i| Some(volume[i]?.ln_1p()));
                self.weighted(widths, &log_volume, |i| {
                    let absorption = 1.0 - self.ohlc(i)?.body_fraction()?.abs();
                    Some(-self.impulse(i)? * positive(relative(&volume, i)?) * absorption)
                })
            }
            14 => {
                let turns = self.build(|i| {
                    ratio(
                        nonnegative(self.column("vol")[i]?)?,
                        self.column("oi")[i.checked_sub(1)?]?,
                    )
                });
                self.weighted(widths, &turns, |i| {
                    Some(-self.impulse(i)? * positive(-relative(&turns, i)?))
                })
            }
            15 => {
                let volume = self.build(|i| Some(nonnegative(self.column("vol")[i]?)?.ln_1p()));
                let flow = self.build(|i| self.flow(i));
                let corr = self.build(|i| block_correlation(&volume, &flow, i, self.stride));
                self.weighted(widths, &corr, |i| Some(self.impulse(i)? * corr[i]?))
            }
            16 => {
                let up = self.build(|i| Some(positive(self.flow(i)?)));
                let down = self.build(|i| Some(positive(-self.flow(i)?)));
                self.series(widths, {
                    let a = Memory::new(&up, self.stride, false, self.scales);
                    let b = Memory::new(&down, self.stride, false, self.scales);
                    move |i, n, end| {
                        let u = prior_mean(&up, i + 1)?;
                        let d = prior_mean(&down, i + 1)?;
                        if u + d == 0.0 {
                            return Some(0.0);
                        }
                        Some(
                            self.impulse(i)?
                                * (u * positive(a.score(n, end)?) - d * positive(b.score(n, end)?))
                                / (u + d),
                        )
                    }
                })
            }
            17 => {
                let agreement = self.build(|i| Some(sign(ret[i]?) * self.flow(i)?));
                let m = Memory::new(&agreement, self.stride, false, self.scales);
                self.series(widths, |i, n, end| {
                    let current = agreement[i]?;
                    Some(
                        self.impulse(i)?
                            * balance_signed(current, prior_abs_mean(&agreement, i)?)?
                            * m.score(n, end)?,
                    )
                })
            }
            18 => {
                let net_per_lot = self
                    .build(|i| ratio(self.column("delta_oi")[i]?.abs(), self.column("vol")[i]?));
                self.weighted(widths, &net_per_lot, |i| {
                    Some(-self.impulse(i)? * positive(-relative(&net_per_lot, i)?))
                })
            }
            19 => {
                let illiquidity = self.build(|i| ratio(ret[i]?.abs(), self.column("amount")[i]?));
                self.weighted(widths, &illiquidity, |i| {
                    Some(sign(self.body(i)?) * positive(-relative(&illiquidity, i)?))
                })
            }
            20 | 21 => {
                let vwap = self.build(|i| ratio(self.column("amount")[i]?, self.column("vol")[i]?));
                if self.kind == 20 {
                    let basis = self.build(|i| log_return(self.inputs[0][i]?, vwap[i]?));
                    let m = Memory::new(&basis, self.stride, false, self.scales);
                    // A contract multiplier enters the log basis as a constant.
                    // It cancels in both block centering and the displacement.
                    let change = self.build(|i| Some(basis[i]? - basis[i.checked_sub(1)?]?));
                    self.series(widths, |i, n, end| {
                        Some(
                            balance_signed(
                                basis[i]? - prior_mean(&basis, i)?,
                                prior_abs_mean(&change, i)?,
                            )? * m.score(n, end)?,
                        )
                    })
                } else {
                    let traded = self.build(|i| log_return(vwap[i]?, vwap[i.checked_sub(1)?]?));
                    let a = Memory::new(&traded, self.stride, false, self.scales);
                    let b = Memory::new(ret, self.stride, false, self.scales);
                    self.series(widths, |i, n, end| {
                        Some(impulse(&traded, i)? * (a.slope(n, end)? - b.slope(n, end)?).tanh())
                    })
                }
            }
            22 => {
                let amount = self.build(|i| nonnegative(self.column("amount")[i]?));
                let concentration = self.build(|i| {
                    let short = &amount[(i + 1).checked_sub(self.stride)?..=i];
                    let (sum, energy) =
                        short.iter().try_fold((0.0, 0.0), |(sum, energy), &x| {
                            let x = x?;
                            Some((sum + x, energy + x * x))
                        })?;
                    ratio(energy, sum * sum)
                });
                self.weighted(widths, &concentration, |i| {
                    let neutral = 1.0 / self.stride as f64;
                    Some(
                        -self.impulse(i)?
                            * ((concentration[i]? - neutral) / (1.0 - neutral)).clamp(0.0, 1.0),
                    )
                })
            }
            23 => {
                let impact =
                    self.build(|i| ratio(self.ohlc(i)?.log_range()?, self.column("vol")[i]?));
                self.weighted(widths, &impact, |i| {
                    Some(-sign(self.body(i)?) * positive(relative(&impact, i)?))
                })
            }
            24 => {
                let agreement = self.build(|i| {
                    let (a, b) = (ret[i.checked_sub(1)?]?, ret[i]?);
                    let energy = a * a + b * b;
                    if energy == 0.0 {
                        Some(0.0)
                    } else {
                        Some(2.0 * a * b / energy)
                    }
                });
                let m = Memory::new(&agreement, self.stride, false, self.scales);
                self.series(widths, |i, n, end| {
                    let direction = sign(ret[i]? + ret[i.checked_sub(1)?]?);
                    Some(direction * agreement[i]? * m.score(n, end)?)
                })
            }
            25 => {
                let clipped = self.build(|i| {
                    let limit = 2.0 * prior_power(ret, i)?.sqrt();
                    Some(ret[i]?.clamp(-limit, limit))
                });
                let a = Memory::new(&clipped, self.stride, false, self.scales);
                let b = Memory::new(ret, self.stride, false, self.scales);
                self.series(widths, |i, n, end| {
                    Some(self.impulse(i)? * (a.slope(n, end)? - b.slope(n, end)?).tanh())
                })
            }
            26 => {
                let high = self.build(|i| Some(self.ohlc(i)?.h.ln()));
                let low = self.build(|i| Some(self.ohlc(i)?.l.ln()));
                let up = self.build(|i| Some(positive(high[i]? - extremum(&high, i, f64::max)?)));
                let down = self.build(|i| Some(positive(extremum(&low, i, f64::min)? - low[i]?)));
                let range = self.build(|i| Some(high[i]? - low[i]?));
                self.two_sided(widths, &up, &down, |i| {
                    let scale = prior_mean(&range, i)?;
                    Some((
                        balance_signed(up[i]?, scale)?,
                        balance_signed(down[i]?, scale)?,
                    ))
                })
            }
            _ => unreachable!("unknown long-memory factor"),
        }
    }

    fn weighted(
        &self,
        widths: &[usize],
        state: &Values,
        direction: impl Fn(usize) -> Option<f64>,
    ) -> Vec<Series> {
        let m = Memory::new(state, self.stride, false, self.scales);
        self.series(widths, |i, n, end| {
            Some(direction(i)? * positive(m.score(n, end)?))
        })
    }

    fn two_sided(
        &self,
        widths: &[usize],
        lower: &Values,
        upper: &Values,
        direction: impl Fn(usize) -> Option<(f64, f64)>,
    ) -> Vec<Series> {
        let a = Memory::new(lower, self.stride, false, self.scales);
        let b = Memory::new(upper, self.stride, false, self.scales);
        self.series(widths, |i, n, end| {
            let (left, right) = direction(i)?;
            let leg = |value, memory: &Memory| {
                if value == 0.0 {
                    Some(0.0)
                } else {
                    Some(value * positive(memory.score(n, end)?))
                }
            };
            Some(leg(left, &a)? - leg(right, &b)?)
        })
    }
}

struct Candle {
    c: f64,
    o: f64,
    h: f64,
    l: f64,
}

impl Candle {
    fn log_range(&self) -> Option<f64> {
        log_return(self.h, self.l)
    }

    fn body_fraction(&self) -> Option<f64> {
        ratio(self.c - self.o, self.h - self.l)
    }

    fn location(&self) -> Option<f64> {
        ratio(2.0 * (self.c - self.l) - (self.h - self.l), self.h - self.l)
    }

    fn wick(&self, upper: bool) -> Option<f64> {
        let span = if upper {
            self.h - self.c.max(self.o)
        } else {
            self.c.min(self.o) - self.l
        };
        ratio(span, self.h - self.l)
    }
}

fn sign(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value.signum()
    }
}

fn positive(value: f64) -> f64 {
    value.max(0.0)
}

fn nonnegative(value: f64) -> Option<f64> {
    (value >= 0.0).then_some(value)
}

fn ratio(value: f64, base: f64) -> Option<f64> {
    (base > 0.0).then(|| value / base)
}

fn balance(a: f64, b: f64) -> Option<f64> {
    let sum = a + b;
    if sum == 0.0 {
        Some(0.0)
    } else {
        ratio(a - b, sum)
    }
}

fn balance_signed(value: f64, scale: f64) -> Option<f64> {
    if value == 0.0 {
        Some(0.0)
    } else {
        ratio(value, value.abs() + scale)
    }
}

fn relative(values: &Values, i: usize) -> Option<f64> {
    balance(values[i]?, prior_mean(values, i)?)
}

fn trailing(values: &Values, end: usize) -> Option<&Values> {
    Some(&values[end.checked_sub(RECENT)?..end])
}

fn prior_stat(values: &Values, end: usize, transform: impl Fn(f64) -> f64) -> Option<f64> {
    let sum = trailing(values, end)?
        .iter()
        .try_fold(0.0, |sum, &x| Some(sum + transform(x?)))?;
    Some(sum / RECENT as f64)
}

fn prior_mean(values: &Values, end: usize) -> Option<f64> {
    prior_stat(values, end, |x| x)
}

fn prior_abs_mean(values: &Values, end: usize) -> Option<f64> {
    prior_stat(values, end, f64::abs)
}

fn prior_power(values: &Values, end: usize) -> Option<f64> {
    prior_stat(values, end, |x| x * x)
}

fn return_surprise(returns: &Values, i: usize) -> Option<f64> {
    let r = returns[i]?;
    let rms = prior_power(returns, i)?.sqrt();
    if rms == 0.0 {
        return (r == 0.0).then_some(0.0);
    }
    Some((r / rms).tanh())
}

fn impulse(returns: &Values, i: usize) -> Option<f64> {
    let end = i + 1;
    let mean = prior_mean(returns, end)?;
    let scale = prior_power(returns, end)?.sqrt();
    if scale == 0.0 {
        Some(0.0)
    } else {
        ratio(mean, scale)
    }
}

fn extremum(values: &Values, end: usize, f: impl Fn(f64, f64) -> f64) -> Option<f64> {
    let (first, rest) = trailing(values, end)?.split_first()?;
    rest.iter().try_fold((*first)?, |x, &y| Some(f(x, y?)))
}

fn block_correlation(x: &Values, y: &Values, i: usize, stride: usize) -> Option<f64> {
    let start = (i + 1).checked_sub(stride)?;
    let (a, b) = (&x[start..=i], &y[start..=i]);
    let mean = |observations: &Values| {
        Some(observations.iter().copied().sum::<Option<f64>>()? / stride as f64)
    };
    let (x_mean, y_mean) = (mean(a)?, mean(b)?);
    if a.iter().all(|value| *value == a[0]) || b.iter().all(|value| *value == b[0]) {
        return None;
    }
    let mut xx = 0.0;
    let mut yy = 0.0;
    let mut xy = 0.0;
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (a? - x_mean, b? - y_mean);
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    Some(ratio(xy, xx.sqrt() * yy.sqrt())?.clamp(-1.0, 1.0))
}
