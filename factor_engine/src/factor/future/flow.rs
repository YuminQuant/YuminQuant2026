use std::collections::{BTreeSet, HashMap, VecDeque};

use super::windowed::{self, WindowVariant, WINDOWS};
use crate::core::{
    AssetClass, DatasetId, FactorContext, FactorRowKey, FactorSeries, FactorSpec, FactorValue,
    Frequency, Lookback,
};
use crate::data::DataPool;
use crate::error::{err, Result};
use crate::factor::future::minute_input::{
    future_minute_request, product, FutureMinuteField,
    FutureMinuteField::{ContractDiff, ContractLevel, Raw, VwapNotional},
    FutureWarmupSource,
};
use crate::factor::future::rolling::{atr, with_atr};
use crate::factor::Factor;
use crate::operators::{ts_corr, ts_delay, ts_mean, ts_median, ts_rank, ts_std_dev, ts_sum};

const FIRST_ID: usize = 50;
const EPS: f64 = 1e-8;
const SIGMA_FLOOR: f64 = 1e-6;
const OI_FLOOR: f64 = 1.0;
const SEASONAL_LOOKBACK_DAYS: usize = 4;
type Values = [Option<f64>];
type Series = Vec<Option<f64>>;

const CLOSE_VOL: &[FutureMinuteField] = &[Raw("close"), Raw("vol")];
const CLOSE_OI_CHANGE: &[FutureMinuteField] = &[Raw("close"), ContractDiff("oi")];
const CLOSE_VOL_OI_CHANGE: &[FutureMinuteField] = &[Raw("close"), Raw("vol"), ContractDiff("oi")];
const OHLCV: &[FutureMinuteField] = &[
    Raw("close"),
    Raw("vol"),
    Raw("high"),
    Raw("low"),
    Raw("open"),
];

const DESCRIPTIONS: [&str; 40] = [
    "Continuous rolling price trend weighted by bounded relative traded volume.",
    "Continuous price trend weighted by the ratio of relative volume in two consecutive short windows.",
    "Rolling volume-weighted average of continuous one-bar price direction.",
    "Continuous price direction weighted by excess relative volume over the main window.",
    "Continuous price direction weighted by squared traded volume over the main window.",
    "Difference between volume-weighted price direction in the latest and immediately preceding windows.",
    "Continuous price trend weighted by the rolling mean of bounded relative volume.",
    "Signed volume flow discounted by the normalized concentration of volume across the main window.",
    "Normalized Herfindahl concentration of traded volume across the main window.",
    "Current log-one-plus volume standardized against the same clock time in the prior four trading days. Four matching historical observations are required. The public window is fixed by the trading-session budget.",
    "Continuous price trend weighted by positive net open interest change, scaled by its lagged rolling median magnitude.",
    "Continuous price trend weighted by negative net open interest change, scaled by its lagged rolling median magnitude.",
    "Continuous price trend times the tanh of signed net open interest change over its lagged rolling median magnitude.",
    "Price direction weighted by positive open interest changes and normalized by total absolute open interest change.",
    "Price direction weighted by negative open interest changes and normalized by total absolute open interest change.",
    "Continuous price trend weighted by unsigned rolling open interest path efficiency.",
    "Lagged correlation between open interest change and next-bar log return, multiplied by the standardized current open interest change.",
    "Signed rolling net open interest change divided by its cumulative absolute change.",
    "One minus unsigned rolling open interest path efficiency. A window with no open interest movement returns zero.",
    "Centered rolling percentile rank of open interest within the same actual contract, using average ranks for ties.",
    "Standardized rolling log return divided by one plus relative traded volume.",
    "Relative-volume-weighted log return divided by lagged return volatility.",
    "Signed log-return efficiency weighted by positive deviations from normal volume.",
    "Signed log-return efficiency weighted by negative deviations from normal volume.",
    "Rolling correlation between log returns and log relative volume.",
    "Normalized difference in mean relative volume between up and down bars. Both directions are required.",
    "Rolling volume-weighted close location within each bar's high-low range.",
    "Rolling volume-weighted open-to-close body divided by each bar's high-low range.",
    "Close minus rolling VWAP, scaled by rolling ATR. Uses multiplier-normalized traded amount where available and volume-weighted typical price otherwise.",
    "Volume-weighted signed log-return efficiency minus unweighted signed log-return efficiency.",
    "Continuous price trend times summed positive open interest changes per traded lot.",
    "Continuous price trend times summed negative open interest changes per traded lot.",
    "Continuous price trend times net open interest change per traded lot.",
    "Price-direction-weighted positive open interest changes per traded lot.",
    "Price-direction-weighted negative open interest changes per traded lot.",
    "Price-direction-weighted positive open interest changes on excess-volume bars per excess-volume-weighted traded lot.",
    "Price-direction-weighted negative open interest changes on excess-volume bars per excess-volume-weighted traded lot.",
    "Total absolute open interest change per traded lot over the main window.",
    "Rolling correlation between log-one-plus volume and log-one-plus absolute open interest change.",
    "Twice the lesser of accumulated positive and negative open interest changes per traded lot.",
];

const ALIASES: [&str; 40] = [
    "trend_rel_volume",
    "trend_volume_acceleration",
    "volume_weighted_direction",
    "excess_volume_direction",
    "squared_volume_direction",
    "volume_direction_change",
    "trend_volume_activity",
    "volume_direction_diversified",
    "volume_concentration",
    "volume_seasonal_surprise",
    "price_positive_oi",
    "price_negative_oi",
    "price_signed_oi",
    "positive_oi_direction",
    "negative_oi_direction",
    "price_oi_efficiency",
    "oi_return_lagged_corr",
    "oi_signed_efficiency",
    "oi_path_reversal",
    "oi_level_rank",
    "volume_discounted_trend",
    "rel_volume_weighted_return",
    "high_volume_efficiency",
    "low_volume_efficiency",
    "return_rel_volume_corr",
    "up_down_volume_asymmetry",
    "volume_weighted_location",
    "volume_weighted_body",
    "vwap_atr_deviation",
    "volume_efficiency_premium",
    "price_positive_oi_per_volume",
    "price_negative_oi_per_volume",
    "price_net_oi_per_volume",
    "direction_positive_oi_per_volume",
    "direction_negative_oi_per_volume",
    "excess_volume_positive_oi",
    "excess_volume_negative_oi",
    "abs_oi_per_volume",
    "volume_abs_oi_corr",
    "two_sided_oi_per_volume",
];

struct SeasonalVolume;

#[derive(Clone, Copy)]
struct FlowWindows {
    main: usize,
    short: usize,
    baseline: usize,
}

impl FlowWindows {
    fn for_formula(index: usize, n: usize) -> Self {
        let (short, baseline) = match index {
            5 => (n, (6 * n).min(180)),
            16 | 19 => (n.div_ceil(3), n),
            _ => (n.div_ceil(3), (2 * n).min(540)),
        };
        Self {
            main: n,
            short,
            baseline,
        }
    }

    fn variant(self, index: usize) -> WindowVariant {
        let Self {
            main: n,
            short,
            baseline,
        } = self;
        let basis = format!(
            "Lagged scale or relative-volume baseline min(2 × main, 540) = {baseline} bars."
        );
        let (history_bars, detail) = match index {
            1 => (n + baseline, format!("Price trend {n}; recent and preceding activity windows ceil(main / 3) = {short}. {basis}")),
            5 => (2 * n + baseline, format!("Recent and preceding weighted-flow windows both {n}; lagged return scale min(6 × main, 180) = {baseline}.")),
            8 | 26 | 27 => (n - 1, format!("Volume-weighted sample window {n} bars.")),
            16 => (n + 1, format!("Lagged correlation over {n} minus 1 completed pairs; OI scale {n}; both alignment delays fixed at one bar.")),
            19 => (n - 1, format!("OI percentile over {n} bars with average tied ranks.")),
            17 | 18 | 29 | 37..=39 => (n, format!("Primary aggregation {n} bars, with an anchor for the return or OI difference.")),
            28 => (n, format!("VWAP and ATR both {n} bars.")),
            _ => (n + baseline, format!("Main trend, flow or correlation window {n} bars. {basis}")),
        };
        WindowVariant {
            n,
            history_bars,
            detail,
        }
    }
}

fn template(index: usize) -> FactorSpec {
    let id = format!("yq_{:03}", FIRST_ID + index);
    let family = [
        "volume",
        "open_interest",
        "price_volume",
        "volume_open_interest",
    ][index / 10];
    FactorSpec {
        name: id.clone(),
        id,
        aliases: vec![ALIASES[index].into()],
        asset_class: AssetClass::Future,
        frequency: Frequency::Minute1,
        version: "0.2.0".into(),
        tags: vec![family.into()],
        description: DESCRIPTIONS[index].into(),
        dependencies: Vec::new(),
        intraday_raw_dependencies: Vec::new(),
        lookback: Lookback::default(),
    }
}

pub(super) fn register(factors: &mut Vec<Box<dyn Factor>>) {
    for index in 0..DESCRIPTIONS.len() {
        if index == 9 {
            factors.push(Box::new(SeasonalVolume));
            continue;
        }
        let variants = WINDOWS
            .into_iter()
            .map(|n| FlowWindows::for_formula(index, n).variant(index))
            .collect();
        windowed::register(
            factors,
            template(index),
            fields(index),
            variants,
            move |inputs, windows| {
                windows
                    .iter()
                    .map(|&n| {
                        let parameters = FlowWindows::for_formula(index, n);
                        match index {
                            0..=8 => volume(index, inputs, parameters),
                            10..=19 => open_interest(index - 10, inputs, parameters),
                            20..=29 => price_volume(index - 20, inputs, parameters),
                            _ => volume_interest(index - 30, inputs, parameters),
                        }
                    })
                    .collect()
            },
        );
    }
}

fn fields(index: usize) -> &'static [FutureMinuteField] {
    match index {
        8 | 9 => &[Raw("vol")],
        10..=16 => CLOSE_OI_CHANGE,
        17 | 18 => &[ContractDiff("oi")],
        19 => &[ContractLevel("oi")],
        26 => &[Raw("close"), Raw("vol"), Raw("high"), Raw("low")],
        27 => OHLCV,
        28 => &[
            Raw("close"),
            Raw("vol"),
            Raw("high"),
            Raw("low"),
            VwapNotional,
        ],
        30..=36 => CLOSE_VOL_OI_CHANGE,
        37..=39 => &[Raw("vol"), ContractDiff("oi")],
        _ => CLOSE_VOL,
    }
}

impl Factor for SeasonalVolume {
    fn spec(&self) -> FactorSpec {
        let mut spec = template(9);
        spec.dependencies = vec![future_minute_request(fields(9))];
        spec.lookback.trading_days = SEASONAL_LOOKBACK_DAYS;
        spec
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        volume_surprise(self.spec(), context, data)
    }
}

fn map(values: &Values, op: impl Fn(f64) -> f64) -> Series {
    values
        .iter()
        .map(|value| Some(op((*value)?)).filter(|v| v.is_finite()))
        .collect()
}

fn zip(a: &Values, b: &Values, op: impl Fn(f64, f64) -> Option<f64>) -> Series {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| op(a?, b?).filter(|v| v.is_finite()))
        .collect()
}

fn mul(a: &Values, b: &Values) -> Series {
    zip(a, b, |a, b| Some(a * b))
}

fn ratio(n: f64, d: f64) -> Option<f64> {
    if d != 0.0 {
        Some(n / d)
    } else {
        (n == 0.0).then_some(0.0)
    }
}

fn sum(values: &Values, window: usize) -> Series {
    ts_sum(values, window, window)
}

fn lag(values: &Values, offset: usize) -> Series {
    ts_delay(values, offset)
}

fn log_returns(close: &Values) -> Series {
    zip(close, &lag(close, 1), |a, b| {
        (a > 0.0 && b > 0.0).then(|| a.ln() - b.ln())
    })
}

fn sigma(returns: &Values, windows: FlowWindows) -> Series {
    map(
        &lag(&ts_std_dev(returns, windows.baseline, windows.baseline), 1),
        |s| s.max(SIGMA_FLOOR),
    )
}

fn direction(returns: &Values, windows: FlowWindows) -> Series {
    zip(returns, &sigma(returns, windows), |r, s| {
        Some((r / s).tanh())
    })
}

fn standardized_trend(returns: &Values, windows: FlowWindows) -> Series {
    zip(
        &sum(returns, windows.main),
        &sigma(returns, windows),
        |r, s| Some(r / ((windows.main as f64).sqrt() * s)),
    )
}

fn trend(returns: &Values, windows: FlowWindows) -> Series {
    map(&standardized_trend(returns, windows), f64::tanh)
}

fn phi(value: f64) -> f64 {
    value / (1.0 + value)
}

fn baseline(vol: &Values, windows: FlowWindows) -> Series {
    lag(&ts_mean(vol, windows.baseline, windows.baseline), 1)
}

fn relative_volume(vol: &Values, windows: FlowWindows) -> Series {
    zip(vol, &baseline(vol, windows), |v, normal| {
        (normal > 0.0).then(|| v / normal)
    })
}

fn rvol(vol: &Values, windows: FlowWindows) -> Series {
    zip(
        &sum(vol, windows.main),
        &sum(&baseline(vol, windows), windows.main),
        |v, normal| (normal > 0.0).then(|| v / normal),
    )
}

fn nonnegative(values: &Values) -> Series {
    values
        .iter()
        .map(|v| v.filter(|x| x.is_finite() && *x >= 0.0))
        .collect()
}

fn excess(relative: &Values, high: bool) -> Series {
    map(relative, |v| {
        if high {
            (v - 1.0).max(0.0)
        } else {
            (1.0 - v).max(0.0)
        }
    })
}

fn weighted_mean(values: &Values, weights: &Values, window: usize, epsilon: f64) -> Series {
    zip(
        &sum(&mul(values, weights), window),
        &sum(weights, window),
        |n, d| ratio(n, d + epsilon),
    )
}

fn signed_efficiency(values: &Values, epsilon: f64, windows: FlowWindows) -> Series {
    zip(
        &sum(values, windows.main),
        &sum(&map(values, f64::abs), windows.main),
        |n, d| ratio(n, d + epsilon),
    )
}

fn concentration(vol: &Values, windows: FlowWindows) -> Series {
    zip(
        &sum(&map(vol, |v| v * v), windows.main),
        &sum(vol, windows.main),
        |squares, total| {
            Some(if total == 0.0 {
                0.0
            } else {
                ((windows.main as f64 * (squares / (total * total)) - 1.0)
                    / (windows.main - 1) as f64)
                    .clamp(0.0, 1.0)
            })
        },
    )
}

fn volume(index: usize, inputs: &[Series], windows: FlowWindows) -> Series {
    if index == 8 {
        return concentration(&nonnegative(&inputs[0]), windows);
    }
    let returns = log_returns(&inputs[0]);
    let vol = nonnegative(&inputs[1]);
    match index {
        0 => mul(&trend(&returns, windows), &map(&rvol(&vol, windows), phi)),
        1 => {
            let activity = sum(&relative_volume(&vol, windows), windows.short);
            let acceleration = zip(&activity, &lag(&activity, windows.short), |a, b| {
                Some(phi(a / (b + EPS)))
            });
            mul(&trend(&returns, windows), &acceleration)
        }
        2 => weighted_mean(&direction(&returns, windows), &vol, windows.main, 0.0),
        3 => weighted_mean(
            &direction(&returns, windows),
            &excess(&relative_volume(&vol, windows), true),
            windows.main,
            EPS,
        ),
        4 => weighted_mean(
            &direction(&returns, windows),
            &map(&vol, |v| v * v),
            windows.main,
            0.0,
        ),
        5 => {
            let flow = weighted_mean(&direction(&returns, windows), &vol, windows.short, 0.0);
            zip(&flow, &lag(&flow, windows.short), |a, b| Some(a - b))
        }
        6 => mul(
            &trend(&returns, windows),
            &ts_mean(
                &map(&relative_volume(&vol, windows), phi),
                windows.main,
                windows.main,
            ),
        ),
        7 => mul(
            &weighted_mean(&direction(&returns, windows), &vol, windows.main, 0.0),
            &map(&concentration(&vol, windows), |h| 1.0 - h),
        ),
        _ => unreachable!(),
    }
}

fn oi_leg(change: &Values, positive: bool) -> Series {
    map(
        change,
        |d| if positive { d.max(0.0) } else { (-d).max(0.0) },
    )
}

fn robust_scale(values: &Values, windows: FlowWindows) -> Series {
    map(
        &lag(
            &ts_median(&map(values, f64::abs), windows.baseline, windows.baseline),
            1,
        ),
        |v| v.max(OI_FLOOR),
    )
}

fn open_interest(index: usize, inputs: &[Series], windows: FlowWindows) -> Series {
    if index == 9 {
        return map(
            &ts_rank(&nonnegative(&inputs[0]), windows.baseline, windows.baseline),
            |rank| 2.0 * (rank - 1.0) / (windows.baseline - 1) as f64 - 1.0,
        );
    }
    if index == 7 {
        return signed_efficiency(&inputs[0], 0.0, windows);
    }
    if index == 8 {
        let change = &inputs[0];
        return zip(
            &sum(change, windows.main),
            &sum(&map(change, f64::abs), windows.main),
            |net, path| {
                Some(if path == 0.0 {
                    0.0
                } else {
                    1.0 - net.abs() / path
                })
            },
        );
    }
    let returns = log_returns(&inputs[0]);
    let change = &inputs[1];
    match index {
        0..=2 => {
            // Summing actual-contract differences avoids treating a roll as an OI jump.
            let net = sum(change, windows.main);
            let normalized = zip(&net, &robust_scale(&net, windows), |d, scale| {
                Some(d / scale)
            });
            let score = map(&normalized, |x| match index {
                0 => phi(x.max(0.0)),
                1 => phi((-x).max(0.0)),
                _ => x.tanh(),
            });
            mul(&trend(&returns, windows), &score)
        }
        3 | 4 => {
            let flow = sum(
                &mul(&direction(&returns, windows), &oi_leg(change, index == 3)),
                windows.main,
            );
            zip(&flow, &sum(&map(change, f64::abs), windows.main), |n, d| {
                Some(n / (d + EPS))
            })
        }
        5 => mul(
            &trend(&returns, windows),
            &map(&signed_efficiency(change, 0.0, windows), f64::abs),
        ),
        6 => {
            // At t, the most recent pair is (change[t-2], return[t-1]).
            let correlation = lag(
                &ts_corr(
                    &lag(change, 1),
                    &returns,
                    windows.baseline - 1,
                    windows.baseline - 1,
                ),
                1,
            );
            let shock = zip(change, &robust_scale(change, windows), |d, scale| {
                Some((d / scale).tanh())
            });
            mul(&correlation, &shock)
        }
        _ => unreachable!(),
    }
}

fn bar_position(close: &Values, high: &Values, low: &Values, open: Option<&Values>) -> Series {
    (0..close.len())
        .map(|i| {
            let (c, h, l) = (close[i]?, high[i]?, low[i]?);
            let numerator = match open {
                Some(open) => c - open[i]?,
                None => (c - l) - (h - c),
            };
            if h == l {
                Some(0.0)
            } else {
                ratio(numerator, h - l)
            }
        })
        .collect()
}

fn volume_asymmetry(returns: &Values, relative: &Values, windows: FlowWindows) -> Series {
    let mut result = vec![None; returns.len()];
    for (index, (returns, relative)) in returns
        .windows(windows.main)
        .zip(relative.windows(windows.main))
        .enumerate()
    {
        result[index + windows.main - 1] = (|| {
            let (mut up, mut down, mut up_count, mut down_count) = (0.0, 0.0, 0, 0);
            for (&r, &v) in returns.iter().zip(relative) {
                let (r, v) = (r?, v?);
                if r > 0.0 {
                    up += v;
                    up_count += 1;
                } else if r < 0.0 {
                    down += v;
                    down_count += 1;
                }
            }
            if up_count == 0 || down_count == 0 {
                return None;
            }
            let (up, down) = (up / up_count as f64, down / down_count as f64);
            ratio(up - down, up + down)
        })();
    }
    result
}

fn price_volume(index: usize, inputs: &[Series], windows: FlowWindows) -> Series {
    let close = &inputs[0];
    let vol = nonnegative(&inputs[1]);
    match index {
        6 | 7 => {
            let open = inputs.get(4).map(Vec::as_slice);
            weighted_mean(
                &bar_position(close, &inputs[2], &inputs[3], open),
                &vol,
                windows.main,
                0.0,
            )
        }
        8 => {
            let (high, low, notional) = (&inputs[2], &inputs[3], &inputs[4]);
            let price_volume = (0..close.len())
                .map(|i| {
                    let volume = vol[i]?;
                    if volume == 0.0 {
                        return Some(0.0);
                    }
                    notional[i].or_else(|| Some((close[i]? + high[i]? + low[i]?) / 3.0 * volume))
                })
                .collect::<Series>();
            let vwap = zip(
                &sum(&price_volume, windows.main),
                &sum(&vol, windows.main),
                |value, volume| (volume > 0.0).then(|| value / volume),
            );
            let deviation = zip(close, &vwap, |c, w| Some(c - w));
            deviation
                .into_iter()
                .zip(atr(close, high, low, windows.main))
                .map(|(d, a)| {
                    let d = d?;
                    with_atr(a, |a| Some(d / a))
                })
                .collect()
        }
        _ => {
            let returns = log_returns(close);
            match index {
                0 => zip(
                    &standardized_trend(&returns, windows),
                    &rvol(&vol, windows),
                    |r, v| Some(r / (1.0 + v)),
                ),
                1 => zip(
                    &weighted_mean(&returns, &relative_volume(&vol, windows), windows.main, 0.0),
                    &sigma(&returns, windows),
                    |r, s| Some(r / s),
                ),
                2 | 3 => signed_efficiency(
                    &mul(
                        &returns,
                        &excess(&relative_volume(&vol, windows), index == 2),
                    ),
                    EPS,
                    windows,
                ),
                4 => ts_corr(
                    &returns,
                    &map(&relative_volume(&vol, windows), f64::ln),
                    windows.main,
                    windows.main,
                ),
                5 => volume_asymmetry(&returns, &relative_volume(&vol, windows), windows),
                9 => zip(
                    &signed_efficiency(&mul(&returns, &vol), 0.0, windows),
                    &signed_efficiency(&returns, 0.0, windows),
                    |a, b| Some(a - b),
                ),
                _ => unreachable!(),
            }
        }
    }
}

fn volume_interest(index: usize, inputs: &[Series], windows: FlowWindows) -> Series {
    let has_price = index < 7;
    let offset = usize::from(has_price);
    let vol = nonnegative(&inputs[offset]);
    let change = &inputs[offset + 1];
    let per_volume = |activity: &Values| {
        zip(activity, &sum(&vol, windows.main), |n, d| {
            Some(n / (d + EPS))
        })
    };
    match index {
        7 => per_volume(&sum(&map(change, f64::abs), windows.main)),
        8 => ts_corr(
            &map(&vol, f64::ln_1p),
            &map(change, |d| d.abs().ln_1p()),
            windows.main,
            windows.main,
        ),
        9 => per_volume(&zip(
            &sum(&oi_leg(change, true), windows.main),
            &sum(&oi_leg(change, false), windows.main),
            |u, d| Some(2.0 * u.min(d)),
        )),
        _ => {
            let returns = log_returns(&inputs[0]);
            match index {
                0..=2 => {
                    let activity = match index {
                        0 => oi_leg(change, true),
                        1 => oi_leg(change, false),
                        _ => change.to_vec(),
                    };
                    mul(
                        &trend(&returns, windows),
                        &per_volume(&sum(&activity, windows.main)),
                    )
                }
                3 | 4 => per_volume(&sum(
                    &mul(&direction(&returns, windows), &oi_leg(change, index == 3)),
                    windows.main,
                )),
                5 | 6 => {
                    let activity = mul(&direction(&returns, windows), &oi_leg(change, index == 5));
                    let excess = excess(&relative_volume(&vol, windows), true);
                    zip(
                        &sum(&mul(&activity, &excess), windows.main),
                        &sum(&mul(&vol, &excess), windows.main),
                        |n, d| Some(n / (d + EPS)),
                    )
                }
                _ => unreachable!(),
            }
        }
    }
}

type Slots<'a> = HashMap<(&'a str, (&'a str, usize)), f64>;

fn volume_surprise(
    spec: FactorSpec,
    context: &FactorContext,
    data: &DataPool,
) -> Result<FactorSeries> {
    let input = data
        .future_minute_input()
        .ok_or_else(|| err("missing futures minute input configuration"))?;
    let same_contract = input.options().warmup_source == FutureWarmupSource::SameContract;
    let targets = context
        .target_dates
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let mut prior = VecDeque::<(i32, Slots<'_>)>::new();
    let mut output = Vec::new();
    for &date in &context.load_dates {
        let mut slots = Slots::new();
        if let Some(table) = data
            .minute(DatasetId::FutureMinute1m, date)
            .filter(|table| table.len > 0)
        {
            let day = data
                .future_minute_day_index(date)
                .ok_or_else(|| err("missing futures minute day index"))?;
            let times = table.required_utf8("trade_time")?;
            let vol = nonnegative(&table.required_f64_cast("vol")?);
            let active = input
                .selection(date)
                .map(|m| m.values().map(String::as_str).collect::<BTreeSet<_>>());
            for (code, indices) in &day.groups {
                let code = code.as_str();
                let emit = targets.contains(&date)
                    && active.as_ref().is_none_or(|active| active.contains(code));
                let product = if active.is_some() && emit && !same_contract {
                    product(code)
                } else {
                    None
                };
                let history = if emit {
                    prior
                        .iter()
                        .filter_map(|(date, slots)| {
                            input
                                .history_contract(*date, code, product.as_deref(), same_contract)
                                .map(|code| (code, slots))
                        })
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                // Some historical trading dates have the same clock time on two
                // calendar dates. Match occurrences in chronological order.
                let mut clock_counts = HashMap::new();
                let mut previous_time = None;
                for &row in indices {
                    let time = times[row].as_deref().expect("indexed minute timestamp");
                    if previous_time == Some(time) {
                        return Err(err(format!(
                            "duplicate minute timestamp {time} for {code} on {date}"
                        )));
                    }
                    previous_time = Some(time);
                    let slot = time.get(11..19).map(|clock| {
                        let count = clock_counts.entry(clock).or_insert(0);
                        let slot = (clock, *count);
                        *count += 1;
                        slot
                    });
                    let current = vol[row].map(f64::ln_1p);
                    if let Some((slot, value)) = slot.zip(current) {
                        slots.insert((code, slot), value);
                    }
                    if emit {
                        let value = current.zip(slot).and_then(|(current, slot)| {
                            let mut count = 0;
                            let (mut mean, mut m2) = (0.0, 0.0);
                            for &(code, slots) in &history {
                                if let Some(value) = slots.get(&(code, slot)) {
                                    count += 1;
                                    let delta = value - mean;
                                    mean += delta / count as f64;
                                    m2 += delta * (value - mean);
                                }
                            }
                            (count == SEASONAL_LOOKBACK_DAYS).then(|| {
                                (current - mean) / ((m2 / count as f64).max(0.0).sqrt() + EPS)
                            })
                        });
                        output.push(FactorValue {
                            key: FactorRowKey::Minute {
                                trade_date: date,
                                trade_time: time.into(),
                                ts_code: code.into(),
                            },
                            value,
                        });
                    }
                }
            }
        }
        prior.push_back((date, slots));
        if prior.len() > SEASONAL_LOOKBACK_DAYS {
            prior.pop_front();
        }
    }
    Ok(FactorSeries {
        spec,
        values: output,
    })
}
