mod inputs;
mod model;

use std::any::Any;
use std::collections::{HashMap, VecDeque};

use rayon::prelude::*;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::{err, Result};
use crate::factor::common::financial::add_months;
use crate::factor::{Factor, FactorUpdatePolicy};
use crate::operators::{cs_fill_median_by_group, cs_neutralize_regression, cs_zscore};

use self::inputs::{Feature, Inputs};
use super::hazq_monthly_inputs::Market;
use self::model::{fit, quantile, Method, TrainingMonth};

const HISTORY: usize = 24;
const MIN_MONTHS: usize = 12;
const PROVIDER: &str = "stock|daily|hazq_nonlinear";

macro_rules! outputs {
    ($($variant:ident, $id:literal, $feature:ident, $method:ident, $formula:literal;)+) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum Output { $($variant,)+ }
        const OUTPUTS: &[Output] = &[$(Output::$variant,)+];
        impl Output {
            fn id(self) -> &'static str { match self { $(Self::$variant => $id,)+ } }
            fn feature(self) -> Feature { match self { $(Self::$variant => Feature::$feature,)+ } }
            fn method(self) -> Method { match self { $(Self::$variant => Method::$method,)+ } }
            fn formula(self) -> &'static str { match self { $(Self::$variant => $formula,)+ } }
        }
    };
}

outputs! {
    DividendSpline, "div_yield_nl_spline", Dividend, Spline, "Daily basic dv_ttm; absent observations are not raw zero.";
    EpsGrowth, "eps_growth_nl_sawtooth", EpsGrowth, Saw, "Quarterly parent net profit / same-quarter period-end total_share; change versus q-4 divided by absolute prior EPS.";
    ParentProfit, "parent_net_profit_nl_spline", ParentProfit, Spline, "Single-quarter parent net profit; explicit proxy for the report's unavailable ex-nonrecurring earnings.";
    RetainedProfit, "undistr_profit_nl_spline", RetainedProfit, Spline, "Change in undistr_porfit versus the preceding quarter end.";
    Bet, "bet_cagr_nl_spline", Bet, Spline, "Static log1p(g*PE_TTM)/log1p(g), with g=two-year rolling consensus CAGR. No time-series standardization.";
    OperatingCash, "oper_cash_in_nl_spline", OperatingCash, Spline, "Single-quarter operating activity cash inflow c_inf_fr_operate_a.";
    RoeChange, "consensus_roe_fy2_chg_nl_quadratic", RoeChange, Quadratic, "Consensus FY2 ROE versus three month ends earlier for the same absolute fiscal year, divided by absolute prior ROE.";
    TaxRefund, "tax_refund_ttm_nl_quadratic", TaxRefund, Quadratic, "TTM cash tax refunds recp_tax_rends; four valid single quarters.";
    ParentComprehensive, "parent_compr_income_nl_spline", ParentComprehensive, Spline, "Single-quarter total comprehensive income attributable to the parent.";
    RoeLevel, "consensus_roe_fy3_nl_quadratic", RoeLevel, Quadratic, "Consensus ROE FY3 level.";
    IncomeTax, "income_tax_nl_sawtooth", IncomeTax, Saw, "Single-quarter income_tax.";
    ComprehensiveGrowth, "compr_income_yoy_nl_sawtooth", ComprehensiveGrowth, Saw, "Single-quarter total comprehensive income YoY change divided by absolute prior value.";
    FxCash, "fx_cash_ttm_nl_sawtooth", FxCash, Saw, "TTM impact of currency movements on cash eff_fx_flu_cash; four valid single quarters.";
    TaxPayable, "taxes_payable_mv_nl_quadratic", TaxPayable, Quadratic, "Quarter-to-quarter change in taxes_payable / month-end market value in yuan.";
    Minority, "minority_equity_mv_nl_quadratic", Minority, Quadratic, "Quarter-to-quarter change in minority_int / month-end market value in yuan.";
    DividendThreshold, "div_yield_nl_threshold", Dividend, Threshold, "Daily basic dv_ttm; absent observations are not raw zero.";
    Coverage, "analyst_coverage_3m_nl_quadratic", Coverage, Quadratic, "Deduplicated report count over three calendar months, including zero coverage.";
    Bp, "bp_nl_spline", Bp, Spline, "Latest visible parent equity / month-end total market value in yuan.";
    Gap, "earnings_open_gap_nl_spline", Gap, Spline, "Latest formal earnings report within six calendar months. First trading session strictly after disclosure; open/pre_close - 1 minus the non-BJ mean that day.";
}

#[derive(Default)]
struct State {
    anchor: Option<i32>,
    pending: Option<Snapshot>,
    history: VecDeque<TrainingMonth>,
    held: HashMap<String, Vec<Option<f64>>>,
}

struct Snapshot {
    codes: Vec<String>,
    groups: Vec<Option<String>>,
    size: Vec<Option<f64>>,
    features: Vec<Vec<Option<f64>>>,
}

impl Factor for Output {
    fn spec(&self) -> FactorSpec {
        let feature = self.feature();
        let mut tags = vec![
            "HAZQ",
            "nonlinear",
            "deprecated",
            "monthly_update",
            "daily",
            "neutralize",
            "pit",
        ];
        if feature != Feature::Coverage {
            tags.push("fundamental");
        }
        if feature.uses_consensus() || feature == Feature::Coverage {
            tags.push("analyst");
        }
        if feature == Feature::Gap {
            tags.push("earnings_announcement");
        }
        FactorSpec {
            id: self.id().into(),
            aliases: vec![],
            name: self.id().into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: tags.into_iter().map(str::to_owned).collect(),
            description: format!(
                "{} {:?}; fit at month-end on 24 strictly preceding cross-sections with labels realized by this close, requiring at least 12 valid months. +                 Training target: next-session adjusted open to next month-end adjusted close. Missing features filled by SW L1 median, 5 raw MAD clipped using observed inputs, then z-scored and SW L1/SIZE neutralized. +                 Strip linear feature, industry and SIZE from model scores. Hold final month-end values daily. No BJ.",
                self.formula(), self.method()
            ),
            dependencies: inputs::requirements(feature),
            intraday_raw_dependencies: vec![],
            lookback: Lookback {
                trading_days: if feature == Feature::Gap { 720 } else { 590 },
            },
        }
    }

    fn requirements_for_context(&self, context: &FactorContext) -> Vec<DataRequest> {
        let mut ends = Vec::new();
        let mut entries = Vec::new();
        for pair in context.load_dates.windows(2) {
            if pair[0] / 100 != pair[1] / 100 {
                ends.push(pair[0]);
                entries.push(pair[1]);
            }
        }
        ends.extend(context.load_dates.last().copied());
        let mut price_dates = ends.clone();
        price_dates.extend(entries);
        let mut requirements = self.spec().dependencies;
        for request in &mut requirements {
            let dates = match request.dataset {
                DatasetId::StockDailyBasic
                | DatasetId::StockConsensus
                | DatasetId::StockBarraDaily => &ends,
                DatasetId::StockDailyPv if self.feature() == Feature::Gap => &context.load_dates,
                DatasetId::StockDailyPv | DatasetId::StockAdjFactor => &price_dates,
                _ => continue,
            };
            *request = request.clone().with_explicit_dates(dates.clone());
        }
        requirements
    }

    fn compute_provider_key(&self) -> String {
        PROVIDER.into()
    }
    fn update_policy(&self) -> FactorUpdatePolicy {
        FactorUpdatePolicy::FinancialEventStateDailyFast
    }
    fn initial_compute_state(&self, _: &[String]) -> Box<dyn Any + Send> {
        Box::<State>::default()
    }

    fn warmup_with_state(&self, state: &(dyn Any + Send), start_date: i32) -> Option<usize> {
        let anchor = state.downcast_ref::<State>()?.anchor?;
        if start_date > add_months(anchor, 2) {
            return None;
        }
        Some(if self.feature() == Feature::Gap {
            170
        } else {
            115
        })
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        compute(&[*self], context, data, &mut State::default())?
            .pop()
            .ok_or_else(|| err("missing HAZQ nonlinear output"))
    }

    fn compute_many(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<FactorSeries>> {
        self.compute_many_stateful(ids, context, data, &mut State::default())
    }

    fn compute_many_stateful(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
        state: &mut (dyn Any + Send),
    ) -> Result<Vec<FactorSeries>> {
        let outputs = OUTPUTS
            .iter()
            .copied()
            .filter(|o| ids.iter().any(|id| id == o.id()))
            .collect::<Vec<_>>();
        compute(
            &outputs,
            context,
            data,
            state
                .downcast_mut()
                .ok_or_else(|| err("HAZQ nonlinear state mismatch"))?,
        )
    }
}

fn compute(
    outputs: &[Output],
    context: &FactorContext,
    data: &DataPool,
    state: &mut State,
) -> Result<Vec<FactorSeries>> {
    if outputs.is_empty() || context.target_dates.is_empty() {
        return Ok(vec![]);
    }
    if state
        .anchor
        .is_some_and(|anchor| context.start_date > add_months(anchor, 2))
    {
        *state = State::default();
    }
    let panel = data.stock_universe_panel()?;
    let calendar = data.trading_calendar()?;
    let targets = panel.slice_dates(&context.target_dates);
    let Some(first) = calendar.month_end_on_or_before(context.target_dates[0]) else {
        return empty(outputs, &targets);
    };
    let last = *context.target_dates.last().unwrap();
    let mut anchors: Vec<_> = panel
        .dates()
        .iter()
        .copied()
        .filter(|&d| {
            d <= last
                && state.anchor.is_none_or(|old| d > old)
                && calendar.month_end_on_or_before(d) == Some(d)
        })
        .collect();
    if state.anchor.is_none() {
        let discard = anchors
            .partition_point(|&d| d < first)
            .saturating_sub(HISTORY);
        anchors.drain(..discard);
    }
    let features = outputs.iter().fold(Vec::new(), |mut cols, output| {
        if !cols.contains(&output.feature()) {
            cols.push(output.feature());
        }
        cols
    });
    let cache_methods: Vec<_> = features
        .iter()
        .map(|&feature| {
            let has = |method| {
                outputs
                    .iter()
                    .any(|o| o.feature() == feature && o.method() == method)
            };
            (
                has(Method::Quadratic) || has(Method::Saw),
                has(Method::Threshold),
            )
        })
        .collect();
    let mut values = vec![vec![None; targets.shape_len()]; outputs.len()];
    let inputs = (!anchors.is_empty())
        .then(|| Inputs::new(data, &features))
        .transpose()?;
    let market = (!anchors.is_empty())
        .then(|| Market::new(data, features.contains(&Feature::Gap)))
        .transpose()?;
    let mut anchors = anchors.into_iter().peekable();
    for (day, &date) in targets.dates().iter().enumerate() {
        while let Some(anchor) = anchors.next_if(|d| *d <= date) {
            let market = market.as_ref().expect("market inputs for month-end");
            if let Some(previous) = state.pending.take() {
                let previous_anchor = state.anchor.expect("pending sample has an anchor");
                if let Some(entry) = calendar
                    .open_date_after(previous_anchor, 1)
                    .filter(|&d| d <= anchor)
                {
                    let y = market.labels(&previous.codes, entry, anchor);
                    state
                        .history
                        .push_back(TrainingMonth::new(previous, y, &cache_methods));
                    if state.history.len() > HISTORY {
                        state.history.pop_front();
                    }
                }
            }
            let current = inputs
                .as_ref()
                .expect("fundamental inputs for month-end")
                .snapshot(anchor, panel, calendar, market, &features)?;
            if anchor >= first {
                state.held.clear();
                if state.history.len() == HISTORY {
                    let column_outputs: Vec<_> = outputs
                        .par_iter()
                        .map(|output| {
                            let col = features
                                .iter()
                                .position(|&f| f == output.feature())
                                .unwrap();
                            fit(output.method(), col, &state.history)
                                .map(|fit| {
                                    fit.score(
                                        &current.features[col],
                                        &current.groups,
                                        &current.size,
                                    )
                                })
                                .unwrap_or_else(|| vec![None; current.codes.len()])
                        })
                        .collect();
                    state
                        .held
                        .extend(current.codes.iter().enumerate().filter_map(|(i, code)| {
                            current.groups[i].as_ref()?;
                            Some((code.clone(), column_outputs.iter().map(|c| c[i]).collect()))
                        }));
                }
            }
            state.anchor = Some(anchor);
            state.pending = Some(current);
        }
        if state.anchor != calendar.month_end_on_or_before(date) {
            continue;
        }
        let n = targets.instruments().len();
        for (i, code) in targets.instruments().iter().enumerate() {
            let offset = day * n + i;
            if !targets.is_present_offset(offset) {
                continue;
            }
            if let Some(held) = state.held.get(code) {
                for (out, value) in values.iter_mut().zip(held) {
                    out[offset] = *value;
                }
            }
        }
    }
    values
        .into_iter()
        .zip(outputs)
        .map(|(v, output)| {
            Ok(targets
                .column_from_values(v)?
                .to_factor_series(output.spec()))
        })
        .collect()
}

fn empty(
    outputs: &[Output],
    panel: &crate::factor::common::DailyPanel,
) -> Result<Vec<FactorSeries>> {
    outputs
        .iter()
        .map(|output| {
            Ok(panel
                .column_from_values(vec![None; panel.shape_len()])?
                .to_factor_series(output.spec()))
        })
        .collect()
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

fn prepare(
    mut raw: Vec<Option<f64>>,
    groups: &[Option<String>],
    size: &[Option<f64>],
) -> Vec<Option<f64>> {
    let mut observed: Vec<_> = raw.iter().flatten().copied().collect();
    if observed.is_empty() {
        return raw;
    }
    observed.sort_by(f64::total_cmp);
    let center = quantile(&observed, 0.5);
    for x in &mut observed {
        *x = (*x - center).abs();
    }
    observed.sort_by(f64::total_cmp);
    let bound = 5.0 * quantile(&observed, 0.5);
    raw = cs_fill_median_by_group(&raw, groups);
    if bound > 0.0 {
        for x in raw.iter_mut().flatten() {
            *x = x.clamp(center - bound, center + bound);
        }
    }
    cs_neutralize_regression(&cs_zscore(&raw), &[size], Some(groups), None)
}
