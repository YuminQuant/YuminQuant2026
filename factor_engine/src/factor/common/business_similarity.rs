use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

use jieba_rs::Jieba;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::{err, Result};
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::{
    ClassificationLevel, ClassificationMap, DailyPanel, FinancialEventSchedule, FinancialPitReader,
    MainBusinessReader, ReportTypePreference,
};
use crate::factor::{Factor, FactorUpdatePolicy};

const PROVIDER: &str = "stock|daily|business_similarity";
const HISTORY_YEARS: i32 = 3;
const FINANCIAL_QUARTERS: usize = 16;
// To bootstrap the last held month-end, we need the full month ending there and its opening anchor.
const MONTHLY_LOOKBACK: usize = 66;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Output {
    Centrality,
    Complexity,
    Linkage,
    LinkageComplex,
}

const OUTPUTS: [Output; 4] = [
    Output::Centrality,
    Output::Complexity,
    Output::Linkage,
    Output::LinkageComplex,
];

impl Output {
    fn id(self) -> &'static str {
        match self {
            Self::Centrality => "business_centrality",
            Self::Complexity => "business_complexity",
            Self::Linkage => "business_linkage",
            Self::LinkageComplex => "business_linkage_complex",
        }
    }

    fn is_monthly(self) -> bool {
        matches!(self, Self::Linkage | Self::LinkageComplex)
    }

    fn needs_industry(self) -> bool {
        matches!(self, Self::Complexity | Self::LinkageComplex)
    }
}

impl Factor for Output {
    fn spec(&self) -> FactorSpec {
        let mut dependencies = vec![
            DataRequest::financial_quarters(
                DatasetId::StockMainBusiness,
                &["bz_item", "bz_type", "update_flag"],
                FINANCIAL_QUARTERS,
            ),
            DataRequest::financial_quarters(
                DatasetId::StockBalanceSheet,
                &["total_assets"],
                FINANCIAL_QUARTERS,
            ),
        ];
        let mut tags = vec![
            "MSZQ",
            "cs_network",
            "fundamental",
            "mainbz",
            "pit",
            "daily",
        ];
        if matches!(self, Self::Centrality | Self::Complexity) {
            tags.push("deprecated");
        }
        if self.needs_industry() {
            dependencies.push(DataRequest::new(
                DatasetId::StockCiClassification,
                &["l1_code"],
            ));
        }
        if self.is_monthly() {
            tags.extend(["price_volume", "monthly_update"]);
            dependencies.extend([
                DataRequest::new(DatasetId::StockDailyPv, &["close", "amount"]).with_panel_only(),
                DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only(),
                DataRequest::new(DatasetId::StockDailyBasic, &["total_mv"]).with_panel_only(),
            ]);
        }
        let (name, alias, formula) = match self {
            Self::Centrality => ("Business Centrality", "Centrality", "Sum of cosine similarities to other stocks."),
            Self::Complexity => ("Business Complexity", "Complexity", "Mean cosine similarity to stocks outside the CITIC L1 industry minus the mean within the industry, excluding self."),
            Self::Linkage => ("Business Linkage", "Linkage", "At actual month-end, similarity x monthly trading amount x month-end market cap weighted peer return minus own adjusted monthly return; hold until the next month-end."),
            Self::LinkageComplex => ("Complexity Adjusted Business Linkage", "Linkage_Complex", "Product of business linkage and business complexity, both evaluated at actual month-end and held until the next month-end."),
        };
        FactorSpec {
            id: self.id().into(),
            aliases: vec![alias.into()],
            name: name.into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: tags.into_iter().map(str::to_owned).collect(),
            description: format!("{formula} Cosine uses deduplicated Jieba terms from annual mainbz product names (update_flag=0), gated by formal consolidated balance-sheet disclosure. Carry the last usable annual report in the three prior report years. No BJ, neutralization or imputation."),
            dependencies,
            intraday_raw_dependencies: vec![],
            lookback: Lookback { trading_days: if self.is_monthly() { MONTHLY_LOOKBACK } else { 0 } },
        }
    }

    fn requirements_for_context(&self, context: &FactorContext) -> Vec<DataRequest> {
        let mut anchors = context
            .load_dates
            .windows(2)
            .filter(|pair| pair[0] / 100 != pair[1] / 100)
            .map(|pair| pair[0])
            .collect::<Vec<_>>();
        anchors.extend(context.load_dates.last().copied());
        self.spec()
            .dependencies
            .into_iter()
            .map(|request| {
                if matches!(
                    request.dataset,
                    DatasetId::StockAdjFactor | DatasetId::StockDailyBasic
                ) {
                    request.with_explicit_dates(anchors.clone())
                } else {
                    request
                }
            })
            .collect()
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

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        compute_outputs(&[*self], context, data, &mut State::default())?
            .pop()
            .ok_or_else(|| err("missing business similarity output"))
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
        let outputs: Vec<_> = OUTPUTS
            .into_iter()
            .filter(|output| ids.iter().any(|id| id == output.id()))
            .collect();
        compute_outputs(
            &outputs,
            context,
            data,
            state
                .downcast_mut()
                .ok_or_else(|| err("business similarity state mismatch"))?,
        )
    }
}

#[derive(Clone, PartialEq)]
struct Terms {
    ids: Arc<[usize]>,
    inv_norm: f64,
}

#[derive(Default)]
struct State {
    tokens: HashMap<String, usize>,
    reports: BTreeMap<i32, HashMap<String, Option<Terms>>>,
    stocks: Vec<String>,
    active: Vec<bool>,
    graph: Vec<Option<Terms>>,
    as_of: Option<i32>,
    centrality: Option<Vec<Option<f64>>>,
    industry: Vec<Option<String>>,
    complexity: Option<Vec<Option<f64>>>,
    held_date: Option<i32>,
    held: HashMap<String, [Option<f64>; 2]>,
}

struct FinancialInputs<'a> {
    balance: FinancialPitReader<'a>,
    mainbz: MainBusinessReader<'a>,
    events: FinancialEventSchedule,
}

impl State {
    fn refresh(&mut self, date: i32, panel: &DailyPanel, financial: &FinancialInputs<'_>) {
        let Ok(day) = panel.dates().binary_search(&date) else {
            return;
        };
        let stocks = panel.instruments();
        let offset = day * stocks.len();
        let year = date / 10_000;
        let minimum = (year - HISTORY_YEARS) * 10_000 + 1231;
        let changed = self.stocks != stocks;
        let time_update = self
            .as_of
            .is_none_or(|old| old > date || old / 10_000 != year)
            || financial.events.has_event_after_until(self.as_of, date);
        if changed {
            self.stocks = stocks.to_vec();
            self.active = vec![false; stocks.len()];
            self.graph = vec![None; stocks.len()];
        }
        let mut graph_changed = changed;
        for (i, code) in stocks.iter().enumerate() {
            let active = !is_bj_stock(code) && panel.is_present_offset(offset + i);
            if active == self.active[i] && (!active || !time_update) {
                continue;
            }
            self.active[i] = active;
            let terms = active
                .then(|| {
                    financial
                        .balance
                        .end_dates(code)
                        .rev()
                        .skip_while(|&period| period >= date)
                        .take_while(|&period| period >= minimum)
                        .filter(|&period| period % 10_000 == 1231)
                        .filter(|&period| {
                            financial
                                .balance
                                .record_for_end_date(code, date, period)
                                .is_some()
                        })
                        .find_map(|period| {
                            self.reports
                                .entry(period)
                                .or_default()
                                .entry(code.clone())
                                .or_insert_with(|| {
                                    load_terms(&financial.mainbz, code, period, &mut self.tokens)
                                })
                                .clone()
                        })
                })
                .flatten();
            if self.graph[i] != terms {
                self.graph[i] = terms;
                graph_changed = true;
            }
        }
        self.as_of = Some(date);
        self.reports.retain(|&period, _| period >= minimum);
        if graph_changed {
            self.centrality = None;
            self.complexity = None;
        }
    }

    fn centrality(&mut self) -> &[Option<f64>] {
        self.centrality
            .get_or_insert_with(|| centrality(&self.graph, self.tokens.len()))
    }

    fn complexity(&mut self, date: i32, classification: &ClassificationMap) -> &[Option<f64>] {
        if self.complexity.is_none()
            || self
                .stocks
                .iter()
                .zip(&self.industry)
                .any(|(code, group)| group.as_deref() != classification.group_for(date, code))
        {
            self.industry = classification.groups_for(date, &self.stocks);
            self.complexity = Some(complexity(&self.graph, &self.industry, self.tokens.len()));
        }
        self.complexity.as_deref().unwrap_or_default()
    }
}

fn generic_item(value: &str) -> bool {
    matches!(
        value,
        "\u{5176}\u{4ed6}"
            | "\u{5176}\u{4ed6}\u{4e1a}\u{52a1}"
            | "\u{5176}\u{4ed6}\u{4e3b}\u{8425}\u{4e1a}\u{52a1}"
            | "\u{5176}\u{4ed6}\u{4ea7}\u{54c1}"
            | "\u{5408}\u{8ba1}"
            | "\u{5c0f}\u{8ba1}"
            | "\u{603b}\u{8ba1}"
            | "\u{4e3b}\u{8425}\u{4e1a}\u{52a1}"
            | "\u{4e3b}\u{8425}\u{4e1a}\u{52a1}\u{5408}\u{8ba1}"
            | "\u{4e1a}\u{52a1}"
            | "\u{4ea7}\u{54c1}"
            | "\u{7684}"
    )
}

fn load_terms(
    mainbz: &MainBusinessReader<'_>,
    code: &str,
    period: i32,
    vocabulary: &mut HashMap<String, usize>,
) -> Option<Terms> {
    static TOKENIZER: OnceLock<Jieba> = OnceLock::new();
    let mut ids = Vec::new();
    for row in mainbz.records_for_end_date(code, period) {
        if row.update_flag() != 0 || row.bz_type() != Some("P") {
            continue;
        }
        let Some(item) = row
            .bz_item()
            .map(str::trim)
            .filter(|v| !v.is_empty() && !generic_item(v))
        else {
            continue;
        };
        for word in TOKENIZER.get_or_init(Jieba::new).cut(item, true) {
            let word = word.trim();
            if generic_item(word) || !word.chars().any(char::is_alphabetic) {
                continue;
            }
            let next = vocabulary.len();
            ids.push(*vocabulary.entry(word.to_ascii_lowercase()).or_insert(next));
        }
    }
    ids.sort_unstable();
    ids.dedup();
    (!ids.is_empty()).then(|| Terms {
        inv_norm: (ids.len() as f64).sqrt().recip(),
        ids: ids.into(),
    })
}

fn centrality(graph: &[Option<Terms>], vocabulary: usize) -> Vec<Option<f64>> {
    let mut sum = vec![0.0; vocabulary];
    let mut peers = 0;
    for terms in graph.iter().flatten() {
        peers += 1;
        for &id in terms.ids.iter() {
            sum[id] += terms.inv_norm;
        }
    }
    graph
        .iter()
        .map(|terms| {
            let terms = terms.as_ref()?;
            (peers > 1).then(|| (dot(terms, &sum) - 1.0).max(0.0))
        })
        .collect()
}

fn complexity(
    graph: &[Option<Terms>],
    groups: &[Option<String>],
    vocabulary: usize,
) -> Vec<Option<f64>> {
    let mut sum = vec![0.0; vocabulary];
    let mut n = 0;
    let mut by_group: HashMap<&str, (usize, HashMap<usize, f64>)> = HashMap::new();
    for (terms, group) in graph.iter().zip(groups) {
        let (Some(terms), Some(group)) = (terms, group.as_deref()) else {
            continue;
        };
        n += 1;
        let (count, terms_sum) = by_group.entry(group).or_default();
        *count += 1;
        for &id in terms.ids.iter() {
            sum[id] += terms.inv_norm;
            *terms_sum.entry(id).or_default() += terms.inv_norm;
        }
    }
    graph
        .iter()
        .zip(groups)
        .map(|(terms, group)| {
            let terms = terms.as_ref()?;
            let (count, terms_sum) = by_group.get(group.as_deref()?)?;
            if *count <= 1 || *count == n {
                return None;
            }
            let group_dot = terms.inv_norm
                * terms
                    .ids
                    .iter()
                    .map(|id| terms_sum.get(id).copied().unwrap_or_default())
                    .sum::<f64>();
            let inside = (group_dot - 1.0).max(0.0) / (*count - 1) as f64;
            let outside = (dot(terms, &sum) - group_dot).max(0.0) / (n - *count) as f64;
            Some(outside - inside)
        })
        .collect()
}

fn positive(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite() && *v > 0.0)
}

fn dot(terms: &Terms, sums: &[f64]) -> f64 {
    terms.inv_norm * terms.ids.iter().map(|&id| sums[id]).sum::<f64>()
}

fn linkage(
    graph: &[Option<Terms>],
    returns: &[Option<f64>],
    weights: &[Option<f64>],
    vocabulary: usize,
) -> Vec<Option<f64>> {
    let mut sum_weight = vec![0.0; vocabulary];
    let mut sum_return = vec![0.0; vocabulary];
    // For symmetric cosine X X^T, accumulate X^T w and X^T (w * r) instead of storing any edges.
    for ((terms, ret), weight) in graph.iter().zip(returns).zip(weights) {
        if let (Some(terms), Some(ret), Some(weight)) = (terms, ret, weight) {
            let scaled = terms.inv_norm * weight;
            for &id in terms.ids.iter() {
                sum_weight[id] += scaled;
                sum_return[id] += scaled * ret;
            }
        }
    }
    graph
        .iter()
        .zip(returns)
        .zip(weights)
        .map(|((terms, ret), weight)| {
            let terms = terms.as_ref()?;
            let ret = (*ret)?;
            let own = weight.unwrap_or(0.0);
            let gross = dot(terms, &sum_weight);
            let denominator = gross - own;
            // Exclude self. Ignore floating-point residue when the only overlap is self.
            if denominator <= gross.abs() * (16.0 * f64::EPSILON) {
                return None;
            }
            let value = (dot(terms, &sum_return) - own * ret) / denominator - ret;
            value.is_finite().then_some(value)
        })
        .collect()
}

struct MonthlyMarket {
    dates: Vec<i32>,
    adjusted: Vec<Option<f64>>,
    mv: Vec<Option<f64>>,
    amounts: Arc<[Option<f64>]>,
}

impl MonthlyMarket {
    fn new(universe: &DailyPanel, data: &DataPool) -> Result<Self> {
        let calendar = data.trading_calendar()?;
        let dates: Vec<_> = universe
            .dates()
            .iter()
            .copied()
            .filter(|&day| calendar.month_end_on_or_before(day) == Some(day))
            .collect();
        let anchors = universe.slice_dates(&dates);
        let pv = data.daily_panel(DatasetId::StockDailyPv)?;
        let close = anchors.column_from_panel(pv, "close")?;
        let adj = anchors
            .column_from_panel(data.daily_panel(DatasetId::StockAdjFactor)?, "adj_factor")?;
        let pv_amount = universe.column_from_panel(pv, "amount")?;
        let adjusted = close
            .values()
            .iter()
            .zip(adj.values())
            .map(|(&c, &a)| positive(Some(positive(c)? * positive(a)?)))
            .collect();
        Ok(Self {
            dates,
            adjusted,
            mv: anchors
                .column_from_panel(data.daily_panel(DatasetId::StockDailyBasic)?, "total_mv")?
                .values()
                .to_vec(),
            amounts: Arc::from(pv_amount.values()),
        })
    }

    fn inputs(
        &self,
        date: i32,
        previous: i32,
        panel: &DailyPanel,
    ) -> Option<(Vec<Option<f64>>, Vec<Option<f64>>)> {
        let width = panel.instruments().len();
        let anchor = self.dates.binary_search(&date).ok()? * width;
        let start = self.dates.binary_search(&previous).ok()? * width;
        let daily_start = panel.dates().binary_search(&previous).ok()? + 1;
        let daily_end = panel.dates().binary_search(&date).ok()? + 1;
        let mut amounts = vec![0.0; width];
        for day in daily_start..daily_end {
            for (total, &amount) in amounts
                .iter_mut()
                .zip(&self.amounts[day * width..(day + 1) * width])
            {
                if let Some(amount) = positive(amount) {
                    *total += amount;
                }
            }
        }
        let returns = (0..width)
            .map(|i| {
                let value = self.adjusted[anchor + i]? / self.adjusted[start + i]? - 1.0;
                value.is_finite().then_some(value)
            })
            .collect();
        let weights = amounts
            .into_iter()
            .enumerate()
            .map(|(i, amount)| positive(Some(amount * positive(self.mv[anchor + i])?)))
            .collect();
        Some((returns, weights))
    }
}

fn compute_outputs(
    outputs: &[Output],
    context: &FactorContext,
    data: &DataPool,
    state: &mut State,
) -> Result<Vec<FactorSeries>> {
    if outputs.is_empty() {
        return Ok(vec![]);
    }
    let universe = data.stock_universe_panel()?;
    let targets = universe.slice_dates(&context.target_dates);
    let mut values = vec![vec![None; targets.shape_len()]; outputs.len()];
    let balance = data.financial_reader(
        DatasetId::StockBalanceSheet,
        ReportTypePreference::balance_sheet_consolidated(),
    )?;
    let events = FinancialEventSchedule::from_pit_readers(std::slice::from_ref(&balance));
    let financial = FinancialInputs {
        balance,
        mainbz: data.main_business_reader()?,
        events,
    };
    let classification = outputs
        .iter()
        .any(|v| v.needs_industry())
        .then(|| {
            ClassificationMap::from_table(
                data.daily(DatasetId::StockCiClassification)?,
                ClassificationLevel::Sector,
            )
        })
        .transpose()?;
    let monthly = outputs
        .iter()
        .any(|v| v.is_monthly())
        .then(|| MonthlyMarket::new(universe, data))
        .transpose()?;
    let calendar = data.trading_calendar()?;
    let width = targets.instruments().len();
    if targets.instruments() != universe.instruments() {
        return Err(err(
            "business similarity target instruments are not aligned",
        ));
    }
    for (day, &date) in targets.dates().iter().enumerate() {
        if let Some(market) = &monthly {
            let anchor = calendar.month_end_on_or_before(date);
            if anchor != state.held_date {
                state.held.clear();
                state.held_date = anchor;
                if let Some(anchor) = anchor {
                    let previous = calendar.previous_open(anchor / 100 * 100 + 1);
                    if let Some((returns, weights)) =
                        previous.and_then(|p| market.inputs(anchor, p, universe))
                    {
                        state.refresh(anchor, universe, &financial);
                        let link = linkage(&state.graph, &returns, &weights, state.tokens.len());
                        let adjusted: Vec<_> = if outputs.contains(&Output::LinkageComplex) {
                            link.iter()
                                .zip(state.complexity(anchor, classification.as_ref().unwrap()))
                                .map(|(&link, &value)| Some(link? * value?))
                                .collect()
                        } else {
                            vec![None; width]
                        };
                        state.held.extend(
                            targets
                                .instruments()
                                .iter()
                                .cloned()
                                .zip(link.into_iter().zip(adjusted).map(|(a, b)| [a, b])),
                        );
                    }
                }
            }
        }
        if outputs.iter().any(|v| !v.is_monthly()) {
            state.refresh(date, universe, &financial);
        }
        let offset = day * width;
        for (output, buffer) in outputs.iter().copied().zip(&mut values) {
            match output {
                Output::Centrality => {
                    buffer[offset..offset + width].copy_from_slice(state.centrality())
                }
                Output::Complexity => buffer[offset..offset + width]
                    .copy_from_slice(state.complexity(date, classification.as_ref().unwrap())),
                Output::Linkage | Output::LinkageComplex => {
                    let leg = usize::from(output == Output::LinkageComplex);
                    for (i, code) in targets.instruments().iter().enumerate() {
                        if targets.is_present_offset(offset + i) {
                            buffer[offset + i] = state.held.get(code).and_then(|row| row[leg]);
                        }
                    }
                }
            }
        }
    }
    outputs
        .iter()
        .zip(values)
        .map(|(output, values)| {
            Ok(targets
                .column_from_values(values)?
                .to_factor_series(output.spec()))
        })
        .collect()
}
