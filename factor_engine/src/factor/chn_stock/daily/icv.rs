use std::any::Any;
use std::collections::HashMap;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::{err, Result};
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::vector::clean;
use crate::factor::common::{
    ClassificationLevel, ClassificationMap, FinancialPitReader, ReportTypePreference,
};
use crate::factor::{Factor, FactorUpdatePolicy};
use crate::operators::cs_neutralize_regression;

const ID: &str = "icv";
const HISTORY_QUARTERS: usize = 160;
const HISTORICAL_GROWTH: f64 = 1.15;
const RD_RETENTION: f64 = 0.50;
const SGA_RETENTION: f64 = 0.80;
const SGA_CAPITALIZED_SHARE: f64 = 0.15;

struct Icv;

pub fn create() -> Box<dyn Factor> {
    Box::new(Icv)
}

#[derive(Default)]
struct State {
    anchor: Option<i32>,
    held: HashMap<String, f64>,
    books: HashMap<String, CapitalBook>,
}

impl Factor for Icv {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: ID.into(),
            aliases: vec!["ICV".into()],
            name: "Intangible Capital Value".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: [
                "GSZQ", "fundamental", "financial", "valuation", "pit", "monthly_update",
                "neutralize", "size", "sector", "daily",
            ]
                .into_iter().map(str::to_owned).collect(),
            description: "GSZQ approximation: (R&D capital + selling and administrative capital - goodwill) / total market value. Uses matched annual PIT income and balance statements. Expensed R&D proxies for total R&D, and selling plus administrative expenses proxy for payroll and promotion. Annual retention is 50% for R&D and 80% for selling and administrative capital; 15% of selling and administrative expenses are capitalized. Initialize each stock at its first valid input using 15% historical growth and listing year as an age proxy. Without disclosed R&D, use only selling and administrative capital less goodwill; once initialized, missing annual flows only depreciate the stock. Blank goodwill on a valid statement is zero. Exclude BJ, neutralize by SW L1 and Barra SIZE at month-end, and hold the residual daily.".into(),
            dependencies: vec![
                DataRequest::financial_quarters(
                    DatasetId::StockIncome,
                    &["rd_exp", "sell_exp", "admin_exp"],
                    HISTORY_QUARTERS,
                ).with_annual_financial_only(),
                DataRequest::financial_quarters(
                    DatasetId::StockBalanceSheet,
                    &["goodwill"],
                    HISTORY_QUARTERS,
                ).with_annual_financial_only(),
                DataRequest::new(DatasetId::StockBasic, &["list_date"]),
                DataRequest::new(DatasetId::StockDailyBasic, &["total_mv"]).with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![],
            lookback: Lookback { trading_days: 32 },
        }
    }

    fn requirements_for_context(&self, context: &FactorContext) -> Vec<DataRequest> {
        let dates = &context.load_dates;
        let candidates: Vec<_> = dates
            .windows(2)
            .filter(|pair| pair[0] / 100 != pair[1] / 100)
            .map(|pair| pair[0])
            .chain(dates.last().copied())
            .collect();
        self.spec()
            .dependencies
            .into_iter()
            .map(|request| match request.dataset {
                DatasetId::StockDailyBasic | DatasetId::StockBarraDaily => {
                    request.with_explicit_dates(candidates.clone())
                }
                _ => request,
            })
            .collect()
    }

    fn update_policy(&self) -> FactorUpdatePolicy {
        FactorUpdatePolicy::FinancialEventStateDailyFast
    }

    fn initial_compute_state(&self, _: &[String]) -> Box<dyn Any + Send> {
        Box::<State>::default()
    }

    fn compute(&self, context: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.run(context, data, &mut State::default())
    }

    fn compute_many_stateful(
        &self,
        ids: &[String],
        context: &FactorContext,
        data: &DataPool,
        state: &mut (dyn Any + Send),
    ) -> Result<Vec<FactorSeries>> {
        if !ids.iter().any(|id| id == ID) {
            return Ok(vec![]);
        }
        let state = state
            .downcast_mut()
            .ok_or_else(|| err("icv state mismatch"))?;
        Ok(vec![self.run(context, data, state)?])
    }
}

impl Icv {
    fn run(
        &self,
        context: &FactorContext,
        data: &DataPool,
        state: &mut State,
    ) -> Result<FactorSeries> {
        let universe = data.stock_universe_panel()?;
        let calendar = data.trading_calendar()?;
        let targets = universe.slice_dates(&context.target_dates);
        let anchors: Vec<_> = targets
            .dates()
            .iter()
            .map(|&date| calendar.month_end_on_or_before(date))
            .collect();
        let needed_anchors: Vec<_> = anchors
            .iter()
            .enumerate()
            .filter_map(|(idx, &anchor)| {
                anchor.filter(|&date| {
                    state.anchor.is_none_or(|old| date > old)
                        && (idx == 0 || anchors[idx - 1] != anchor)
                })
            })
            .collect();
        let month_ends = universe.slice_dates(&needed_anchors);
        if month_ends.dates() != needed_anchors {
            return Err(err("icv month-end missing from warmup panel"));
        }
        let inputs = if needed_anchors.is_empty() {
            None
        } else {
            let basic = data.daily(DatasetId::StockBasic)?;
            let codes = basic.required_utf8("ts_code")?;
            let list_dates = basic.required_i32_date_cast("list_date")?;
            let listing_years: HashMap<_, _> = codes
                .iter()
                .zip(list_dates)
                .filter_map(|(code, date)| Some((code.as_deref()?, date? / 10_000)))
                .collect();
            Some((
                month_ends
                    .column_from_panel(data.daily_panel(DatasetId::StockDailyBasic)?, "total_mv")?,
                month_ends
                    .column_from_panel(data.daily_panel(DatasetId::StockBarraDaily)?, "SIZE")?,
                ClassificationMap::from_table(
                    data.daily(DatasetId::StockSwClassification)?,
                    ClassificationLevel::Sector,
                )?,
                listing_years,
                data.financial_reader(
                    DatasetId::StockIncome,
                    ReportTypePreference::consolidated(),
                )?,
                data.financial_reader(
                    DatasetId::StockBalanceSheet,
                    ReportTypePreference::balance_sheet_consolidated(),
                )?,
            ))
        };
        let mut next_month_end = 0;
        let mut output = vec![None; targets.shape_len()];
        for (day, anchor) in anchors.into_iter().enumerate() {
            let Some(anchor) = anchor else {
                continue;
            };
            if needed_anchors.get(next_month_end) == Some(&anchor) {
                let (market_cap, size, sectors, listing_years, income, balance) =
                    inputs
                        .as_ref()
                        .ok_or_else(|| err("icv month-end inputs missing"))?;
                let instruments = month_ends.instruments();
                let n = instruments.len();
                let start = next_month_end * n;
                let groups = sectors.groups_for(anchor, instruments);
                let raw: Vec<_> = instruments
                    .iter()
                    .enumerate()
                    .map(|(j, code)| {
                        let offset = start + j;
                        if !month_ends.is_present_offset(offset) || is_bj_stock(code) {
                            return None;
                        }
                        let mv = clean(market_cap.values()[offset]).filter(|v| *v > 0.0)?;
                        let book = state.books.entry(code.clone()).or_default();
                        let numerator = book.value_at(
                            code,
                            anchor,
                            listing_years.get(code.as_str()).copied(),
                            income,
                            balance,
                        )?;
                        clean(Some(numerator / (mv * 10_000.0)))
                    })
                    .collect();
                let residuals = cs_neutralize_regression(
                    &raw,
                    &[&size.values()[start..start + n]],
                    Some(&groups),
                    None,
                );
                state.held.clear();
                state.held.extend(
                    instruments
                        .iter()
                        .zip(residuals)
                        .filter_map(|(code, value)| value.map(|v| (code.clone(), v))),
                );
                state.anchor = Some(anchor);
                next_month_end += 1;
            }
            if state.anchor != Some(anchor) {
                continue;
            }
            for (j, code) in targets.instruments().iter().enumerate() {
                let offset = day * targets.instruments().len() + j;
                if targets.is_present_offset(offset) {
                    output[offset] = state.held.get(code).copied();
                }
            }
        }
        Ok(targets
            .column_from_values(output)?
            .to_factor_series(self.spec()))
    }
}

#[derive(Clone, Copy, PartialEq)]
struct AnnualFlows {
    year: i32,
    rd: Option<f64>,
    sga: Option<f64>,
}

#[derive(Clone, Copy, Default)]
struct Capital {
    rd: Option<f64>,
    sga: Option<f64>,
}

#[derive(Default)]
struct CapitalBook {
    events: (Option<i32>, Option<i32>),
    history: Vec<(AnnualFlows, Capital)>,
    numerator: Option<f64>,
}

impl CapitalBook {
    fn value_at(
        &mut self,
        code: &str,
        date: i32,
        listing_year: Option<i32>,
        income: &FinancialPitReader<'_>,
        balance: &FinancialPitReader<'_>,
    ) -> Option<f64> {
        let events = (
            income.last_disclosure_on_or_before(code, date),
            balance.last_disclosure_on_or_before(code, date),
        );
        if self.events != events {
            self.events = events;
            self.numerator = self.refresh(code, date, listing_year, income, balance);
        }
        self.numerator
    }

    fn refresh(
        &mut self,
        code: &str,
        date: i32,
        listing_year: Option<i32>,
        income: &FinancialPitReader<'_>,
        balance: &FinancialPitReader<'_>,
    ) -> Option<f64> {
        let (end, statement) = income
            .end_dates(code)
            .rev()
            .filter(|end| *end % 10_000 == 1231)
            .find_map(|end| {
                income.record_for_end_date(code, date, end)?;
                Some((end, balance.record_for_end_date(code, date, end)?))
            })?;
        let flows = income.end_dates(code).filter_map(|period| {
            if period > end || period % 10_000 != 1231 {
                return None;
            }
            let record = income.record_for_end_date(code, date, period)?;
            let sga = match (
                clean(record.column("sell_exp")),
                clean(record.column("admin_exp")),
            ) {
                (Some(a), Some(b)) => clean(Some(a + b)),
                (a, b) => a.or(b),
            };
            Some(AnnualFlows {
                year: period / 10_000,
                rd: clean(record.column("rd_exp")),
                sga,
            })
        });
        let capital = self.update_history(listing_year, flows)?;
        let goodwill = clean(statement.column("goodwill")).unwrap_or(0.0);
        clean(Some(capital.rd.unwrap_or(0.0) + capital.sga? - goodwill))
    }

    fn update_history(
        &mut self,
        listing_year: Option<i32>,
        flows: impl IntoIterator<Item = AnnualFlows>,
    ) -> Option<Capital> {
        // A PIT revision invalidates only the changed year and the subsequent recurrence.
        let mut len = 0;
        for flow in flows {
            if self.history.get(len).is_none_or(|(old, _)| *old != flow) {
                self.history.truncate(len);
                let (gap, previous) = self
                    .history
                    .last()
                    .map_or((0, Capital::default()), |(old, capital)| {
                        (flow.year - old.year, *capital)
                    });
                let years_before_first = (flow.year - listing_year.unwrap_or(flow.year)).max(0);
                let rd =
                    update_capital(previous.rd, flow.rd, RD_RETENTION, gap, years_before_first);
                let sga = update_capital(
                    previous.sga,
                    flow.sga.map(|value| SGA_CAPITALIZED_SHARE * value),
                    SGA_RETENTION,
                    gap,
                    years_before_first,
                );
                self.history.push((flow, Capital { rd, sga }));
            }
            len += 1;
        }
        self.history.truncate(len);
        self.history.last().map(|(_, capital)| *capital)
    }
}

fn update_capital(
    previous: Option<f64>,
    flow: Option<f64>,
    retention: f64,
    gap: i32,
    years_before_first: i32,
) -> Option<f64> {
    let stock = if let Some(previous) = previous {
        previous * retention.powi(gap) + flow.unwrap_or(0.0)
    } else {
        let ratio = retention / HISTORICAL_GROWTH;
        flow? * (1.0 - ratio.powi(years_before_first + 1)) / (1.0 - ratio)
    };
    clean(Some(stock))
}
