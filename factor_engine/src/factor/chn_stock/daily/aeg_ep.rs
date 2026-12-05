use std::any::Any;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorSeries, FactorSpec, Frequency,
    Lookback,
};
use crate::data::DataPool;
use crate::error::{err, Result};
use crate::factor::common::stock_daily_ops::{is_bj_stock, neutralize_size_sector};
use crate::factor::common::{
    routed_financial_stock_snapshots_for_date, DividendReader, FinancialEventMarkerBuilder,
    FinancialPitReader, FinancialStatementDataset, FinancialStockEventRoute,
    InstrumentAlignedSnapshotCache, ReportTypePreference,
};
use crate::factor::{Factor, FactorUpdatePolicy};

const ID: &str = "aeg_ep";
const PROFIT: &str = "n_income_attr_p";
const FORECASTS: [&str; 4] = ["con_eps_fy0", "con_eps_fy1", "con_eps_fy2", "con_eps_fy3"];
const WAN: f64 = 10_000.0;
const FINANCIAL_QUARTERS: usize = 16;
const PAYOUT_YEARS: usize = 3;
const MIN_PAYOUT_YEARS: usize = 2;

struct AegEp;

pub fn create() -> Box<dyn Factor> {
    Box::new(AegEp)
}

#[derive(Clone)]
struct Snapshot {
    profit_ttm: f64,
    payout: f64,
}

type State = InstrumentAlignedSnapshotCache<Snapshot>;

impl Factor for AegEp {
    fn spec(&self) -> FactorSpec {
        FactorSpec {
            id: ID.into(),
            aliases: vec!["AEG_EP".into()],
            name: "Abnormal Earnings Growth Adjusted Earnings Yield".into(),
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: "0.1.0".into(),
            tags: ["MSZQ", "analyst", "fundamental", "consensus", "pit", "valuation", "dividend", "neutralize", "size", "sector", "daily"]
                .into_iter().map(str::to_owned).collect(),
            description: "PIT single-quarter parent net profit TTM / current shares, plus the sum of FY1-FY3 dividend reinvestment, all divided by unadjusted close. Requires all four PIT-aligned consensus EPS values. Each term is mean historical fiscal-year payout ratio x max(FYk EPS,0) x (FYk EPS - FY(k-1) EPS)/abs(FY(k-1) EPS), without compounding. Negative growth is retained; zero prior EPS is invalid. Average at least two of the last three visible fiscal years with positive annual parent profit. Cash dividends require visible announcement and ex-date; zero requires an explicit annual zero-cash plan and the end of the following year to have passed. Daily SW L1 and Barra SIZE residual, excludes BJ; no extra clipping, standardization, or fill.".into(),
            dependencies: vec![
                DataRequest::financial_quarters(DatasetId::StockIncome, &[PROFIT], FINANCIAL_QUARTERS),
                DataRequest::financial_quarters(
                    DatasetId::StockDividend,
                    &["ann_date", "end_date", "div_proc", "cash_div_tax", "ex_date", "base_share", "imp_ann_date"],
                    FINANCIAL_QUARTERS,
                ),
                DataRequest::new(DatasetId::StockConsensus, &FORECASTS).with_panel_only(),
                DataRequest::new(DatasetId::StockDailyBasic, &["total_share"]).with_panel_only(),
                DataRequest::new(DatasetId::StockDailyPv, &["close"]).with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: vec![],
            lookback: Lookback { trading_days: 0 },
        }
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
            .ok_or_else(|| err("aeg_ep snapshot state mismatch"))?;
        Ok(vec![self.run(context, data, state)?])
    }
}

impl AegEp {
    fn run(
        &self,
        context: &FactorContext,
        data: &DataPool,
        cache: &mut State,
    ) -> Result<FactorSeries> {
        let universe = data.stock_universe_panel()?;
        let panel = universe.slice_dates(&context.target_dates);
        let quarterly = data.financial_reader(
            DatasetId::StockIncome,
            ReportTypePreference::income_single_quarter(),
        )?;
        let annual =
            data.financial_reader(DatasetId::StockIncome, ReportTypePreference::consolidated())?;
        let dividend = data.dividend_reader()?;
        let consensus = data.daily_panel(DatasetId::StockConsensus)?;
        let forecasts = FORECASTS
            .map(|field| panel.column_from_panel(consensus, field))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let shares = panel
            .column_from_panel(data.daily_panel(DatasetId::StockDailyBasic)?, "total_share")?;
        let close = panel.column_from_panel(data.daily_panel(DatasetId::StockDailyPv)?, "close")?;
        let width = panel.instruments().len();
        let mut values = vec![None; panel.shape_len()];
        let route = FinancialStockEventRoute::new(&[&quarterly, &annual]).with_dividend(&dividend);
        for (day, &date) in panel.dates().iter().enumerate() {
            let rows = routed_financial_stock_snapshots_for_date(
                &panel,
                date,
                cache,
                &route,
                |_, code, offset| is_bj_stock(code) || !panel.is_present_offset(offset),
                |date, code, _| {
                    let mut marker = FinancialEventMarkerBuilder::new();
                    marker.include_reader_latest_ttm(
                        FinancialStatementDataset::Income,
                        &quarterly,
                        code,
                        date,
                    );
                    marker.include_reader_annual_chain(
                        FinancialStatementDataset::Income,
                        &annual,
                        code,
                        date,
                        PAYOUT_YEARS,
                    );
                    if let Some(anchor) = annual.latest_annual_end_date(code, date) {
                        let cash = annual_cash(&dividend, code, anchor, date);
                        for (key, value) in ["aeg_cash_0", "aeg_cash_1", "aeg_cash_2"]
                            .into_iter()
                            .zip(cash)
                        {
                            if let Some(value) = value {
                                marker.include_synthetic(key, value.to_bits() as i64);
                            }
                        }
                    }
                    marker.build()
                },
                |date, code, _| snapshot(&quarterly, &annual, &dividend, code, date),
            );
            for (i, row) in rows.into_iter().enumerate() {
                let Some(row) = row else { continue };
                let offset = day * width + i;
                values[offset] = raw_aeg_ep(
                    row,
                    shares.values()[offset],
                    close.values()[offset],
                    std::array::from_fn(|j| forecasts[j].values()[offset]),
                );
            }
        }
        let raw = panel.column_from_values(values)?;
        Ok(neutralize_size_sector(&raw, &panel, data)?.to_factor_series(self.spec()))
    }
}

fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

fn positive(value: f64) -> Option<f64> {
    (value.is_finite() && value > 0.0).then_some(value)
}

fn annual_cash(
    reader: &DividendReader<'_>,
    code: &str,
    anchor: i32,
    date: i32,
) -> [Option<f64>; PAYOUT_YEARS] {
    let year = anchor / 10_000;
    let first = (year - PAYOUT_YEARS as i32 + 1) * 10_000 + 101;
    let mut cash = [None; PAYOUT_YEARS];
    // The PIT reader deduplicates a report period and ex-date and returns wan yuan.
    for (end, _, amount) in reader.implemented_cash_by_report(code, first, date) {
        let slot = year - end / 10_000;
        if (0..PAYOUT_YEARS as i32).contains(&slot) {
            let total = &mut cash[slot as usize];
            *total = Some(total.unwrap_or(0.0) + amount);
        }
    }
    for (i, total) in cash.iter_mut().enumerate() {
        if total.is_none()
            && reader.has_mature_zero_cash_plan(code, anchor - i as i32 * 10_000, date)
        {
            *total = Some(0.0);
        }
    }
    cash
}

fn snapshot(
    quarterly: &FinancialPitReader<'_>,
    annual: &FinancialPitReader<'_>,
    dividends: &DividendReader<'_>,
    code: &str,
    date: i32,
) -> Option<Snapshot> {
    let end = quarterly.latest_quarter_end_date(code, date)?;
    let profit_ttm = finite(quarterly.ttm_sum_for_end_date(code, date, end, PROFIT)?)?;
    let anchor = annual.latest_annual_end_date(code, date)?;
    let (mut sum, mut count) = (0.0, 0);
    for (slot, cash) in annual_cash(dividends, code, anchor, date)
        .into_iter()
        .enumerate()
    {
        let end = anchor - slot as i32 * 10_000;
        let Some(profit) = annual
            .annual_value_for_end_date(code, date, end, PROFIT)
            .and_then(positive)
        else {
            continue;
        };
        if let Some(ratio) = cash.and_then(|wan| finite(wan / (profit / WAN))) {
            sum += ratio;
            count += 1;
        }
    }
    if count < MIN_PAYOUT_YEARS {
        return None;
    }
    Some(Snapshot {
        profit_ttm,
        payout: finite(sum / count as f64)?,
    })
}

fn raw_aeg_ep(
    snapshot: Snapshot,
    shares_wan: Option<f64>,
    close: Option<f64>,
    forecasts: [Option<f64>; 4],
) -> Option<f64> {
    let [fy0, fy1, fy2, fy3] = forecasts.map(|value| value.and_then(finite));
    let forecasts = [fy0?, fy1?, fy2?, fy3?];
    let mut earnings = snapshot.profit_ttm / (WAN * positive(shares_wan?)?);
    for pair in forecasts.windows(2) {
        let growth = (pair[1] - pair[0]) / positive(pair[0].abs())?;
        earnings += snapshot.payout * pair[1].max(0.0) * growth;
    }
    finite(earnings / positive(close?)?)
}
