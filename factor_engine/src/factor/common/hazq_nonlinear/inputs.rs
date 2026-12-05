use std::collections::HashMap;

use crate::calendar::TradingCalendar;
use crate::core::{DataRequest, DatasetId};
use crate::data::DataPool;
use crate::error::{err, Result};
use crate::factor::common::dfzq_analyst_coverage::publication_dates;
use crate::factor::common::financial::{
    add_days, add_months, analyst_fiscal_years, previous_quarter_end_date,
};
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::{
    ClassificationLevel, ClassificationMap, DailyPanel, FinancialPitReader, PanelColumn,
    ReportTypePreference,
};

use super::{finite, prepare, Snapshot};

const PROFIT: &str = "n_income_attr_p";
const EQUITY: &str = "total_hldr_eqy_exc_min_int";
const REPORTS: &[&str] = &["report_date", "org_name", "author_name", "report_title"];
const CAGR: &str = "con_npcgrate_2y_roll";
const ROE: &[&str] = &["con_roe_fy0", "con_roe_fy1", "con_roe_fy2", "con_roe_fy3"];
const QUARTERS: usize = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Feature {
    Dividend,
    EpsGrowth,
    ParentProfit,
    RetainedProfit,
    Bet,
    OperatingCash,
    RoeChange,
    TaxRefund,
    ParentComprehensive,
    RoeLevel,
    IncomeTax,
    ComprehensiveGrowth,
    FxCash,
    TaxPayable,
    Minority,
    Coverage,
    Bp,
    Gap,
}

impl Feature {
    pub(super) fn uses_consensus(self) -> bool {
        matches!(self, Self::RoeChange | Self::RoeLevel | Self::Bet)
    }

    pub(super) fn basic_field(self) -> Option<&'static str> {
        match self {
            Self::Bet => Some("pe_ttm"),
            Self::Dividend => Some("dv_ttm"),
            Self::Bp | Self::TaxPayable | Self::Minority => Some("total_mv"),
            _ => None,
        }
    }

    fn balance_field(self) -> Option<&'static str> {
        match self {
            Self::EpsGrowth => Some("total_share"),
            Self::RetainedProfit => Some("undistr_porfit"),
            Self::TaxPayable => Some("taxes_payable"),
            Self::Minority => Some("minority_int"),
            Self::Bp => Some(EQUITY),
            _ => None,
        }
    }

    fn income_field(self) -> Option<&'static str> {
        match self {
            Self::EpsGrowth | Self::ParentProfit => Some(PROFIT),
            Self::ParentComprehensive => Some("compr_inc_attr_p"),
            Self::IncomeTax => Some("income_tax"),
            Self::ComprehensiveGrowth => Some("t_compr_income"),
            _ => None,
        }
    }

    fn needs_income(self) -> bool {
        self.income_field().is_some() || matches!(self, Self::RoeChange | Self::Gap)
    }

    fn cash_field(self) -> Option<&'static str> {
        match self {
            Self::OperatingCash => Some("c_inf_fr_operate_a"),
            Self::TaxRefund => Some("recp_tax_rends"),
            Self::FxCash => Some("eff_fx_flu_cash"),
            _ => None,
        }
    }
}

pub(super) fn requirements(feature: Feature) -> Vec<DataRequest> {
    use DatasetId::*;
    let pv = if feature == Feature::Gap {
        &["open", "close", "pre_close"][..]
    } else {
        &["open", "close"]
    };
    let mut requests = vec![
        DataRequest::new(StockBasic, &[]),
        DataRequest::new(StockSwClassification, &["l1_code"]),
        DataRequest::new(StockBarraDaily, &["SIZE"]).with_panel_only(),
        DataRequest::new(StockDailyPv, pv).with_panel_only(),
        DataRequest::new(StockAdjFactor, &["adj_factor"]).with_panel_only(),
    ];
    if let Some(field) = feature.basic_field() {
        requests.push(DataRequest::new(StockDailyBasic, &[field]).with_panel_only());
    }
    if feature.needs_income() {
        requests.push(DataRequest::financial_quarters(
            StockIncome,
            feature.income_field().as_slice(),
            QUARTERS,
        ));
    }
    if let Some(field) = feature.balance_field() {
        requests.push(DataRequest::financial_quarters(
            StockBalanceSheet,
            &[field],
            QUARTERS,
        ));
    }
    if let Some(field) = feature.cash_field() {
        requests.push(DataRequest::financial_quarters(
            StockCashFlow,
            &[field],
            QUARTERS,
        ));
    }
    let consensus = match feature {
        Feature::Bet => &[CAGR][..],
        Feature::RoeChange => ROE,
        Feature::RoeLevel => &["con_roe_fy3"],
        _ => &[],
    };
    if !consensus.is_empty() {
        requests.push(DataRequest::new(StockConsensus, consensus).with_panel_only());
    }
    if feature == Feature::Coverage {
        requests.push(DataRequest::new(StockAnalystReport, REPORTS));
    }
    requests
}

struct Columns<'a> {
    panel: &'a DailyPanel,
    fields: HashMap<&'static str, PanelColumn>,
}

impl<'a> Columns<'a> {
    fn new(
        data: &'a DataPool,
        dataset: DatasetId,
        fields: impl IntoIterator<Item = &'static str>,
    ) -> Result<Self> {
        let panel = data.daily_panel(dataset)?;
        let mut columns = HashMap::new();
        for field in fields {
            if !columns.contains_key(field) {
                columns.insert(field, panel.column(field)?);
            }
        }
        Ok(Self {
            panel,
            fields: columns,
        })
    }

    fn row(&self, date: i32, field: &str) -> Option<&[Option<f64>]> {
        let d = self.panel.dates().binary_search(&date).ok()?;
        let n = self.panel.instruments().len();
        Some(&self.fields.get(field)?.values()[d * n..(d + 1) * n])
    }

    fn get(&self, date: i32, code: &str, field: &str) -> Option<f64> {
        let i = self
            .panel
            .instruments()
            .binary_search_by(|c| c.as_str().cmp(code))
            .ok()?;
        finite(self.row(date, field)?[i]?)
    }
}

pub(super) struct Market<'a> {
    pv: Columns<'a>,
    adj: Columns<'a>,
    gap_means: HashMap<i32, f64>,
}

impl<'a> Market<'a> {
    pub(super) fn new(data: &'a DataPool, need_gap: bool) -> Result<Self> {
        let fields = if need_gap {
            &["open", "close", "pre_close"][..]
        } else {
            &["open", "close"]
        };
        let pv = Columns::new(data, DatasetId::StockDailyPv, fields.iter().copied())?;
        let adj = Columns::new(data, DatasetId::StockAdjFactor, ["adj_factor"])?;
        let mut gap_means = HashMap::new();
        if need_gap {
            let eligible: Vec<_> = pv
                .panel
                .instruments()
                .iter()
                .map(|code| !is_bj_stock(code))
                .collect();
            for &date in pv.panel.dates() {
                let (Some(open), Some(previous)) =
                    (pv.row(date, "open"), pv.row(date, "pre_close"))
                else {
                    continue;
                };
                let (sum, n) = open
                    .iter()
                    .zip(previous)
                    .zip(&eligible)
                    .filter_map(|((&o, &p), &ok)| ok.then(|| price_ratio(o, p)).flatten())
                    .fold((0.0, 0), |(sum, n), v| (sum + v, n + 1));
                if n > 0 {
                    gap_means.insert(date, sum / f64::from(n));
                }
            }
        }
        Ok(Self { pv, adj, gap_means })
    }

    pub(super) fn labels(&self, codes: &[String], entry: i32, settled: i32) -> Vec<Option<f64>> {
        codes
            .iter()
            .map(|code| {
                let start = self.pv.get(entry, code, "open")?
                    * positive(self.adj.get(entry, code, "adj_factor")?)?;
                let end = self.pv.get(settled, code, "close")?
                    * positive(self.adj.get(settled, code, "adj_factor")?)?;
                price_ratio(Some(end), Some(start))
            })
            .collect()
    }

    fn excess_gap(&self, date: i32, code: &str) -> Option<f64> {
        finite(
            price_ratio(
                self.pv.get(date, code, "open"),
                self.pv.get(date, code, "pre_close"),
            )? - self.gap_means.get(&date)?,
        )
    }
}

fn price_ratio(value: Option<f64>, base: Option<f64>) -> Option<f64> {
    finite(positive(value?)? / positive(base?)? - 1.0)
}

fn positive(value: f64) -> Option<f64> {
    (value > 0.0 && value.is_finite()).then_some(value)
}

struct Flow<'a> {
    cumulative: FinancialPitReader<'a>,
    single: FinancialPitReader<'a>,
}

impl<'a> Flow<'a> {
    fn new(data: &'a DataPool, dataset: DatasetId) -> Result<Self> {
        Ok(Self {
            cumulative: data.financial_reader(dataset, ReportTypePreference::consolidated())?,
            single: data
                .financial_reader(dataset, ReportTypePreference::income_single_quarter())?,
        })
    }

    fn latest(&self, code: &str, date: i32) -> Option<i32> {
        self.cumulative
            .latest_quarter_end_date(code, date)
            .into_iter()
            .chain(self.single.latest_quarter_end_date(code, date))
            .max()
    }

    fn quarter(&self, code: &str, date: i32, q: i32, field: &str) -> Option<f64> {
        if let Some(value) = self
            .single
            .record_for_end_date(code, date, q)
            .and_then(|record| record.column(field))
            .and_then(finite)
        {
            return Some(value);
        }
        let value = self
            .cumulative
            .record_for_end_date(code, date, q)?
            .column(field)?;
        if q % 10000 == 331 {
            return finite(value);
        }
        let previous = previous_quarter_end_date(q)?;
        finite(
            value
                - self
                    .cumulative
                    .record_for_end_date(code, date, previous)?
                    .column(field)?,
        )
    }

    fn ttm(&self, code: &str, date: i32, mut q: i32, field: &str) -> Option<f64> {
        let mut total = 0.0;
        for _ in 0..4 {
            total += self.quarter(code, date, q, field)?;
            q = previous_quarter_end_date(q)?;
        }
        finite(total)
    }
}

pub(super) struct Inputs<'a> {
    classification: ClassificationMap,
    size: Columns<'a>,
    basic: Option<Columns<'a>>,
    consensus: Option<Columns<'a>>,
    income: Option<Flow<'a>>,
    balance: Option<FinancialPitReader<'a>>,
    cash: Option<Flow<'a>>,
    reports: Option<HashMap<&'a str, Vec<i32>>>,
}

impl<'a> Inputs<'a> {
    pub(super) fn new(data: &'a DataPool, features: &[Feature]) -> Result<Self> {
        let has = |feature| features.contains(&feature);
        let consensus = features
            .iter()
            .flat_map(|feature| match feature {
                Feature::RoeChange => ROE,
                Feature::RoeLevel => &["con_roe_fy3"],
                Feature::Bet => &[CAGR],
                _ => &[],
            })
            .copied()
            .collect::<Vec<_>>();
        Ok(Self {
            classification: ClassificationMap::from_table(
                data.daily(DatasetId::StockSwClassification)?,
                ClassificationLevel::Sector,
            )?,
            size: Columns::new(data, DatasetId::StockBarraDaily, ["SIZE"])?,
            basic: features
                .iter()
                .any(|f| f.basic_field().is_some())
                .then(|| {
                    Columns::new(
                        data,
                        DatasetId::StockDailyBasic,
                        features.iter().filter_map(|f| f.basic_field()),
                    )
                })
                .transpose()?,
            consensus: (!consensus.is_empty())
                .then(|| Columns::new(data, DatasetId::StockConsensus, consensus))
                .transpose()?,
            income: features
                .iter()
                .any(|f| f.needs_income())
                .then(|| Flow::new(data, DatasetId::StockIncome))
                .transpose()?,
            balance: features
                .iter()
                .any(|f| f.balance_field().is_some())
                .then(|| {
                    data.financial_reader(
                        DatasetId::StockBalanceSheet,
                        ReportTypePreference::balance_sheet_consolidated(),
                    )
                })
                .transpose()?,
            cash: features
                .iter()
                .any(|f| f.cash_field().is_some())
                .then(|| Flow::new(data, DatasetId::StockCashFlow))
                .transpose()?,
            reports: has(Feature::Coverage)
                .then(|| publication_dates(data.analyst_report_reader()?))
                .transpose()?,
        })
    }

    pub(super) fn snapshot(
        &self,
        date: i32,
        panel: &DailyPanel,
        calendar: &TradingCalendar,
        market: &Market<'_>,
        features: &[Feature],
    ) -> Result<Snapshot> {
        let index = panel
            .dates()
            .binary_search(&date)
            .map_err(|_| err("missing HAZQ month-end anchor"))?;
        let codes = panel.instruments();
        let mut groups = self.classification.groups_for(date, codes);
        let mut size = vec![None; codes.len()];
        let mut raw = vec![vec![None; codes.len()]; features.len()];
        let lag_month = add_days(add_months(date / 100 * 100 + 1, -2), -1);
        let lag = calendar.month_end_on_or_before(lag_month);
        let coverage_since = add_months(date, -3);
        let earliest_gap = add_months(date, -6);
        for (i, code) in codes.iter().enumerate() {
            if is_bj_stock(code) || !panel.is_present_offset(index * codes.len() + i) {
                groups[i] = None;
            }
            if groups[i].is_none() {
                continue;
            }
            size[i] = self.size.get(date, code, "SIZE");
            let iq = self.income.as_ref().and_then(|r| r.latest(code, date));
            let bq = self
                .balance
                .as_ref()
                .and_then(|r| r.latest_quarter_end_date(code, date));
            let cq = self.cash.as_ref().and_then(|r| r.latest(code, date));
            let basic = |field| self.basic.as_ref()?.get(date, code, field);
            let con = |d, field| self.consensus.as_ref()?.get(d, code, field);
            let income = |q, field| self.income.as_ref()?.quarter(code, date, q, field);
            let bal = |q, field| {
                self.balance
                    .as_ref()?
                    .record_for_end_date(code, date, q)?
                    .column(field)
                    .and_then(finite)
            };
            let eps = |q| finite(income(q, PROFIT)? / positive(bal(q, "total_share")?)?);
            let delta =
                |q, field| finite(bal(q, field)? - bal(previous_quarter_end_date(q)?, field)?);
            let mv = || positive(basic("total_mv")? * 10_000.0);
            for (col, &feature) in features.iter().enumerate() {
                raw[col][i] = (|| match feature {
                    Feature::Dividend => basic("dv_ttm"),
                    Feature::EpsGrowth => yoy(eps(iq?)?, eps(iq? - 10000)?),
                    Feature::ParentProfit | Feature::ParentComprehensive | Feature::IncomeTax => {
                        income(iq?, feature.income_field()?)
                    }
                    Feature::ComprehensiveGrowth => yoy(
                        income(iq?, "t_compr_income")?,
                        income(iq? - 10000, "t_compr_income")?,
                    ),
                    Feature::RetainedProfit => delta(bq?, "undistr_porfit"),
                    Feature::TaxPayable | Feature::Minority => {
                        finite(delta(bq?, feature.balance_field()?)? / mv()?)
                    }
                    Feature::Bp => finite(bal(bq?, EQUITY)? / mv()?),
                    Feature::Bet => bet(basic("pe_ttm")?, con(date, CAGR)? / 100.0),
                    Feature::OperatingCash => {
                        self.cash
                            .as_ref()?
                            .quarter(code, date, cq?, "c_inf_fr_operate_a")
                    }
                    Feature::FxCash | Feature::TaxRefund => {
                        self.cash
                            .as_ref()?
                            .ttm(code, date, cq?, feature.cash_field()?)
                    }
                    Feature::RoeChange => {
                        let lag = lag?;
                        let annual = &self.income.as_ref()?.cumulative;
                        let current = analyst_fiscal_years(date, code, annual)[2];
                        let old_fy0 = analyst_fiscal_years(lag, code, annual)[0];
                        let prior = ROE.get(usize::try_from(current - old_fy0).ok()?)?;
                        yoy(con(date, ROE[2])?, con(lag, prior)?)
                    }
                    Feature::RoeLevel => con(date, ROE[3]),
                    Feature::Coverage => {
                        let dates = self
                            .reports
                            .as_ref()?
                            .get(code.as_str())
                            .map(Vec::as_slice)
                            .unwrap_or(&[]);
                        Some(
                            (dates.partition_point(|d| *d <= date)
                                - dates.partition_point(|d| *d <= coverage_since))
                                as f64,
                        )
                    }
                    Feature::Gap => {
                        let annual = &self.income.as_ref()?.cumulative;
                        let end = annual.latest_quarter_end_date(code, date)?;
                        let ann = annual.first_disclosure_for_end_date(code, date, end)?;
                        let reaction = calendar.first_open_on_or_after(add_days(ann, 1))?;
                        (ann >= earliest_gap && reaction <= date)
                            .then(|| market.excess_gap(reaction, code))
                            .flatten()
                    }
                })();
            }
        }
        let features = raw
            .into_iter()
            .map(|column| prepare(column, &groups, &size))
            .collect();
        Ok(Snapshot {
            codes: codes.to_vec(),
            groups,
            size,
            features,
        })
    }
}

fn yoy(current: f64, previous: f64) -> Option<f64> {
    (previous.abs() > 1e-10)
        .then(|| (current - previous) / previous.abs())
        .and_then(finite)
}

fn bet(pe: f64, growth: f64) -> Option<f64> {
    let pe = positive(pe)?;
    if growth <= -1.0 || pe * growth <= -1.0 {
        return None;
    }
    if growth.abs() <= 1e-12 {
        return Some(pe);
    }
    positive((pe * growth).ln_1p() / growth.ln_1p())
}
