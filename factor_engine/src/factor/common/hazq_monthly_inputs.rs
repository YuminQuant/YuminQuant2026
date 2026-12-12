use super::financial::previous_quarter_end_date;
use super::stock_daily_ops::is_bj_stock;
use super::{DailyPanel, FinancialPitReader, PanelColumn, ReportTypePreference};
use crate::core::DatasetId;
use crate::data::DataPool;
use crate::error::Result;
use std::collections::HashMap;

fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

pub(super) struct Columns<'a> {
    panel: &'a DailyPanel,
    fields: HashMap<&'static str, PanelColumn>,
}

impl<'a> Columns<'a> {
    pub(super) fn new(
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

    pub(super) fn row(&self, date: i32, field: &str) -> Option<&[Option<f64>]> {
        let d = self.panel.dates().binary_search(&date).ok()?;
        let n = self.panel.instruments().len();
        Some(&self.fields.get(field)?.values()[d * n..(d + 1) * n])
    }

    pub(super) fn get(&self, date: i32, code: &str, field: &str) -> Option<f64> {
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

    pub(super) fn excess_gap(&self, date: i32, code: &str) -> Option<f64> {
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

pub(super) fn positive(value: f64) -> Option<f64> {
    (value > 0.0 && value.is_finite()).then_some(value)
}

pub(super) struct Flow<'a> {
    pub(super) cumulative: FinancialPitReader<'a>,
    pub(super) single: FinancialPitReader<'a>,
}

impl<'a> Flow<'a> {
    pub(super) fn new(data: &'a DataPool, dataset: DatasetId) -> Result<Self> {
        Ok(Self {
            cumulative: data.financial_reader(dataset, ReportTypePreference::consolidated())?,
            single: data
                .financial_reader(dataset, ReportTypePreference::income_single_quarter())?,
        })
    }

    pub(super) fn latest(&self, code: &str, date: i32) -> Option<i32> {
        self.cumulative
            .latest_quarter_end_date(code, date)
            .into_iter()
            .chain(self.single.latest_quarter_end_date(code, date))
            .max()
    }

    pub(super) fn quarter(&self, code: &str, date: i32, q: i32, field: &str) -> Option<f64> {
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

    pub(super) fn ttm(&self, code: &str, date: i32, mut q: i32, field: &str) -> Option<f64> {
        let mut total = 0.0;
        for _ in 0..4 {
            total += self.quarter(code, date, q, field)?;
            q = previous_quarter_end_date(q)?;
        }
        finite(total)
    }
}
