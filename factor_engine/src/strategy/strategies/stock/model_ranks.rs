use std::collections::{BTreeMap, BTreeSet};

use crate::data::Table;
use crate::error::{err, Result};

pub(super) struct ModelRanks {
    ids: Vec<String>,
}

impl ModelRanks {
    pub(super) fn parse(value: &str) -> Result<Self> {
        let ids: Vec<String> = value.split(',').map(|id| id.trim().to_owned()).collect();
        let unique: BTreeSet<&str> = ids.iter().map(String::as_str).collect();
        if unique.len() != ids.len()
            || ids.iter().any(|id| {
                id.is_empty()
                    || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    || matches!(id.as_str(), "trade_date" | "ts_code")
            })
        {
            return Err(err("signal_models requires distinct model column names"));
        }
        Ok(Self { ids })
    }

    pub(super) fn columns(&self) -> Vec<String> {
        ["trade_date".to_owned(), "ts_code".to_owned()]
            .into_iter()
            .chain(self.ids.iter().cloned())
            .collect()
    }

    pub(super) fn scores(&self, table: &Table, date: i32) -> Result<BTreeMap<String, f64>> {
        let dates = table.required_i32_date_cast("trade_date")?;
        let symbols = table.required_utf8("ts_code")?;
        let columns = self
            .ids
            .iter()
            .map(|id| table.required_f64_cast(id))
            .collect::<Result<Vec<_>>>()?;
        let rows: Vec<_> = (0..table.len)
            .filter_map(|i| {
                let symbol = symbols[i].as_ref()?;
                (dates[i] == Some(date)
                    && !symbol.ends_with(".BJ")
                    && columns.iter().all(|col| col[i].is_some_and(f64::is_finite)))
                .then_some(i)
            })
            .collect();
        if rows.is_empty() {
            return Ok(BTreeMap::new());
        }
        let mut scores = vec![0.0; table.len];
        let mut order = rows.clone();
        for column in &columns {
            order.sort_unstable_by(|&a, &b| column[a].unwrap().total_cmp(&column[b].unwrap()));
            let mut start = 0;
            while start < order.len() {
                let value = column[order[start]];
                let end = start + order[start..].partition_point(|&i| column[i] == value);
                let rank = (start + end) as f64 / (2.0 * rows.len() as f64) - 0.5;
                for &i in &order[start..end] {
                    scores[i] += rank / columns.len() as f64;
                }
                start = end;
            }
        }
        Ok(rows
            .into_iter()
            .map(|i| (symbols[i].clone().unwrap(), scores[i]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ColumnData;

    #[test]
    fn averages_midpoint_ranks_on_the_common_universe() {
        let date = 20260424;
        let mut table = Table::empty();
        table
            .insert("trade_date", ColumnData::I32(vec![Some(date); 5]))
            .unwrap();
        table
            .insert(
                "ts_code",
                ColumnData::Utf8(
                    ["A.SH", "B.SH", "C.SH", "D.SH", "E.BJ"]
                        .into_iter()
                        .map(|symbol| Some(symbol.to_owned()))
                        .collect(),
                ),
            )
            .unwrap();
        table
            .insert(
                "first",
                ColumnData::F64(vec![Some(1.0), Some(1.0), Some(4.0), None, Some(100.0)]),
            )
            .unwrap();
        table
            .insert(
                "second",
                ColumnData::F64(vec![
                    Some(8.0),
                    Some(4.0),
                    Some(2.0),
                    Some(100.0),
                    Some(100.0),
                ]),
            )
            .unwrap();
        table
            .insert(
                "third",
                ColumnData::F64(vec![
                    Some(1.0),
                    Some(2.0),
                    Some(3.0),
                    Some(100.0),
                    Some(100.0),
                ]),
            )
            .unwrap();

        let models = ModelRanks::parse("first, second,third").unwrap();
        let scores = models.scores(&table, date).unwrap();
        assert_eq!(scores.len(), 3);
        assert!((scores["A.SH"] + 1.0 / 18.0).abs() < 1e-12);
        assert!((scores["B.SH"] + 1.0 / 18.0).abs() < 1e-12);
        assert!((scores["C.SH"] - 1.0 / 9.0).abs() < 1e-12);
        assert!(ModelRanks::parse("first,first").is_err());
    }
}
