use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{err, Result};
use crate::storage_io;
use crate::strategy::config::StrategyRunConfig;

use super::super::model_ranks::ModelRanks;
use super::risk::{daily_path, read};

const MODEL_43: &str = "mdl_000043";
const MODEL_44: &str = "mdl_000044";
const MODEL_45: &str = "mdl_000045";

#[derive(Clone, Copy)]
enum Mode {
    Raw,
    Rank,
    Calibrated,
    Triple,
    TripleRank,
    RankModels,
    Single(usize),
}

pub(super) struct Alpha {
    mode: Mode,
    models: Option<ModelRanks>,
    coefficients: BTreeMap<i32, Option<[f64; 3]>>,
}

impl Alpha {
    pub(super) fn from_config(config: &StrategyRunConfig) -> Result<Self> {
        let mode = match config.strategy_params.get("alpha_mode").map(String::as_str) {
            None | Some("raw") => Mode::Raw,
            Some("rank") => Mode::Rank,
            Some("calibrated") => Mode::Calibrated,
            Some("triple") => Mode::Triple,
            Some("triple_rank") => Mode::TripleRank,
            Some("rank_models") => Mode::RankModels,
            Some("mdl43") => Mode::Single(0),
            Some("mdl44") => Mode::Single(1),
            Some("mdl45") => Mode::Single(2),
            Some(value) => return Err(err(format!("strategy003 invalid alpha_mode {value}"))),
        };
        let coefficients = if matches!(mode, Mode::Calibrated | Mode::Triple | Mode::Single(_)) {
            let path = config
                .strategy_params
                .get("calibration_path")
                .ok_or_else(|| err("strategy003 requires calibration_path"))?;
            load_calibration(Path::new(path))?
        } else {
            BTreeMap::new()
        };
        let models = config
            .strategy_params
            .get("signal_models")
            .map(|value| ModelRanks::parse(value))
            .transpose()?;
        if matches!(mode, Mode::RankModels) && models.is_none() {
            return Err(err("strategy003 rank_models requires signal_models"));
        }
        if models.is_some() && !matches!(mode, Mode::RankModels | Mode::TripleRank) {
            return Err(err("strategy003 signal_models requires rank_models or triple_rank"));
        }
        Ok(Self {
            mode,
            models,
            coefficients,
        })
    }

    pub(super) fn signals(&self, root: &Path, date: i32) -> Result<(BTreeMap<String, f64>, bool)> {
        if let Some(models) = &self.models {
            let path = daily_path(root, "", date);
            let columns = models.columns();
            let table = crate::data::parquet_io::read_parquet(&path, Some(&columns))?;
            let signals = models.scores(&table, date)?;
            if signals.is_empty() {
                return Err(err(format!("strategy003 missing eligible signals on {date}")));
            }
            return Ok((signals, false));
        }

        let triple = matches!(self.mode, Mode::Triple | Mode::TripleRank);
        let single = matches!(self.mode, Mode::Single(_));
        let names = match self.mode {
            Mode::Single(index) => {
                let name = [MODEL_43, MODEL_44, MODEL_45][index];
                [name, name]
            }
            _ => [MODEL_43, MODEL_44],
        };
        let mut columns = vec!["trade_date", "ts_code", names[0]];
        if !single {
            columns.push(names[1]);
        }
        if triple {
            columns.push(MODEL_45);
        }
        let table = read(&daily_path(root, "", date), &columns)?;
        let dates = table.required_i32_date_cast("trade_date")?;
        let left = table.required_f64_cast(names[0])?;
        let right = if single {
            None
        } else {
            Some(table.required_f64_cast(names[1])?)
        };
        let third = if triple {
            Some(table.required_f64_cast(MODEL_45)?)
        } else {
            None
        };
        let mut scores = BTreeMap::new();
        for (i, symbol) in table.required_utf8("ts_code")?.iter().enumerate() {
            let b = right.as_ref().map_or(Some(0.0), |column| column[i]);
            let c = third.as_ref().map_or(Some(0.0), |column| column[i]);
            if let (Some(symbol), Some(a), Some(b), Some(c)) = (symbol, left[i], b, c) {
                if dates[i] == Some(date)
                    && !symbol.ends_with(".BJ")
                    && a.is_finite()
                    && b.is_finite()
                    && c.is_finite()
                {
                    scores.insert(symbol.clone(), [a, b, c]);
                }
            }
        }
        if scores.is_empty() {
            return Err(err(format!(
                "strategy003 missing eligible signals on {date}"
            )));
        }

        if matches!(self.mode, Mode::Raw) {
            return Ok((
                scores
                    .into_iter()
                    .map(|(s, v)| (s, (v[0] + v[1]) * 0.5))
                    .collect(),
                true,
            ));
        }

        let coefficients = match self.mode {
            Mode::Calibrated | Mode::Triple | Mode::Single(_) => self
                .coefficients
                .get(&date)
                .ok_or_else(|| err(format!("strategy003 calibration has no row for {date}")))?
                .as_ref(),
            _ => None,
        };
        let beta = match (self.mode, coefficients) {
            (Mode::Triple, Some(beta)) => *beta,
            (Mode::Triple | Mode::TripleRank, None) => [1.0 / 3.0; 3],
            (Mode::Single(index), Some(beta)) => [beta[index], 0.0, 0.0],
            (Mode::Single(_), None) => [1.0, 0.0, 0.0],
            (_, Some(beta)) => [beta[0], beta[1], 0.0],
            (_, None) => [0.5, 0.5, 0.0],
        };
        let (symbols, scores): (Vec<_>, Vec<_>) = scores.into_iter().unzip();
        let mut alpha = vec![0.0; scores.len()];
        let columns = if triple {
            3
        } else if single {
            1
        } else {
            2
        };
        for (j, beta) in beta.into_iter().enumerate().take(columns) {
            for (value, rank) in alpha.iter_mut().zip(rank_midpoints(&scores, j)) {
                *value += beta * rank;
            }
        }
        let signals = symbols.into_iter().zip(alpha).collect();
        Ok((signals, coefficients.is_some()))
    }
}

fn rank_midpoints(scores: &[[f64; 3]], column: usize) -> Vec<f64> {
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_unstable_by(|&a, &b| scores[a][column].total_cmp(&scores[b][column]));
    let mut ranks = vec![0.0; scores.len()];
    let mut start = 0;
    while start < order.len() {
        let key = scores[order[start]][column];
        let end = start + order[start..].partition_point(|&i| scores[i][column] == key);
        let midpoint = (start + end) as f64 / (2.0 * order.len() as f64) - 0.5;
        for &index in &order[start..end] {
            ranks[index] = midpoint;
        }
        start = end;
    }
    ranks
}

fn load_calibration(path: &Path) -> Result<BTreeMap<i32, Option<[f64; 3]>>> {
    let text = storage_io::read_to_string(path)?;
    let mut lines = text.lines();
    if lines.next() != Some("signal_date,usable,beta43,beta44,beta45,mature_through,train_days") {
        return Err(err("strategy003 unexpected calibration columns"));
    }
    let mut coefficients = BTreeMap::new();
    for line in lines {
        let fields: Vec<_> = line.split(',').collect();
        let [date, usable, a, b, c, through, count] = fields.as_slice() else {
            return Err(err(format!("strategy003 invalid calibration row {line}")));
        };
        let date = date.parse::<i32>()?;
        let count = count.parse::<usize>()?;
        let value = match *usable {
            "0" if count < 63
                && a.is_empty()
                && b.is_empty()
                && c.is_empty()
                && through.is_empty() =>
            {
                None
            }
            "1" if count >= 63 && through.parse::<i32>()? <= date => {
                let beta = [a.parse::<f64>()?, b.parse::<f64>()?, c.parse::<f64>()?];
                if !beta.iter().all(|value| value.is_finite()) {
                    return Err(err("strategy003 non-finite calibration coefficient"));
                }
                Some(beta)
            }
            _ => {
                return Err(err(format!(
                    "strategy003 invalid calibration availability for {date}"
                )))
            }
        };
        if coefficients.insert(date, value).is_some() {
            return Err(err(format!("strategy003 duplicate calibration on {date}")));
        }
    }
    if coefficients.is_empty() {
        return Err(err("strategy003 calibration file is empty"));
    }
    Ok(coefficients)
}
