use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use arrow_schema::DataType;

use crate::artifact_io::{self, StoragePathExt};
use crate::calendar::TradingCalendar;
use crate::config::EngineConfig;
use crate::data::parquet_io::{read_parquet, read_parquet_with_null_types};
use crate::data::read_ahead::{visit_filtered_inputs, write_files};
use crate::data::{ColumnData, Table};
use crate::derive::storage::write_derived_parquet;
use crate::error::{err, Result};
use crate::factor::common::stock_daily_ops::is_bj_stock;
use crate::factor::common::{ClassificationLevel, ClassificationMap};

const RETURN_LAG: usize = 20;
const HISTORY: usize = 252;
const MIN_OBSERVATIONS: usize = 60;
const ST_START: i32 = 20160101;
const METRICS: [&str; 9] = [
    "hhi_l1",
    "hhi_l2",
    "positive_share_l1",
    "positive_share_l2",
    "return_dispersion",
    "turnover_percentile",
    "positive_percentile",
    "dispersion_percentile",
    "difficulty",
];
const COUNTS: [&str; 4] = [
    "return_stocks",
    "citic_l1_stocks",
    "citic_l2_stocks",
    "valid_components",
];

type Prices = HashMap<String, f64>;
type Values = [Option<f64>; METRICS.len()];
type Counts = [Option<i32>; COUNTS.len()];
type Row = (Values, Counts);

pub struct MarketDifficultyRequest {
    pub start_date: i32,
    pub end_date: i32,
    pub date_batch_size: usize,
}

fn daily(root: &Path, source: &str, date: i32, fields: &[(&str, DataType)]) -> Result<Table> {
    let path = root
        .join(source)
        .join((date / 10000).to_string())
        .join(format!("{date}.parquet"));
    let columns = ["trade_date", "ts_code"]
        .into_iter()
        .chain(fields.iter().map(|(name, _)| *name))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let types = fields
        .iter()
        .map(|(name, kind)| (name.to_string(), kind.clone()))
        .collect();
    let table = read_parquet_with_null_types(&path, &columns, &types)?;
    if table
        .required_i32_date_cast("trade_date")?
        .iter()
        .any(|day| *day != Some(date))
    {
        return Err(err(format!("invalid trade_date in {}", path.display())));
    }
    Ok(table)
}

fn positive(x: Option<f64>) -> Option<f64> {
    x.filter(|x| x.is_finite() && *x > 0.0)
}

fn numeric_map(table: &Table, field: &str) -> Result<Prices> {
    Ok(table
        .required_utf8("ts_code")?
        .iter()
        .zip(table.required_f64_cast(field)?)
        .filter_map(|(code, value)| Some((code.as_ref()?.clone(), positive(value)?)))
        .collect())
}

struct Stock {
    code: String,
    close: Option<f64>,
    amount: Option<f64>,
    cap: Option<f64>,
}

struct Day {
    prices: Prices,
    stocks: Vec<Stock>,
}

fn read_day(root: &Path, date: i32, metrics: bool) -> Result<Day> {
    let fields = [("close", DataType::Float64), ("amount", DataType::Float64)];
    let pv = daily(root, "pv", date, &fields[..if metrics { 2 } else { 1 }])?;
    let adj = numeric_map(
        &daily(
            root,
            "adj_factor",
            date,
            &[("adj_factor", DataType::Float64)],
        )?,
        "adj_factor",
    )?;
    let mut caps = Prices::new();
    let mut st = HashSet::new();
    if metrics {
        caps = numeric_map(
            &daily(root, "basic", date, &[("total_mv", DataType::Float64)])?,
            "total_mv",
        )?;
        if date >= ST_START {
            let filters = daily(root, "trade_filter", date, &[("is_st", DataType::Boolean)])?;
            let ColumnData::Bool(flags) = &filters.columns["is_st"] else {
                return Err(err("trade_filter.is_st must be boolean"));
            };
            st.extend(
                filters
                    .required_utf8("ts_code")?
                    .iter()
                    .zip(flags)
                    .filter_map(|(code, flag)| {
                        (*flag == Some(true)).then_some(code.as_deref()).flatten()
                    })
                    .map(str::to_owned),
            );
        }
    }
    let close = pv.required_f64_cast("close")?;
    let amount = metrics
        .then(|| pv.required_f64_cast("amount"))
        .transpose()?;
    let mut prices = Prices::with_capacity(pv.len);
    let mut stocks = Vec::with_capacity(if metrics { pv.len } else { 0 });
    for (i, symbol) in pv.required_utf8("ts_code")?.iter().enumerate() {
        let Some(code) = symbol.as_deref().filter(|code| !is_bj_stock(code)) else {
            continue;
        };
        let adjusted = positive(
            close[i]
                .zip(adj.get(code))
                .map(|(close, factor)| close * factor),
        );
        if let Some(price) = adjusted {
            prices.insert(code.to_owned(), price);
        }
        if let Some(amount) = &amount {
            if !st.contains(code) {
                stocks.push(Stock {
                    code: code.to_owned(),
                    close: adjusted,
                    amount: amount[i].filter(|x| x.is_finite() && *x >= 0.0),
                    cap: caps.get(code).copied(),
                });
            }
        }
    }
    Ok(Day { prices, stocks })
}

#[derive(Default)]
struct Industry {
    amount: Option<f64>,
    contribution: Option<f64>,
}

fn industry_metrics(groups: &BTreeMap<&str, Industry>) -> (Option<f64>, Option<f64>, bool) {
    let amounts = groups
        .values()
        .filter_map(|group| group.amount)
        .collect::<Vec<_>>();
    let turnover = amounts.iter().sum::<f64>();
    let mut hhi = None;
    if amounts.len() > 1 && turnover > 0.0 {
        let baseline = 1.0 / amounts.len() as f64;
        let concentration = amounts
            .iter()
            .map(|amount| (amount / turnover).powi(2))
            .sum::<f64>();
        hhi = Some(((concentration - baseline) / (1.0 - baseline)).clamp(0.0, 1.0));
    }

    // Industry weight times cap-weighted return equals sum(cap * return)
    // divided by total market cap. The common denominator cancels in the share.
    let effective = groups
        .values()
        .filter(|group| group.contribution.is_some())
        .count();
    let mut positive = groups
        .values()
        .filter_map(|group| group.contribution)
        .filter(|value| *value > 0.0)
        .collect::<Vec<_>>();
    let total = positive.iter().sum::<f64>();
    if total <= 0.0 {
        return (hhi, None, effective > 0);
    }
    positive.sort_unstable_by(|a, b| b.total_cmp(a));
    let head = positive
        .into_iter()
        .take(effective.div_ceil(10))
        .sum::<f64>();
    (hhi, Some(head / total), false)
}

fn raw_metrics(
    date: i32,
    stocks: &[Stock],
    earlier: &Prices,
    industries: &[ClassificationMap; 2],
) -> ([Option<f64>; 5], [i32; 3], bool) {
    let mut grouped = [BTreeMap::<&str, Industry>::new(), BTreeMap::new()];
    let (mut count, mut mean, mut m2) = (0, 0.0, 0.0);
    let mut classified = [0, 0];
    for stock in stocks {
        let ret = stock
            .close
            .zip(earlier.get(&stock.code))
            .map(|(now, old)| now / old - 1.0)
            .filter(|x| x.is_finite());
        if let Some(ret) = ret {
            count += 1;
            let delta = ret - mean;
            mean += delta / f64::from(count);
            m2 += delta * (ret - mean);
        }
        for (i, mapping) in industries.iter().enumerate() {
            if let Some(code) = mapping.group_for(date, &stock.code) {
                classified[i] += 1;
                let group = grouped[i].entry(code).or_default();
                if let Some(amount) = stock.amount {
                    *group.amount.get_or_insert(0.0) += amount;
                }
                if let Some((cap, ret)) = stock.cap.zip(ret) {
                    *group.contribution.get_or_insert(0.0) += cap * ret;
                }
            }
        }
    }
    let (h1, p1, zero_l1) = industry_metrics(&grouped[0]);
    let (h2, p2, zero_l2) = industry_metrics(&grouped[1]);
    let dispersion = (count > 1).then(|| (m2.max(0.0) / f64::from(count)).sqrt());
    (
        [h1, h2, p1, p2, dispersion],
        [count, classified[0], classified[1]],
        zero_l1 || zero_l2,
    )
}

fn percentile(history: &VecDeque<[Option<f64>; 5]>, column: usize) -> Option<f64> {
    let value = history.back()?[column]?;
    let mut count = 0;
    let mut below = 0;
    for candidate in history.iter().filter_map(|row| row[column]) {
        count += 1;
        below += usize::from(candidate <= value);
    }
    (count >= MIN_OBSERVATIONS).then(|| below as f64 / count as f64)
}

fn row(history: &VecDeque<[Option<f64>; 5]>, coverage: [i32; 3], no_positive: bool) -> Row {
    let [h1, h2, p1, p2, dispersion] = std::array::from_fn(|i| percentile(history, i));
    let turnover = h1.zip(h2).map(|(a, b)| (a + b) / 2.0);
    let contribution = p1.zip(p2).map(|(a, b)| (a + b) / 2.0);
    let spread = dispersion.map(|x| 1.0 - x);
    let parts = [turnover, contribution, spread];
    let count = parts.iter().flatten().count();
    // When positive contribution is absent we can still use both other dimensions.
    let difficulty =
        (turnover.is_some() && spread.is_some() && (contribution.is_some() || no_positive))
            .then(|| parts.iter().flatten().sum::<f64>() / count as f64);
    let [hhi_l1, hhi_l2, positive_l1, positive_l2, raw_spread] = *history.back().unwrap();
    (
        [
            hhi_l1,
            hhi_l2,
            positive_l1,
            positive_l2,
            raw_spread,
            turnover,
            contribution,
            spread,
            difficulty,
        ],
        [
            Some(coverage[0]),
            Some(coverage[1]),
            Some(coverage[2]),
            Some(count as i32),
        ],
    )
}

fn merge_year(path: &Path, updates: BTreeMap<i32, Row>) -> Result<()> {
    let _lock = artifact_io::lock(path)?;
    let mut rows = BTreeMap::new();
    if path.storage_exists() {
        let old = read_parquet(path, None)?;
        let metrics = METRICS
            .map(|name| old.required_f64_cast(name))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let counts = COUNTS
            .map(|name| old.required_i32(name))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        for (i, date) in old.required_i32("trade_date")?.iter().enumerate() {
            let date =
                date.ok_or_else(|| err("null trade_date in existing difficulty partition"))?;
            rows.insert(
                date,
                (
                    std::array::from_fn(|k| metrics[k][i]),
                    std::array::from_fn(|k| counts[k][i]),
                ),
            );
        }
    }
    rows.extend(updates);
    let mut columns = BTreeMap::from([(
        "trade_date".to_owned(),
        ColumnData::I32(rows.keys().copied().map(Some).collect()),
    )]);
    for (i, name) in METRICS.iter().enumerate() {
        columns.insert(
            name.to_string(),
            ColumnData::F64(rows.values().map(|(values, _)| values[i]).collect()),
        );
    }
    for (i, name) in COUNTS.iter().enumerate() {
        columns.insert(
            name.to_string(),
            ColumnData::I32(rows.values().map(|(_, values)| values[i]).collect()),
        );
    }
    write_derived_parquet(path, &Table::new(columns)?)
}

pub fn derive(config: &EngineConfig, request: &MarketDifficultyRequest) -> Result<()> {
    if request.start_date > request.end_date || request.date_batch_size == 0 {
        return Err(err("invalid market difficulty range or date-batch-size"));
    }
    let root = &config.data_root;
    let calendar = TradingCalendar::load(root, &config.stock_calendar_exchange)?;
    let targets = calendar.open_dates_between(request.start_date, request.end_date);
    let Some(&first) = targets.first() else {
        return Ok(());
    };
    let metrics_start = calendar.warmup_start(first, HISTORY - 1);
    let dates = calendar.open_dates_between(
        calendar.warmup_start(metrics_start, RETURN_LAG),
        request.end_date,
    );
    let industry = read_parquet(
        &config.stock_ci_classification_path,
        Some(&["ts_code", "l1_code", "l2_code", "in_date", "out_date"].map(str::to_owned)),
    )?;
    let industries = [
        ClassificationMap::from_table(&industry, ClassificationLevel::Sector)?,
        ClassificationMap::from_table(&industry, ClassificationLevel::Industry)?,
    ];
    if first < ST_START {
        println!("derive-market-difficulty historical ST coverage starts at {ST_START}");
    }
    let daily_root = root.join("chn_stock_data/daily");
    let mut prices = VecDeque::with_capacity(RETURN_LAG);
    let mut history = VecDeque::with_capacity(HISTORY);
    let mut output = BTreeMap::<i32, BTreeMap<i32, Row>>::new();
    for batch in dates.chunks(request.date_batch_size) {
        visit_filtered_inputs(
            root,
            batch,
            |&date| Ok((date, read_day(&daily_root, date, date >= metrics_start)?)),
            |(date, day)| {
                if prices.len() == RETURN_LAG {
                    let old = prices.pop_front().unwrap();
                    if date >= metrics_start {
                        let (metrics, counts, no_positive) =
                            raw_metrics(date, &day.stocks, &old, &industries);
                        if history.len() == HISTORY {
                            history.pop_front();
                        }
                        history.push_back(metrics);
                        if date >= first {
                            output
                                .entry(date / 10000)
                                .or_default()
                                .insert(date, row(&history, counts, no_positive));
                        }
                    }
                }
                prices.push_back(day.prices);
                Ok(())
            },
        )?;
        println!(
            "derive-market-difficulty through={} dates={}",
            batch.last().unwrap(),
            batch.len()
        );
    }
    if output.values().map(BTreeMap::len).sum::<usize>() != targets.len() {
        return Err(err(
            "market difficulty calendar lacks 20 sessions of return history",
        ));
    }
    let output_root: PathBuf = root.join("derived/stock/market_difficulty/v1");
    write_files(root, output.into_iter().collect(), |(year, rows)| {
        let valid = rows
            .values()
            .filter(|(values, _)| values[METRICS.len() - 1].is_some())
            .count();
        println!(
            "derive-market-difficulty year={year} dates={} valid={valid}",
            rows.len()
        );
        merge_year(&output_root.join(format!("{year}.parquet")), rows)
    })?;
    Ok(())
}
