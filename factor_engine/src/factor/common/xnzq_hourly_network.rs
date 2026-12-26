use std::collections::{HashMap, HashSet};

use nalgebra::DMatrix;
use rayon::prelude::*;

use crate::core::{
    AssetClass, DataRequest, DatasetId, FactorContext, FactorRowKey, FactorSeries, FactorSpec,
    FactorValue, Frequency, IntradayDailyRawRequest, IntradayDailyRawSeries, IntradayDailyRawSpec,
    Lookback,
};
use crate::data::{DataPool, Table};
use crate::error::{err, Result};
use crate::factor::common::financial::add_months;
use crate::factor::common::stock_daily_ops::{is_bj_stock, neutralize_size_sector};
use crate::factor::common::stock_minute_raw_spec;
use crate::factor::Factor;

const VERSION: &str = "0.1.0";
const PROVIDER: &str = "xnzq_hourly_network";
const CLOSES: [&str; 4] = [
    "xnzq_close_1030",
    "xnzq_close_1130",
    "xnzq_close_1400",
    "xnzq_close_1500",
];
const PC_DAYS: usize = 20;
const KATZ_DAYS: usize = 60;

#[derive(Clone, Copy)]
pub enum HourlyNetwork {
    Pc1,
    Katz,
}

impl HourlyNetwork {
    fn id(self) -> &'static str {
        match self {
            Self::Pc1 => "return_pc1_20d_hourly",
            Self::Katz => "return_katz_60d_hourly",
        }
    }

    fn days(self) -> usize {
        match self {
            Self::Pc1 => PC_DAYS,
            Self::Katz => KATZ_DAYS,
        }
    }
}

impl Factor for HourlyNetwork {
    fn spec(&self) -> FactorSpec {
        let (name, tag, method) = match self {
            Self::Pc1 => ("Hourly Return Resonance", "pca", "20-session uncentered PC1 contribution / own second moment, 10-session half-life"),
            Self::Katz => ("Hourly Return Network Centrality", "centrality", "60-session Pearson squared maximum spanning tree plus undirected top-3 neighbors; Katz with half inverse spectral radius, minus one"),
        };
        FactorSpec {
            id: self.id().into(),
            name: name.into(),
            aliases: vec![],
            asset_class: AssetClass::Stock,
            frequency: Frequency::Daily,
            version: VERSION.into(),
            tags: ["XNZQ", "price_volume", "cs_network", "intraday", tag, "neutralize", "sector", "size", "daily"]
                .into_iter().map(str::to_owned).collect(),
            description: format!("{method}. Daily adjusted returns from previous close to 10:30, 11:30, 14:00 and 15:00. Require complete window; full suspensions flat up to 25%. Non-BJ, non-ST, listed at least six months. SW L1 and Barra SIZE residual."),
            dependencies: vec![
                DataRequest::new(DatasetId::StockBasic, &["list_date", "delist_date"]),
                DataRequest::new(DatasetId::StockDailySt, &[]),
                DataRequest::new(DatasetId::StockDailySuspend, &["suspend_type", "suspend_timing"]),
                DataRequest::new(DatasetId::StockDailyPv, &["close", "pre_close"]).with_panel_only(),
                DataRequest::new(DatasetId::StockAdjFactor, &["adj_factor"]).with_panel_only(),
                DataRequest::new(DatasetId::StockBarraDaily, &["SIZE"]).with_panel_only(),
                DataRequest::new(DatasetId::StockSwClassification, &["l1_code"]),
            ],
            intraday_raw_dependencies: CLOSES.iter()
                .map(|id| IntradayDailyRawRequest::new(id, self.days() - 1)).collect(),
            lookback: Lookback { trading_days: self.days() },
        }
    }

    fn compute_provider_key(&self) -> String {
        PROVIDER.into()
    }

    fn intraday_raw_provider_key(&self, _: &str) -> String {
        PROVIDER.into()
    }

    fn intraday_raw_specs(&self) -> Vec<IntradayDailyRawSpec> {
        // Raw IDs are registered globally once, even for Katz-only runs.
        match self {
            Self::Pc1 => CLOSES
                .map(|id| stock_minute_raw_spec(id, VERSION, &["close"], 1))
                .to_vec(),
            Self::Katz => vec![],
        }
    }

    fn minute_compute(
        &self,
        id: &str,
        ctx: &FactorContext,
        data: &DataPool,
    ) -> Result<Option<IntradayDailyRawSeries>> {
        Ok(self.minute_compute_many(&[id.to_owned()], ctx, data)?.pop())
    }

    fn minute_compute_many(
        &self,
        ids: &[String],
        ctx: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<IntradayDailyRawSeries>> {
        let mut result: Vec<_> = CLOSES
            .iter()
            .filter(|id| ids.iter().any(|i| i == **id))
            .map(|id| IntradayDailyRawSeries {
                spec: stock_minute_raw_spec(id, VERSION, &["close"], 1),
                values: vec![],
            })
            .collect();
        for &day in &ctx.target_dates {
            let Some(t) = data.minute(DatasetId::StockMinute1m, day) else {
                continue;
            };
            let symbols = t.required_utf8("ts_code")?;
            let times = t.required_utf8("trade_time")?;
            let prices = t.required_f64_cast("close")?;
            let mut slots = HashMap::new();
            for ((code, time), value) in symbols.iter().zip(times).zip(prices) {
                let (Some(code), Some(time)) = (code.as_deref(), time.as_deref()) else {
                    continue;
                };
                let Some(slot) = *slots.entry(time).or_insert_with(|| {
                    let clock = time.trim().rsplit([' ', 'T']).next()?;
                    let idx = match clock.get(..5)? {
                        "10:30" => 0,
                        "11:30" => 1,
                        "14:00" => 2,
                        "15:00" => 3,
                        _ => return None,
                    };
                    if clock.len() > 5 && !clock[5..].starts_with(":00") {
                        return None;
                    }
                    result.iter().position(|r| r.spec.raw_id == CLOSES[idx])
                }) else {
                    continue;
                };
                if !is_bj_stock(code) {
                    result[slot].values.push(FactorValue {
                        key: FactorRowKey::Daily {
                            trade_date: day,
                            ts_code: code.into(),
                        },
                        value: positive(value),
                    });
                }
            }
        }
        Ok(result)
    }

    fn compute(&self, ctx: &FactorContext, data: &DataPool) -> Result<FactorSeries> {
        self.compute_many(&[self.id().into()], ctx, data)?
            .pop()
            .ok_or_else(|| err("missing hourly network output"))
    }

    fn compute_many(
        &self,
        ids: &[String],
        _: &FactorContext,
        data: &DataPool,
    ) -> Result<Vec<FactorSeries>> {
        let panel = data.stock_universe_panel()?;
        let dates = panel.dates();
        let n = panel.instruments().len();
        let mut outputs: Vec<_> = [Self::Pc1, Self::Katz]
            .into_iter()
            .filter(|k| ids.iter().any(|i| i == k.id()))
            .map(|k| (k, vec![None; panel.shape_len()]))
            .collect();
        let st = events(data.daily(DatasetId::StockDailySt)?, false)?;
        let halted = events(data.daily(DatasetId::StockDailySuspend)?, true)?;
        let basic = data.daily(DatasetId::StockBasic)?;
        let listed: HashMap<_, _> = basic
            .required_utf8("ts_code")?
            .iter()
            .zip(basic.required_i32_date_cast("list_date")?)
            .zip(basic.required_i32_date_cast("delist_date")?)
            .filter_map(|((code, date), end)| {
                Some((
                    code.as_deref()?,
                    (add_months(date?, 6), end.unwrap_or(i32::MAX)),
                ))
            })
            .collect();
        let ranges: Vec<_> = panel
            .instruments()
            .iter()
            .map(|s| listed.get(s.as_str()).copied().filter(|_| !is_bj_stock(s)))
            .collect();
        let pv = data.daily_panel(DatasetId::StockDailyPv)?;
        let close = panel.column_from_panel(pv, "close")?;
        let pre = panel.column_from_panel(pv, "pre_close")?;
        let adj =
            panel.column_from_panel(data.daily_panel(DatasetId::StockAdjFactor)?, "adj_factor")?;
        let hourly = CLOSES
            .iter()
            .map(|id| panel.column_from_panel(data.intraday_daily_raw_panel(id)?, id))
            .collect::<Result<Vec<_>>>()?;
        // One circular history per instrument, shared by both windows.
        let mut history = vec![[Session::Missing; KATZ_DAYS]; n];
        for (day, &date) in dates.iter().enumerate().skip(1) {
            for (i, code) in panel.instruments().iter().enumerate() {
                let pos = day * n + i;
                let session = if halted.contains(&(date, code.as_str())) {
                    Session::Halt
                } else {
                    let prior = pos - n;
                    let previous = if halted.contains(&(dates[day - 1], code.as_str())) {
                        // On resumption the previous trading close may precede the loaded window.
                        positive(pre.values()[pos])
                    } else {
                        positive(close.values()[prior])
                            .zip(positive(adj.values()[prior]))
                            .zip(positive(adj.values()[pos]))
                            .map(|((p, a), b)| p * a / b)
                    };
                    session_returns(previous, std::array::from_fn(|k| hourly[k].values()[pos]))
                };
                history[i][day % KATZ_DAYS] = session;
            }
            if !panel.is_target_date(date) {
                continue;
            }
            for (kind, output) in &mut outputs {
                let days = kind.days();
                if day < days {
                    continue;
                }
                let mut stocks = Vec::with_capacity(n);
                let mut samples = Vec::with_capacity(days * 4 * n);
                for (i, code) in panel.instruments().iter().enumerate() {
                    if !ranges[i].is_some_and(|(start, end)| start <= date && date < end)
                        || st.contains(&(date, code.as_str()))
                    {
                        continue;
                    }
                    if append_window(&history[i], day, days, &mut samples) {
                        stocks.push(i)
                    }
                }
                if stocks.len() < 2 {
                    continue;
                }
                let matrix = DMatrix::from_vec(4 * days, stocks.len(), samples);
                let values = match kind {
                    Self::Pc1 => pc1(matrix),
                    Self::Katz => katz(matrix)?,
                };
                for (i, value) in stocks.into_iter().zip(values) {
                    output[day * n + i] = value
                }
            }
        }
        outputs
            .into_iter()
            .map(|(kind, v)| {
                let raw = panel.column_from_values(v)?;
                Ok(neutralize_size_sector(&raw, panel, data)?.to_factor_series(kind.spec()))
            })
            .collect()
    }
}

fn positive(x: Option<f64>) -> Option<f64> {
    x.filter(|p| p.is_finite() && *p > 0.)
}

fn events(t: &Table, suspension: bool) -> Result<HashSet<(i32, &str)>> {
    let fields = if suspension && t.len > 0 {
        Some((
            t.required_utf8("suspend_type")?,
            t.required_utf8("suspend_timing")?,
        ))
    } else {
        None
    };
    Ok(t.required_utf8("ts_code")?
        .iter()
        .zip(t.required_i32_date_cast("trade_date")?)
        .enumerate()
        .filter_map(|(i, (code, date))| {
            if let Some((types, timing)) = fields {
                if types[i].as_deref() != Some("S")
                    || !timing[i].as_deref().unwrap_or_default().trim().is_empty()
                {
                    return None;
                }
            }
            Some((date?, code.as_deref()?))
        })
        .collect())
}

#[derive(Clone, Copy)]
enum Session {
    Missing,
    Halt,
    Returns([f64; 4]),
}

fn session_returns(previous: Option<f64>, prices: [Option<f64>; 4]) -> Session {
    let Some(mut prev) = positive(previous) else {
        return Session::Missing;
    };
    let mut r = [0.; 4];
    for (k, p) in prices.into_iter().enumerate() {
        let Some(p) = positive(p) else {
            return Session::Missing;
        };
        r[k] = p / prev - 1.;
        prev = p;
    }
    Session::Returns(r)
}

fn append_window(
    history: &[Session; KATZ_DAYS],
    day: usize,
    days: usize,
    x: &mut Vec<f64>,
) -> bool {
    let start = x.len();
    let mut halts = 0;
    for d in day + 1 - days..=day {
        match history[d % KATZ_DAYS] {
            Session::Returns(r) => x.extend_from_slice(&r),
            Session::Halt if halts < days / 4 => {
                halts += 1;
                x.extend_from_slice(&[0.; 4]);
            }
            _ => {
                x.truncate(start);
                return false;
            }
        }
    }
    true
}

// X = sqrt(W) R. The principal contribution equals (x_i' u_1)^2,
// where u_1 belongs to the 80 x 80 Gram matrix, not the stock matrix.
fn pc1(mut x: DMatrix<f64>) -> Vec<Option<f64>> {
    let decay: Vec<_> = (0..x.nrows())
        .map(|k| (-0.5 * (PC_DAYS - 1 - k / 4) as f64 / 10.).exp2())
        .collect();
    for mut col in x.column_iter_mut() {
        for (r, w) in col.iter_mut().zip(&decay) {
            *r *= w;
        }
    }
    let gram = &x * x.transpose();
    let eigen = gram.symmetric_eigen();
    let u = eigen.eigenvectors.column(eigen.eigenvalues.imax());
    x.column_iter()
        .map(|col| {
            let ss = col.norm_squared();
            (ss > 0.).then(|| (col.dot(&u).powi(2) / ss).clamp(0., 1.))
        })
        .collect()
}

fn katz(mut x: DMatrix<f64>) -> Result<Vec<Option<f64>>> {
    let mut out = vec![None; x.ncols()];
    let mut valid = Vec::new();
    for i in 0..x.ncols() {
        let mut col = x.column_mut(i);
        let mean = col.mean();
        col.add_scalar_mut(-mean);
        let norm = col.norm();
        if norm <= 1e-14 {
            continue;
        }
        col /= norm;
        if valid.len() != i {
            x.swap_columns(i, valid.len())
        }
        valid.push(i);
    }
    let n = valid.len();
    if n < 2 {
        return Ok(out);
    }
    let edges = network(&similarities(&x, n));
    for (i, v) in valid.into_iter().zip(centrality(n, &edges)?) {
        out[i] = Some(v)
    }
    Ok(out)
}

// Compute only one triangle in blocks, never sort or retain all stock pairs as edges.
fn similarities(x: &DMatrix<f64>, n: usize) -> Vec<Vec<f64>> {
    const BLOCK: usize = 128;
    let mut rows: Vec<_> = (0..n).map(|i| vec![0.; i]).collect();
    rows.par_chunks_mut(BLOCK)
        .enumerate()
        .for_each(|(b, chunk)| {
            let start = b * BLOCK;
            let block = x.columns(start, chunk.len());
            for left in (0..=start).step_by(BLOCK) {
                let cross = x.columns(left, BLOCK.min(n - left)).tr_mul(&block);
                for (k, row) in chunk.iter_mut().enumerate() {
                    for (s, &r) in row[left..].iter_mut().zip(cross.column(k).iter()) {
                        *s = (r * r).min(1.);
                    }
                }
            }
        });
    rows
}

type Edge = (usize, usize, f64);

fn network(rows: &[Vec<f64>]) -> Vec<Edge> {
    let n = rows.len();
    let mut edges = Vec::with_capacity(4 * n);
    let mut top = vec![[(0., usize::MAX); 3]; n];
    for (i, row) in rows.iter().enumerate() {
        for (j, &s) in row.iter().enumerate() {
            for (a, b) in [(i, j), (j, i)] {
                let best = &mut top[a];
                if s < best[2].0 {
                    continue;
                }
                let pos = best.partition_point(|&(v, k)| v > s || (v == s && k < b));
                if pos < 3 {
                    best[pos..].rotate_right(1);
                    best[pos] = (s, b);
                }
            }
        }
    }
    for (i, list) in top.into_iter().enumerate() {
        for (s, j) in list {
            if j != usize::MAX {
                edges.push((i.min(j), i.max(j), s));
            }
        }
    }
    // Dense Prim on rho^2 is Kruskal on 1-rho^2 with the same total
    // edge ordering: strongest first, then endpoints in symbol order.
    let mut best = vec![(0, 0, -1.); n];
    let mut used = vec![false; n];
    let mut root = 0;
    for _ in 1..n {
        used[root] = true;
        let mut next = None;
        for j in 0..n {
            if used[j] {
                continue;
            }
            let (a, b) = (root.min(j), root.max(j));
            let e = (a, b, rows[b][a]);
            if stronger(e, best[j]) {
                best[j] = e
            }
            if next.is_none_or(|k| stronger(best[j], best[k])) {
                next = Some(j)
            }
        }
        root = next.unwrap();
        edges.push(best[root]);
    }
    edges.sort_unstable_by_key(|&(i, j, _)| (i, j));
    edges.dedup_by_key(|e| (e.0, e.1));
    for e in &mut edges {
        e.2 += 1e-12
    }
    edges
}

fn stronger((a, b, s): Edge, (i, j, w): Edge) -> bool {
    s > w || (s == w && (a, b) < (i, j))
}

fn multiply(edges: &[Edge], x: &[f64], y: &mut [f64]) {
    y.fill(0.);
    for &(i, j, w) in edges {
        y[i] += w * x[j];
        y[j] += w * x[i];
    }
}

// Lanczos projection of the sparse symmetric adjacency. The positive seed
// overlaps the Perron vector. Check the Ritz residual before accepting a root.
fn spectral_radius(n: usize, edges: &[Edge]) -> Result<f64> {
    let mut v = vec![1. / (n as f64).sqrt(); n];
    let mut previous = vec![0.; n];
    let mut work = vec![0.; n];
    let mut diag = Vec::new();
    let mut off = vec![0.];
    let limit = n.min(256);
    for k in 0..limit {
        multiply(edges, &v, &mut work);
        for (x, q) in work.iter_mut().zip(&previous) {
            *x -= off[k] * q
        }
        let a = v.iter().zip(&work).map(|(q, x)| q * x).sum::<f64>();
        diag.push(a);
        for (x, q) in work.iter_mut().zip(&v) {
            *x -= a * q
        }
        let b = work.iter().map(|x| x * x).sum::<f64>().sqrt();
        off.push(b);
        let m = k + 1;
        if m % 16 == 0 || m == limit || b <= 1e-14 * diag[0] {
            let t = DMatrix::from_fn(m, m, |i, j| match i.abs_diff(j) {
                0 => diag[i],
                1 => off[i.max(j)],
                _ => 0.,
            });
            let eig = t.symmetric_eigen();
            let index = eig.eigenvalues.imax();
            let lambda = eig.eigenvalues[index];
            if b * eig.eigenvectors[(k, index)].abs() <= 1e-9 * lambda {
                return Ok(lambda);
            }
        }
        std::mem::swap(&mut previous, &mut v);
        for (q, x) in v.iter_mut().zip(&work) {
            *q = x / b
        }
    }
    Err(err("Katz spectral radius did not converge"))
}

fn centrality(n: usize, edges: &[Edge]) -> Result<Vec<f64>> {
    let alpha = 0.5 / spectral_radius(n, edges)?;
    let mut x = vec![1.; n];
    let mut y = vec![0.; n];
    for _ in 0..80 {
        multiply(edges, &x, &mut y);
        let mut delta = 0_f64;
        for (v, u) in x.iter_mut().zip(&y) {
            let next = 1. + alpha * u;
            delta = delta.max((next - *v).abs());
            *v = next;
        }
        if delta < 1e-12 {
            return Ok(x.into_iter().map(|v| v - 1.).collect());
        }
    }
    Err(err("Katz centrality did not converge"))
}
