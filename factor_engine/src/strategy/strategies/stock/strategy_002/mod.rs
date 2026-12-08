mod optimizer;
mod risk;

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::artifact_io::{self, AtomicWriter};
use crate::calendar::TradingCalendar;
use crate::error::{err, Result};
use crate::strategy::account::AccountState;
use crate::strategy::config::{BarFrequency, StrategyAssetClass, StrategyRunConfig};
use crate::strategy::context::StrategyContext;
use crate::strategy::market::{clock_minute, BarEvent, SessionOpenEvent};
use crate::strategy::order::FillEvent;
use crate::strategy::strategy::Strategy;

use optimizer::{Diagnostics, LotPosition, Optimizer, Stock};
use risk::{daily_path, read, Benchmark, RiskModel};

const TWAP_MINUTES: u16 = 30;

struct Leg {
    start: f64,
    target: f64,
    session_start: f64,
}

struct Audit {
    fills: BufWriter<AtomicWriter>,
    rebalance: BufWriter<AtomicWriter>,
    targets: BufWriter<AtomicWriter>,
}

struct RebalanceRisk {
    stocks: Vec<Stock>,
    symbols: Vec<String>,
    covariance_root: nalgebra::DMatrix<f64>,
}

pub struct Strategy002 {
    calendar: TradingCalendar,
    risk: RiskModel,
    benchmark: Benchmark,
    sessions: usize,
    rebalance_days: usize,
    parent_date: i32,
    legs: BTreeMap<String, Leg>,
    rebalance_risk: Option<RebalanceRisk>,
    audit: Option<Audit>,
}

impl Strategy002 {
    pub fn from_config(config: &StrategyRunConfig) -> Result<Self> {
        if config.asset_class != StrategyAssetClass::Stock
            || config.bar_frequency != BarFrequency::Minute
            || !config.respect_price_limits
            || !config.minute_open_limits
            || config.slippage_bps != 0.0
        {
            return Err(err(
                "strategy002 requires stock minute-open limit execution and zero slippage",
            ));
        }
        let rebalance_days = config
            .strategy_params
            .get("rebalance_days")
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(5);
        if rebalance_days == 0 {
            return Err(err("strategy002 rebalance_days must be positive"));
        }
        let calendar = TradingCalendar::load(&config.data_root, "SSE")?;
        Ok(Self {
            risk: RiskModel::new(&config.data_root, calendar.clone())?,
            benchmark: Benchmark::load(&config.data_root, config.start_date, config.end_date)?,
            calendar,
            sessions: 0,
            rebalance_days,
            parent_date: 0,
            legs: BTreeMap::new(),
            rebalance_risk: None,
            audit: None,
        })
    }

    fn rebalance(&mut self, ctx: &StrategyContext, date: i32) -> Result<()> {
        let initial = self.parent_date == 0;
        self.parent_date = date;
        self.legs.clear();
        let config = ctx.config();
        let as_of = self
            .calendar
            .previous_open(date)
            .ok_or_else(|| err(format!("strategy002 missing session before {date}")))?;
        self.risk.advance(as_of)?;
        let benchmark = self
            .benchmark
            .weights(&config.data_root, &self.calendar, as_of)?;
        let alpha = signals(&config.model_root, as_of)?;
        let excluded = st_stocks(&config.data_root, as_of)?;
        let account = ctx.account();
        let open = |symbol: &str| ctx.market().open_price(symbol);
        let previous_value = |symbol: &str| {
            account.position(symbol).map_or(0.0, |position| {
                position.quantity * open(symbol).unwrap_or_else(|| position.mark_price())
            })
        };
        let equity = account.cash()
            + account.dividend_receivable()
            + account
                .positions()
                .keys()
                .map(|s| previous_value(s))
                .sum::<f64>();
        if !equity.is_finite() || equity <= 0.0 {
            return Err(err(format!("strategy002 invalid equity on {date}")));
        }
        let names = alpha
            .keys()
            .chain(benchmark.keys())
            .chain(account.positions().keys())
            .cloned()
            .collect::<BTreeSet<_>>();
        let fallback = self.risk.fallback_variances();
        let stocks = names
            .iter()
            .map(|symbol| {
                let previous = previous_value(symbol) / equity;
                let benchmark_weight = benchmark.get(symbol).copied().unwrap_or(0.0);
                let replacement;
                let exposure = if let Some(exposure) = self.risk.exposures().get(symbol) {
                    exposure
                } else {
                    replacement = self.risk.fallback_exposure(symbol);
                    &replacement
                };
                let mut lower = (benchmark_weight - 0.005).max(0.0);
                let mut upper = (benchmark_weight + 0.005).min(0.01);
                if open(symbol).is_none() || account.is_delisted(symbol) {
                    lower = lower.max(previous);
                    upper = upper.min(previous);
                } else {
                    let locked = (account.position_quantity(symbol)
                        - account.sellable_quantity(symbol))
                    .max(0.0);
                    lower = lower.max(locked * open(symbol).unwrap_or(0.0) / equity);
                    if excluded.contains(symbol) || !exposure.eligible {
                        upper = upper.min(previous);
                    }
                }
                Stock {
                    alpha: alpha.get(symbol).copied().unwrap_or(0.0),
                    previous,
                    benchmark: benchmark_weight,
                    lower,
                    upper,
                    industry: exposure.industry,
                    exposure: exposure.values.clone(),
                    variance: self.risk.variance(symbol, fallback[exposure.industry]),
                }
            })
            .collect::<Vec<_>>();
        let covariance_root = self.risk.covariance_root();
        let optimizer = Optimizer {
            stocks: &stocks,
            covariance_root: &covariance_root,
            buy: config.buy_commission_bps / 10_000.0,
            sell: (config.sell_commission_bps + config.stamp_tax_bps) / 10_000.0,
            initial,
            available_budget: 1.0
                - (account.dividend_receivable()
                    + config.min_commission * (300 + account.positions().len()) as f64)
                    / equity,
        };
        let weights = match optimizer.solve() {
            Ok(weights) => weights,
            Err(error) if !initial => {
                eprintln!("[strategy002] {date} {error}; keeping existing positions");
                if let Some(audit) = &mut self.audit {
                    write_diagnostics(
                        &mut audit.rebalance,
                        date,
                        "infeasible",
                        equity,
                        &optimizer
                            .diagnostics(&stocks.iter().map(|s| s.previous).collect::<Vec<_>>()),
                    )?;
                }
                self.rebalance_risk = Some(RebalanceRisk {
                    stocks,
                    symbols: names.into_iter().collect(),
                    covariance_root,
                });
                return Ok(());
            }
            Err(error) => {
                return Err(err(format!(
                    "strategy002 initial rebalance {date}: {error}"
                )))
            }
        };
        let lot = config.lot_size;
        let positions = names
            .iter()
            .enumerate()
            .filter_map(|(index, symbol)| {
                let current = account.position_quantity(symbol);
                if weights[index] < 1e-8 && current <= 0.0 {
                    return None;
                }
                Some(LotPosition {
                    index,
                    current,
                    sellable: account.sellable_quantity(symbol),
                    share_weight: open(symbol)? / equity,
                })
            })
            .collect::<Vec<_>>();
        let rounded = optimizer.rounded_weights(&weights, &positions, lot);
        for (index, symbol) in names.iter().enumerate() {
            let Some(price) = open(symbol) else {
                continue;
            };
            let current = account.position_quantity(symbol);
            let target = (rounded[index] * equity / price).round();
            if (target - current).abs() > 1e-8 {
                self.legs.insert(
                    symbol.clone(),
                    Leg {
                        start: current,
                        target,
                        session_start: current,
                    },
                );
            }
        }
        if let Some(audit) = &mut self.audit {
            write_diagnostics(
                &mut audit.rebalance,
                date,
                "target",
                equity,
                &optimizer.diagnostics(&weights),
            )?;
            write_diagnostics(
                &mut audit.rebalance,
                date,
                "rounded_target",
                equity,
                &optimizer.diagnostics(&rounded),
            )?;
            for ((symbol, stock), (weight, realized)) in
                names.iter().zip(&stocks).zip(weights.iter().zip(&rounded))
            {
                if *weight > 1e-8 || *realized > 1e-8 || stock.previous > 1e-8 {
                    writeln!(
                        audit.targets,
                        "{date},{symbol},{},{weight},{realized},{},{}",
                        stock.previous, stock.benchmark, stock.alpha
                    )?;
                }
            }
        }
        self.rebalance_risk = Some(RebalanceRisk {
            stocks,
            symbols: names.into_iter().collect(),
            covariance_root,
        });
        Ok(())
    }
}

fn signals(root: &Path, date: i32) -> Result<BTreeMap<String, f64>> {
    let path = daily_path(root, "", date);
    let table = read(
        &path,
        &["trade_date", "ts_code", "mdl_000043", "mdl_000044"],
    )?;
    let dates = table.required_i32_date_cast("trade_date")?;
    let left = table.required_f64_cast("mdl_000043")?;
    let right = table.required_f64_cast("mdl_000044")?;
    let mut signals = BTreeMap::new();
    for (i, symbol) in table.required_utf8("ts_code")?.iter().enumerate() {
        if let (Some(symbol), Some(a), Some(b)) = (symbol, left[i], right[i]) {
            if dates[i] == Some(date) && !symbol.ends_with(".BJ") && a.is_finite() && b.is_finite()
            {
                signals.insert(symbol.clone(), (a + b) * 0.5);
            }
        }
    }
    if signals.is_empty() {
        return Err(err(format!("strategy002 missing paired signals on {date}")));
    }
    Ok(signals)
}

fn st_stocks(root: &Path, date: i32) -> Result<BTreeSet<String>> {
    let table = read(
        &daily_path(root, "chn_stock_data/daily/trade_filter", date),
        &["ts_code", "is_st"],
    )?;
    let Some(crate::data::ColumnData::Bool(flags)) = table.columns.get("is_st") else {
        return Err(err("strategy002 requires boolean is_st"));
    };
    Ok(table
        .required_utf8("ts_code")?
        .iter()
        .zip(flags)
        .filter_map(|(symbol, flag)| {
            if *flag == Some(true) {
                symbol.clone()
            } else {
                None
            }
        })
        .collect())
}

fn write_diagnostics(
    writer: &mut BufWriter<AtomicWriter>,
    date: i32,
    stage: &str,
    equity: f64,
    d: &Diagnostics,
) -> Result<()> {
    writeln!(
        writer,
        "{date},{stage},{equity},{},{},{},{},{},{},{},{},{}",
        d.positions,
        d.invested,
        d.member,
        d.turnover,
        d.cost,
        d.industry,
        d.size,
        d.te,
        d.stock_violation
    )?;
    Ok(())
}

impl Strategy for Strategy002 {
    fn name(&self) -> &'static str {
        "stock::strategy_002"
    }

    fn prepare_session(
        &mut self,
        _config: &StrategyRunConfig,
        account: &AccountState,
        _date: i32,
    ) -> Result<Option<BTreeSet<String>>> {
        if self.sessions % self.rebalance_days == 0 {
            return Ok(None);
        }
        Ok(Some(
            self.legs
                .keys()
                .chain(account.positions().keys())
                .cloned()
                .collect(),
        ))
    }

    fn on_start(&mut self, ctx: &mut StrategyContext) -> Result<()> {
        let path = ctx.config().output_dir();
        artifact_io::create_dir_all(&path)?;
        let open = |name| artifact_io::open_writer(&path.join(name)).map(BufWriter::new);
        let mut audit = Audit {
            fills: open("fills.csv")?,
            rebalance: open("rebalance.csv")?,
            targets: open("targets.csv")?,
        };
        writeln!(audit.fills,"trade_date,trade_time,symbol,side,quantity,price,notional,fee,tax,slippage,cash_after,realized_pnl,net_realized_pnl")?;
        writeln!(audit.rebalance,"trade_date,stage,equity,n_positions,stock_weight,member_weight,one_way_turnover,estimated_cost,max_industry_deviation,size_deviation,predicted_te,max_stock_violation")?;
        writeln!(
            audit.targets,
            "trade_date,symbol,previous_weight,target_weight,rounded_weight,benchmark_weight,alpha"
        )?;
        self.audit = Some(audit);
        Ok(())
    }

    fn on_session_open(
        &mut self,
        ctx: &mut StrategyContext,
        event: &SessionOpenEvent,
    ) -> Result<()> {
        if self.sessions % self.rebalance_days == 0 {
            self.rebalance(ctx, event.trade_date)?;
        } else {
            for (symbol, leg) in &mut self.legs {
                let current = ctx.account().position_quantity(symbol);
                // Corporate actions can change share counts between sessions.
                if (leg.target - leg.start) * (leg.target - current) <= 0.0 {
                    leg.target = current;
                }
                leg.session_start = current;
            }
        }
        Ok(())
    }

    fn on_bar_open(&mut self, ctx: &mut StrategyContext, event: &BarEvent) -> Result<()> {
        let Some(minute) = clock_minute(&event.trade_time).filter(|m| (570..=900).contains(m))
        else {
            return Ok(());
        };
        let elapsed = (minute - 570 + 1).min(TWAP_MINUTES);
        let lot = ctx.config().lot_size;
        for sell in [true, false] {
            for (symbol, leg) in &self.legs {
                let delta = leg.target - leg.session_start;
                if (delta < 0.0) != sell || delta == 0.0 {
                    continue;
                }
                let due = if elapsed == TWAP_MINUTES {
                    leg.target
                } else {
                    let scheduled =
                        (delta.abs() * f64::from(elapsed) / f64::from(TWAP_MINUTES) / lot).floor()
                            * lot;
                    leg.session_start + delta.signum() * scheduled
                };
                let quantity = due - ctx.account().position_quantity(symbol);
                if quantity * delta > 0.0 {
                    ctx.order_stock_slice(symbol, quantity, self.parent_date);
                }
            }
        }
        Ok(())
    }

    fn on_bar(&mut self, _ctx: &mut StrategyContext, _event: &BarEvent) -> Result<()> {
        Ok(())
    }

    fn on_session_end(&mut self, ctx: &mut StrategyContext, event: &BarEvent) -> Result<()> {
        if let (Some(risk), Some(audit)) = (&self.rebalance_risk, &mut self.audit) {
            let equity = ctx.account().equity();
            let weights = risk
                .symbols
                .iter()
                .map(|symbol| {
                    ctx.account()
                        .position(symbol)
                        .map_or(0.0, |p| p.market_value() / equity)
                })
                .collect::<Vec<_>>();
            let optimizer = Optimizer {
                stocks: &risk.stocks,
                covariance_root: &risk.covariance_root,
                buy: ctx.config().buy_commission_bps / 10_000.0,
                sell: (ctx.config().sell_commission_bps + ctx.config().stamp_tax_bps) / 10_000.0,
                initial: false,
                available_budget: 1.0,
            };
            write_diagnostics(
                &mut audit.rebalance,
                event.trade_date,
                "close_using_rebalance_risk",
                equity,
                &optimizer.diagnostics(&weights),
            )?;
        }
        self.sessions += 1;
        Ok(())
    }

    fn on_fill(&mut self, _ctx: &mut StrategyContext, f: &FillEvent) -> Result<()> {
        if let Some(audit) = &mut self.audit {
            writeln!(
                audit.fills,
                "{},{},{},{},{},{},{},{},{},{},{},{},{}",
                f.trade_date,
                f.trade_time,
                f.symbol,
                f.side.as_str(),
                f.quantity,
                f.fill_price,
                f.notional,
                f.fee,
                f.tax,
                f.slippage_cost,
                f.cash_after,
                f.realized_pnl,
                f.net_realized_pnl
            )?;
        }
        Ok(())
    }

    fn on_end(&mut self, _ctx: &mut StrategyContext) -> Result<()> {
        if let Some(audit) = self.audit.take() {
            for mut writer in [audit.fills, audit.rebalance, audit.targets] {
                writer.flush()?;
                writer
                    .into_inner()
                    .map_err(|e| err(e.to_string()))?
                    .commit()?;
            }
        }
        Ok(())
    }
}
