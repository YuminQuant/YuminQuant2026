mod alpha;
mod optimizer;
mod risk;

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufWriter, Write};

use crate::artifact_io::{self, AtomicWriter};
use crate::calendar::TradingCalendar;
use crate::error::{err, Result};
use crate::strategy::account::AccountState;
use crate::strategy::config::{BarFrequency, StrategyAssetClass, StrategyRunConfig};
use crate::strategy::context::StrategyContext;
use crate::strategy::market::{clock_minute, BarEvent, SessionOpenEvent};
use crate::strategy::order::FillEvent;
use crate::strategy::strategy::Strategy;

use optimizer::{Diagnostics, LotPosition, Optimizer, RiskLimits, Stock};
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

pub struct Strategy003 {
    calendar: TradingCalendar,
    risk: RiskModel,
    benchmark: Benchmark,
    extra_indices: Option<[Benchmark; 2]>,
    csi2000: Option<Benchmark>,
    sessions: usize,
    rebalance_days: usize,
    rebalance_offset: usize,
    turnover: super::TurnoverPolicy,
    min_trade_fraction_of_initial_cash: f64,
    alpha: alpha::Alpha,
    limits: RiskLimits,
    parent_date: i32,
    legs: BTreeMap<String, Leg>,
    rebalance_risk: Option<RebalanceRisk>,
    audit: Option<Audit>,
}

impl Strategy003 {
    pub fn from_config(config: &StrategyRunConfig) -> Result<Self> {
        if config.asset_class != StrategyAssetClass::Stock
            || config.bar_frequency != BarFrequency::Minute
            || !config.respect_price_limits
            || !config.minute_open_limits
            || config.slippage_bps != 0.0
        {
            return Err(err(
                "strategy003 requires stock minute-open limit execution and zero slippage",
            ));
        }
        let daily = config.strategy_class == "stock::strategy_005";
        let rebalance_days = config
            .strategy_params
            .get("rebalance_days")
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(if daily { 1 } else { 5 });
        if rebalance_days == 0 {
            return Err(err("strategy003 rebalance_days must be positive"));
        }
        let rebalance_offset = config
            .strategy_params
            .get("rebalance_offset")
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(0);
        if rebalance_offset >= rebalance_days {
            return Err(err(
                "strategy003 rebalance_offset must be less than rebalance_days",
            ));
        }
        if daily && rebalance_days != 1 {
            return Err(err("daily enhancement requires rebalance_days = 1"));
        }
        let turnover = super::TurnoverPolicy::from_config(config, daily)?;
        let minimum = config
            .strategy_params
            .get("min_trade_fraction_of_initial_cash")
            .map(|v| v.parse::<f64>())
            .transpose()?
            .unwrap_or(0.0);
        if !(0.0..=1.0).contains(&minimum) {
            return Err(err(
                "strategy003 minimum trade fraction must be in [0, 1]",
            ));
        }
        let calendar = TradingCalendar::load(&config.data_root, "SSE")?;
        let limits = RiskLimits::from_params(&config.strategy_params)?;
        let load = |code| Benchmark::load_index(
            &config.data_root, config.start_date, config.end_date, code,
        );
        let extra_indices = if limits.index_bands {
            Some([load("000852_SH")?, load("000300_SH")?])
        } else {
            None
        };
        let csi2000 = if limits.index_bands && limits.member_bands[3] != (0.0, 1.0) {
            Some(load("932000_CSI")?)
        } else {
            None
        };
        Ok(Self {
            risk: RiskModel::new(&config.data_root, calendar.clone())?,
            benchmark: Benchmark::load_index(
                &config.data_root,
                config.start_date,
                config.end_date,
                "000905_SH",
            )?,
            extra_indices,
            csi2000,
            calendar,
            sessions: 0,
            rebalance_days,
            rebalance_offset,
            turnover,
            min_trade_fraction_of_initial_cash: minimum,
            alpha: alpha::Alpha::from_config(config)?,
            limits,
            parent_date: 0,
            legs: BTreeMap::new(),
            rebalance_risk: None,
            audit: None,
        })
    }

    fn is_rebalance_day(&self) -> bool {
        self.sessions == 0 || self.sessions % self.rebalance_days == self.rebalance_offset
    }

    fn rebalance(&mut self, ctx: &StrategyContext, date: i32) -> Result<()> {
        let initial = self.parent_date == 0;
        self.legs.clear();
        let config = ctx.config();
        let as_of = self
            .calendar
            .previous_open(date)
            .ok_or_else(|| err(format!("strategy003 missing session before {date}")))?;
        self.risk.advance(as_of)?;
        let benchmark = self
            .benchmark
            .weights(&config.data_root, &self.calendar, as_of)?;
        let (alpha, cost_in_objective) = self.alpha.signals(&config.model_root, as_of)?;
        let membership = if let Some([other, csi300]) = &self.extra_indices {
            Some([other.members_at(as_of)?, csi300.members_at(as_of)?])
        } else {
            None
        };
        let mut limits = self.limits;
        let csi2000 = match &self.csi2000 {
            Some(index) if index.available_at(as_of) => Some(index.members_at(as_of)?),
            _ => {
                // Do not impose a minimum or backfill future constituents before inception.
                limits.member_bands[3] = (0.0, 1.0);
                None
            }
        };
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
            return Err(err(format!("strategy003 invalid equity on {date}")));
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
                let deviation = if self.limits.member_active_only && benchmark_weight == 0.0 {
                    f64::INFINITY
                } else {
                    self.limits.stock_deviation
                };
                let mut lower = if limits.active_upper_only { 0.0 } else { (benchmark_weight - deviation).max(0.0) };
                let mut upper = (benchmark_weight + deviation).min(self.limits.stock_cap);
                if benchmark_weight == 0.0 {
                    upper = upper.min(self.limits.nonmember_cap);
                }
                if open(symbol).is_none() || account.is_delisted(symbol) {
                    // No tradable price: the existing shares cannot be rebalanced.
                    // Keep their full weight in every portfolio-level constraint.
                    if previous > 0.0 {
                        eprintln!(
                            "[frozen] {date} {symbol} weight={previous:.10} normal_cap={upper:.10} excess={:.10}",
                            (previous - upper).max(0.0)
                        );
                    }
                    lower = previous;
                    upper = previous;
                } else {
                    let locked = (account.position_quantity(symbol)
                        - account.sellable_quantity(symbol))
                    .max(0.0);
                    lower = lower.max(locked * open(symbol).unwrap_or(0.0) / equity);
                    if self.limits.exclude_st
                        && (excluded.contains(symbol) || symbol.ends_with(".BJ"))
                    {
                        if self.limits.member_active_only {
                            lower = locked * open(symbol).unwrap_or(0.0) / equity;
                        }
                        upper = upper.min(lower);
                    } else if !exposure.eligible {
                        // Keep the benchmark exposure, but never require a purchase
                        // when risk data is missing. Only unsellable shares are locked.
                        lower = locked * open(symbol).unwrap_or(0.0) / equity;
                        upper = previous;
                        if previous > 0.0 || benchmark_weight > 0.0 {
                            eprintln!(
                                "[risk_missing] {date} {symbol} benchmark={benchmark_weight:.10} lower={lower:.10} upper={upper:.10}"
                            );
                        }
                    } else if excluded.contains(symbol) {
                        upper = upper.min(previous);
                    }
                }
                Stock {
                    alpha: alpha.get(symbol).copied().unwrap_or(0.0),
                    previous,
                    benchmark: benchmark_weight,
                    member1000: membership.as_ref().is_some_and(|m| m[0].contains_key(symbol)),
                    member500: benchmark_weight > 0.0,
                    member300: membership.as_ref().is_some_and(|m| m[1].contains_key(symbol)),
                    member2000: csi2000.is_some_and(|m| m.contains_key(symbol)),
                    lower,
                    upper,
                    industry: exposure.industry,
                    exposure: exposure.values.clone(),
                    variance: self.risk.variance(symbol, fallback[exposure.industry]),
                }
            })
            .collect::<Vec<_>>();
        let covariance_root = self.risk.covariance_root();
        let mut optimizer = Optimizer {
            stocks: &stocks,
            covariance_root: &covariance_root,
            buy: config.buy_commission_bps / 10_000.0,
            sell: (config.sell_commission_bps + config.stamp_tax_bps) / 10_000.0,
            cost_in_objective,
            limits,
            initial,
            one_way_turnover_limit: self.turnover.base,
            available_budget: 1.0
                - (account.dividend_receivable()
                    + config.min_commission * (300 + account.positions().len()) as f64)
                    / equity,
        };
        let solution = self.turnover.solve(date, initial, |limit| {
            optimizer.one_way_turnover_limit = limit;
            let Some(weights) = optimizer.solve()? else {
                return Ok(None);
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
            let rounded_diagnostics = optimizer.diagnostics(&rounded);
            // Whole lots can invalidate an otherwise feasible continuous solution.
            if self.turnover.two_way
                && ((!initial && rounded_diagnostics.turnover > limit + 1e-8)
                    || rounded_diagnostics.member + 1e-8 < self.limits.min_member
                    || rounded_diagnostics.stock_violation > 1e-8
                    || (limits.index_bands && optimizer.violation(&rounded) > 1e-6))
            {
                return Ok(None);
            }
            Ok(Some((weights, rounded, rounded_diagnostics)))
        });
        let (weights, rounded, rounded_diagnostics) = match solution {
            Ok(Some(target)) => target,
            Err(error) if initial => {
                return Err(err(format!("strategy003 initial rebalance {date}: {error}")));
            }
            failed => {
                let reason = failed.err().map_or_else(|| "infeasible".to_owned(), |e| e.to_string());
                eprintln!("[{}] {date} {reason}; keeping existing positions", self.name());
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
        };
        self.parent_date = date;
        let below_threshold = !initial
            && rounded_diagnostics.turnover * equity
                < self.min_trade_fraction_of_initial_cash * config.initial_cash;
        if !below_threshold {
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
                &rounded_diagnostics,
            )?;
            if below_threshold {
                write_diagnostics(
                    &mut audit.rebalance,
                    date,
                    "below_threshold",
                    equity,
                    &rounded_diagnostics,
                )?;
            }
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

fn st_stocks(root: &std::path::Path, date: i32) -> Result<BTreeSet<String>> {
    let table = read(
        &daily_path(root, "chn_stock_data/daily/trade_filter", date),
        &["ts_code", "is_st"],
    )?;
    let Some(crate::data::ColumnData::Bool(flags)) = table.columns.get("is_st") else {
        return Err(err("strategy003 requires boolean is_st"));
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
        "{date},{stage},{equity},{},{},{},{},{},{},{},{},{},{:.10},{:.10},{:.10},{:.10},{:.10}",
        d.positions,
        d.invested,
        d.member,
        d.turnover,
        d.cost,
        d.industry,
        d.size,
        d.te,
        d.stock_violation,
        d.max_style,
        d.member500,
        d.member300,
        d.member1000,
        d.member2000
    )?;
    Ok(())
}

impl Strategy for Strategy003 {
    fn name(&self) -> &'static str {
        if self.turnover.two_way {
            "stock::strategy_005"
        } else {
            "stock::strategy_003"
        }
    }

    fn prepare_session(
        &mut self,
        _config: &StrategyRunConfig,
        account: &AccountState,
        _date: i32,
    ) -> Result<Option<BTreeSet<String>>> {
        if self.is_rebalance_day() {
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
        writeln!(audit.rebalance,"trade_date,stage,equity,n_positions,stock_weight,member_weight,one_way_turnover,estimated_cost,max_industry_deviation,size_deviation,predicted_te,max_stock_violation,max_style_deviation,member500_weight,member300_weight,member1000_weight,member2000_weight")?;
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
        if self.is_rebalance_day() {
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
                cost_in_objective: false,
                limits: self.limits,
                initial: false,
                one_way_turnover_limit: self.turnover.base,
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
