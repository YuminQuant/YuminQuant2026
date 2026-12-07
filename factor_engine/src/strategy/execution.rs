use std::collections::BTreeMap;

use crate::error::{err, Result};
use crate::strategy::account::AccountState;
use crate::strategy::config::{BarFrequency, StrategyAssetClass, StrategyRunConfig};
use crate::strategy::market::{FutureContractMeta, MarketSnapshot};
use crate::strategy::order::{FillEvent, Order, OrderSide};

#[derive(Clone, Debug)]
pub struct ExecutionEngine {
    fill_id: i64,
    stock_parent_date: Option<i32>,
    stock_parent_notional: BTreeMap<(String, bool), f64>,
}

impl ExecutionEngine {
    pub fn new() -> Self {
        Self {
            fill_id: 0,
            stock_parent_date: None,
            stock_parent_notional: BTreeMap::new(),
        }
    }

    pub fn fill_orders(
        &mut self,
        config: &StrategyRunConfig,
        account: &mut AccountState,
        market: &MarketSnapshot,
        orders: Vec<Order>,
        future_meta: &BTreeMap<String, FutureContractMeta>,
    ) -> Result<Vec<FillEvent>> {
        let mut fills = Vec::new();
        for order in orders {
            match config.asset_class {
                StrategyAssetClass::Stock => {
                    self.fill_stock_order(config, account, market, order, &mut fills)
                }
                StrategyAssetClass::Future => {
                    let ticks = config.future.spread_ticks + config.future.slippage_ticks;
                    let quote_cost = if ticks > 0.0 && market.bar(&order.symbol).is_some() {
                        let tick_size = future_meta.get(&order.symbol).and_then(|meta| meta.tick_size)
                            .ok_or_else(|| err(format!("missing tick size for {} on {}", order.symbol, market.event.trade_date)))?;
                        ticks * tick_size
                    } else {
                        0.0
                    };
                    self.fill_future_order(config, account, market, order, quote_cost, &mut fills)
                }
                StrategyAssetClass::MultiAsset => {}
            }
        }
        Ok(fills)
    }

    fn fill_stock_order(
        &mut self,
        config: &StrategyRunConfig,
        account: &mut AccountState,
        market: &MarketSnapshot,
        order: Order,
        fills: &mut Vec<FillEvent>,
    ) {
        if account.is_delisted(&order.symbol) {
            return;
        }
        let Some(bar) = market.bar(&order.symbol) else {
            return;
        };
        let Some(price) = market.open_price(&order.symbol) else {
            return;
        };
        let side = OrderSide::from_signed_quantity(order.signed_quantity);
        // Flags are daily-close pessimistic by default, or minute-open bands when configured.
        if config.respect_price_limits && side == OrderSide::Buy && bar.is_limit_up {
            return;
        }
        if config.respect_price_limits && side == OrderSide::Sell && bar.is_limit_down {
            return;
        }

        let requested_qty = order.signed_quantity.abs();
        let parent = order.stock_parent_id.filter(|_| config.min_commission > 0.0).map(|date| {
            if self.stock_parent_date != Some(date) {
                self.stock_parent_date = Some(date);
                self.stock_parent_notional.clear();
            }
            (order.symbol.clone(), side == OrderSide::Buy)
        });
        let previous = parent.as_ref()
            .and_then(|key| self.stock_parent_notional.get(key))
            .copied();
        let quantity = match side {
            OrderSide::Buy => affordable_buy_quantity(
                account.cash(), requested_qty, price, config, previous.unwrap_or(0.0),
            ),
            OrderSide::Sell => requested_qty.min(account.sellable_quantity(&order.symbol)),
            _ => 0.0,
        };
        if quantity <= 0.0 {
            return;
        }

        if let Some(key) = parent {
            self.stock_parent_notional.insert(key, previous.unwrap_or(0.0) + quantity * price);
        }
        let previous = order.stock_parent_id.map(|_| previous.unwrap_or(0.0));
        self.settle_stock_fill(config, account, market, order, side, quantity, price, previous, fills);
    }

    pub(super) fn force_delisting_sale(
        &mut self,
        config: &StrategyRunConfig,
        account: &mut AccountState,
        market: &MarketSnapshot,
        order: Order,
        price: f64,
    ) -> Vec<FillEvent> {
        let quantity = account.position_quantity(&order.symbol);
        let mut fills = Vec::new();
        account.clear_share_locks(&order.symbol);
        self.settle_stock_fill(config, account, market, order, OrderSide::Sell, quantity, price, None, &mut fills);
        for fill in &mut fills {
            fill.execution_phase = "forced_delisting";
        }
        fills
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_stock_fill(
        &mut self,
        config: &StrategyRunConfig,
        account: &mut AccountState,
        market: &MarketSnapshot,
        order: Order,
        side: OrderSide,
        quantity: f64,
        price: f64,
        previous: Option<f64>,
        fills: &mut Vec<FillEvent>,
    ) {
        let notional = quantity * price;
        let rate = config.commission_bps_for_side(side) / 10_000.0;
        let fee = stock_commission_increment(
            previous.unwrap_or(0.0), notional, rate, config.min_commission,
        );
        let tax = if side == OrderSide::Sell {
            notional * config.stamp_tax_bps / 10_000.0
        } else {
            0.0
        };
        let slippage_cost = notional * config.slippage_bps / 10_000.0;
        let total_cost = fee + tax + slippage_cost;
        let realized_pnl = if side == OrderSide::Buy {
            account.apply_buy(&order.symbol, quantity, price, total_cost);
            account.record_buy_cost(total_cost);
            0.0
        } else {
            account.apply_sell(&order.symbol, quantity, price, total_cost)
        };
        account.mark_price(&order.symbol, price);
        self.push_fill(
            config,
            account,
            market,
            order,
            side,
            quantity,
            if side == OrderSide::Buy {
                quantity
            } else {
                -quantity
            },
            price,
            notional,
            fee,
            tax,
            slippage_cost,
            realized_pnl,
            fills,
        );
    }

    fn fill_future_order(
        &mut self,
        config: &StrategyRunConfig,
        account: &mut AccountState,
        market: &MarketSnapshot,
        order: Order,
        quote_cost: f64,
        fills: &mut Vec<FillEvent>,
    ) {
        let Some(bar) = market.bar(&order.symbol) else {
            return;
        };
        let Some(price) = market.open_price(&order.symbol) else {
            return;
        };
        if let Some(side) = order.future_side {
            self.fill_explicit_future_order(config, account, market, &order, side, price, quote_cost, fills);
            return;
        }
        let multiplier = bar.multiplier.max(1.0);
        let slippage_per_lot = future_slippage_per_lot(multiplier, quote_cost);
        let margin_ratio = config.future_margin_ratio(&order.symbol);
        let lot = config.lot_size.max(1.0);
        let mut remaining = round_down_lot(order.signed_quantity.abs(), lot);
        if remaining <= 0.0 {
            return;
        }

        if order.signed_quantity > 0.0 {
            let current = account.position_quantity(&order.symbol);
            if current < 0.0 {
                let close_qty = remaining.min(-current);
                self.fill_future_segment(
                    config,
                    account,
                    market,
                    &order,
                    OrderSide::Cover,
                    close_qty,
                    close_qty,
                    price,
                    multiplier,
                    margin_ratio,
                    slippage_per_lot,
                    fills,
                );
                remaining -= close_qty;
            }
            let open_qty = affordable_future_open_quantity(
                account,
                remaining,
                price,
                config,
                multiplier,
                margin_ratio,
                slippage_per_lot,
            );
            if open_qty > 0.0 {
                self.fill_future_segment(
                    config,
                    account,
                    market,
                    &order,
                    OrderSide::Buy,
                    open_qty,
                    open_qty,
                    price,
                    multiplier,
                    margin_ratio,
                    slippage_per_lot,
                    fills,
                );
            }
        } else {
            let current = account.position_quantity(&order.symbol);
            if current > 0.0 {
                let close_qty = remaining.min(current);
                self.fill_future_segment(
                    config,
                    account,
                    market,
                    &order,
                    OrderSide::Sell,
                    close_qty,
                    -close_qty,
                    price,
                    multiplier,
                    margin_ratio,
                    slippage_per_lot,
                    fills,
                );
                remaining -= close_qty;
            }
            let open_qty = affordable_future_open_quantity(
                account,
                remaining,
                price,
                config,
                multiplier,
                margin_ratio,
                slippage_per_lot,
            );
            if open_qty > 0.0 {
                self.fill_future_segment(
                    config,
                    account,
                    market,
                    &order,
                    OrderSide::Short,
                    open_qty,
                    -open_qty,
                    price,
                    multiplier,
                    margin_ratio,
                    slippage_per_lot,
                    fills,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_explicit_future_order(
        &mut self,
        config: &StrategyRunConfig,
        account: &mut AccountState,
        market: &MarketSnapshot,
        order: &Order,
        side: OrderSide,
        price: f64,
        quote_cost: f64,
        fills: &mut Vec<FillEvent>,
    ) {
        let Some(spec) = market.future_day.as_ref().and_then(|day| day.spec(&order.symbol)) else {
            return;
        };
        let Some(bar) = market.bar(&order.symbol) else { return; };
        let used: f64 = fills.iter().filter(|fill| fill.symbol == order.symbol)
            .map(|fill| fill.quantity).sum();
        let volume = bar.volume.unwrap_or(0.0) - used;
        if volume <= 0.0 {
            return;
        }
        if config.respect_price_limits && !spec.allows_price(side, price) {
            return;
        }
        let requested = order.signed_quantity.abs();
        let margin_ratio = spec.margin(side);
        let slippage_per_lot = future_slippage_per_lot(spec.multiplier, quote_cost);
        let quantity = match side {
            OrderSide::Buy | OrderSide::Short => {
                let lots = round_down_lot(requested.min(volume), spec.min_lots);
                let unit_margin = price * spec.multiplier * margin_ratio;
                let unit_cost = spec.fee(price, 1.0, 0.0) + slippage_per_lot;
                let unit_need = unit_margin + unit_cost;
                if unit_need <= 0.0 || !unit_need.is_finite() {
                    return;
                }
                let totals = account.summary();
                let margin_cap = totals.equity.max(0.0) * config.future.max_margin_ratio;
                let cash_capacity = (totals.equity - totals.margin_required).max(0.0) / unit_need;
                let margin_capacity = (margin_cap - totals.margin_required).max(0.0)
                    / (unit_margin + unit_cost * config.future.max_margin_ratio);
                let affordable = round_down_lot(cash_capacity.min(margin_capacity), spec.min_lots);
                lots.min(affordable)
            }
            OrderSide::Sell | OrderSide::Cover => {
                let held = account.future_position(&order.symbol, side)
                    .map_or(0.0, |position| position.quantity.abs());
                // Retain any unfilled balance so the strategy can retry in its close window.
                round_down_lot(requested.min(held).min(volume), spec.min_close_lots)
            }
        };
        if quantity <= 0.0 {
            return;
        }
        let signed_quantity = order.signed_quantity.signum() * quantity;
        let date = market.event.trade_date;
        let close_today_lots = match side {
            OrderSide::Sell | OrderSide::Cover => account.future_position(&order.symbol, side)
                .map_or(0.0, |position| position.close_today_quantity(date, quantity)),
            OrderSide::Buy | OrderSide::Short => 0.0,
        };
        let fee = spec.fee(price, quantity, close_today_lots);
        let slippage = slippage_per_lot * quantity;
        let realized = account.apply_position_trade(
            &order.symbol, signed_quantity, price, fee + slippage,
            spec.multiplier, margin_ratio, Some((side, date)),
        );
        self.push_fill(
            config, account, market, order.clone(), side, quantity, signed_quantity, price,
            price * spec.multiplier * quantity, fee, 0.0, slippage, realized, fills,
        );
    }

    fn fill_future_segment(
        &mut self,
        config: &StrategyRunConfig,
        account: &mut AccountState,
        market: &MarketSnapshot,
        order: &Order,
        side: OrderSide,
        quantity: f64,
        signed_quantity: f64,
        price: f64,
        multiplier: f64,
        margin_ratio: f64,
        slippage_per_lot: f64,
        fills: &mut Vec<FillEvent>,
    ) {
        if quantity <= 0.0 {
            return;
        }
        let notional = quantity * price * multiplier;
        let fee = notional * config.commission_bps_for_side(side) / 10_000.0;
        let tax = 0.0;
        let slippage_cost = slippage_per_lot * quantity;
        let total_cost = fee + tax + slippage_cost;
        let realized_pnl = account.apply_derivative_trade(
            &order.symbol,
            signed_quantity,
            price,
            total_cost,
            multiplier,
            margin_ratio,
        );
        account.mark_price_with_spec(&order.symbol, price, multiplier, margin_ratio, false);
        self.push_fill(
            config,
            account,
            market,
            order.clone(),
            side,
            quantity,
            signed_quantity,
            price,
            notional,
            fee,
            tax,
            slippage_cost,
            realized_pnl,
            fills,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_fill(
        &mut self,
        config: &StrategyRunConfig,
        account: &AccountState,
        market: &MarketSnapshot,
        order: Order,
        side: OrderSide,
        quantity: f64,
        signed_quantity: f64,
        price: f64,
        notional: f64,
        fee: f64,
        tax: f64,
        slippage_cost: f64,
        realized_pnl: f64,
        fills: &mut Vec<FillEvent>,
    ) {
        let total_cost = fee + tax + slippage_cost;
        self.fill_id += 1;
        let position = match order.future_side {
            Some(side) => account.future_position(&order.symbol, side),
            None => account.position(&order.symbol),
        }.cloned().unwrap_or_default();
        let fill_time = (market.event.bar_frequency == BarFrequency::Minute)
            .then(|| market.event.trade_time.clone());
        let totals = account.summary();
        fills.push(FillEvent {
            strategy_id: config.strategy_id.clone(),
            asset_class: config.asset_class.as_str().to_string(),
            trade_date: market.event.trade_date,
            trade_time: market.event.trade_time.clone(),
            bar_frequency: market.event.bar_frequency.as_str().to_string(),
            symbol: order.symbol,
            order_id: order.order_id,
            fill_id: self.fill_id,
            side,
            quantity,
            signed_quantity,
            fill_price: price,
            notional,
            fee,
            tax,
            slippage_cost,
            realized_pnl,
            net_realized_pnl: realized_pnl - total_cost,
            cash_after: account.cash(),
            position_qty_after: position.quantity,
            avg_cost_after: position.avg_cost,
            unrealized_pnl_after: totals.unrealized_pnl,
            account_pnl_after: totals.equity - account.initial_cash(),
            signal_time: order.signal_time,
            fill_time,
            execution_phase: "open",
        });
    }
}

fn affordable_buy_quantity(
    cash: f64,
    requested_qty: f64,
    price: f64,
    config: &StrategyRunConfig,
    previous: f64,
) -> f64 {
    let lot = config.lot_size.max(1.0);
    let unit_cost = price * (1.0 + (config.buy_commission_bps + config.slippage_bps) / 10_000.0);
    if unit_cost <= 0.0 || !unit_cost.is_finite() {
        return 0.0;
    }
    let effective_cash = if config.min_commission > 0.0 {
        if previous == 0.0 {
            // Both the proportional and minimum-commission cash constraints must hold.
            let fixed_budget = (cash - config.min_commission) / (1.0 + config.slippage_bps / 10_000.0);
            cash.min(fixed_budget * (unit_cost / price))
        } else {
            let commission_credit =
                (config.min_commission - previous * config.buy_commission_bps / 10_000.0).max(0.0);
            let notional_only = cash * (unit_cost / (price * (1.0 + config.slippage_bps / 10_000.0)));
            (cash + commission_credit).min(notional_only)
        }
    } else {
        cash
    };
    let affordable = (effective_cash / unit_cost / lot).floor() * lot;
    let requested = (requested_qty / lot).floor() * lot;
    requested.min(affordable).max(0.0)
}

fn stock_commission_increment(previous: f64, notional: f64, rate: f64, minimum: f64) -> f64 {
    if notional <= 0.0 {
        return 0.0;
    }
    let paid = if previous > 0.0 { (previous * rate).max(minimum) } else { 0.0 };
    ((previous + notional) * rate).max(minimum) - paid
}

fn affordable_future_open_quantity(
    account: &AccountState,
    requested_qty: f64,
    price: f64,
    config: &StrategyRunConfig,
    multiplier: f64,
    margin_ratio: f64,
    slippage_per_lot: f64,
) -> f64 {
    let lot = config.lot_size.max(1.0);
    let requested = round_down_lot(requested_qty, lot);
    if requested <= 0.0 {
        return 0.0;
    }
    let unit_notional = price * multiplier.max(1.0);
    let unit_need = unit_notional * margin_ratio.max(0.0)
        + unit_notional * config.buy_commission_bps.max(config.short_commission_bps) / 10_000.0
        + slippage_per_lot;
    if unit_need <= 0.0 || !unit_need.is_finite() {
        return requested;
    }
    let totals = account.summary();
    let cap_margin = totals.equity.max(0.0) * config.future.max_margin_ratio;
    let available_by_cap = (cap_margin - totals.margin_required).max(0.0);
    let available_margin = (totals.equity - totals.margin_required)
        .max(0.0)
        .min(available_by_cap);
    let affordable = round_down_lot(available_margin / unit_need, lot);
    requested.min(affordable).max(0.0)
}

fn future_slippage_per_lot(multiplier: f64, quote_cost: f64) -> f64 {
    quote_cost * multiplier
}

fn round_down_lot(quantity: f64, lot: f64) -> f64 {
    if quantity <= 0.0 || !quantity.is_finite() || lot <= 0.0 || !lot.is_finite() {
        return 0.0;
    }
    (quantity / lot).floor() * lot
}
