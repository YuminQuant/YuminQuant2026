use std::collections::BTreeMap;
use crate::artifact_io as fs;
use std::path::{Path, PathBuf};

use crate::error::{err, Result};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StrategyAssetClass {
    Stock,
    Future,
    MultiAsset,
}

impl StrategyAssetClass {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "stock" => Some(Self::Stock),
            "future" => Some(Self::Future),
            "multi_asset" | "multi-asset" => Some(Self::MultiAsset),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Future => "future",
            Self::MultiAsset => "multi_asset",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BarFrequency {
    Daily,
    Minute,
}

impl BarFrequency {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "daily" | "day" | "1d" => Some(Self::Daily),
            "minute" | "1m" | "minute_1m" => Some(Self::Minute),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Daily => "daily",
            Self::Minute => "minute",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FillPrice {
    NextOpen,
}

impl FillPrice {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "next_open" => Some(Self::NextOpen),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FutureMarkPrice {
    Close,
    Settle,
}

impl FutureMarkPrice {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "close" => Some(Self::Close),
            "settle" => Some(Self::Settle),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FutureConfig {
    pub default_margin_ratio: f64,
    pub max_margin_ratio: f64,
    pub mark_price: FutureMarkPrice,
    pub margin_by_product: BTreeMap<String, f64>,
    pub daily_costs: bool,
    pub pool_id: Option<String>,
    pub product_pnl: bool,
    pub spread_ticks: f64,
    pub slippage_ticks: f64,
    pub settle_root: Option<PathBuf>,
    pub min_lots_by_product: BTreeMap<String, u32>,
}

impl Default for FutureConfig {
    fn default() -> Self {
        Self {
            default_margin_ratio: 0.12,
            max_margin_ratio: 1.0,
            mark_price: FutureMarkPrice::Close,
            margin_by_product: BTreeMap::new(),
            daily_costs: false,
            pool_id: None,
            product_pnl: false,
            spread_ticks: 0.0,
            slippage_ticks: 0.0,
            settle_root: None,
            min_lots_by_product: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct StrategyRunConfig {
    pub asset_class: StrategyAssetClass,
    pub strategy_id: String,
    pub strategy_class: String,
    pub start_date: i32,
    pub end_date: i32,
    pub initial_cash: f64,
    pub bar_frequency: BarFrequency,
    pub fill_price: FillPrice,
    pub respect_price_limits: bool,
    pub minute_open_limits: bool,
    pub force_delisting_exit: bool,
    pub delisting_exit_time: String,
    pub commission_bps: f64,
    pub buy_commission_bps: f64,
    pub sell_commission_bps: f64,
    pub min_commission: f64,
    pub short_commission_bps: f64,
    pub cover_commission_bps: f64,
    pub stamp_tax_bps: f64,
    pub slippage_bps: f64,
    pub lot_size: f64,
    pub data_root: PathBuf,
    pub model_root: PathBuf,
    pub factor_root: PathBuf,
    pub future: FutureConfig,
    pub detail: bool,
    pub market_products: Vec<String>,
    pub market_symbols: Vec<String>,
    pub strategy_params: BTreeMap<String, String>,
    pub(crate) session_inputs: BTreeMap<String, super::session_io::InputTemplate>,
}

impl StrategyRunConfig {
    pub fn load(path: &Path, data_root: PathBuf, factor_root: PathBuf) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        let doc = SimpleToml::parse(&content);
        let asset_class = doc
            .string("", "asset_class")
            .and_then(|value| StrategyAssetClass::parse(&value))
            .ok_or_else(|| err("missing or invalid strategy asset_class"))?;
        let strategy_id = doc
            .string("", "strategy_id")
            .ok_or_else(|| err("missing strategy_id"))?;
        let strategy_class = doc
            .string("", "strategy_class")
            .ok_or_else(|| err("missing strategy_class"))?;
        let start_date = doc
            .i32("", "start_date")
            .ok_or_else(|| err("missing start_date"))?;
        let end_date = doc
            .i32("", "end_date")
            .ok_or_else(|| err("missing end_date"))?;
        let initial_cash = doc
            .f64("", "initial_cash")
            .ok_or_else(|| err("missing initial_cash"))?;
        let bar_frequency = doc
            .string("clock", "bar_frequency")
            .and_then(|value| BarFrequency::parse(&value))
            .ok_or_else(|| err("missing or invalid [clock].bar_frequency"))?;
        for (section, key, valid) in [
            (
                "execution",
                "respect_price_limits",
                doc.string("execution", "respect_price_limits")
                    .map(|v| parse_bool(Some(&v)).is_some()),
            ),
            (
                "execution",
                "fill_price",
                doc.string("execution", "fill_price")
                    .map(|v| FillPrice::parse(&v).is_some()),
            ),
            (
                "future",
                "mark_price",
                doc.string("future", "mark_price")
                    .map(|v| FutureMarkPrice::parse(&v).is_some()),
            ),
            (
                "output",
                "detail",
                doc.string("output", "detail")
                    .map(|v| parse_bool(Some(&v)).is_some()),
            ),
        ] {
            if valid == Some(false) {
                eprintln!("[strategy warning] invalid [{section}].{key}; using existing default");
            }
        }
        let fill_price = doc
            .string("execution", "fill_price")
            .and_then(|value| FillPrice::parse(&value))
            .unwrap_or(FillPrice::NextOpen);
        let model_root = doc
            .string("paths", "model_root")
            .map(PathBuf::from)
            .unwrap_or_else(|| data_root.join("models"));
        let mut future = FutureConfig::default();
        if asset_class == StrategyAssetClass::Future {
            if doc.string("execution", "slippage_bps").is_some() {
                return Err(err("futures [execution].slippage_bps was removed; use spread_ticks and slippage_ticks"));
            }
            future.pool_id = doc.string("future", "pool_id");
            if future.pool_id.as_ref().is_some_and(|pool| {
                pool.is_empty()
                    || !pool.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
                    })
            }) {
                return Err(err(
                    "[future].pool_id must contain only letters, digits, underscores or hyphens",
                ));
            }
            future.spread_ticks = doc.nonnegative_f64("execution", "spread_ticks")?;
            future.slippage_ticks = doc.nonnegative_f64("execution", "slippage_ticks")?;
            if !(future.spread_ticks + future.slippage_ticks).is_finite() {
                return Err(err("combined futures tick costs must be finite"));
            }
            future.product_pnl = match doc.string("output", "product_pnl") {
                Some(value) => parse_bool(Some(&value))
                    .ok_or_else(|| err("[output].product_pnl must be true or false"))?,
                None => false,
            };
        }
        future.daily_costs = match doc.string("future", "daily_costs") {
            Some(value) => parse_bool(Some(&value))
                .ok_or_else(|| err("[future].daily_costs must be true or false"))?,
            None => false,
        };
        future.settle_root = doc.string("paths", "future_settle_root").map(PathBuf::from);
        for (product, value) in doc.section_values("future.min_lots_by_product") {
            let lots = value.parse::<u32>().ok().filter(|&lots| lots > 0)
                .ok_or_else(|| err(format!("invalid minimum lots for {product}: {value}")))?;
            future.min_lots_by_product.insert(product.to_ascii_uppercase(), lots);
        }
        future.default_margin_ratio = doc
            .f64("future", "default_margin_ratio")
            .unwrap_or(future.default_margin_ratio)
            .max(0.0);
        future.max_margin_ratio = doc
            .f64("future", "max_margin_ratio")
            .unwrap_or(future.max_margin_ratio)
            .clamp(0.0, 1.0);
        future.mark_price = doc
            .string("future", "mark_price")
            .and_then(|value| FutureMarkPrice::parse(&value))
            .unwrap_or(future.mark_price);
        future.margin_by_product = doc
            .section_values("future.margin_by_product")
            .into_iter()
            .filter_map(|(product, value)| {
                value
                    .parse::<f64>()
                    .ok()
                    .filter(|ratio| ratio.is_finite() && *ratio >= 0.0)
                    .map(|ratio| (product.to_ascii_uppercase(), ratio))
            })
            .collect();

        let commission_bps = doc.f64("execution", "commission_bps").unwrap_or(0.0);
        let min_commission = doc.string("execution", "min_commission")
            .map(|value| value.parse::<f64>())
            .transpose()?
            .unwrap_or(0.0);
        if !min_commission.is_finite() || min_commission < 0.0 {
            return Err(err("execution.min_commission must be finite and nonnegative"));
        }
        let buy_commission_bps = doc
            .f64("execution", "buy_commission_bps")
            .or_else(|| doc.f64("execution", "long_commission_bps"))
            .unwrap_or(commission_bps);
        let sell_commission_bps = doc
            .f64("execution", "sell_commission_bps")
            .unwrap_or(commission_bps);
        let short_commission_bps = doc
            .f64("execution", "short_commission_bps")
            .unwrap_or(commission_bps);
        let cover_commission_bps = doc
            .f64("execution", "cover_commission_bps")
            .unwrap_or(commission_bps);
        let detail = parse_bool(doc.string("output", "detail").as_deref()).unwrap_or(false);
        let market_products = doc
            .string("market", "products")
            .map(|value| parse_csv_upper(&value))
            .unwrap_or_default();
        let market_symbols = doc
            .string("market", "symbols")
            .map(|value| parse_csv_upper(&value))
            .unwrap_or_default();

        let limit_mode = doc
            .string("execution", "price_limit_mode")
            .unwrap_or_else(|| "daily_close".into());
        if !matches!(limit_mode.as_str(), "daily_close" | "minute_open") {
            return Err(err("price_limit_mode must be daily_close or minute_open"));
        }
        if limit_mode == "minute_open"
            && (asset_class != StrategyAssetClass::Stock || bar_frequency != BarFrequency::Minute)
        {
            return Err(err("minute_open price limits require stock minute bars"));
        }
        let force_delisting_exit = match doc.string("execution", "force_delisting_exit") {
            Some(value) => parse_bool(Some(&value))
                .ok_or_else(|| err("force_delisting_exit must be true or false"))?,
            None => true,
        };
        let delisting_exit_time = doc
            .string("execution", "delisting_exit_time")
            .unwrap_or_else(|| "15:00".into());
        let valid_exit_time = delisting_exit_time
            .split_once(':')
            .filter(|(h, m)| {
                h.len() == 2 && m.len() == 2 && h.bytes().chain(m.bytes()).all(|b| b.is_ascii_digit())
            })
            .and_then(|(h, m)| Some((h.parse::<u32>().ok()?, m.parse::<u32>().ok()?)))
            .is_some_and(|(h, m)| m < 60 && (570..=900).contains(&(h * 60 + m)));
        if !valid_exit_time || (bar_frequency == BarFrequency::Daily && delisting_exit_time != "15:00") {
            return Err(err("delisting_exit_time must be HH:MM from 09:30 to 15:00; daily bars require 15:00"));
        }
        let mut session_inputs = BTreeMap::new();
        for section in doc.sections.keys() {
            let Some(name) = section.strip_prefix("session_inputs.") else { continue; };
            let path = doc.string(section, "path").filter(|value| !value.is_empty())
                .ok_or_else(|| err(format!("missing [{section}].path")))?;
            let columns = doc.string(section, "columns").unwrap_or_default()
                .split(',').map(str::trim).filter(|name| !name.is_empty()).map(str::to_owned).collect();
            let optional = match doc.string(section, "optional") {
                Some(value) => parse_bool(Some(&value))
                    .ok_or_else(|| err(format!("invalid [{section}].optional")))?,
                None => false,
            };
            session_inputs.insert(name.to_owned(), super::session_io::InputTemplate {
                path: PathBuf::from(path), columns, optional,
            });
        }
        Ok(Self {
            minute_open_limits: limit_mode == "minute_open",
            force_delisting_exit,
            delisting_exit_time,
            asset_class,
            strategy_id,
            strategy_class,
            start_date,
            end_date,
            initial_cash,
            bar_frequency,
            fill_price,
            respect_price_limits: parse_bool(
                doc.string("execution", "respect_price_limits").as_deref(),
            )
            .unwrap_or(true),
            commission_bps,
            buy_commission_bps,
            sell_commission_bps,
            min_commission,
            short_commission_bps,
            cover_commission_bps,
            stamp_tax_bps: doc.f64("execution", "stamp_tax_bps").unwrap_or(0.0),
            slippage_bps: doc.f64("execution", "slippage_bps").unwrap_or(0.0),
            lot_size: doc.f64("execution", "lot_size").unwrap_or(1.0).max(1.0),
            data_root,
            model_root,
            factor_root,
            future,
            detail,
            market_products,
            market_symbols,
            strategy_params: doc.section_values("strategy"),
            session_inputs,
        })
    }

    pub fn output_dir(&self) -> PathBuf {
        self.data_root
            .join("strategy")
            .join(self.asset_class.as_str())
            .join(&self.strategy_id)
    }

    pub fn future_margin_ratio(&self, symbol: &str) -> f64 {
        let product = future_product_from_symbol(symbol);
        self.future
            .margin_by_product
            .get(&product)
            .copied()
            .unwrap_or(self.future.default_margin_ratio)
            .max(0.0)
    }

    pub fn future_min_lots(&self, symbol: &str) -> f64 {
        let product = future_product_from_symbol(symbol);
        self.future.min_lots_by_product.get(&product)
            .map_or(self.lot_size, |&lots| f64::from(lots))
    }

    pub fn commission_bps_for_side(&self, side: crate::strategy::order::OrderSide) -> f64 {
        match side {
            crate::strategy::order::OrderSide::Buy => self.buy_commission_bps,
            crate::strategy::order::OrderSide::Sell => self.sell_commission_bps,
            crate::strategy::order::OrderSide::Short => self.short_commission_bps,
            crate::strategy::order::OrderSide::Cover => self.cover_commission_bps,
        }
    }
}

pub fn future_product_from_symbol(symbol: &str) -> String {
    let head = symbol.split('.').next().unwrap_or(symbol);
    let product = head
        .chars()
        .take_while(|ch| ch.is_ascii_alphabetic())
        .collect::<String>();
    if product.is_empty() {
        head.to_ascii_uppercase()
    } else {
        product.to_ascii_uppercase()
    }
}

#[derive(Default)]
struct SimpleToml {
    sections: BTreeMap<String, BTreeMap<String, String>>,
}

impl SimpleToml {
    fn parse(content: &str) -> Self {
        let mut doc = Self::default();
        let mut section = String::new();
        for raw in content.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_string();
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                eprintln!("[strategy warning] ignoring malformed configuration line: {line}");
                continue;
            };
            doc.sections
                .entry(section.clone())
                .or_default()
                .insert(key.trim().to_string(), clean_value(value.trim()));
        }
        doc
    }

    fn string(&self, section: &str, key: &str) -> Option<String> {
        self.sections.get(section)?.get(key).cloned()
    }

    fn i32(&self, section: &str, key: &str) -> Option<i32> {
        let raw = self.string(section, key)?;
        let parsed = raw.parse().ok();
        if parsed.is_none() {
            eprintln!("[strategy warning] invalid [{section}].{key}={raw}; using existing fallback/error handling");
        }
        parsed
    }

    fn f64(&self, section: &str, key: &str) -> Option<f64> {
        let raw = self.string(section, key)?;
        let parsed = raw.parse().ok();
        if parsed.is_none() {
            eprintln!("[strategy warning] invalid [{section}].{key}={raw}; using existing fallback/error handling");
        }
        parsed
    }

    fn nonnegative_f64(&self, section: &str, key: &str) -> Result<f64> {
        let Some(raw) = self.string(section, key) else {
            return Ok(0.0);
        };
        raw.parse::<f64>()
            .ok()
            .filter(|value| value.is_finite() && *value >= 0.0)
            .ok_or_else(|| err(format!("[{section}].{key} must be finite and nonnegative")))
    }

    fn section_values(&self, section: &str) -> BTreeMap<String, String> {
        self.sections.get(section).cloned().unwrap_or_default()
    }
}

fn clean_value(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
        trimmed[1..trimmed.len() - 1].to_string()
    } else {
        trimmed.to_string()
    }
}

fn parse_bool(value: Option<&str>) -> Option<bool> {
    match value?.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "y" => Some(true),
        "false" | "0" | "no" | "n" => Some(false),
        _ => None,
    }
}

fn parse_csv_upper(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(|item| item.to_ascii_uppercase())
        .collect()
}
