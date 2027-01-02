//! A product has at most one position, including on main-contract roll days.
use crate::error::{err, Result};
use crate::strategy::config::{future_product_from_symbol as product, StrategyRunConfig};
use std::collections::BTreeMap;

pub type CtaStrategy003 = super::cta_strategy_001::MinuteCta<true, true>;

struct Position {
    date: i32,
    minute: u16,
    elapsed: usize,
    next_has_night: bool,
    due: bool,
}

pub(super) struct Horizons {
    bars: BTreeMap<String, usize>,
    positions: BTreeMap<String, Position>,
    end: i32,
}

impl Horizons {
    pub fn new(config: &StrategyRunConfig) -> Result<Self> {
        let mut bars = BTreeMap::new();
        for item in config
            .strategy_params
            .get("horizons")
            .ok_or_else(|| err("missing horizons"))?
            .split(',')
        {
            let (k, h) = item
                .trim()
                .split_once(':')
                .ok_or_else(|| err("expected PRODUCT:minutes or PRODUCT:1D"))?;
            let n = match h {
                "1D" => 0,
                "5" | "15" | "30" | "60" => h.parse().unwrap(),
                _ => return Err(err("unsupported CTA horizon")),
            };
            if k.is_empty() || bars.insert(k.to_owned(), n).is_some() {
                return Err(err("invalid or duplicate product"));
            }
        }
        Ok(Self {
            bars,
            positions: BTreeMap::new(),
            end: config.end_date,
        })
    }
    pub fn supports(&self, s: &str) -> bool {
        self.bars.contains_key(&product(s))
    }
    pub fn held(&self) -> impl Iterator<Item = &String> {
        self.positions.keys()
    }
    pub fn can_enter(&self, s: &str, date: i32) -> bool {
        !self.occupied(s) && (date < self.end || self.bars.get(&product(s)) != Some(&0))
    }
    pub fn occupied(&self, s: &str) -> bool {
        self.positions.keys().any(|k| product(k) == product(s))
    }
    pub fn carry(&self, s: &str, date: i32) -> bool {
        date < self.end && matches!(self.bars.get(&product(s)), Some(0 | 30 | 60))
    }
    pub fn count(&mut self, s: &str, date: i32, minute: u16) {
        let pos = self.positions.entry(s.to_owned()).or_insert(Position {
            date,
            minute,
            elapsed: 0,
            next_has_night: false,
            due: false,
        });
        pos.elapsed += 1;
    }
    pub fn close(&mut self, s: &str) {
        self.positions.remove(s);
    }
    pub fn due(&mut self, s: &str, date: i32, minute: u16) -> bool {
        let Some(p) = self.positions.get_mut(s) else {
            return false;
        };
        let h = self.bars[&product(s)];
        if h > 0 {
            return p.elapsed >= h;
        }
        if date > p.date {
            let night = |t| !(480..1080).contains(&t);
            p.next_has_night |= night(minute);
            // Place the exit on the target open. Retry if the matcher cannot fill.
            let clock = |t: u16| (t + 360) % 1440;
            p.due |= p.elapsed >= 225
                && (clock(minute) >= clock(p.minute) || (night(p.minute) && !p.next_has_night));
        }
        p.due
    }
}
