use std::path::PathBuf;

use crate::core::{AssetClass, Frequency};
use crate::error::{err, Result};

pub const DEFAULT_BACKTEST_LABEL: &str = "future_vwap_return_1d";
pub const DEFAULT_UNIVERSE: &str = "mkt_all";
pub const DEFAULT_BENCHMARK: &str = "mkt_mean";
pub const DEFAULT_GROUPS: usize = 10;
pub const DEFAULT_FACTOR_BATCH_SIZE: usize = 10;
pub const DEFAULT_DATE_BATCH_SIZE: usize = 120;
pub const DEFAULT_BACKTEST_THREADS: usize = 4;
pub const DEFAULT_EXCLUDE_LIMIT: bool = true;
pub const DEFAULT_EXCLUDE_ST: bool = true;

#[derive(Clone, Debug)]
pub struct BacktestRunRequest {
    pub asset_class: AssetClass,
    pub frequency: Frequency,
    pub start_date: i32,
    pub end_date: i32,
    pub factor_ids: Option<Vec<String>>,
    pub tags: Option<Vec<String>>,
    pub all_factors: bool,
    pub factor_root: Option<PathBuf>,
    pub label_id: String,
    pub groups: usize,
    pub rebalance: RebalanceRule,
    pub neutralize: NeutralizeSpec,
    pub universe: String,
    pub benchmark: String,
    pub exclude_limit: bool,
    pub exclude_st: bool,
    pub limit_side: LimitSide,
    pub factor_batch_size: usize,
    pub date_batch_size: usize,
    pub threads: Option<usize>,
    pub factor_fill: FactorFill,
    pub detail: BacktestDetail,
    pub detail_sector: BacktestDetailSector,
    pub output_dir: Option<PathBuf>,
    pub config_path: Option<PathBuf>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BacktestDetail {
    pub holdings: bool,
    pub industry_weights: bool,
}

impl BacktestDetail {
    pub fn none() -> Self {
        Self {
            holdings: false,
            industry_weights: false,
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        let mut detail = Self::none();
        for part in value
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
        {
            match part.to_ascii_lowercase().as_str() {
                "none" => {
                    if detail.any() {
                        return Err(err("--detail none cannot be combined with other values"));
                    }
                }
                "holdings" | "holding" | "positions" | "position" => detail.holdings = true,
                "industry_weights" | "industry-weight" | "industry_weights_sw_l1" => {
                    detail.industry_weights = true
                }
                "all" => {
                    detail.holdings = true;
                    detail.industry_weights = true;
                }
                _ => {
                    return Err(err(format!(
                        "--detail must be none|holdings|industry_weights|all, got {value}"
                    )))
                }
            }
        }
        Ok(detail)
    }

    pub fn any(&self) -> bool {
        self.holdings || self.industry_weights
    }

    pub fn needs_sector(&self) -> bool {
        self.industry_weights
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BacktestDetailSector {
    ShenwanL1,
    CiticL1,
}

impl BacktestDetailSector {
    pub fn parse(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "sw" | "sw_l1" | "shenwan" | "shenwan_l1" => Ok(Self::ShenwanL1),
            "ci" | "ci_l1" | "citic" | "citic_l1" | "zhongxin" | "zhongxin_l1" => Ok(Self::CiticL1),
            _ => Err(err(format!(
                "--detail-sector must be sw_l1|ci_l1, got {value}"
            ))),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::ShenwanL1 => "sw_l1",
            Self::CiticL1 => "ci_l1",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FactorFill {
    None,
    ForwardFill,
}

impl FactorFill {
    pub fn parse(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "none" | "" => Ok(Self::None),
            "ffill" | "forward_fill" | "forward-fill" => Ok(Self::ForwardFill),
            _ => Err(err(format!(
                "--factor-fill must be none|ffill, got {value}"
            ))),
        }
    }

    pub fn is_forward_fill(&self) -> bool {
        matches!(self, Self::ForwardFill)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LimitSide {
    Both,
    Up,
    Down,
}

impl LimitSide {
    pub fn parse(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "both" | "all" | "limit" => Ok(Self::Both),
            "up" | "limit_up" | "limit-up" => Ok(Self::Up),
            "down" | "limit_down" | "limit-down" => Ok(Self::Down),
            _ => Err(err(format!(
                "--limit-side must be both|up|down, got {value}"
            ))),
        }
    }

    pub fn allows(&self, is_limit_up: bool, is_limit_down: bool, is_limit: bool) -> bool {
        match self {
            Self::Both => !is_limit,
            Self::Up => !is_limit_up,
            Self::Down => !is_limit_down,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RebalanceRule {
    Daily,
    Every(usize),
    Weekly,
    Biweekly,
    Monthly,
    Quarterly,
}

impl RebalanceRule {
    pub fn parse(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "daily" | "1" => Ok(Self::Daily),
            "weekly" | "week" => Ok(Self::Weekly),
            "biweekly" | "bi-weekly" | "2week" | "2weeks" => Ok(Self::Biweekly),
            "monthly" | "month" => Ok(Self::Monthly),
            "quarterly" | "quarter" => Ok(Self::Quarterly),
            other => {
                let days = other.parse::<usize>()?;
                if days == 0 {
                    return Err(err("--rebalance fixed-day value must be greater than 0"));
                }
                if days == 1 {
                    Ok(Self::Daily)
                } else {
                    Ok(Self::Every(days))
                }
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Daily => "daily".to_string(),
            Self::Every(days) => days.to_string(),
            Self::Weekly => "weekly".to_string(),
            Self::Biweekly => "biweekly".to_string(),
            Self::Monthly => "monthly".to_string(),
            Self::Quarterly => "quarterly".to_string(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NeutralizeSpec {
    None,
    Sector(BacktestDetailSector),
    Barra {
        columns: Vec<String>,
        sector: Option<BacktestDetailSector>,
        all: bool,
    },
}

impl NeutralizeSpec {
    pub fn parse(value: &str) -> Result<Self> {
        let value = value.trim();
        if value.is_empty() || value.eq_ignore_ascii_case("none") {
            return Ok(Self::None);
        }
        if value.eq_ignore_ascii_case("sector") {
            return Ok(Self::Sector(BacktestDetailSector::ShenwanL1));
        }
        if let Ok(source) = BacktestDetailSector::parse(value) {
            return Ok(Self::Sector(source));
        }
        let Some(rest) = value.strip_prefix("barra:") else {
            return Err(err(format!(
                "--neutralize must be none|sector|ci_l1|barra:COL[,COL][+sector|+ci_l1], got {value}"
            )));
        };
        let mut sector = None;
        let mut all = false;
        let mut columns = Vec::new();
        for part in rest
            .split('+')
            .map(str::trim)
            .filter(|part| !part.is_empty())
        {
            let industry = if part.eq_ignore_ascii_case("sector") {
                Some(BacktestDetailSector::ShenwanL1)
            } else {
                BacktestDetailSector::parse(part).ok()
            };
            if let Some(industry) = industry {
                if sector.as_ref().is_some_and(|prior| prior != &industry) {
                    return Err(err("--neutralize requires one industry classification"));
                }
                sector = Some(industry);
                continue;
            }
            for column in part
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
            {
                if matches!(
                    column.to_ascii_lowercase().as_str(),
                    "all" | "*" | "__all__"
                ) {
                    all = true;
                    continue;
                }
                columns.push(column.to_string());
            }
        }
        columns.sort();
        columns.dedup();
        if columns.is_empty() && sector.is_none() && !all {
            return Err(err(
                "--neutralize barra: requires at least one Barra column, all, or +sector",
            ));
        }
        Ok(Self::Barra {
            columns,
            sector,
            all,
        })
    }

    pub fn label(&self) -> String {
        match self {
            Self::None => "none".to_string(),
            Self::Sector(source) => Self::sector_label(source).to_string(),
            Self::Barra {
                columns,
                sector,
                all,
            } => {
                let mut label = if *all {
                    "barra_all".to_string()
                } else {
                    format!("barra_{}", columns.join("_"))
                };
                if let Some(source) = sector {
                    let name = Self::sector_label(source);
                    if columns.is_empty() && !*all {
                        label = format!("barra_{name}");
                    } else {
                        label.push('_');
                        label.push_str(name);
                    }
                }
                label
            }
        }
    }

    pub fn barra_columns(&self) -> Vec<String> {
        match self {
            Self::Barra { columns, .. } => columns.clone(),
            _ => Vec::new(),
        }
    }

    pub fn uses_sector(&self) -> bool {
        self.sector_source().is_some()
    }

    pub fn sector_source(&self) -> Option<&BacktestDetailSector> {
        match self {
            Self::Sector(source) | Self::Barra { sector: Some(source), .. } => Some(source),
            _ => None,
        }
    }

    fn sector_label(source: &BacktestDetailSector) -> &'static str {
        match source {
            BacktestDetailSector::ShenwanL1 => "sector",
            BacktestDetailSector::CiticL1 => "ci_l1",
        }
    }

    pub fn uses_all_barra(&self) -> bool {
        matches!(self, Self::Barra { all: true, .. })
    }
}
