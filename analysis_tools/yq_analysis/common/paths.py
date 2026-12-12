"""Default local paths. HDFS inputs stay project-relative."""
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[2]
ROOT = ANALYSIS.parent
DATA = ROOT / "data"
TEMPLATES = ANALYSIS / "templates"
REPORTS = DATA / "reports"
PLOTS = ANALYSIS / "plots"
STOCK_BACKTEST = DATA / "backtest/stock/daily"
FUTURE_BACKTEST = DATA / "backtest/future/minute_1m"
STOCK_RUNS = DATA / "strategy/stock"
FUTURE_RUNS = DATA / "strategy/future"
FACTOR_METADATA = DATA / "factors/factor_metadata.parquet"
SECTORS = ROOT / "factor_engine/docs/FUTURE_SECTORS.md"


def strategy_report_dir(asset: str, strategy_id: str) -> Path:
    return REPORTS / asset / "strategy" / strategy_id


def strategy_plot_dir(asset: str, strategy_id: str) -> Path:
    return PLOTS / asset / "strategy" / strategy_id


def input_path(value, default, *, hdfs=False):
    """Convert a default checkout path to its HDFS-relative equivalent when requested."""
    from .storage import source_path

    value = Path(value)
    if hdfs:
        return source_path(default.relative_to(ROOT).as_posix() if value == default else value)
    return value.resolve()
