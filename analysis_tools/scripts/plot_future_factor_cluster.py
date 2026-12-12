"""Plot a futures factor family directly from its Rust summaries."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_tools"))

from yq_analysis.future_cluster import families, plot_family, read_family
from yq_analysis.future_io import load_future_sectors
from yq_analysis.report_source import initialize_hdfs, source_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor", required=True, help="Family ID, e.g. yq_001")
    parser.add_argument("--start-date", type=int)
    parser.add_argument("--end-date", type=int)
    parser.add_argument("--backtest-root", type=Path)
    parser.add_argument("--group", default="all", help="all, sector:<abbr> or product with exchange suffix")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hdfs-config", type=Path)
    parser.add_argument("--dpi", type=int, default=100)
    args = parser.parse_args()
    initialize_hdfs(args.hdfs_config)
    default = Path("data/backtest/future/minute_1m")
    root = source_path(args.backtest_root or (default if args.hdfs_config else ROOT / default))
    path = families(root, args.factor).get(args.factor)
    if not path:
        parser.error(f"No summaries for {args.factor} under {root}")
    sectors = load_future_sectors(ROOT / "factor_engine/docs/FUTURE_SECTORS.md")
    results = read_family(path, args.group, start_date=args.start_date, end_date=args.end_date)
    plot_family(args.factor, results, sectors, args.output,
                group=args.group, dpi=args.dpi)


if __name__ == "__main__":
    main()
