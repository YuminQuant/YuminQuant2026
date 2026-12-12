"""Plot a futures factor family directly from its Rust summaries."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yq_analysis.common.paths import FUTURE_BACKTEST, PLOTS, input_path
from yq_analysis.future.factor import families, plot_family, read_family, load_sectors
from yq_analysis.common.storage import initialize_hdfs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor", required=True, help="Family ID, e.g. yq_001")
    parser.add_argument("--backtest-root", type=Path, default=FUTURE_BACKTEST)
    parser.add_argument("--group", default="all", help="all, sector:<abbr> or product with exchange suffix")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hdfs-config", type=Path)
    parser.add_argument("--dpi", type=int, default=100)
    args = parser.parse_args()
    initialize_hdfs(args.hdfs_config)
    root = input_path(args.backtest_root, FUTURE_BACKTEST, hdfs=args.hdfs_config)
    path = families(root, args.factor).get(args.factor)
    if not path:
        parser.error(f"No summaries for {args.factor} under {root}")
    sectors = load_sectors()
    results = read_family(path, args.group)
    suffix = "" if args.group == "all" else "_" + args.group.replace(":", "_")
    output = args.output or PLOTS / "future/factor" / f"{args.factor}{suffix}.png"
    plot_family(args.factor, results, sectors, output, group=args.group, dpi=args.dpi)
    print(output)


if __name__ == "__main__":
    main()
