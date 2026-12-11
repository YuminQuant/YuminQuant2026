"""Compute futures factor-family diagnostics for the standalone plotting command."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_tools"))

from yq_analysis.future_cluster import evaluate_future_cluster, family_columns, write_cluster_diagnostics
from yq_analysis.future_io import load_future_sectors
from yq_analysis.report_source import initialize_hdfs, initialize_worker_hdfs, source_path


def factor_files(args):
    if args.factor_dir:
        directories = [source_path(args.factor_dir)]
    else:
        root = source_path(args.factor_root)
        years = range(args.start_date // 10000, args.end_date // 10000 + 1)
        directories = [root / str(year) for year in years]
    files = []
    for directory in directories:
        for path in directory.iterdir():
            day, _, suffix = path.name.rpartition(".")
            if suffix == "parquet" and day.isdigit() and args.start_date <= int(day) <= args.end_date:
                files.append((int(day), path))
    files.sort(key=lambda item: item[0])
    if not files:
        raise ValueError("No factor files in the requested date range")
    return zip(*files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor", required=True)
    parser.add_argument("--start-date", type=int, required=True)
    parser.add_argument("--end-date", type=int, required=True)
    factors = parser.add_mutually_exclusive_group(required=True)
    factors.add_argument("--factor-dir", help="Single directory with daily factor Parquets")
    factors.add_argument("--factor-root", help="Parent of date-partitioned factor year dirs")
    parser.add_argument("--columns", help="Exact output columns expected from the factor registry")
    parser.add_argument("--label-root", type=Path, required=True, help="Parent of date-partitioned label year dirs")
    parser.add_argument("--pool", type=Path, required=True, help="Pool Parquet or directory of year files")
    parser.add_argument("--sector-doc", type=Path, default=ROOT / "factor_engine/docs/FUTURE_SECTORS.md")
    parser.add_argument("--group", default="all", help="all, sector:<abbr>, or product with exchange suffix")
    parser.add_argument("--native-sample", action="store_true", help="Use each horizon's full valid pairs")
    parser.add_argument("--max-lag", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True, help="Local Parquet for the analysis results")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--hdfs", action="store_true", help="Use the authenticated worker's HDFS storage")
    storage.add_argument("--hdfs-config", type=Path, help="Use an authenticated deployment configuration")
    args = parser.parse_args()
    if args.hdfs:
        initialize_worker_hdfs()
    elif args.hdfs_config:
        initialize_hdfs(args.hdfs_config)
    dates, paths = factor_files(args)
    sectors = load_future_sectors(args.sector_doc)["abbr"]
    variants = family_columns(paths[0], args.factor)
    if args.columns and set(variants.values()) != set(args.columns.split(",")):
        raise ValueError(f"Factor columns differ from the expected registry for {args.factor}")
    common_sample = not args.native_sample
    diagnostics = evaluate_future_cluster(
        paths, source_path(args.label_root), source_path(args.pool), sectors, variants,
        group=args.group, common_sample=common_sample, max_lag=args.max_lag,
    )
    write_cluster_diagnostics(args.output, diagnostics, {
        "factor": args.factor, "group": args.group, "dates": dates,
        "variants": variants, "common_sample": common_sample,
        "sector_order": sectors.cat.categories.tolist(),
    })


if __name__ == "__main__":
    main()
