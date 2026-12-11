"""Run one label-year or factor-family task inside the HDFS Slurm worker."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["labels", "backtest"])
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--labels", required=True, help="Absolute logical HDFS label root")
    parser.add_argument("--family")
    parser.add_argument("--columns")
    parser.add_argument("--backtest-root")
    parser.add_argument("--plot-path")
    parser.add_argument("--overwrite-existing", action="store_true")
    args = parser.parse_args()
    paths = json.loads(os.environ["YQ_PATH_SETTINGS"])
    roots = json.loads(os.environ["YQ_ENGINE_ROOTS"])
    source = Path(__file__).resolve().parents[1]
    common = [
        "--asset", "future", "--frequency", "minute_1m",
        "--start-date", args.start_date, "--end-date", args.end_date,
        "--date-batch-size", "20", "--threads", os.environ["YQ_ALLOCATED_CPUS"],
    ]
    if args.action == "labels":
        config = Path(os.environ["TMPDIR"]) / "cluster-labels.toml"
        config.write_text(
            "[paths]\n"
            f"base_data_dir = {json.dumps(paths['input_data_root'])}\n"
            f"label_root = {json.dumps(args.labels)}\n"
        )
        labels = ",".join(f"future_open_return_{h}m" for h in (1, 5, 10, 15, 30, 60))
        subprocess.run(
            [args.engine, "label-run", *common, "--config", config, "--labels", labels,
             "--label-batch-size", "6", "--future-adjust-night", "true",
             "--future-adjust-morning", "true", "--future-adjust-noon", "true"], check=True,
        )
        return

    subprocess.run(
        [args.engine, "backtest", *common, "--factors", args.columns,
         "--label-root", args.labels, "--output-dir", args.backtest_root,
         "--label", "future_open_return_5m", "--future-pool-id", "liquidity_001",
         "--quantile-mode", "trailing-5", "--quantile", "95"], check=True,
    )
    env = {**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(Path(os.environ["TMPDIR"]) / "matplotlib")}
    plot_flag = ["--overwrite-existing"] if args.overwrite_existing else []
    subprocess.run(
        [sys.executable, "-B", source / "analysis_tools/scripts/plot_future_factor_cluster.py",
         "--hdfs", "--factor", args.family, "--columns", args.columns,
         "--start-date", args.start_date, "--end-date", args.end_date,
         "--factor-root", Path(roots["factors"]) / "future/minute_1m",
         "--label-root", Path(args.labels) / "future/minute_1m",
         "--pool", Path(paths["input_data_root"]) / "future_data/basic/mapping_pool/liquidity_001",
         "--backtest-root", args.backtest_root, "--hdfs-output", args.plot_path, *plot_flag],
        env=env, check=True,
    )


if __name__ == "__main__":
    main()
