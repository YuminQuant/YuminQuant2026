"""Submit the annual label and dependent factor-family backtest Slurm arrays."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
PARTITION = "future/minute_1m"
POOL = "future_data/basic/mapping_pool/liquidity_001"


def family_inventory(engine, requested, env):
    inventory = json.loads(subprocess.check_output([engine, "future-factor-families"], text=True, env=env))
    if requested is None:
        return inventory
    families = list(dict.fromkeys(requested.split(",")))
    missing = set(families).difference(inventory)
    if missing:
        raise ValueError(f"Unknown futures factor families: {sorted(missing)}")
    return {family: inventory[family] for family in families}


def read_table(fs, relative, columns):
    import pyarrow.parquet as pq

    with fs.open_input(relative) as stream:
        return pq.ParquetFile(stream).read(columns=columns).to_pydict()


def verify_inputs(fs, paths, start, end):
    inputs = paths["input_hdfs_prefix"]
    factor_root = paths["outputs"]["factors"] + "/" + PARTITION
    calendar = read_table(fs, inputs + "/calendar/trade_cal_SHFE.parquet", ["cal_date", "is_open"])
    sessions = sorted(int(day) for day, opened in zip(calendar["cal_date"], calendar["is_open"]) if int(opened) == 1)
    requested = [day for day in sessions if start <= day <= end]
    if not requested:
        raise ValueError("No trading sessions in the requested range")
    if end > sessions[-1]:
        raise ValueError(f"Calendar coverage ends on {sessions[-1]}")
    history = [day for day in sessions if day < requested[0]][-5:]
    if len(history) != 5:
        raise ValueError("Expected five earlier trading dates for threshold warmup")

    for directory, dates in ((factor_root, history + requested), (inputs + "/future_data/minute", requested)):
        for year, target in by_year(dates).items():
            paths_in_year = fs.list(f"{directory}/{year}")
            available = {int(Path(line).stem) for line in paths_in_year.splitlines()
                         if line.endswith(".parquet") and Path(line).stem.isdigit()}
            missing = sorted(set(target) - available)
            if missing:
                raise ValueError(f"Missing {directory} dates: {missing}")
    for year, target in by_year(requested).items():
        pool = read_table(fs, f"{inputs}/{POOL}/{year}.parquet", ["trade_date"])
        missing = sorted(set(target) - {int(day) for day in pool["trade_date"]})
        if missing:
            raise ValueError(f"Missing liquidity_001 dates: {missing}")
    return requested


def by_year(dates):
    result = {}
    for day in dates:
        result.setdefault(day // 10000, []).append(day)
    return result


def source_archive(directory):
    bundle = directory / "source.tar.gz"
    sources = [
        ROOT / "scripts/run_future_cluster_task.py",
        ROOT / "analysis_tools/scripts/plot_future_factor_cluster.py",
        ROOT / "factor_engine/docs/FUTURE_SECTORS.md",
        *sorted((ROOT / "analysis_tools/yq_analysis").glob("*.py")),
    ]
    with tarfile.open(bundle, "w:gz") as out:
        for path in sources:
            out.add(path, arcname=path.relative_to(ROOT))
    return bundle


def plans(args, paths, families, dates, inputs):
    project = Path(paths["output_project_root"])
    label_root = paths["outputs"]["labels"] + "/future_cluster"
    backtest_root = paths["outputs"]["backtest"] + "/" + PARTITION
    if args.validation_id:
        label_root += "/validation-" + args.validation_id
        backtest_root += "/validation-" + args.validation_id

    def command(action, start, end):
        return ["{python}", "-B", "{code}/source/scripts/run_future_cluster_task.py",
                action, "--engine", "{code}/yq-hdfs-engine", "--start-date", str(start),
                "--end-date", str(end), "--labels", str(project / label_root)]

    labels = [{
        "id": f"year-{year}", "kind": "label", "inputs": inputs[:2],
        "command": command("labels", days[0], days[-1]),
        "outputs": [f"{label_root}/{PARTITION}/{year}/{day}.parquet" for day in days],
        "overwrite_existing": not args.validation_id,
    } for year, days in by_year(dates).items()]
    backtests = []
    for family, columns in families.items():
        png = f"{backtest_root}/plots/{family}.png"
        argv = command("backtest", dates[0], dates[-1])
        argv += ["--family", family, "--columns", ",".join(columns),
                 "--backtest-root", str(project / backtest_root), "--plot-path", png]
        if not args.validation_id:
            argv.append("--overwrite-existing")
        backtests.append({
            "id": family, "kind": "backtest", "inputs": inputs,
            "python_path": ["{code}/plot-deps"],
            "command": argv,
            "outputs": [f"{backtest_root}/{column}/{name}" for column in columns
                        for name in ("summary.parquet", "factor_stats.parquet")] + [png],
            "overwrite_existing": not args.validation_id,
        })
    resources = {"cpus": args.cpus, "memory_mb": args.memory_gb * 1024,
                 "time_minutes": args.time_minutes, "max_parallel": args.max_parallel}
    return (
        {"job_name": "yq_fct_labels", "resources": resources, "tasks": labels},
        {"job_name": "yq_fct_backtest", "resources": resources, "tasks": backtests},
        label_root,
        backtest_root,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="Directory containing cluster.toml")
    parser.add_argument("--engine", type=Path, required=True, help="Release HDFS-enabled Rust engine")
    parser.add_argument("--plot-deps", type=Path, required=True, help="Tar archive with node-compatible matplotlib wheels")
    parser.add_argument("--start-date", type=int, required=True)
    parser.add_argument("--end-date", type=int, required=True)
    parser.add_argument("--families", help="Optional comma-separated family IDs")
    parser.add_argument("--validation-id", help="Send sample outputs to isolated paths under the standard roots")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--memory-gb", type=int, default=16)
    parser.add_argument("--time-minutes", type=int, default=180)
    parser.add_argument("--max-parallel", type=int, default=16)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    for day in (args.start_date, args.end_date):
        datetime.strptime(str(day), "%Y%m%d")
    if args.start_date > args.end_date:
        parser.error("start date must precede end date")
    if args.validation_id and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.validation_id):
        parser.error("invalid validation ID")
    args.engine = args.engine.resolve(strict=True)
    args.plot_deps = args.plot_deps.resolve(strict=True)
    deployment = args.deployment.resolve()
    sys.path.insert(0, str(deployment))
    from yq_cluster.auth import renewing_kerberos
    from yq_cluster.paths import resolve
    from yq_cluster.slurm import submit, validate_plan
    from yq_cluster.storage import Hdfs, sha256

    config_path = deployment / "cluster.toml"
    config = tomllib.loads(config_path.read_text())
    config["_config_path"] = str(config_path)
    paths = resolve(config)
    if paths["output_backend"] != "hdfs":
        raise ValueError("The deployment must use HDFS")
    conventional = ROOT / "tmp"
    conventional.mkdir(exist_ok=True)
    runtime = Path(config["project"]["runtime_root"])
    release = "releases/computation/future-cluster-" + uuid4().hex
    with tempfile.TemporaryDirectory(dir=conventional) as work, renewing_kerberos(config["hdfs"], runtime) as (env, ticket):
        fs = Hdfs(config["hdfs"], env)
        families = family_inventory(args.engine, args.families, env)
        dates = verify_inputs(fs, paths, args.start_date, args.end_date)
        files = [(args.engine, "yq-hdfs-engine", True, False),
                 (source_archive(Path(work)), "source.tar", False, True),
                 (args.plot_deps, "plot-deps.tgz", False, True)]
        items = [dict(path=f"{release}/{name}", mount="code/" + name,
                      size=source.stat().st_size, sha256=sha256(source), executable=exe, archive=archive)
                 for source, name, exe, archive in files]
        labels, backtests, label_root, backtest_root = plans(args, paths, families, dates, items)
        for plan in (labels, backtests):
            validate_plan(plan, config["slurm"])
        print(json.dumps({
            "trading_days": len(dates), "label_tasks": len(labels["tasks"]), "label_root": label_root,
            "backtest_tasks": len(backtests["tasks"]), "factor_columns": sum(map(len, families.values())),
            "backtest_root": backtest_root,
        }), flush=True)
        if args.preview:
            return
        for (source, _, _, _), item in zip(files, items):
            fs.upload(source, item["path"])
        labels_result = submit(config, labels, fs, ticket)
        print(json.dumps({"labels": labels_result}), flush=True)
        backtest_result = submit(config, backtests, fs, ticket, dependency=labels_result["job_id"])
        print(json.dumps({"backtests": backtest_result}), flush=True)


if __name__ == "__main__":
    main()
