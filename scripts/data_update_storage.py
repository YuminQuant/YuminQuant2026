"""Storage helpers for update_incremental; deployment and credentials stay external."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import pandas as pd

from data_manager.core.index_daily_storage import merge_index_quotes, write_local_parquet
from data_manager.downloader.alternative.analyst_report_downloader import DEDUP_COLUMNS
from data_manager.downloader.chn_stock.fin_statement_downloader import _concat_preserve_schema


def partition_keys(paths):
    keys = {paths[name]: ["ts_code", "end_date", "report_type", "f_ann_date", "ann_date"]
            for name in ("fin_income_dir", "fin_balance_dir", "fin_cashflow_dir")}
    keys.update({paths[name]: None for name in ("fin_express_dir", "fin_forecast_dir", "fund_portfolio_dir")})
    keys[paths["fin_dividend_dir"]] = ["ts_code", "end_date", "ann_date"]
    keys[paths["fin_mainbz_dir"]] = ["ts_code", "end_date", "bz_type", "bz_code", "bz_item", "curr_type", "update_flag"]
    keys[paths["analyst_report_dir"]] = DEDUP_COLUMNS
    keys[paths["fut_limit_dir"]] = ["ts_code", "trade_date"]
    keys["future_data/basic/mapping"] = ["ts_code", "trade_date"]
    return {PurePosixPath(path).as_posix(): cols for path, cols in keys.items()}


@contextmanager
def hdfs_deployment(deployment, scratch_parent):
    import tomllib

    deployment = Path(deployment).resolve()
    sys.path.insert(0, str(deployment))
    from yq_cluster.auth import renewing_kerberos
    from yq_cluster.paths import resolve
    from yq_cluster.storage import Hdfs

    config = tomllib.loads((deployment / "cluster.toml").read_text())
    deployment_packages = Path(config["project"]["runtime_root"]) / "data_update_deps"
    if deployment_packages.is_dir():
        sys.path.append(str(deployment_packages))
    config["paths"]["output_backend"] = "hdfs"
    scratch_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="data-update-", dir=scratch_parent) as work:
        work = Path(work)
        with renewing_kerberos(config["hdfs"], work) as (env, _):
            yield Hdfs(config["hdfs"], env), resolve(config)["input_hdfs_prefix"], work / "stage"


def hdfs_write_frame(fs, path, frame):
    import pyarrow as pa
    import pyarrow.parquet as pq

    with fs.open_output(path, overwrite=True) as stream:
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), stream, compression="snappy")


def hdfs_read_frame(fs, path):
    import pyarrow.parquet as pq

    with fs.open_input(path) as stream:
        return pq.ParquetFile(stream).read(use_threads=False).to_pandas()


def publish_stage(fs, prefix, stage, paths):
    keys = partition_keys(paths)
    index_root = PurePosixPath(paths["index_daily_dir"])
    for path in sorted(stage.rglob("*.parquet")):
        relative = PurePosixPath(path.relative_to(stage).as_posix())
        dest = f"{prefix}/{relative}"
        index_file = relative.is_relative_to(index_root) and re.fullmatch(r"\d{4}", relative.stem)
        with fs.lock(dest):
            if index_file:
                old = hdfs_read_frame(fs, dest) if fs.exists(dest) else pd.DataFrame()
                fresh = pd.read_parquet(path)
                hdfs_write_frame(fs, dest, merge_index_quotes(relative.stem, old, fresh))
            elif str(relative.parent) in keys and fs.exists(dest):
                old = hdfs_read_frame(fs, dest)
                fresh = pd.read_parquet(path)
                dedup = keys[str(relative.parent)]
                frame = _concat_preserve_schema([old, fresh])
                hdfs_write_frame(fs, dest, frame.drop_duplicates(subset=dedup, keep="last"))
            else:
                with path.open("rb") as source, fs.open_output(dest, overwrite=True) as target:
                    shutil.copyfileobj(source, target)


def compact_index_daily(root, *, fs=None):
    """Migrate legacy YYYY/ folders without network downloads; verify before deleting each folder."""
    if fs is None:
        root = Path(root).resolve(strict=True)

        def entries(path, directories):
            return sorted(p for p in path.iterdir() if p.is_dir() == directories and not p.is_symlink())

        def remove(path):
            if path.resolve().parent.parent != root:
                raise ValueError(f"refusing to remove {path}")
            shutil.rmtree(path)

        read = pd.read_parquet
        write = write_local_parquet
        exists = Path.is_file
        lock = lambda path: nullcontext()
    else:
        import pyarrow.fs as afs

        root = PurePosixPath(root)

        def entries(path, directories):
            infos = fs.fs.get_file_info(afs.FileSelector(fs.path(str(path))))
            kind = afs.FileType.Directory if directories else afs.FileType.File
            return sorted(path / PurePosixPath(i.path).name for i in infos if i.type == kind)

        def remove(path):
            fs.remove(str(path), str(path))

        read = lambda path: hdfs_read_frame(fs, str(path))
        write = lambda path, frame: hdfs_write_frame(fs, str(path), frame)
        exists = lambda path: fs.exists(str(path))
        lock = lambda path: fs.lock(str(path))

    years, days = 0, 0
    with ThreadPoolExecutor(max_workers=32 if fs else 1) as pool:
        for code in entries(root, True):
            for directory in entries(code, True):
                year = directory.name
                if not re.fullmatch(r"\d{4}", year):
                    continue
                daily = entries(directory, False)
                if entries(directory, True) or not daily or any(
                    not re.fullmatch(rf"{year}\d{{4}}\.parquet", p.name) for p in daily
                ):
                    raise ValueError(f"unexpected or empty index date directory: {directory}")
                dest = code / f"{year}.parquet"
                with lock(dest):
                    parts = list(pool.map(read, daily))
                    for part, path in zip(parts, daily):
                        if len(part) != 1 or int(part["trade_date"].iloc[0]) != int(path.stem):
                            raise ValueError(f"invalid daily index record: {path}")
                    old = read(dest) if exists(dest) else pd.DataFrame()
                    merged = merge_index_quotes(year, old, *parts)
                    if merged["ts_code"].iloc[0].replace(".", "_") != code.name:
                        raise ValueError(f"index code does not match {code}")
                    if not old.equals(merged):
                        write(dest, merged)
                    pd.testing.assert_frame_equal(merged, read(dest))
                    remove(directory)
                years += 1
                days += len(daily)
                print(f"compact {code.name}/{year}: {len(daily)} daily files -> {len(merged)} annual rows", flush=True)
    return years, days
