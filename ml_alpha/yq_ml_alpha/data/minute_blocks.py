"""Build date-ordered model inputs without concatenating wide futures frames."""
from contextlib import closing
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa

from yq_ml_alpha.data.stores import MINUTE_KEY_COLUMNS, daily_path, require_hdfs_input, validate_minute_keys
from yq_ml_alpha.data.tensor_storage import ChunkedTensor
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import cache, transient_parquet_tables


def _load_day(dataset, date):
    provider = dataset.feature_provider
    path = daily_path(provider.root, date)
    require_hdfs_input(path)
    columns = provider.feature_columns
    requested = [*MINUTE_KEY_COLUMNS, *columns]
    # Project from HDFS in one pass. Avoid retaining the Arrow table alongside
    # the compact training array or spawning a second pool per file.
    with transient_parquet_tables():
        table = cache().read(artifact_io.read_path(path), requested, required=requested,
                             pre_buffer=True, use_threads=False)
    keys = table.select(MINUTE_KEY_COLUMNS).to_pandas(use_threads=False)
    validate_minute_keys(keys, date, path)
    keys["trade_date"] = keys["trade_date"].astype("int32")
    keys["_row"] = np.arange(len(keys))
    if dataset.future_pool is not None:
        keys = dataset.future_pool.filter(keys, date)
    keys = dataset.filter_sector(keys)
    keys = dataset.filters.apply(dataset.universe.filter(keys, date), date)
    frame = keys.merge(dataset._read_labels(date), on=dataset.config.key_columns,
                       how="inner", validate="one_to_one", sort=False)
    if len(keys) and frame.empty:
        raise ValueError(f"no matching minute factor and label keys on {date}")
    frame = frame.loc[dataset._valid_label_rows(frame, finite=True)]
    rows = frame.pop("_row").to_numpy()
    # Gather only eligible rows, one column at a time. XGBoost converts
    # bounded row slices to C order when transferring them to the device.
    values = np.empty((len(rows), len(columns)), dtype=np.float32, order="F")
    for i, name in enumerate(columns):
        values[:, i] = table[name].to_numpy()[rows]
    del table
    values[~np.isfinite(values)] = dataset.config.preprocess.feature_fill_value
    return frame, values


def load_minute_blocks(dataset, dates, split):
    started = perf_counter()
    workers = artifact_io.io_options(dataset.feature_provider.root)["workers"]
    results = [None] * len(dates)
    total = 0
    reads = artifact_io.completed_io_map(lambda date: _load_day(dataset, date), dates,
                                         root=dataset.feature_provider.root)
    with closing(reads):
        for count, (i, result) in enumerate(reads, 1):
            results[i] = result
            total += len(result[0])
            print(f"ml-alpha load split={split} [{count}/{len(dates)}] date={dates[i]} "
                  f"step=done total_rows={total} workers={workers} "
                  f"elapsed_s={perf_counter() - started:.2f}", flush=True)
    if not total:
        raise ValueError(f"no usable minute labels for {split} {dates[0]}..{dates[-1]}")
    pa.default_memory_pool().release_unused()
    frame = pd.concat([part for part, _ in results], ignore_index=True)
    blocks = ChunkedTensor([values for _, values in results if len(values)])
    print(f"ml-alpha load split={split} step=complete dates={len(dates)} total_rows={total} "
          f"feature_gib={blocks.nbytes / 2**30:.2f} elapsed_s={perf_counter() - started:.2f}", flush=True)
    return frame, blocks
