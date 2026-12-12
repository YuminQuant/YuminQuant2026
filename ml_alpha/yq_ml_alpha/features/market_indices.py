"""Align annual index quotes to trading sessions without filling pre-launch history."""
from contextlib import closing

import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import shared_prediction_day
from yq_ml_alpha.output import artifact_io


def read_index_daily(config, code, dates):
    root = config.data_root / "index_data" / "daily" / code.replace(".", "_")
    sessions = pd.Index(dates, dtype=np.int64, name="trade_date")
    columns = ["close", "pre_close", "amount", "vol"]

    def year_frame(year):
        path = root / f"{year}.parquet"

        def read():
            try:
                frame = artifact_io.read_parquet(path, columns=["trade_date", *columns])
            except FileNotFoundError:
                return None
            frame = frame.set_index("trade_date")
            frame.index = frame.index.astype(np.int64)
            if frame.index.has_duplicates or (frame.index // 10000 != year).any():
                raise ValueError(f"invalid index dates in {path}")
            return frame

        return shared_prediction_day(("index_quotes", path), read)

    years = (sessions // 10000).unique()
    with closing(artifact_io.ordered_io_map(year_frame, years, root=root)) as reads:
        frames = [frame for frame in reads if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame(index=sessions, columns=columns, dtype=np.float64)
    return pd.concat(frames).reindex(sessions).astype(np.float64)
