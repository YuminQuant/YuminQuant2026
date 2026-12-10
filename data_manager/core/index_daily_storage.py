"""Canonical annual storage for exchange index quotes."""
from pathlib import Path
from uuid import uuid4

import pandas as pd


def write_local_parquet(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.part")
    try:
        frame.to_parquet(pending, index=False, compression="snappy")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def merge_index_quotes(year, *frames):
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise ValueError(f"index daily {year}: no quotes to merge")
    frame = pd.concat(frames, ignore_index=True)
    frame["trade_date"] = pd.to_numeric(frame["trade_date"], errors="raise").astype("int32")
    if not frame["trade_date"].floordiv(10000).eq(int(year)).all():
        raise ValueError(f"index daily {year}: quotes from another year")
    if frame["ts_code"].isna().any() or frame["ts_code"].nunique() != 1:
        raise ValueError(f"index daily {year}: invalid or mixed index codes")
    return (frame.drop_duplicates(subset=["trade_date"], keep="last")
            .sort_values("trade_date").reset_index(drop=True))
