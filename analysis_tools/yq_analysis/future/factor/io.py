from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from yq_analysis.common.storage import source_path


def _settings(source):
    metadata = source.metadata.metadata or {}
    return {
        "holding_label_id": metadata.get(b"holding_label_id", b"").decode(),
        "holding_direction": metadata.get(b"holding_direction", b"").decode(),
        "label_id": metadata.get(b"label_id", b"").decode(),
        "quantile_mode": metadata.get(b"quantile_mode", b"daily").decode(),
        "tail_quantile": int(metadata.get(b"tail_quantile", b"90")),
        "pool_id": metadata.get(b"pool_id", b"").decode(),
    }


def iter_family_summaries(path, *, factor_id=None):
    """One period summary per physical output and scope."""
    with path.open("rb") as stream:
        source = pq.ParquetFile(stream)
        settings = _settings(source)
        if not {"start_date", "end_date", "factor_id", "days"}.issubset(source.schema_arrow.names):
            raise ValueError(f"Expected a period summary in {path}. Rerun the Rust family backtest.")
        frame = source.read().to_pandas()
    if factor_id is not None:
        frame = frame.loc[frame.factor_id.eq(factor_id)]
    if frame.empty or frame.duplicated(["factor_id", "ts_code"]).any():
        raise ValueError(f"Missing or duplicate period summaries for {factor_id or path.parent.name}")
    for member, rows in frame.groupby("factor_id", sort=False):
        yield member, dict(settings, summary=rows.reset_index(drop=True))


def load_result(root: str | Path, factor_id: str) -> dict:
    """Load one physical output, e.g. yq_001_5 or yq_059."""
    match = re.fullmatch(r"(yq_\d{3,})_\d+", factor_id)
    family = match[1] if match else factor_id
    path = source_path(root) / family / "summary.parquet"
    return dict(iter_family_summaries(path, factor_id=factor_id))[factor_id]


FAMILY_ID = re.compile(r"yq_\d{3,}")


def families(root, selected=None):
    return dict(sorted(
        (path.parent.name, path) for path in root.glob("yq_*/summary.parquet")
        if FAMILY_ID.fullmatch(path.parent.name) and selected in (None, path.parent.name)
    ))


def read_family(path, group="all"):
    results = {}
    reference = None
    for factor, result in iter_family_summaries(path):
        family = path.parent.name
        window = "fixed" if factor == family else factor.removeprefix(family + "_")
        if factor != family and not window.isdigit():
            raise ValueError(f"Unexpected member {factor} in {path}")
        indexed = result["summary"].set_index("ts_code")
        if group not in indexed.index or "all" not in indexed.index:
            raise ValueError(f"Missing scope {group} or all in {path}")
        period = tuple(indexed.loc["all", ["start_date", "end_date", "days"]])
        if reference is not None and period != reference:
            raise ValueError(f"Inconsistent periods in {path}")
        reference = period
        result["factor_id"] = factor
        results[window] = result
    return dict(sorted(results.items(), key=lambda pair: int(pair[0]) if pair[0].isdigit() else 0))
