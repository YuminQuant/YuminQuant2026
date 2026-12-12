from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from yq_analysis.report_source import source_path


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


def load_future_backtest_result(root: str | Path, factor_id: str) -> dict:
    """Load one physical output, e.g. yq_001_5 or yq_059."""
    match = re.fullmatch(r"(yq_\d{3,})_\d+", factor_id)
    family = match[1] if match else factor_id
    path = source_path(root) / family / "summary.parquet"
    return dict(iter_family_summaries(path, factor_id=factor_id))[factor_id]


def load_future_sectors(path: str | Path) -> pd.DataFrame:
    """Read the sector and contract tables in FUTURE_SECTORS.md."""
    rows = [
        [part.strip() for part in line.strip("|").split("|")]
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.startswith("| ")
    ]
    sectors = pd.DataFrame(
        [row for row in rows if len(row) == 5 and row[3] in {"商品", "金融", "运价"}],
        columns=["abbr", "sector", "name", "kind", "product"],
    )
    contracts = pd.DataFrame(
        [row for row in rows if len(row) == 4 and row[0].isascii() and row[0].isupper()],
        columns=["product", "english", "chinese", "exchange"],
    )
    members = sectors.assign(product=sectors["product"].str.split(", ")).explode("product")
    mapping = members.merge(contracts, on="product", how="outer", validate="one_to_one", indicator=True)
    if mapping.empty or mapping["_merge"].ne("both").any():
        raise ValueError(f"Sector and product tables do not match in {path}")
    order = sectors["abbr"].drop_duplicates()
    mapping["abbr"] = pd.Categorical(mapping["abbr"], categories=order, ordered=True)
    mapping["ts_code"] = mapping["product"] + "." + mapping["exchange"]
    return mapping.drop(columns="_merge").sort_values("abbr", kind="stable").set_index("ts_code")
