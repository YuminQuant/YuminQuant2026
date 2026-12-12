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


def _member_groups(source, factor_id):
    groups = {}
    index = source.schema.names.index("factor_id")
    for i in range(source.num_row_groups):
        stats = source.metadata.row_group(i).column(index).statistics
        if stats and stats.has_min_max and stats.min == stats.max:
            members = [stats.min]
        else:
            ids = source.read_row_group(i, columns=["factor_id"])["factor_id"]
            members = ids.unique().to_pylist()
        for member in members:
            if factor_id is None or factor_id == member:
                groups.setdefault(member, []).append(i)
    return groups


def _member_frame(source, indices, acf_scope):
    if acf_scope is None:
        return source.read_row_groups(indices).to_pandas()
    # All, sectors and products have separate row groups. Keep only the lag
    # arrays needed by the selected curve, but read scalar metrics for all rows.
    index = source.schema.names.index("ts_code")
    scalars = [c for c in source.schema_arrow.names if c != "acf"]
    parts = []
    for i in indices:
        stats = source.metadata.row_group(i).column(index).statistics
        skip = stats and stats.has_min_max and not (stats.min <= acf_scope <= stats.max)
        parts.append(source.read_row_group(i, columns=scalars if skip else None).to_pandas())
    return pd.concat(parts, ignore_index=True)


def iter_family_summaries(path, *, factor_id=None, acf_scope=None, start_date=None, end_date=None):
    """Read one family file once, selecting members by factor_id."""
    with path.open("rb") as stream:
        source = pq.ParquetFile(stream)
        settings = _settings(source)
        if "factor_id" not in source.schema_arrow.names:
            raise ValueError(f"Missing factor_id in {path}. Rerun the Rust family backtest.")
        groups = _member_groups(source, factor_id)
        if not groups:
            raise ValueError(f"No rows for {factor_id or path.parent.name} in {path}")
        for member, indices in groups.items():
            frame = _member_frame(source, indices, acf_scope)
            frame = frame.loc[frame.factor_id.eq(member)]
            if start_date is not None:
                frame = frame.loc[frame.trade_date >= start_date]
            if end_date is not None:
                frame = frame.loc[frame.trade_date <= end_date]
            if frame.empty:
                raise ValueError(f"Empty date range for {member} in {path}")
            yield member, dict(settings, summary=frame)


def load_future_backtest_result(root: str | Path, factor_id: str, *, start_date=None, end_date=None) -> dict:
    """Load one physical output, e.g. yq_001_5 or yq_059, from a family file."""
    match = re.fullmatch(r"(yq_\d{3,})_\d+", factor_id)
    family = match[1] if match else factor_id
    path = source_path(root) / family / "summary.parquet"
    results = iter_family_summaries(path, factor_id=factor_id, start_date=start_date, end_date=end_date)
    return dict(results)[factor_id]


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
