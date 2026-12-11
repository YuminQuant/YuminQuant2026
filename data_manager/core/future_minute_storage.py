"""Parquet schema shared by futures minute ingestion and data migrations."""

import pyarrow as pa
import pyarrow.compute as pc


def normalize_future_minute_strings(table: pa.Table) -> pa.Table:
    """Store contract codes and timestamps as Arrow UTF-8 with 32-bit offsets."""
    for name in ("ts_code", "trade_time"):
        index = table.schema.get_field_index(name)
        if index < 0:
            raise ValueError(f"Missing or ambiguous futures minute column: {name}")
        field = table.schema.field(index)
        if field.type != pa.string():
            table = table.set_column(index, field.with_type(pa.string()), pc.cast(table.column(index), pa.string(), safe=True))
    return table
