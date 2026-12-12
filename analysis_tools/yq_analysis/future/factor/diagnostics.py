"""Distribution diagnostics from engine-produced daily statistics (no raw rereads)."""
from pathlib import Path
import json
from yq_analysis.common.storage import read_parquet


def family_distributions(path: Path) -> dict:
    if not path.is_file():
        return {}
    frame = read_parquet(path)
    if "trade_date" in frame or frame.duplicated(["factor_id", "ts_code"]).any():
        raise ValueError(f"Expected one distribution per factor and scope in {path}")
    return {
        factor: {"available": True, "scopes": json.loads(rows.to_json(orient="records", double_precision=15))}
        for factor, rows in frame.groupby("factor_id", sort=False)
    }
