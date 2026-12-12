from pathlib import Path

import pandas as pd

from yq_analysis.common.paths import SECTORS


def load_sectors(path: str | Path = SECTORS) -> pd.DataFrame:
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
