import json
from pathlib import Path

import pandas as pd

from yq_analysis.common.paths import SECTORS

NAMES_ZH = Path(__file__).resolve().with_name("names_zh.json")
ASSET_CLASSES = {"Commodity": "商品", "Financial": "金融", "Freight": "运价"}


def load_sectors(path: str | Path = SECTORS) -> pd.DataFrame:
    """Join the current sector and product tables with Chinese display names."""
    names = json.loads(NAMES_ZH.read_text(encoding="utf-8"))
    sector_rows, contract_rows = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        row = [part.strip() for part in line.strip("|").split("|")]
        if len(row) == 4 and row[2] in ASSET_CLASSES:
            abbr, english, kind, codes = row
            sector_rows.append([abbr, english, names["sectors"].get(abbr), ASSET_CLASSES[kind], codes])
        elif len(row) == 5 and row[3] in ASSET_CLASSES.values():
            sector_rows.append(row)
        elif len(row) in (3, 4) and row[0].isascii() and row[0].isalpha() and row[0].isupper():
            if len(row) == 3:
                row.insert(2, names["products"].get(row[0]))
            contract_rows.append(row)

    for group, rows in (("sectors", sector_rows), ("products", contract_rows)):
        missing = sorted(code for code, _, chinese, *_ in rows if not chinese or not chinese.strip())
        if missing:
            raise ValueError(f"Missing Chinese names for {group} in {NAMES_ZH}: {', '.join(missing)}")
    sectors = pd.DataFrame(
        sector_rows,
        columns=["abbr", "sector", "name", "kind", "product"],
    )
    contracts = pd.DataFrame(
        contract_rows,
        columns=["product", "english", "chinese", "exchange"],
    )
    members = sectors.assign(product=sectors["product"].str.split(",")).explode("product")
    members["product"] = members["product"].str.strip()
    mapping = members.merge(contracts, on="product", how="outer", validate="one_to_one", indicator=True)
    if mapping.empty or mapping["_merge"].ne("both").any():
        raise ValueError(f"Sector and product tables do not match in {path}")
    order = sectors["abbr"].drop_duplicates()
    mapping["abbr"] = pd.Categorical(mapping["abbr"], categories=order, ordered=True)
    mapping["ts_code"] = mapping["product"] + "." + mapping["exchange"]
    return mapping.drop(columns="_merge").sort_values("abbr", kind="stable").set_index("ts_code")
