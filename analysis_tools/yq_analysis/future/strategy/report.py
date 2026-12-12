"""Generate a standalone HTML report from local CTA backtest outputs."""

import argparse
import json
from pathlib import Path
import re

from yq_analysis.common.html import embed_json, publish
from yq_analysis.common.paths import FUTURE_RUNS, TEMPLATES, strategy_report_dir
from ..sectors import load_sectors
from .io import load_result
from .metrics import make_report, build_cta_report_views


def load_cta_report(signal, *, root=FUTURE_RUNS, year=None, market_root=None, periods_per_year=240):
    """Read one strategy, optionally selecting an independent annual run."""
    inputs = load_result(signal, root, market_root, year)
    return make_report(*inputs, periods_per_year=periods_per_year, year=year)


def load_cta_report_views(signal, *, root=FUTURE_RUNS, market_root=None, periods_per_year=240, product_scopes=None):
    """Build report tables and curves with gaps before each product's first day."""
    daily, products, holding, missing = load_result(signal, root, market_root)
    return build_cta_report_views(daily, products, holding, missing,
                                  periods_per_year=periods_per_year, product_scopes=product_scopes)


def _rows(table):
    return json.loads(table.reset_index().to_json(orient="records", double_precision=12))


def _product_labels(products, sectors):
    lookup = sectors.set_index("product")
    labels = {}
    for code in products:
        if code in lookup.index:
            row = lookup.loc[code]
            labels[code] = {"name": row.chinese, "sector": str(row.abbr), "sector_name": row["name"]}
        else:
            labels[code] = {"name": "", "sector": "Other", "sector_name": "未分类"}
    return labels


def _encode_pnl(curves):
    data = {}
    for code, series in curves.items():
        start = int(curves.index.get_loc(series.first_valid_index()))
        data[code] = {"start": start, "values": series.iloc[start:].round(6).tolist()}
    return data


def generate_report(signal, *, root, market_root, output):
    sectors = load_sectors()
    scopes = {"product:" + code: [code] for code in sectors['product']}
    scopes.update({"sector:" + str(abbr): group['product'].tolist()
                   for abbr, group in sectors.groupby("abbr", observed=True)})
    portfolio, product_tables, curves, scoped, active_dates = load_cta_report_views(
        signal, root=root, market_root=market_root, product_scopes=scopes)
    for code in curves.columns:
        if "product:" + code not in scoped:
            raise ValueError(f"Missing portfolio scope for {code}; update FUTURE_SECTORS.md")
    data = {
        "signal": signal,
        "dates": [f"{date // 10000:04d}-{date // 100 % 100:02d}-{date % 100:02d}" for date in curves.index],
        "products": _product_labels(curves.columns, sectors),
        "portfolio": _rows(portfolio),
        "portfolio_scopes": {scope: _rows(table) for scope, table in scoped.items()},
        "product_tables": {str(period): _rows(table) for period, table in product_tables.items()},
        "product_columns": list(product_tables["All"].reset_index().columns),
        "portfolio_columns": list(portfolio.reset_index().columns),
        "pnl": _encode_pnl(curves),
        "active_dates": active_dates,
    }
    template = (TEMPLATES / "future/strategy_report.html").read_text(encoding="utf-8")
    publish(output, template.replace("__CTA_DATA__", embed_json(data)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signal", required=True, help="CTA backtest directory name, e.g. mdl_100000")
    parser.add_argument("--root", type=Path, default=FUTURE_RUNS, help="Root of local strategy outputs")
    parser.add_argument("--market-root", type=Path, help="Override the local futures minute data root")
    parser.add_argument("--output", type=Path, help="Override the generated HTML path")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", args.signal):
        parser.error("--signal must be a single backtest directory name")
    output = args.output or strategy_report_dir("future", args.signal) / "report.html"
    print(generate_report(args.signal, root=args.root, market_root=args.market_root, output=output).resolve())


if __name__ == "__main__":
    main()
