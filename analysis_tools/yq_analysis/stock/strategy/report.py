"""Publish a stock strategy report and optionally refresh a notebook section."""
from pathlib import Path
import argparse
import json
from html import escape

from yq_analysis.common.html import plot_link, publish
from yq_analysis.common.paths import ROOT, STOCK_RUNS, TEMPLATES, strategy_plot_dir, strategy_report_dir
from .io import load_strategy_run
from .plots import plot_strategy_summary


def save_report(report, folder, strategy_id, figure):
    folder.mkdir(parents=True, exist_ok=True)
    daily = report["daily"]
    for name in ["portfolio_total","portfolio_by_year","activity","daily","diagnostics","monthly_returns"]:
        report[name].to_csv(folder / (name + ".csv"))
    summary = {**report["portfolio_total"].iloc[0].to_dict(), **report["activity"].iloc[0].to_dict(),
        "mean_utilization_pct":daily.gross_exposure.mean()*100,
        "dividend_income":daily.dividend_income_cum.iloc[-1],
        "first_date":int(daily.trade_date.iloc[0]),"last_date":int(daily.trade_date.iloc[-1])}
    (folder / "summary.json").write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")
    print(json.dumps(summary,indent=2,default=str),flush=True)
    import matplotlib.pyplot as plt
    plt.close(plot_strategy_summary(report, save=figure))
    tables = "".join(f"<h2>{key}</h2>{report[key].round(4).to_html()}"
                     for key in ("portfolio_total", "portfolio_by_year", "activity", "diagnostics"))
    template = (TEMPLATES / "stock/strategy_report.html").read_text(encoding="utf-8")
    output = folder / "report.html"
    publish(output, template.format(strategy=escape(strategy_id), tables=tables,
                                    figure=escape(plot_link(figure, output))))
    print(output)


def update_notebook(args):
    import nbformat
    from nbclient import NotebookClient
    title = "# " + args.strategy_id
    existing = nbformat.read(args.notebook,as_version=4) if args.notebook.exists() else nbformat.v4.new_notebook()
    cells = []
    skipping = False
    for cell in existing.cells:
        if cell.cell_type == "markdown" and cell.source.strip().startswith("# "):
            skipping = cell.source.strip() == title
        if not skipping:
            cells.append(cell)
    code = f"""from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
%matplotlib inline
PROJECT_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'analysis_tools').is_dir())
sys.path.insert(0, str(PROJECT_ROOT / 'analysis_tools'))
from yq_analysis.common.paths import strategy_plot_dir
from yq_analysis.stock.strategy import load_result, plot_comparison
strategy_id = {args.strategy_id!r}
strategy_report, strategy_fills, strategy_config = load_result(Path({str(args.root.resolve())!r}), strategy_id)
display(pd.DataFrame([{{"initial_cash": strategy_config["initial_cash"], **strategy_config["strategy"]}}]))
display(strategy_report['portfolio_total'].round(3))
display(strategy_report['activity'].round(3))
display(strategy_report['daily'][['equity','account_pnl','dividend_income_cum','gross_exposure']].tail(1).round(3))
fig = plot_comparison({{strategy_id: strategy_report}}, save=strategy_plot_dir("stock", strategy_id) / "comparison.png")
display(fig)
plt.close(fig)
"""
    fresh = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_markdown_cell(title), nbformat.v4.new_code_cell(code)],
        metadata=existing.metadata,
    )
    NotebookClient(fresh, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    existing.cells = cells + fresh.cells
    nbformat.write(existing, args.notebook)
    print(args.notebook, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STOCK_RUNS)
    parser.add_argument("--strategy-id", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--notebook", type=Path, help="Also refresh the named local notebook")
    args = parser.parse_args()
    if Path(args.strategy_id).name != args.strategy_id or args.strategy_id in ("", ".."):
        parser.error("Expected a single strategy directory name")
    report, _, _ = load_strategy_run(args.root, args.strategy_id)
    folder = args.output_dir or strategy_report_dir("stock", args.strategy_id)
    figure = strategy_plot_dir("stock", args.strategy_id) / "summary.png"
    save_report(report, folder, args.strategy_id, figure)
    if args.notebook:
        update_notebook(args)


if __name__ == "__main__":
    main()
