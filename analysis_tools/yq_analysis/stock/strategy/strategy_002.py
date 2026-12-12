"""Generate the HDFS CSI 1000 enhancement report from the completed run configuration."""
import csv
import io
import json
import math
import os
import statistics as stats
try:
    import tomllib
except ImportError:
    import tomli as tomllib
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from html import escape

import pyarrow.parquet as pq
from yq_analysis.common.paths import TEMPLATES


def mdd(values):
    high, worst = 1.0, 0.0
    for v in values:
        high=max(high,v)
        worst=min(worst,v/high-1)
    return worst

def section(data):
    active = [r["active_return"] for r in data]
    te = stats.stdev(active)*math.sqrt(252) if len(data)>1 else 0
    port = math.prod(1+r["strategy_return"] for r in data)
    bench = math.prod(1+r["benchmark_return"] for r in data)
    return dict(strategy=port-1, benchmark=bench-1, excess=port/bench-1, te=te,
                ir=stats.mean(active)*252/te if te else None,
                costs=sum(r["fees"] for r in data))


def pct(x): return f"{x:.2%}"
def ratio(x): return "—" if x is None else f"{x:.2f}"


def chart(series):
    width, height, pad = 920, 300, 45
    lo = min(1.0, *(r[k] for r in series for k in ("strategy_nav","benchmark_nav","relative_nav")))
    hi = max(1.0, *(r[k] for r in series for k in ("strategy_nav","benchmark_nav","relative_nav")))
    content = []
    for k,color in [("strategy_nav","#075a8d"),("benchmark_nav","#b2561e"),("relative_nav","#267a5c")]:
        points = " ".join(f"{pad+i*(width-2*pad)/(len(series)-1):.1f},{height-pad-(r[k]-lo)*(height-2*pad)/max(hi-lo,1e-6):.1f}" for i,r in enumerate(series))
        content.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.7"/>')
    for i in range(5):
        v = lo+(hi-lo)*i/4
        y = height-pad-i*(height-2*pad)/4
        content.append(f'<text x="3" y="{y:.1f}" font-size="12">{v:.2f}</text><path d="M{pad} {y}H{width-pad}" stroke="#9caab8" opacity=".25"/>')
    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="策略、基准、相对净值">{ "".join(content) }</svg>'

def tr(values):
    return "<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in values)+"</tr>"


def benchmark_returns(fs, table, config, dates):
    def relative_file(stem, date):
        return f"data/{stem}/{date//10000}/{date}.parquet"

    def adjusted(date):
        p = table(relative_file("chn_stock_data/daily/pv", date), ["ts_code", "close"])
        a = table(relative_file("chn_stock_data/daily/adj_factor", date), ["ts_code", "adj_factor"])
        factors = dict(zip(a["ts_code"], a["adj_factor"]))
        return {s: close*factors[s] for s, close in zip(p["ts_code"], p["close"])
                if close and close > 0 and factors.get(s, 0) and factors[s] > 0}

    snapshots = {}
    for year in range(dates[0]//10000 - 1, dates[-1]//10000 + 1):
        for month in range(1, 13):
            if year*100+month > dates[-1]//100:
                break
            path = f"data/index_data/monthly_weight/000852_SH/{year}/{year}{month:02}.parquet"
            if not fs.exists(path):
                continue
            w = table(path, ["trade_date", "con_code", "weight"])
            for d,s,v in zip(w["trade_date"],w["con_code"],w["weight"]):
                if v and v > 0:
                    snapshots.setdefault(int(d),{})[s] = v

    assert snapshots and min(snapshots) < dates[0]
    cal = table("data/calendar/trade_cal_SSE.parquet", ["cal_date","is_open"])
    days = sorted(int(d) for d,o in zip(cal["cal_date"],cal["is_open"])
                  if o == 1 and min(snapshots) <= int(d) <= dates[-1])
    assert [d for d in days if config["start_date"] <= d <= config["end_date"]] == dates
    expected_dates = sorted(int(d) for d,o in zip(cal["cal_date"],cal["is_open"])
                            if o == 1 and config["start_date"] <= int(d) <= config["end_date"])
    assert expected_dates == dates
    weights, last_prices = {}, {}
    benchmark, coverage = {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(days), 16):
            batch = days[start:start+16]
            for date, prices in zip(batch, pool.map(adjusted, batch)):
                if weights:
                    matched = sum(w for s,w in weights.items() if s in prices and s in last_prices)
                    wealth = {s: w * (prices[s]/last_prices[s] if s in prices and s in last_prices else 1.0)
                              for s,w in weights.items()}
                    total = sum(wealth.values())
                    benchmark[date], coverage[date] = total-1, matched
                    weights = {s:v/total for s,v in wealth.items()}
                if date in snapshots:
                    total = sum(snapshots[date].values())
                    weights = {s:w/total for s,w in snapshots[date].items()}
                    last_prices = {s:prices[s] for s in weights if s in prices}
                else:
                    last_prices.update({s:prices[s] for s in weights if s in prices})
    return benchmark, coverage


def generate_report(fs, strategy, output, commit):
    source = f"data/strategy/stock/{strategy}"
    with fs.open_input(f"{source}/run_config.toml") as file:
        config = tomllib.loads(file.read().decode("utf-8"))
    if config["strategy_id"] != strategy or config["strategy_class"] != "stock::strategy_002":
        raise ValueError("The run configuration does not match Strategy002")
    initial = float(config["initial_cash"])
    parameters = config.get("strategy", {})
    execution = config.get("execution", {})
    period = int(parameters.get("rebalance_days", 5))
    offset = int(parameters.get("rebalance_offset", 0))
    profile = parameters.get("risk_profile", "baseline")
    alpha_mode = parameters.get("alpha_mode", "raw")
    # Match the Rust presets for historical run_config files without explicit overrides.
    style, industry, te, stock_cap, stock_deviation, member, all_styles = {
        "baseline": (.2, .02, .05, .01, .005, .8, False),
        "public_fund": (.2, .02, .07, .10, .01, .8, True),
        "private_fund": (.3, .05, .05, .10, .01, .8, True),
        "private_te7_fund": (.3, .05, .07, .10, .01, .8, True),
        "member20": (.3, .05, .07, .10, .02, .2, True),
        "public_50m": (.3, .05, .07, .02, .01, .8, True),
        "unrestricted_members": (.3, .05, math.inf, .10, math.inf, 0, True),
        "index_bands": (.3, .05, math.inf, .10, math.inf, 0, True),
    }[profile]
    limits = {
        "min_stock_weight": .98, "style_deviation_limit": style,
        "industry_deviation_limit": industry, "tracking_error_limit": te,
        "stock_weight_cap": stock_cap, "stock_active_weight_limit": stock_deviation,
        "min_member_weight": member, "all_style_constraints": all_styles,
        "member_active_only": profile == "public_50m", "index_bands": profile == "index_bands",
        "exclude_st": profile in {"public_50m", "index_bands"},
        "one_way_turnover_limit": .20, "min_trade_fraction_of_initial_cash": 0,
    }
    limits.update({k: parameters[k] for k in limits.keys() & parameters.keys()})
    bands = {}
    if limits["index_bands"]:
        for index, field, lower, upper in [
            ("csi1000", "member_weight", .30, .40),
            ("csi500", "member500_weight", .10, .20),
            ("csi300", "member300_weight", .00, .05),
        ]:
            bands[field] = (parameters.get(f"{index}_min_weight", lower),
                            parameters.get(f"{index}_max_weight", upper))
    buy_bps = execution.get("buy_commission_bps", execution.get("long_commission_bps", execution.get("commission_bps", 0)))
    sell_bps = execution.get("sell_commission_bps", execution.get("commission_bps", 0)) + execution.get("stamp_tax_bps", 0)
    slippage_bps = execution.get("slippage_bps", 0)
    minimum_fee = execution.get("min_commission", 0)

    def table(path, columns):
        with fs.open_input(path) as file:
            return pq.read_table(file, columns=columns).to_pydict()

    def rows(name):
        with fs.open_input(f"{source}/{name}") as file:
            return list(csv.DictReader(io.TextIOWrapper(file, encoding="utf-8")))

    h = table(f"{source}/holdings.parquet", [
        "trade_date", "cash", "account_pnl", "dividend_receivable",
        "dividend_income_cum", "net_market_value",
    ])
    dates = list(map(int, h["trade_date"]))
    assert dates == sorted(set(dates)) and len(dates) >= 2
    assert config["start_date"] <= dates[0] <= dates[-1] <= config["end_date"]
    assert max(abs(initial + pnl - cash - mv - div) for pnl, cash, mv, div in
               zip(h["account_pnl"], h["cash"], h["net_market_value"], h["dividend_receivable"])) <= .05

    benchmark, coverage = benchmark_returns(fs, table, config, dates)
    fees = defaultdict(float)
    traded = defaultdict(float)
    cashflow = defaultdict(float)
    costs = dict.fromkeys(("fee","tax","slippage"),0.0)
    for r in rows("fills.csv"):
        d = int(r["trade_date"])
        notional = float(r["notional"])
        cost = 0.0
        for k in costs:
            value = float(r[k])
            costs[k] += value
            cost += value
        fees[d] += cost
        traded[d] += notional
        cashflow[d] += (notional if r["side"]=="sell" else -notional)-cost
    if not slippage_bps:
        assert abs(costs["slippage"]) < 1e-8
    audit = rows("rebalance.csv")
    marks = {int(r["trade_date"]):r for r in audit if r["stage"]=="close_using_rebalance_risk"}
    targets = [r for r in audit if r["stage"]=="target"]
    rounded = [r for r in audit if r["stage"]=="rounded_target"]
    skipped = [int(r["trade_date"]) for r in audit if r["stage"]=="infeasible"]
    planned = sorted({dates[0], *dates[offset::period]})
    assert sorted(marks) == dates
    assert sorted(skipped + [int(r["trade_date"]) for r in targets]) == planned
    threshold_skips = [int(r["trade_date"]) for r in audit if r["stage"] == "below_threshold"]
    risk_fields = ("member_weight", "predicted_te", "max_industry_deviation",
                   "size_deviation", "stock_weight", "n_positions", "max_stock_violation")
    assert len(rounded)==len(targets)
    equity, cash, bn, gn = initial, initial, 1.0, 1.0
    series = []
    for i,d in enumerate(dates):
        end = initial+h["account_pnl"][i]
        ret = end/equity-1
        cash += cashflow[d]
        assert abs(cash+h["dividend_income_cum"][i]-h["dividend_receivable"][i]-h["cash"][i]) <= .05
        bn *= 1+benchmark[d]
        gn *= 1+ret+fees[d]/equity
        m = marks[d]
        series.append(dict(date=d, strategy_nav=end/initial, benchmark_nav=bn,
            gross_addback_nav=gn, relative_nav=(end/initial)/bn,
            strategy_return=ret, benchmark_return=benchmark[d], active_return=ret-benchmark[d],
            gross_turnover=traded[d]/equity, fees=fees[d], benchmark_coverage=coverage[d],
            max_style_deviation=float(m["max_style_deviation"]) if limits["all_style_constraints"] else abs(float(m["size_deviation"])),
            **{k:float(m[k]) for k in (*risk_fields, *(k for k in bands if k not in risk_fields))}))
        equity = end

    summary = section(series)
    summary.update(gross_addback=gn-1, annual_relative=(1+summary["excess"])**(252/len(series))-1,
        relative_mdd=mdd(r["relative_nav"] for r in series),
        strategy_mdd=mdd(r["strategy_nav"] for r in series),
        daily_turnover=stats.mean(r["gross_turnover"] for r in series),
        mean_members=stats.mean(r["member_weight"] for r in series),
        member_breach=sum(r["member_weight"]<limits["min_member_weight"]-1e-6 for r in series),
        industry_breach=sum(r["max_industry_deviation"]>limits["industry_deviation_limit"]+1e-6 for r in series),
        style_breach=sum(r["max_style_deviation"]>limits["style_deviation_limit"]+1e-6 for r in series),
        te_breach=sum(r["predicted_te"]>limits["tracking_error_limit"]+1e-6 for r in series),
        stock_weight_breach=sum(r["stock_weight"]<limits["min_stock_weight"]-1e-6 or r["stock_weight"]>1+1e-6 for r in series),
        individual_breach=sum(r["max_stock_violation"]>1e-6 for r in series),
        min_coverage=min(r["benchmark_coverage"] for r in series),
        average_positions=stats.mean(r["n_positions"] for r in series),
        max_target_te=max(float(r["predicted_te"]) for r in targets),
        max_rounded_te=max(float(r["predicted_te"]) for r in rounded),
        max_held_te=max(r["predicted_te"] for r in series),
        solve_skips=skipped, threshold_skips=threshold_skips, cost_breakdown=costs,
        index_band_breaches={k:sum(not lo-1e-6 <= r[k] <= hi+1e-6 for r in series)
                             for k,(lo,hi) in bands.items()},
        resolved_limits={k: "unlimited" if v == math.inf else v for k,v in limits.items()},
        run_config=config, first_trade_date=dates[0], last_trade_date=dates[-1])
    by_year = defaultdict(list)
    for r in series: by_year[r["date"]//10000].append(r)

    annual = []
    for year, data in sorted(by_year.items()):
        g=section(data)
        annual.append(tr([year,*(pct(g[k]) for k in ("strategy","benchmark","excess","te")),
                          ratio(g["ir"]),f"{g['costs']:,.0f}"]))
    sign = "跑赢" if summary["excess"]>0 else "落后于"
    template = (TEMPLATES / "stock/strategy_002_report.html").read_text(encoding="utf-8")
    page = template.format(
        first_date=dates[0],
        last_date=dates[-1],
        initial=initial,
        alpha_mode=escape(alpha_mode),
        profile=escape(profile),
        period=period,
        offset=offset,
        buy_bps=buy_bps,
        sell_bps=sell_bps,
        minimum_fee=minimum_fee,
        slippage_bps=slippage_bps,
        configuration=escape(json.dumps({'limits': summary['resolved_limits'], 'index_bands': bands, 'config': config}, ensure_ascii=False, indent=2, default=str)),
        sign=sign,
        summary_excess=pct(summary['excess']),
        summary_te=pct(summary['te']),
        summary_ir=ratio(summary['ir']),
        summary_annual_relative=pct(summary['annual_relative']),
        summary_relative_mdd=pct(summary['relative_mdd']),
        chart=chart(series),
        summary_strategy=pct(summary['strategy']),
        summary_benchmark=pct(summary['benchmark']),
        summary_strategy_mdd=pct(summary['strategy_mdd']),
        summary_gross_addback=pct(summary['gross_addback']),
        summary_costs=summary['costs'],
        costs_fee=costs['fee'],
        costs_tax=costs['tax'],
        summary_daily_turnover=pct(summary['daily_turnover']),
        annual=''.join(annual),
        summary_max_target_te=pct(summary['max_target_te']),
        summary_max_rounded_te=pct(summary['max_rounded_te']),
        summary_max_held_te=pct(summary['max_held_te']),
        summary_te_breach=summary['te_breach'],
        summary_average_positions=summary['average_positions'],
        summary_mean_members=pct(summary['mean_members']),
        summary_member_breach=summary['member_breach'],
        summary_stock_weight_breach=summary['stock_weight_breach'],
        summary_industry_breach=summary['industry_breach'],
        summary_style_breach=summary['style_breach'],
        summary_individual_breach=summary['individual_breach'],
        len_skipped=len(skipped),
        len_threshold_skips=len(threshold_skips),
        skip_dates=escape(', '.join(map(str, skipped))),
        summary_min_coverage=pct(summary['min_coverage']),
        commit=escape(commit),
        source=escape(source),
    )
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(series[0]))
    writer.writeheader()
    writer.writerows(series)
    for filename, content in (("daily.csv",buf.getvalue()),("metrics.json",json.dumps(summary,ensure_ascii=False,indent=2,default=str,allow_nan=False)),("report.html",page)):
        with fs.open_output(f"{output}/{filename}") as file:
            file.write(content.encode("utf-8"))
    print(fs.path(f"{output}/report.html"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy_id")
    parser.add_argument("output", nargs="?", help="Project-relative HDFS report directory")
    parser.add_argument("commit", nargs="?", default="unknown")
    args = parser.parse_args()
    from yq_cluster.storage import Hdfs

    fs = Hdfs(json.loads(os.environ["YQ_HDFS_CONFIG"]))
    output = args.output or f"data/reports/stock/strategy/{args.strategy_id}"
    generate_report(fs, args.strategy_id, output, args.commit)


if __name__ == "__main__":
    main()
