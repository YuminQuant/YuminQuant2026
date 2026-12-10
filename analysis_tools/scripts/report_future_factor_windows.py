"""Render the futures minute window migration catalog from Rust factor metadata."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path
import re

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
MAIN_WINDOWS = (5, 10, 15, 30, 60, 90, 120, 180, 360)
ID_PATTERN = re.compile(r"(yq_\d{3})(?:_(\d+))?")
DETAIL_PATTERN = re.compile(r"^(.*?) Window parameters \| (.*) \| Prior bars: (\d+) \| Prior trading days: (\d+)$")
FAMILIES = (
    (1, 25, "均线、收益与量仓"),
    (26, 51, "趋势、ER、布林带与 MACD"),
    (52, 67, "RSI"),
    (68, 79, "Aroon"),
    (80, 119, "成交量、持仓与价量"),
    (120, 129, "多尺度波动"),
    (130, 141, "方差比与振幅"),
    (186, 255, "偏度"),
    (256, 294, "信噪比"),
    (295, 312, "方差时序"),
    (313, 393, "Ljung–Box"),
    (394, 474, "长记忆"),
    (475, 564, "Runs"),
    (565, 672, "反转与延续"),
    (673, 687, "等待确认"),
    (688, 702, "CCI"),
)


def legacy_groups():
    """Map old registry entries to their original formulas, independently of new periods."""
    mapping = {
        1: [1, 3], 2: [2], 4: [4, 5, 6], 7: [7, 8], 9: [9, 10, 11],
        12: [12, 13], 14: [14, 15], 16: [16, 17], 18: [18, 19],
        20: [20, 21, 22], 23: [23, 24, 25], 26: [26, 27], 28: [28, 29, 30],
        31: [31, 32, 33], 34: [34, 35, 36], 37: [37, 38, 39],
        40: [40, 41, 42], 43: [43, 44, 45], 46: [46, 47, 48],
        49: [49, 50], 51: [51],
    }
    mapping.update({i: [i] for i in range(52, 120)})
    mapping.update({i: [i, i + 22, i + 44] for i in range(120, 142)})
    start = 186
    for count in [3, 3, 1, 3, 3, 3, 3, 3, 4, 4, 4, 2, 3, 2, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3]:
        mapping[start] = list(range(start, start + count))
        start += count
    mapping.update({i: [i, i + 1, i + 2] for i in range(256, 703, 3)})
    assert sorted(i for ids in mapping.values() for i in ids) == list(range(1, 703))
    return {number: mapping[key] for number, key in enumerate(sorted(mapping), 1)}


def read_formulas(metadata):
    formulas = defaultdict(list)
    rows = pq.read_table(metadata, filters=[("asset_class", "=", "future"), ("frequency", "=", "minute_1m")])
    for row in rows.to_pylist():
        match = ID_PATTERN.fullmatch(row["factor_id"])
        if match:
            formula_id, window = match.groups()
            formulas[int(formula_id[3:])].append((int(window or 0), row))
    expected = set(legacy_groups())
    if set(formulas) != expected:
        raise ValueError(f"Formula coverage differs from the old registry: missing={sorted(expected - formulas.keys())}, extra={sorted(formulas.keys() - expected)}")
    for formula_id, items in formulas.items():
        items.sort(key=lambda item: item[0])
        windows = tuple(window for window, _ in items)
        if windows not in (MAIN_WINDOWS, (0,)):
            raise ValueError(f"yq_{formula_id:03} has unexpected windows {windows}")
    return formulas


def formula_details(number, items, legacy_ids):
    formula_id = f"yq_{number:03}"
    _, first = items[0]
    aliases = [alias for alias in json.loads(first["aliases_json"]) if alias != formula_id]
    name = " · ".join(first["tags_json"] and json.loads(first["tags_json"])) or formula_id
    if aliases:
        name = re.sub(r"_5$", "", aliases[0])
    description = first["description"].split(" Window parameters | ", 1)[0]
    old_ids = "、".join(f"yq_{i:03}" for i in legacy_ids)
    scope = "统一主窗口" if items[0][0] else "固定定义，单列"
    metadata = (
        f'<p class="description">{escape(description)}</p>'
        f'<p>旧编号 {escape(old_ids)} · {scope} · <strong>{len(items)} 列</strong></p>'
    )
    rendered = []
    for window, row in items:
        detail = DETAIL_PATTERN.fullmatch(row["description"])
        if detail:
            _, internal, bars, days = detail.groups()
        elif window == 0:
            internal, bars, days = description, "—", "4"
        else:
            raise ValueError(f"No window details for {row['factor_id']}")
        rendered.append(
            f"<tr><td>{window or '—'}</td><td>{escape(internal)}</td>"
            f"<td>{bars}</td><td>{days}</td><td><code>{escape(row['output_column'])}</code></td></tr>"
        )
    return (
        f'<details class="formula"><summary><code>{formula_id}</code> {escape(name)}'
        f' <span class="count">{len(items)} 列</span></summary>{metadata}'
        '<div class="scroll"><table><thead><tr><th>主窗口</th><th>内部参数</th><th>前置 Bar</th>'
        '<th>最多前置交易日</th><th>输出列</th></tr></thead><tbody>'
        + "".join(rendered) + "</tbody></table></div></details>"
    )


def render(formulas):
    mapping = legacy_groups()
    outputs = sum(len(items) for items in formulas.values())
    fixed = sum(len(items) == 1 for items in formulas.values())
    sections = []
    for first, last, name in FAMILIES:
        family = [number for number in sorted(formulas) if first <= mapping[number][0] <= last]
        cards = "".join(formula_details(number, formulas[number], mapping[number]) for number in family)
        sections.append(f'<section><h2>{name}</h2><p>{len(family)} 个公式</p>{cards}</section>')
    body = "".join(sections)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>期货分钟因子窗口改造</title>
<style>
:root {{ color-scheme: light; font: 15px/1.6 "Microsoft YaHei", system-ui, sans-serif; color: #192d33; background: #f4f7f6; }}
body {{ margin: 0; }} main {{ max-width: 1160px; margin: auto; padding: 36px 20px 52px; }}
h1 {{ font-size: clamp(25px, 5vw, 40px); margin: 0 0 14px; }}
h2 {{ font-size: 22px; margin: 28px 0 4px; }} p {{ margin: 8px 0 16px; }}
header, details {{ border: 1px solid #d7e1df; background: white; border-radius: 9px; }}
header {{ padding: 24px; }} .summary {{ color: #16634f; font-weight: bold; }}
label {{ display: block; font-weight: bold; margin: 24px 0 6px; }}
input {{ width: min(100%, 520px); box-sizing: border-box; padding: 10px; border: 1px solid #69827a;
  border-radius: 5px; font: inherit; }}
details {{ margin: 6px 0; padding: 9px 13px; }} summary {{ cursor: pointer; font-weight: bold; }}
.count {{ float: right; color: #16634f; }} code {{ font: .94em Consolas, monospace; }}
.description {{ color: #385052; }} .scroll {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th,td {{ text-align: left; vertical-align: top; border-bottom: 1px solid #dbe4e2; padding: 7px 9px; }}
th {{ background: #eff5f3; }} td:first-child, td:nth-child(n+3) {{ white-space: nowrap; }}
</style>
</head>
<body><main>
<header>
<h1>期货分钟因子窗口改造</h1>
<p class="summary">702 个旧编号归入 {len(formulas)} 个公式 · {outputs} 个输出列 · {fixed} 个固定输出</p>
<p>公共主窗口为 5、10、15、30、60、90、120、180、360 根 1 分钟 Bar。
窗口型输出使用 <code>yq_NNN_n</code>，固定定义使用 <code>yq_NNN</code>。
旧编号用于识别公式来源。列表中的输出以本次编译的 Rust 元数据为准。</p>
<p>每个目标交易日使用本日及最多前四个交易日的数据。前置 Bar 含差分锚点、嵌套窗口和滞后。
历史不足的分钟按公式返回缺失。日期批次可以同时读取多个目标交易日，
每个目标日的计算仍只使用自己的历史范围。</p>
</header>
<label for="search">搜索公式、旧编号或参数</label><input type="search" id="search" autocomplete="off">
<p id="no-match" hidden>没有匹配的公式。</p>
{body}
</main>
<script>
const input = document.querySelector('#search');
const sections = [...document.querySelectorAll('section')];
input.addEventListener('input', () => {{
  const query = input.value.trim().toLowerCase();
  let hits = 0;
  for (const section of sections) {{
    let visible = 0;
    for (const formula of section.querySelectorAll('.formula')) {{
      formula.hidden = !formula.textContent.toLowerCase().includes(query);
      if (!formula.hidden) visible++;
    }}
    section.hidden = visible === 0;
    hits += visible;
  }}
  document.querySelector('#no-match').hidden = hits > 0;
}});
</script>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/factors/factor_metadata.rust.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data/reports/future_factor_windows.html")
    args = parser.parse_args()
    html = render(read_formulas(args.metadata))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
