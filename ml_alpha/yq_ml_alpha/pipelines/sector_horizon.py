"""Cost coverage routing for independent futures sector fits."""
import json
from dataclasses import replace
from collections import defaultdict
from statistics import mean



HORIZONS = {
    "5": "future_open_return_5m",
    "15": "future_open_return_15m",
    "30": "future_open_return_30m_continuous",
    "60": "future_open_return_60m_continuous",
    "1D": "future_open_return_1d",
}
ROUTED = "future_sector_horizon"


def select_horizons(counts, products, threshold=0.90):
    """Pool minute counts within product, then average products equally."""
    groups = defaultdict(list)
    for code, sector in products.items():
        groups[sector].append(code)
    result = {}
    for sector, codes in groups.items():
        coverage = {}
        for h in HORIZONS:
            pairs = [counts[k][h] for k in codes]
            if any(not 0 <= hits <= n or not n for hits, n in pairs):
                raise ValueError(f"invalid coverage counts for {sector}/{h}")
            coverage[h] = mean(hits / n for hits, n in pairs)
        choice = next((h for h, rate in coverage.items() if rate > threshold), None)
        if choice is None:
            raise ValueError(f"no eligible horizon for {sector}")
        result[sector] = dict(horizon=choice, coverage=coverage)
    return result


def routed_config(config, window, phase="final"):
    if config.label.id != ROUTED:
        return config
    from yq_ml_alpha.output import artifact_io
    path = config.label.root / (window.window_id + ".json")
    plan = json.loads(artifact_io.read_text(path, encoding="utf-8"))
    if int(plan["cutoff"]) != window.training_cutoff_date or config.label.lookahead_days != 1:
        raise ValueError("inconsistent horizon cutoff or maturity")
    if window.valid_dates and int(plan["selection_end"]) >= window.valid_dates[0]:
        raise ValueError("selection overlaps validation")
    choice = plan[phase][config.train_sector]["horizon"]
    return replace(config, label=replace(config.label, id=HORIZONS[choice]))


def render_strategy(template, sectors, plan):
    """Bind CTA exits to the same window decision as the fitted models."""
    token = "{product_horizons}"
    if template.count(token) != 1 or not sectors:
        raise ValueError("expected one horizon placeholder and a product universe")
    mapping = []
    for code, sector in sorted(sectors.items()):
        horizon = plan["final"][sector]["horizon"]
        if not code.isascii() or not code.isalpha() or horizon not in HORIZONS:
            raise ValueError(f"invalid exit for {code}")
        mapping.append(f"{code}:{horizon}")
    return template.replace(token, ",".join(mapping))
