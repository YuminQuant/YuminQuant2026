"""One point-in-time input stream, separate annual weights and calibration states."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, closing

import numpy as np
import pandas as pd

from yq_ml_alpha.data.dataset import DatasetBuilder
from yq_ml_alpha.models.online_calibration import CalibrationEngine
from yq_ml_alpha.models.torch_support import _device, _torch_modules
from yq_ml_alpha.output.artifacts import validate_manifest, window_artifact_path
from yq_ml_alpha.pipelines.runtime import build_windows


def _selector(frames):
    def select(dates):
        found = [frames[d] for d in dates if d in frames]
        return pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=["trade_date", "ts_code", "score"])
    return select


def prepare_calibrated_group(items, calendar):
    groups = defaultdict(list)
    for item in items:
        _, _, c, _ = item
        p = c.model.params
        key = (str(c.data_root), repr(c.features), repr(c.filters), repr(c.label), repr(c.universe),
               p["seed"], p["support_stocks"], p["sequence_length"])
        groups[key].append(item)
    result = {}
    for group in groups.values():
        with ExitStack() as stack:
            builders = {i: stack.enter_context(closing(DatasetBuilder(c, calendar=calendar))) for i, _, c, _ in group}
            result.update(_replay_group(group, builders, calendar))
    return result


def _replay_group(group, builders, calendar):
    torch, _ = _torch_modules()
    pos = {date: i for i, date in enumerate(calendar.dates)}
    source = next(iter(builders.values())).feature_provider
    frames = {i: {} for i in builders}
    plans = []
    full = set()
    for i, cls, config, dates in group:
        requested = set(dates)
        p = config.model.params
        depth = p["replay_warmup"] if cls.recursive else p["support_days"]
        for window in build_windows(config, calendar):
            targets = sorted(pos[d] for d in window.predict_dates if d in requested)
            if not targets:
                continue
            # Always replay from activation, including for partial-year reruns.
            start = pos[window.activation_date] if cls.recursive else targets[0]
            queries = sorted(set(targets) | {start})
            first = start - source.lag - depth + 1
            plans.append((first, targets[-1], i, cls, config, window, targets, queries))
            full.update(queries)
    if not plans:
        return {i: _selector(f) for i, f in frames.items()}
    plans.sort(key=lambda r: (r[1], r[0]))
    first = min(r[0] for r in plans)
    end = plans[-1][1]
    # Keep only the overlapping tail needed by the next annual replay.
    data = {}
    stream = source.sections(calendar, first, end, full, set(), calendar.dates[end])
    with torch.no_grad():
        for k, (left, right, i, cls, config, window, targets, queries) in enumerate(plans):
            if right not in data:
                for j, section in stream:
                    if j >= min(r[0] for r in plans[k:]):
                        data[j] = section
                    if j == right:
                        break
            path = window_artifact_path(config.model.artifact_dir, window.window_id)
            validate_manifest(path, config, window, builders[i])
            policy = cls.load(path)
            engine = CalibrationEngine(policy.model, policy.params, _device(torch, policy.params["device"]))
            selected = set(targets)
            for j, scores, _ in engine.replay(data, queries, "final", policy, clip=True):
                if j not in selected:
                    continue
                values = scores.cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite calibrated score at {data[j].date}")
                frames[i][data[j].date] = pd.DataFrame(
                    dict(trade_date=data[j].date, ts_code=data[j].stocks, score=values))
            del engine, policy
            keep = min((r[0] for r in plans[k+1:]), default=end+1)
            data = {j: entry for j, entry in data.items() if j >= keep}
    return {i: _selector(f) for i, f in frames.items()}
