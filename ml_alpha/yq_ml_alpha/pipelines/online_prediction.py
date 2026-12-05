"""Prepared date tensors and causal replay for online bar-model prediction."""
from __future__ import annotations

from contextlib import closing

import numpy as np
import pandas as pd

from yq_ml_alpha.data.dataset import DatasetBuilder
from yq_ml_alpha.data.online_windows import SettledOnlineCalendar
from yq_ml_alpha.models.bar_panel_model import _date_groups, _require_bar_bundle_tensor
from yq_ml_alpha.models.torch_support import _torch_modules
from yq_ml_alpha.output.artifacts import validate_manifest, window_artifact_path
from yq_ml_alpha.pipelines.runtime import _label_horizon, build_windows


class OnlineBarSections:
    """Hold prepared CPU chunks and align each date's return vector once."""

    def __init__(self, batch_size, label):
        self.batch_size, self.label = batch_size, label
        self.sections, self.frames, self.targets = {}, {}, {}

    def add(self, bundle):
        torch, _ = _torch_modules()
        panel = _require_bar_bundle_tensor(bundle)
        for date, rows in _date_groups(bundle.frame).items():
            first, stop = int(rows[0]), int(rows[-1]) + 1
            section = panel[first:stop] if stop - first == len(rows) else panel[rows]
            self.sections[date] = torch.from_numpy(section).split(self.batch_size)
            frame = bundle.frame.loc[rows]
            self.frames[date] = frame[["trade_date", "ts_code"]]
            if self.label in frame:
                self._add_target(date, frame[self.label].to_numpy(dtype=np.float32, na_value=np.nan, copy=True))

    def _add_target(self, date, values):
        torch, _ = _torch_modules()
        count = int(np.isfinite(values).sum())
        self.targets[date] = (torch.from_numpy(values).split(self.batch_size), count)

    def labeled(self, dates, cutoff, schedule, dataset=None):
        schedule.require_settled(dates, cutoff)
        missing = [date for date in dates if date in self.sections and date not in self.targets]
        if missing and dataset is None:
            raise ValueError("missing historical label vectors for online replay")
        if missing:
            for date, table in dataset._prefetch_sequence_labels(missing, dataset._read_labels).items():
                if isinstance(table, Exception):
                    raise table
                index = self.frames[date].ts_code
                aligned = table.set_index("ts_code")[self.label].reindex(index)
                self._add_target(date, aligned.to_numpy(dtype=np.float32, na_value=np.nan, copy=True))
        chunks, count = [], 0
        for date in dates:
            if date in self.targets:
                labels, observed = self.targets[date]
                chunks.extend(zip(self.sections[date], labels))
                count += observed
        return chunks, count


def replay_online(blocks, schedule, sections, learner, targets, *, dataset=None):
    blocks = list(blocks)
    feedback_origins = {prior.origin for block in blocks for prior in block.feedback}
    issued = {}
    for block in blocks:
        for prior in block.feedback:
            state, support = issued.pop(prior.origin)
            labels = sections.labeled(prior.query, block.cutoff, schedule, dataset)
            learner.update(state, support, labels)
        support = sections.labeled(block.support, block.cutoff, schedule, dataset)
        state = learner.issue(support)
        if block.origin in feedback_origins:
            issued[block.origin] = state, support
        for date in block.query:
            if date in targets and date in sections.sections:
                yield date, learner.score(state, sections.sections[date])


def prepare_online_bar_prediction(model_class, config, calendar, dates):
    requested = set(dates)
    schedule = SettledOnlineCalendar(calendar, _label_horizon(config))
    frames = []
    with closing(DatasetBuilder(config, calendar=calendar)) as dataset:
        for window in build_windows(config, calendar):
            targets = requested.intersection(window.predict_dates)
            if not targets:
                continue
            anchor, end = window.activation_date, max(targets)
            path = window_artifact_path(config.model.artifact_dir, window.window_id)
            validate_manifest(path, config, window, dataset)
            model = model_class.load(path)
            learner = model.online_learner()
            params = model.params
            left, _ = schedule.support_bounds(anchor, params["task_sessions"])
            right = schedule.positions[end]
            anchor_pos = schedule.positions[anchor]
            sampled = {schedule.dates[i] for i in range(left, right + 1)
                       if (i - anchor_pos) % params["sample_stride"] == 0}
            blocks = list(schedule.blocks(anchor, end, sessions=params["task_sessions"], sampled_dates=sampled))
            inputs = set(targets)
            for block in blocks:
                inputs.update(block.support)
                for prior in block.feedback:
                    inputs.update(prior.query)
            sections = OnlineBarSections(params["batch_size"], config.label.id)
            bundle = dataset.load_bar_panel(sorted(inputs), False, calendar)
            try:
                sections.add(bundle)
                for date, score in replay_online(blocks, schedule, sections, learner, targets, dataset=dataset):
                    frame = sections.frames[date].copy()
                    frame["score"] = score
                    frames.append(frame)
            finally:
                bundle.close()
            del learner, model, sections, bundle
    result = (pd.concat(frames, ignore_index=True) if frames else
              pd.DataFrame(columns=["trade_date", "ts_code", "score"]))
    by_date = {date: frame for date, frame in result.groupby("trade_date", sort=False)}

    def select(dates):
        frames = [by_date[date] for date in dates if date in by_date]
        return pd.concat(frames, ignore_index=True) if frames else result.iloc[:0].copy()

    return select
