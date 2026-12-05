"""Shared training and point-in-time aggregation for report-title factors."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from yq_ml_alpha.data.report_aggregation import RollingBrokerScores
from yq_ml_alpha.data.report_events import AnalystReportDataset
from yq_ml_alpha.models.base import AlphaModel, load_model_class
from yq_ml_alpha.output import artifact_io


class ReportTitleAlphaModel(AlphaModel):
    prediction_replay_safe = True

    @classmethod
    def run_factor_workflow(cls, config, *, train, predict, resume=False, window_ids=None):
        paths = _train(cls, config, resume=resume, window_ids=window_ids) if train else []
        if predict:
            if window_ids is not None:
                raise ValueError("Report window selection is training-only")
            from yq_ml_alpha.pipelines.grouped_predict import predict_many_configs
            paths.extend(predict_many_configs([config]))
        return paths

    @classmethod
    def prepare_prediction(cls, config, calendar, dates):
        return _ReportPrediction(cls, config, calendar, dates)

    @staticmethod
    def planning_config(config):
        return _history_config(config)


def execute(config, *, train, predict, resume=False, window_ids=None):
    model_class = load_model_class(config.model.class_path)
    return model_class.run_factor_workflow(config, train=train, predict=predict,
                                           resume=resume, window_ids=window_ids)


def _train(model_class, config, *, resume=False, window_ids=None):
    from yq_ml_alpha.calendar import TradingCalendar
    from yq_ml_alpha.output.artifacts import save_manifest, validate_manifest, window_artifact_path
    from yq_ml_alpha.pipelines.runtime import _context, build_windows
    from yq_ml_alpha.pipelines.training_tasks import select_windows

    _validate(config)
    model_class.check_dependencies()
    calendar = TradingCalendar.for_config(config)
    dataset = AnalystReportDataset(config, calendar)
    extended = _history_config(config)
    windows = build_windows(extended, calendar)
    windows = select_windows(windows, window_ids)
    if not windows:
        raise ValueError("no report training windows")
    paths = []
    for index, window in enumerate(windows, 1):
        print(f"ml-alpha reports [{index}/{len(windows)}] {window.window_id} "
              f"cutoff={window.training_cutoff_date}", flush=True)
        path = window_artifact_path(config.model.artifact_dir, window.window_id)
        context = _context(config, window.window_id, dataset.feature_columns)
        if resume and artifact_io.exists(path):
            validate_manifest(path, config, window, dataset)
            continue
        events = dataset.load(sorted(set(window.train_dates) | set(window.valid_dates)),
                              include_label=True, split_name="train_valid")
        train_frame = events.loc[events.trade_date.isin(window.train_dates)]
        valid_frame = events.loc[events.trade_date.isin(window.valid_dates)]
        if train_frame.empty or valid_frame.empty:
            raise ValueError(f"{window.window_id}: empty train or validation report events")
        model = model_class()
        model.fit(train_frame, valid_frame, context)
        model.save(path)
        save_manifest(path, config, window, dataset)
        paths.append(path)
        if config.diagnostics.enabled:
            paths.extend(model.write_diagnostics(context))
        del events, train_frame, valid_frame, model
    return paths


def _history_config(config, earliest_date=None):
    # Whole-year identities are stable even if dates.predict is narrowed later.
    start = pd.Timestamp(str(config.dates.predict[0]))
    months = int(config.features.params.get("aggregation_months", 3))
    first = pd.Timestamp(str(config.dates.train[0])) + pd.DateOffset(
        months=int(config.train_scheme.train_lookback[:-1]))
    history = start - pd.DateOffset(months=months + 1)
    required_year = history.year if earliest_date is None else min(history.year, earliest_date // 10000)
    history_year = max(first.year, required_year)
    lower = history_year * 10000 + 101
    return replace(config, dates=replace(config.dates, predict=(lower, config.dates.predict[1])))


def _validate(config):
    if (config.output.kind != "factor" or config.output.asset != "stock"
            or config.output.frequency != "daily"):
        raise ValueError("report sentiment currently requires a daily stock factor output")
    if config.sample.train_frequency != "daily" or config.sample.predict_frequency != "daily":
        raise ValueError("report events require daily availability dates; do not subsample publications")
    if (config.train_scheme.type != "rolling"
            or config.train_scheme.validation_lookback is None
            or not str(config.train_scheme.train_lookback).endswith("m")
            or config.train_scheme.validation_unit != "dates"):
        raise ValueError("report events require annual calendar-month train/validation windows")
    if config.dates.predict is None or config.label.lookahead_days != 0:
        raise ValueError("report revision is a publication-time label with lookahead_days=0")
    if config.label.id != "report_np_revision_current_fy":
        raise ValueError("unsupported report revision label")
    if config.preprocess.cross_section_transform != "none":
        raise ValueError("report events require transform=none")
    if list(config.features.columns) != ["report_title"]:
        raise ValueError("the report title workflow requires columns=['report_title']")
    if config.materialize.prediction_lookback_sessions <= 0:
        raise ValueError("prediction_lookback_sessions must be positive")


class _ReportPrediction:
    """Score each visible report with its own OOS checkpoint, once per date task."""

    def __init__(self, model_class, config, calendar, dates):
        from yq_ml_alpha.output.artifacts import validate_manifest, window_artifact_path
        from yq_ml_alpha.pipelines.runtime import _context, build_windows

        _validate(config)
        model_class.check_dependencies()
        self.config = config
        self.dataset = AnalystReportDataset(config, calendar)
        self.dates = list(calendar.dates)
        self.positions = {date: i for i, date in enumerate(self.dates)}
        self.lookback = config.materialize.prediction_lookback_sessions
        self.allow_partial = bool(config.features.params.get("allow_partial_prediction_lookback", False))
        left = self._start(dates[0])
        windows = build_windows(_history_config(config, left), calendar)
        self.first_oos = windows[0].predict_dates[0]
        sessions = calendar.between(left, dates[-1])
        reports = self.dataset.prediction_events(sessions)
        parts = []
        for window in windows:
            events = reports.loc[reports.trade_date.isin(window.predict_dates)]
            if events.empty:
                continue
            path = window_artifact_path(config.model.artifact_dir, window.window_id)
            validate_manifest(path, config, window, self.dataset)
            model = model_class.load(path)
            context = _context(config, window.window_id, self.dataset.feature_columns)
            scored = events[["trade_date", "report_date", "ts_code", "org_name"]].copy()
            scored["score"] = model.predict(events, context).to_numpy(dtype=np.float32)
            parts.append(scored.loc[np.isfinite(scored.score)])
            print(f"ml-alpha reports scored window={window.window_id} reports={len(events)}", flush=True)
        scored = (pd.concat(parts, ignore_index=True) if parts else
                  pd.DataFrame(columns=["trade_date", "report_date", "ts_code", "org_name", "score"]))
        self.rolling = RollingBrokerScores(scored)
        self.empty = scored.iloc[:0][["trade_date", "ts_code", "score"]]

    def _start(self, date):
        return self.dates[max(0, self.positions[date] - self.lookback + 1)]

    def __call__(self, dates):
        if not dates:
            return self.empty.copy()

        def daily_scores():
            # Advance the rolling state on the caller; stock-universe IO is independent.
            for date in dates:
                start = self._start(date)
                daily = (self.empty if start < self.first_oos and not self.allow_partial
                         else self.rolling.window(start, date))
                yield date, daily

        def restrict(item):
            date, daily = item
            if daily.empty:
                return daily
            pool = self.dataset.prediction_stock_pool(date)
            return daily.loc[daily.ts_code.isin(pool)]

        return pd.concat(list(artifact_io.ordered_io_map(
            restrict, daily_scores(), root=self.config.output.base_root,
        )), ignore_index=True)
