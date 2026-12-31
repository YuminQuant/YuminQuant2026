from __future__ import annotations

from yq_ml_alpha.output import artifact_io

import gc
import importlib
import json
import math
import re
import datetime as dt
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from yq_ml_alpha.calendar import TradingCalendar
from yq_ml_alpha.config import MlAlphaConfig
from yq_ml_alpha.data.dataset import DatasetBuilder, DatasetBundle
from yq_ml_alpha.data.daily_tensor_sequence import training_sequence_rows
from yq_ml_alpha.data.sampler import refit_dates, sample_dates
from yq_ml_alpha.data.stores import KEY_COLUMNS, MINUTE_KEY_COLUMNS
from yq_ml_alpha.models.base import AlphaModel, ModelContext, load_model_class as _model_class


@dataclass(frozen=True)
class TrainingWindow:
    window_id: str
    train_dates: list[int]
    valid_dates: list[int]
    predict_dates: list[int]
    training_cutoff_date: int | None = None
    activation_date: int | None = None
    training_start_date: int | None = None
    label_date_splits: dict[str, tuple[list[int], list[int]]] | None = None


def _predict_write_window(
    config, dataset, writer, model, window, progress, calendar,
    context=None, schema_dates=None,
):
    with model.prediction_session():
        return _predict_write_window_active(
            config, dataset, writer, model, window, progress, calendar, context, schema_dates,
        )


def _predict_write_window_active(
    config: MlAlphaConfig,
    dataset: DatasetBuilder,
    writer: Any,
    model: AlphaModel,
    window: TrainingWindow,
    progress: "_Progress",
    calendar: TradingCalendar,
    context: ModelContext | None = None,
    schema_dates: list[int] | None = None,
) -> list[Path]:
    written: list[Path] = []
    batches = _chunks(window.predict_dates, config.materialize.predict_batch_size)
    for batch_idx, dates in enumerate(batches, start=1):
        progress.step(f"load_predict {batch_idx}/{len(batches)} dates={_date_span(dates)}")
        predict_bundle = _load_prediction_bundle(config, dataset, calendar, dates, model)
        if predict_bundle.frame.empty:
            progress.step(f"write {batch_idx}/{len(batches)}")
            empty_prediction = _empty_prediction_frame(config.key_columns)
            try:
                written.extend(writer.write(empty_prediction, coverage_dates=dates, schema_dates=schema_dates))
            finally:
                predict_bundle.close()
            del predict_bundle, empty_prediction
            continue
        progress.step(f"predict {batch_idx}/{len(batches)}")
        try:
            batch_context = context or _context(config, window.window_id, predict_bundle.feature_columns)
            score = _predict_model(model, predict_bundle, batch_context)
            progress.step(f"write {batch_idx}/{len(batches)}")
            prediction = _prediction_frame(predict_bundle.frame, score, config.key_columns)
            written.extend(
                writer.write(prediction, coverage_dates=dates, schema_dates=schema_dates)
            )
        finally:
            predict_bundle.close()
        del predict_bundle, score, prediction
    return written


def build_windows(config: MlAlphaConfig, calendar: TradingCalendar) -> list[TrainingWindow]:
    windows = _build_windows(config, calendar)
    model = _model_class(config.model.class_path)
    adjust = getattr(model, "adjust_training_window", None)
    horizon = _label_horizon(config)
    positions = {date: idx for idx, date in enumerate(calendar.dates)}

    def settle(window, cutoff, lookahead):
        prediction_start = window.predict_dates[0] if window.predict_dates else None
        limit = min(positions[cutoff], positions[prediction_start] - 1) if prediction_start else positions[cutoff]
        valid = [date for date in window.valid_dates if positions[date] + lookahead <= limit]
        if window.valid_dates and not valid:
            raise ValueError(f"{window.window_id}: no validation labels settle before prediction")
        if valid:
            limit = min(limit, positions[valid[0]] - 1)
        train = [date for date in window.train_dates if positions[date] + lookahead <= limit]
        if not train:
            raise ValueError(f"{window.window_id}: no training labels settle before the next split")
        return train, valid

    output = []
    for window in windows:
        # T is an end-of-day information cutoff, not a feature date whose
        # future label may be read now and made safe by delaying prediction.
        cutoff = window.training_cutoff_date
        if cutoff is None:
            if window.predict_dates:
                cutoff = calendar.previous_open(window.predict_dates[0])
            else:
                end = max(config.dates.train[1], config.dates.valid[1] if config.dates.valid else config.dates.train[1])
                available = [date for date in calendar.dates if date <= end]
                cutoff = available[-1] if available else None
        if cutoff is None:
            raise ValueError(f"{window.window_id}: no training information cutoff")
        label_splits = None
        if getattr(model, "independent_label_windows", False):
            label_splits = {label.id: settle(window, cutoff, _label_horizon(config, labels=(label,)))
                            for label in (config.label, *config.label.auxiliary)}
            train, valid = (sorted({date for split in label_splits.values() for date in split[i]}) for i in (0, 1))
        else:
            train, valid = settle(window, cutoff, horizon)
        window = replace(window, train_dates=train, valid_dates=valid, training_cutoff_date=cutoff,
                         label_date_splits=label_splits)
        output.append(adjust(config, calendar, window) if adjust is not None else window)
    return output


def _mature_dates(config, calendar, dates, training_date):
    """Labels and declared auxiliary supervision must mature by training-date close."""
    positions = {date: idx for idx, date in enumerate(calendar.dates)}
    horizon = _label_horizon(config)
    limit = positions[training_date]
    return [date for date in dates if positions[date] + horizon <= limit]


def _label_horizon(config: MlAlphaConfig, *, labels=None) -> int:
    horizons = []
    for label in labels if labels is not None else (config.label, *config.label.auxiliary):
        horizon = label.lookahead_days
        if horizon is None:
            match = re.fullmatch(r"future_(?:vwap|open_\d+m_vwap)_return_(\d+)d", label.id)
            if match is None:
                raise ValueError(f"custom label {label.id!r} requires lookahead_days to prevent temporal leakage")
            horizon = int(match.group(1)) + 1
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 0:
            raise ValueError("label.lookahead_days must be a non-negative integer")
        horizons.append(horizon)
    auxiliary = config.features.params.get("supervision_lookahead_days", 0)
    if isinstance(auxiliary, bool) or not isinstance(auxiliary, int) or auxiliary < 0:
        raise ValueError("features.params.supervision_lookahead_days must be a non-negative integer")
    return max(*horizons, auxiliary)


def _settled_dates(config, calendar, dates, prediction_start):
    positions = {date: idx for idx, date in enumerate(calendar.dates)}
    horizon = _label_horizon(config)
    return [date for date in dates if positions[date] + horizon < positions[prediction_start]]


def _build_windows(config: MlAlphaConfig, calendar: TradingCalendar) -> list[TrainingWindow]:
    train_frequency = _train_frequency(config)
    predict_dates = _predict_dates(config, calendar)
    scheme = config.train_scheme.type.lower()
    if config.train_scheme.validation_lookback is not None:
        if not predict_dates:
            raise ValueError("calendar refit windows require a prediction range, including for factor-train")
        return _calendar_windows(config, calendar, predict_dates, train_frequency)
    if not predict_dates:
        if config.train_scheme.prediction_activation == "after_label_maturity":
            raise ValueError("after_label_maturity requires a prediction range with trading dates, including for model-train")
        return _train_only_windows(config, calendar, scheme, train_frequency)
    if scheme == "static":
        return [
            TrainingWindow(
                window_id="static",
                train_dates=sample_dates(calendar, config.dates.train, train_frequency),
                valid_dates=_valid_dates(config, calendar, train_frequency),
                predict_dates=predict_dates,
            )
        ]

    if config.train_scheme.validation_ratio is not None:
        if config.train_scheme.prediction_activation == "after_label_maturity":
            return _delayed_ratio_windows(config, calendar, predict_dates, scheme, train_frequency)
        return _ratio_split_windows(config, calendar, predict_dates, scheme, train_frequency)
    if config.train_scheme.train_sample_count > 0:
        return _sample_count_windows(config, calendar, predict_dates, scheme, train_frequency)

    starts = refit_dates(calendar, predict_dates, config.train_scheme.refit_frequency)
    if predict_dates and (not starts or starts[0] != predict_dates[0]):
        starts = [predict_dates[0], *starts]
    windows = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else None
        segment = [date for date in predict_dates if date >= start and (end is None or date < end)]
        if not segment:
            continue
        ranges = _training_ranges(config, calendar, start, scheme)
        if ranges is None:
            continue
        train_range, valid_range = ranges
        if len(calendar.between(train_range[0], train_range[1])) < config.train_scheme.min_train_days:
            continue
        valid_dates = sample_dates(calendar, valid_range, train_frequency) if valid_range is not None else []
        windows.append(
            TrainingWindow(
                window_id=f"{idx + 1:04d}_{segment[0]}_{segment[-1]}",
                train_dates=sample_dates(calendar, train_range, train_frequency),
                valid_dates=valid_dates,
                predict_dates=segment,
            )
        )
    return windows


def _calendar_windows(config, calendar, predict_dates, train_frequency):
    """Fit at the prior period close, with stable IDs for prediction subsets."""
    frequency = config.train_scheme.refit_frequency.lower().strip()
    if frequency in {"annual", "annual_end", "yearly", "yearly_end", "year_end"}:
        months = 12
    elif frequency in {"semiannual", "semiannual_end", "halfyear", "halfyear_end"}:
        months = 6
    elif frequency in {"quarterly", "quarterly_end"}:
        months = 3
    elif frequency in {"monthly", "monthly_end"}:
        months = 1
    else:
        raise ValueError("validation_lookback requires annual, semiannual, quarterly or monthly refits")
    windows = []
    periods = sorted({(date // 10000, ((date // 100 % 100 - 1) // months) * months + 1)
                      for date in predict_dates})
    for year, month in periods:
        start = pd.Timestamp(year=year, month=month, day=1)
        stop = start + pd.DateOffset(months=months)
        first = int(start.strftime("%Y%m%d"))
        last = int((stop - pd.Timedelta(days=1)).strftime("%Y%m%d"))
        anchor = int((start - pd.Timedelta(days=1)).strftime("%Y%m%d"))
        cutoff = calendar.previous_open(first)
        if cutoff is None or cutoff > config.dates.train[1]:
            raise ValueError(f"{year}: training range/calendar does not cover prior year-end")
        lower = _lookback_start(config, calendar, anchor, cutoff, config.train_scheme.train_lookback)
        valid_start = _lookback_start(config, calendar, anchor, cutoff, config.train_scheme.validation_lookback)
        if lower is None or lower >= valid_start:
            raise ValueError("training lookback must exceed validation lookback")
        if lower < config.dates.train[0] or calendar.dates[0] > lower:
            raise ValueError(f"{year}: insufficient calendar/config history for full training window")
        train_end = calendar.previous_open(valid_start)
        train_dates = calendar.between(lower, train_end)
        if len(train_dates) < config.train_scheme.min_train_days:
            raise ValueError(f"{year}: insufficient training days")
        period_dates = calendar.between(first, last)
        window_id = (f"annual_{year}" if months == 12 else
                     f"semiannual_{year}_H{1 if month == 1 else 2}" if months == 6 else
                     f"quarterly_{year}_Q{(month - 1) // 3 + 1}" if months == 3 else
                     f"monthly_{year}{month:02d}")
        windows.append(TrainingWindow(
            window_id=window_id,
            train_dates=sample_dates(calendar, (lower, train_end), train_frequency),
            valid_dates=sample_dates(calendar, (valid_start, cutoff), train_frequency),
            predict_dates=[date for date in predict_dates if first <= date <= last],
            training_cutoff_date=cutoff,
            activation_date=period_dates[0],
            training_start_date=lower,
        ))
    return windows


def _load_bundle(
    config: MlAlphaConfig,
    dataset: DatasetBuilder,
    calendar: TradingCalendar,
    dates: list[int],
    include_label: bool,
    split_name: str | None = None,
):
    if config.features.type in {"bar_panel", "multi_bar_panel", "rawbar", "resnet_panel"}:
        return dataset.load_bar_panel(dates, include_label, calendar)
    if _uses_sequence_dataset(config):
        sequence_length = int(config.model.params.get("sequence_length", 6))
        sequence_frequency = str(config.model.params.get("sequence_frequency", config.sample.train_frequency))
        return dataset.load_sequence(dates, include_label, calendar, sequence_length, sequence_frequency)
    if split_name is not None:
        return dataset.load(dates, include_label, split_name=split_name)
    return dataset.load(dates, include_label)


def _load_prediction_bundle(config, dataset, calendar, dates, model=None):
    inputs = getattr(model, "prediction_input_scope", None)
    with inputs(dataset.feature_provider) if inputs is not None else nullcontext():
        return _load_bundle(config, dataset, calendar, dates, include_label=False)


def _capture_prediction_weights(model, dataset, window, progress):
    capture = getattr(model, "capture_prediction_weights", None)
    if capture is not None:
        progress.step("capture_prediction_weights")
        capture(dataset.feature_provider, window.predict_dates)


def _fit_model(model: AlphaModel, train_bundle, valid_bundle, context: ModelContext) -> None:
    try:
        fit_bundle = getattr(model, "fit_bundle", None)
        if callable(fit_bundle) and (train_bundle.tensors is not None or getattr(train_bundle, "tensor_source", None) is not None):
            with training_sequence_rows(train_bundle, valid_bundle):
                fit_bundle(train_bundle, valid_bundle, context)
            return
        model.fit(train_bundle.frame, valid_bundle.frame, context)
    finally:
        train_bundle.close()
        valid_bundle.close()


def _load_train_valid(config, dataset, calendar, window, progress):
    """Shared row/date split for both model and factor training entry points."""
    select = getattr(dataset.feature_provider, "select_training_dates", None)
    if select is not None:
        train, valid = select(window)
        if (train != sorted(set(train)) or not set(train).issubset(window.train_dates)
                or valid != sorted(set(valid)) or not set(valid).issubset(window.valid_dates)):
            raise ValueError(f"{window.window_id}: date selection must preserve the settled splits")
        window = replace(window, train_dates=train, valid_dates=valid)
    prepare = getattr(dataset.feature_provider, "training_window", None)
    with prepare(window) if prepare is not None else nullcontext():
        train, valid = _load_window_splits(config, dataset, calendar, window, progress)
    train.training_plan = getattr(dataset.feature_provider, "training_plan", None)
    return train, valid


def _load_window_splits(config, dataset, calendar, window, progress):
    load_online = getattr(dataset.feature_provider, "load_online_splits", None)
    if callable(load_online):
        progress.step("load_online_splits")
        return load_online(calendar, window)
    if config.preprocess.future_sector_ic_align:
        dataset.fit_window_preprocess(window.train_dates)
    if config.train_scheme.validation_unit != "rows":
        def load_split(dates, name, index):
            if window.label_date_splits is None:
                return _load_bundle(config, dataset, calendar, dates, True, split_name=name)
            columns_by_date = {date: [] for date in dates}
            for label, split in window.label_date_splits.items():
                for date in split[index]:
                    columns_by_date[date].append(label)
            return dataset.load(dates, True, split_name=name, label_columns_by_date=columns_by_date)

        progress.step("load_train")
        train = load_split(window.train_dates, "train", 0)
        progress.step("load_valid")
        try:
            valid = load_split(window.valid_dates, "valid", 1)
        except BaseException:
            train.close()
            raise
        for bundle in (train, valid):
            bundle.information_cutoff = window.training_cutoff_date
            bundle.supervision_lookahead_days = config.features.params.get("supervision_lookahead_days", 0)
            bundle.training_start_date = window.training_start_date
        return train, valid
    if _uses_sequence_dataset(config) or config.features.type in {"bar_panel", "multi_bar_panel", "rawbar", "rawbar_sequence", "adjusted_rawbar_sequence", "resnet_panel", "derived_chip_age", "derived_logsigrnn", "factor_sequence", "graph_factor_frame", "hist_factor_frame", "market_style_sequence", "fundamental_lfq", "fundamental_style_sequence", "diversify_sequence", "hist_daily_price_volume", "tra_factor_sequence", "rrl_factor_frame"}:
        raise ValueError("validation_unit=rows supports tabular datasets only")
    progress.step("load_train_valid_pool")
    pool = _load_bundle(config, dataset, calendar, window.train_dates, True, split_name="train_valid_pool")
    frame = pool.frame.sort_values(["trade_date", "ts_code"], kind="mergesort").reset_index(drop=True)
    if len(frame) < 2:
        raise ValueError(f"{window.window_id}: row validation needs at least two labeled rows")
    boundary = max(1, min(len(frame) - 1, math.floor(len(frame) * (1.0 - float(config.train_scheme.validation_ratio)))))
    train_frame = frame.iloc[:boundary].reset_index(drop=True)
    valid_frame = frame.iloc[boundary:].reset_index(drop=True)
    print(f"ml-alpha split unit=rows total_rows={len(frame)} train_rows={len(train_frame)} "
          f"valid_rows={len(valid_frame)} train_dates={_date_span(train_frame.trade_date.unique().tolist())} "
          f"valid_dates={_date_span(valid_frame.trade_date.unique().tolist())}", flush=True)
    dataset.row_split_info = {
        "window_id": window.window_id, "sort_columns": ["trade_date", "ts_code"],
        "total_rows": len(frame), "train_rows": len(train_frame), "valid_rows": len(valid_frame),
        "train_first": train_frame.iloc[0][["trade_date", "ts_code"]].to_dict(),
        "train_last": train_frame.iloc[-1][["trade_date", "ts_code"]].to_dict(),
        "valid_first": valid_frame.iloc[0][["trade_date", "ts_code"]].to_dict(),
        "valid_last": valid_frame.iloc[-1][["trade_date", "ts_code"]].to_dict(),
    }
    return (DatasetBundle(train_frame, pool.feature_columns, pool.label_column),
            DatasetBundle(valid_frame, pool.feature_columns, pool.label_column))


def _predict_model(model: AlphaModel, bundle, context: ModelContext):
    predict_bundle = getattr(model, "predict_bundle", None)
    if callable(predict_bundle) and (bundle.tensors is not None or getattr(bundle, "tensor_source", None) is not None):
        return predict_bundle(bundle, context)
    return model.predict(bundle.frame, context)


def _release_accelerator_memory() -> None:
    gc.collect()
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        return


def _uses_sequence_dataset(config: MlAlphaConfig) -> bool:
    return getattr(_model_class(config.model.class_path), "uses_sequence_dataset", False)


def _train_only_windows(
    config: MlAlphaConfig,
    calendar: TradingCalendar,
    scheme: str,
    train_frequency: str,
) -> list[TrainingWindow]:
    train_pool = _train_only_sample_dates(config, calendar, train_frequency)
    if not train_pool:
        return []
    count = int(config.train_scheme.train_sample_count)
    if config.train_scheme.validation_ratio is not None:
        train_dates, valid_dates = _split_window_dates(config, train_pool)
        if not train_dates:
            return []
    elif count > 0:
        valid_count = max(0, int(config.train_scheme.validation_sample_count))
        if len(train_pool) < count + valid_count:
            return []
        valid_dates = train_pool[-valid_count:] if valid_count > 0 else _valid_dates(config, calendar, train_frequency)
        train_candidates = train_pool[:-valid_count] if valid_count > 0 else train_pool
        if scheme == "rolling":
            train_dates = train_candidates[-count:]
        elif scheme == "expanding":
            train_dates = train_candidates
        else:
            raise ValueError(f"train_sample_count is only supported for rolling/expanding, got {scheme}")
    else:
        train_dates = train_pool
        valid_dates = _valid_dates(config, calendar, train_frequency)
    return [
        TrainingWindow(
            window_id=f"train_only_{train_dates[-1]}",
            train_dates=train_dates,
            valid_dates=valid_dates,
            predict_dates=[],
        )
    ]


def _train_only_sample_dates(config: MlAlphaConfig, calendar: TradingCalendar, train_frequency: str) -> list[int]:
    frequency = train_frequency.lower().strip()
    if frequency in {"monthly", "monthly_end"}:
        return _actual_refit_dates(calendar, config.dates.train, train_frequency)
    return sample_dates(calendar, config.dates.train, train_frequency)


def _feature_start_month(config: MlAlphaConfig, calendar: TradingCalendar) -> int:
    """First month with actual factor values, not merely an empty daily file."""
    import numpy as np
    from yq_ml_alpha.data.stores import is_all_column_request, NON_FEATURE_COLUMNS
    from yq_ml_alpha.data.factor_files import FactorFiles, factor_dates

    if config.features.type != "factor_frame":
        raise ValueError("start_from_features currently requires factor_frame")
    trading_dates = set(calendar.dates)
    files = FactorFiles(config.features.root)
    for date in factor_dates(config.features.root):
        if date not in trading_dates or date < config.dates.train[0] or date > config.dates.train[1]:
            continue
        requested = None if is_all_column_request(config.features.columns) else config.features.columns
        frame = files.read(date, requested)
        columns = [c for c in frame if c not in NON_FEATURE_COLUMNS]
        if not columns or frame.empty:
            continue
        values = frame[columns].astype("float64").to_numpy()
        if np.isfinite(values).any():
            return max(config.dates.train[0], date // 100 * 100 + 1)
    raise ValueError(f"no usable factor data in training range under {config.features.root}")


def _delayed_ratio_windows(config, calendar, predict_dates, scheme, train_frequency):
    """Public scheduling: fit with labels mature at cutoff close.

    The preceding model owns every prediction date until the next activation.
    The first window has no predecessor; its warmup dates remain uncovered.
    """
    import calendar as cal

    start = _feature_start_month(config, calendar) if config.train_scheme.start_from_features else config.dates.train[0]
    frequency = config.train_scheme.refit_frequency
    dates = calendar.between(start, min(config.dates.train[1], predict_dates[-1]))
    cutoffs = [d for d in refit_dates(calendar, dates, frequency)
               if _is_actual_period_end(calendar, d, frequency)]
    candidates = []
    for cutoff in cutoffs:
        # Calendar-month boundaries preserve the full lookback window even when
        # the last trading session occurs before the last calendar day.
        year, month = cutoff // 10000, (cutoff // 100) % 100
        month_end = year * 10000 + month * 100 + cal.monthrange(year, month)[1]
        lower = start
        if scheme == "rolling":
            lower = _lookback_start(config, calendar, month_end, cutoff, config.train_scheme.train_lookback)
            if lower is None or lower < start:
                continue
        activation = calendar.offset(cutoff, 1)
        if activation is None or activation > predict_dates[-1]:
            continue
        pool = sample_dates(calendar, (lower, cutoff), train_frequency)
        pool = _mature_dates(config, calendar, pool, cutoff)
        train, valid = _split_window_dates(config, pool)
        if not train or (not valid and config.train_scheme.validation_unit != "rows"):
            continue
        candidates.append((cutoff, activation, train, valid))
    windows = []
    for idx, (cutoff, activation, train, valid) in enumerate(candidates):
        next_activation = candidates[idx + 1][1] if idx + 1 < len(candidates) else None
        segment = [d for d in predict_dates if d >= activation and (next_activation is None or d < next_activation)]
        if segment:
            windows.append(TrainingWindow(
                window_id=f"cutoff_{cutoff}_active_{activation}",
                train_dates=train, valid_dates=valid, predict_dates=segment,
                training_cutoff_date=cutoff, activation_date=activation,
            ))
    return windows


def _ratio_split_windows(
    config: MlAlphaConfig,
    calendar: TradingCalendar,
    predict_dates: list[int],
    scheme: str,
    train_frequency: str,
) -> list[TrainingWindow]:
    if scheme not in {"rolling", "expanding"}:
        raise ValueError(f"validation_ratio is only supported for rolling/expanding, got {scheme}")
    assert config.dates.predict is not None
    refits = _actual_refit_dates(calendar, config.dates.predict, config.train_scheme.refit_frequency)
    windows = []
    for idx, refit in enumerate(refits):
        next_refit = refits[idx + 1] if idx + 1 < len(refits) else None
        segment = [date for date in predict_dates if date > refit and (next_refit is None or date <= next_refit)]
        if not segment:
            continue
        train_range = _train_range_for_refit(config, calendar, refit, scheme)
        if train_range is None:
            continue
        eligible = sample_dates(calendar, train_range, train_frequency)
        eligible = _settled_dates(config, calendar, eligible, segment[0])
        train_dates, valid_dates = _split_window_dates(config, eligible)
        if not train_dates:
            continue
        windows.append(
            TrainingWindow(
                window_id=f"{len(windows) + 1:04d}_{segment[0]}_{segment[-1]}",
                train_dates=train_dates,
                valid_dates=valid_dates,
                predict_dates=segment,
                training_cutoff_date=refit,
            )
        )
    return windows


def _split_window_dates(config, dates):
    if config.train_scheme.validation_unit == "rows":
        # The entire settled pool is loaded once; the split is determined only
        # after filters, label alignment and missing-label removal.
        return list(dates), []
    return _split_by_validation_ratio(dates, float(config.train_scheme.validation_ratio))


def _split_by_validation_ratio(dates: list[int], ratio: float) -> tuple[list[int], list[int]]:
    if len(dates) < 2:
        return [], []
    valid_count = min(max(1, math.floor(len(dates) * ratio + 0.5)), len(dates) - 1)
    if valid_count <= 0:
        return list(dates), []
    return dates[:-valid_count], dates[-valid_count:]


def _sample_count_windows(
    config: MlAlphaConfig,
    calendar: TradingCalendar,
    predict_dates: list[int],
    scheme: str,
    train_frequency: str,
) -> list[TrainingWindow]:
    assert config.dates.predict is not None
    refits = _actual_refit_dates(calendar, config.dates.predict, config.train_scheme.refit_frequency)
    train_pool = sample_dates(calendar, config.dates.train, train_frequency)
    count = int(config.train_scheme.train_sample_count)
    valid_count = max(0, int(config.train_scheme.validation_sample_count))
    windows = []
    for idx, refit in enumerate(refits):
        next_refit = refits[idx + 1] if idx + 1 < len(refits) else None
        segment = [date for date in predict_dates if date > refit and (next_refit is None or date <= next_refit)]
        if not segment:
            continue
        # The refit date anchors the prediction segment that starts after it.
        # For forward-return labels, the refit-date sample itself would use
        # returns inside the prediction segment, so train/valid samples must be
        # strictly earlier than the refit anchor.
        eligible = [date for date in train_pool if date < refit]
        eligible = _settled_dates(config, calendar, eligible, segment[0])
        if len(eligible) < count + valid_count:
            continue
        valid_dates = eligible[-valid_count:] if valid_count > 0 else []
        candidates = eligible[:-valid_count] if valid_count > 0 else eligible
        if len(candidates) < count:
            continue
        if scheme == "rolling":
            train_dates = candidates[-count:]
        elif scheme == "expanding":
            train_dates = candidates
        else:
            raise ValueError(f"train_sample_count is only supported for rolling/expanding, got {scheme}")
        windows.append(
            TrainingWindow(
                window_id=f"{len(windows) + 1:04d}_{segment[0]}_{segment[-1]}",
                train_dates=train_dates,
                valid_dates=valid_dates,
                predict_dates=segment,
                training_cutoff_date=refit,
            )
        )
    return windows


def _actual_refit_dates(calendar: TradingCalendar, date_range: tuple[int, int], frequency: str) -> list[int]:
    if frequency.lower().strip() in {"quarterly", "quarterly_end"}:
        # Include the preceding quarter end so the first prediction quarter is covered.
        dates = [date for date in calendar.dates if date <= date_range[1]]
        candidates = refit_dates(calendar, dates, frequency)
        anchors = [date for date in candidates if _is_actual_period_end(calendar, date, frequency)]
        previous = [date for date in anchors if date < date_range[0]]
        return previous[-1:] + [date for date in anchors if date >= date_range[0]]
    candidates = refit_dates(calendar, calendar.between(date_range[0], date_range[1]), frequency)
    return [date for date in candidates if _is_actual_period_end(calendar, date, frequency)]


def _is_actual_period_end(calendar: TradingCalendar, date: int, frequency: str) -> bool:
    frequency = frequency.lower().strip()
    next_open = next((item for item in calendar.dates if item > date), None)
    if next_open is not None:
        if frequency in {"quarterly", "quarterly_end"}:
            return (next_open // 10000, ((next_open // 100) % 100 - 1) // 3) != (date // 10000, ((date // 100) % 100 - 1) // 3)
        if frequency in {"monthly", "monthly_end"}:
            return next_open // 100 != date // 100
        if frequency in {"semiannual", "semiannual_end", "halfyear", "halfyear_end"}:
            return _semiannual_key(next_open) != _semiannual_key(date)
        if frequency in {"annual", "annual_end", "yearly", "yearly_end", "year_end"}:
            return next_open // 10000 != date // 10000
        if frequency in {"weekly", "weekly_end"}:
            return _iso_week_key(next_open) != _iso_week_key(date)
    if frequency in {"quarterly", "quarterly_end"}:
        import calendar as cal

        year, month, day = date // 10000, (date // 100) % 100, date % 100
        return month in {3, 6, 9, 12} and day >= cal.monthrange(year, month)[1] - 3
    if frequency in {"monthly", "monthly_end"}:
        import calendar as cal

        text = str(date)
        last_day = cal.monthrange(int(text[:4]), int(text[4:6]))[1]
        return int(text[6:]) >= last_day - 3
    if frequency in {"semiannual", "semiannual_end", "halfyear", "halfyear_end"}:
        import calendar as cal

        text = str(date)
        month = int(text[4:6])
        if month not in {6, 12}:
            return False
        last_day = cal.monthrange(int(text[:4]), month)[1]
        return int(text[6:]) >= last_day - 3
    if frequency in {"annual", "annual_end", "yearly", "yearly_end", "year_end"}:
        import calendar as cal

        text = str(date)
        month = int(text[4:6])
        if month != 12:
            return False
        last_day = cal.monthrange(int(text[:4]), month)[1]
        return int(text[6:]) >= last_day - 3
    return True


def _train_frequency(config: MlAlphaConfig) -> str:
    if not config.sample.train_frequency:
        raise ValueError("sample.train_frequency is required")
    return config.sample.train_frequency


def _predict_frequency(config: MlAlphaConfig) -> str:
    if not config.sample.predict_frequency:
        raise ValueError("sample.predict_frequency is required when dates.predict is not empty")
    return config.sample.predict_frequency


def _predict_dates(config: MlAlphaConfig, calendar: TradingCalendar) -> list[int]:
    if config.dates.predict is None:
        return []
    return sample_dates(calendar, config.dates.predict, _predict_frequency(config))


def _valid_dates(config: MlAlphaConfig, calendar: TradingCalendar, train_frequency: str) -> list[int]:
    if config.dates.valid is None:
        return []
    return sample_dates(calendar, config.dates.valid, train_frequency)


def _iso_week_key(yyyymmdd: int) -> tuple[int, int]:
    import datetime as dt

    text = str(yyyymmdd)
    date = dt.date(int(text[:4]), int(text[4:6]), int(text[6:]))
    year, week, _ = date.isocalendar()
    return year, week


def _semiannual_key(yyyymmdd: int) -> tuple[int, int]:
    year = yyyymmdd // 10000
    month = (yyyymmdd // 100) % 100
    half = 1 if month <= 6 else 2
    return year, half


def _training_ranges(
    config: MlAlphaConfig,
    calendar: TradingCalendar,
    predict_start: int,
    scheme: str,
) -> tuple[tuple[int, int], tuple[int, int] | None] | None:
    train_end_anchor = calendar.previous_open(predict_start) or config.dates.train[1]
    if config.dates.valid is None:
        train_end = train_end_anchor
        valid_range = None
    else:
        valid_days = max(1, int(config.train_scheme.valid_days))
        valid_start = calendar.offset(train_end_anchor, -(valid_days - 1)) or config.dates.valid[0]
        valid_range = (valid_start, train_end_anchor)
        train_end = calendar.previous_open(valid_start) or config.dates.train[1]
    train_range = _train_range_for_end(config, calendar, train_end, scheme, lookback_anchor=predict_start)
    if train_range is None:
        return None
    return train_range, valid_range


def _train_range_for_refit(
    config: MlAlphaConfig,
    calendar: TradingCalendar,
    refit_date: int,
    scheme: str,
) -> tuple[int, int] | None:
    train_end = calendar.previous_open(refit_date) or config.dates.train[1]
    return _train_range_for_end(config, calendar, train_end, scheme, lookback_anchor=refit_date)


def _train_range_for_end(
    config: MlAlphaConfig,
    calendar: TradingCalendar,
    train_end: int,
    scheme: str,
    lookback_anchor: int | None = None,
) -> tuple[int, int] | None:
    train_end = min(train_end, config.dates.train[1])
    if train_end < config.dates.train[0]:
        return None
    lookback = config.train_scheme.train_lookback
    if lookback:
        start = _lookback_start(config, calendar, lookback_anchor or train_end, train_end, lookback)
        if start is None or start < config.dates.train[0]:
            return None
    elif scheme in {"rolling", "expanding"}:
        start = config.dates.train[0]
    else:
        raise ValueError(f"unsupported train scheme: {scheme}")
    if start > train_end:
        return None
    return start, train_end


def _lookback_start(
    config: MlAlphaConfig,
    calendar: TradingCalendar,
    anchor_date: int,
    train_end: int,
    lookback: str,
) -> int | None:
    value = lookback.strip().lower()
    if value.endswith("m") and value[:-1].isdigit():
        import calendar as cal
        months = int(value[:-1])
        if months <= 0:
            raise ValueError("train_scheme.train_lookback months must be > 0")
        end = _int_to_date(anchor_date)
        year, month0 = divmod(end.year * 12 + end.month - 1 - months, 12)
        month = month0 + 1
        last = cal.monthrange(year, month)[1]
        day = last if end.day == cal.monthrange(end.year, end.month)[1] else min(end.day, last)
        start = dt.date(year, month, day) + dt.timedelta(days=1)
        return int(start.strftime("%Y%m%d"))
    if value.endswith("d") and value[:-1].isdigit():
        days = int(value[:-1])
        if days <= 0:
            raise ValueError("train_scheme.train_lookback days must be > 0")
        return calendar.offset(train_end, -(days - 1))
    if value.endswith("y") and value[:-1].isdigit():
        years = int(value[:-1])
        if years <= 0:
            raise ValueError("train_scheme.train_lookback years must be > 0")
        end_date = _int_to_date(anchor_date)
        try:
            shifted = end_date.replace(year=end_date.year - years)
        except ValueError:
            shifted = end_date.replace(year=end_date.year - years, day=28)
        start_date = shifted + dt.timedelta(days=1)
        return int(start_date.strftime("%Y%m%d"))
    raise ValueError("train_scheme.train_lookback must use 'Ny', 'Nm' or 'Nd', for example '24m'")


def _int_to_date(value: int) -> dt.date:
    text = str(value)
    return dt.date(int(text[:4]), int(text[4:6]), int(text[6:]))


def _new_model(config: MlAlphaConfig) -> AlphaModel:
    return _model_class(config.model.class_path)()


def _context(config: MlAlphaConfig, window_id: str, feature_columns: list[str] | None = None) -> ModelContext:
    if feature_columns is None:
        if isinstance(config.features.columns, str):
            raise ValueError("features.columns='__all__' must be resolved by DatasetBuilder before creating context")
        feature_columns = list(config.features.columns)
    return ModelContext(
        run_id=config.run_id,
        alpha_id=config.alpha_id,
        feature_columns=feature_columns,
        label_column=config.label.id,
        artifact_dir=Path(config.model.artifact_dir) / window_id,
        model_params=config.model.params,
        model_search=config.model.search,
        diagnostics=config.diagnostics.__dict__,
        label_columns=config.label.columns,
        data_root=config.data_root,
        label_lookahead_days=config.label.lookahead_days,
    )


def _prediction_frame(source: pd.DataFrame, score: pd.Series, key_columns=KEY_COLUMNS) -> pd.DataFrame:
    if key_columns == MINUTE_KEY_COLUMNS and not score.index.equals(source.index):
        raise ValueError("Minute prediction scores must preserve the input row index")
    columns = {key: source[key].to_numpy() for key in key_columns}
    columns["trade_date"] = columns["trade_date"].astype("int32", copy=False)
    columns["score"] = score.astype("float32").to_numpy()
    return pd.DataFrame(columns)


def _empty_prediction_frame(key_columns=KEY_COLUMNS) -> pd.DataFrame:
    return pd.DataFrame(columns=[*key_columns, "score"])


def _write_missing_coverage(
    writer: Any,
    all_predict_dates: list[int],
    covered_dates: set[int],
    key_columns=KEY_COLUMNS,
) -> list[Path]:
    missing = [date for date in all_predict_dates if date not in covered_dates]
    if not missing:
        return []
    return writer.write(_empty_prediction_frame(key_columns), coverage_dates=missing, schema_dates=all_predict_dates)


def _chunks(values: list[int], size: int) -> list[list[int]]:
    return [values[idx : idx + size] for idx in range(0, len(values), size)]


def _aggregate_diagnostics(config: MlAlphaConfig) -> list[Path]:
    if not config.diagnostics.enabled:
        return []
    artifacts = Path(config.model.artifact_dir)
    diagnostics_dir = artifacts.parent / "diagnostics"
    artifact_io.mkdir(diagnostics_dir, parents=True, exist_ok=True)
    written: list[Path] = []

    if config.diagnostics.write_loss_history:
        frames = []
        for path in sorted(artifact_io.glob(artifacts, "*/loss_history.parquet")):
            frames.append(artifact_io.read_parquet(path))
        if frames:
            out = diagnostics_dir / "loss_history.parquet"
            artifact_io.write_parquet(pd.concat(frames, ignore_index=True), out, index=False)
            written.append(out)

    if config.diagnostics.write_window_summary:
        rows = []
        for path in sorted(artifact_io.glob(artifacts, "*/model_info.json")):
            with artifact_io.open_file(path, "r", encoding="utf-8") as file:
                rows.append(json.load(file))
        if rows:
            out = diagnostics_dir / "window_summary.parquet"
            artifact_io.write_parquet(pd.DataFrame(rows), out, index=False)
            written.append(out)
    return written


class _Progress:
    def __init__(self, label: str, total: int) -> None:
        self.label = label
        self.total = total
        self.current = 0

    def window(self, current: int, window: TrainingWindow) -> None:
        self.current = current
        percent = 100.0 * current / self.total if self.total else 100.0
        predict_span = _date_span(window.predict_dates)
        print(
            f"{self.label} [{current}/{self.total} {percent:5.1f}%] "
            f"window={window.window_id} train={len(window.train_dates)} "
            f"valid={len(window.valid_dates)} predict={len(window.predict_dates)} "
            f"predict_dates={predict_span} "
            f"training_cutoff={window.training_cutoff_date} activation={window.activation_date}",
            flush=True,
        )

    def step(self, name: str) -> None:
        print(f"{self.label} [{self.current}/{self.total}] step={name}", flush=True)

    def done(self) -> None:
        print(f"{self.label} done windows={self.total}", flush=True)


def _date_span(dates: list[int]) -> str:
    if not dates:
        return "-"
    if len(dates) == 1:
        return str(dates[0])
    return f"{dates[0]}..{dates[-1]}"
