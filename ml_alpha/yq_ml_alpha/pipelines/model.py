from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from yq_ml_alpha.pipelines.sector_horizon import ROUTED, routed_config
from yq_ml_alpha.pipelines.sector_model import SectorModel, sector_names, sector_id
from yq_ml_alpha.features.future_sector_ic import load_sectors

from yq_ml_alpha.calendar import TradingCalendar
from yq_ml_alpha.config import MlAlphaConfig, load_config
from yq_ml_alpha.data.dataset import DatasetBuilder
from yq_ml_alpha.data.column_catalog import column_discovery_scope
from yq_ml_alpha.output.alpha_writer import AlphaWriter
from yq_ml_alpha.output.artifacts import window_artifact_path, save_manifest, validate_manifest
from yq_ml_alpha.pipelines.runtime import (
    _Progress,
    _aggregate_diagnostics,
    _context,
    _fit_model,
    _load_bundle,
    _load_train_valid,
    _model_class,
    _new_model,
    _predict_dates,
    _predict_write_window,
    _write_missing_coverage,
    _release_accelerator_memory,
    build_windows,
)


def run(config_path: str | Path) -> list[Path]:
    return run_config(_load_model_config(config_path))


def train_only(config_path: str | Path, *, window_ids=None) -> list[Path]:
    return train_config(_load_model_config(config_path), window_ids=window_ids)


def predict_only(config_path: str | Path) -> list[Path]:
    return predict_config(_load_model_config(config_path))


@column_discovery_scope()
def run_config(config: MlAlphaConfig) -> list[Path]:
    _ensure_model_config(config)
    if config.train_group == "future_sector":
        if config.train_sector is not None:
            raise ValueError("select a sector only for training")
        return train_config(config) + predict_config(config)
    calendar = TradingCalendar.for_config(config)
    dataset = DatasetBuilder(config)
    writer = _new_writer(config)
    written: list[Path] = []
    windows = build_windows(config, calendar)
    all_predict_dates = _predict_dates(config, calendar)
    covered_dates: set[int] = set()
    progress = _Progress("ml-alpha model run", len(windows))
    for idx, window in enumerate(windows, start=1):
        progress.window(idx, window)
        model = _new_model(config)
        train_bundle, valid_bundle = _load_train_valid(config, dataset, calendar, window, progress)
        if train_bundle.frame.empty:
            continue
        context = _context(config, window.window_id, train_bundle.feature_columns)
        progress.step("fit")
        _fit_model(model, train_bundle, valid_bundle, context)
        if config.diagnostics.enabled:
            progress.step("diagnostics")
            written.extend(model.write_diagnostics(context))
        progress.step("save")
        model.save(window_artifact_path(config.model.artifact_dir, window.window_id))
        save_manifest(window_artifact_path(config.model.artifact_dir, window.window_id), config, window, dataset)
        del train_bundle, valid_bundle
        written.extend(
            _predict_write_window(
                config,
                dataset,
                writer,
                model,
                window,
                progress,
                calendar,
                context,
                schema_dates=all_predict_dates,
            )
        )
        covered_dates.update(window.predict_dates)
        del model
        _release_accelerator_memory()
    written.extend(_write_missing_coverage(writer, all_predict_dates, covered_dates, config.key_columns))
    written.extend(_aggregate_diagnostics(config))
    dataset.close()
    progress.done()
    return written


@column_discovery_scope()
def train_config(config: MlAlphaConfig, *, window_ids=None) -> list[Path]:
    _ensure_model_config(config)
    from yq_ml_alpha.pipelines.training_tasks import training_windows, training_config_for_windows
    if config.train_group == "future_sector" and config.train_sector is None:
        return [path for sector in sector_names(load_sectors(config))
                for path in train_config(replace(config, train_sector=sector), window_ids=window_ids)]
    config = training_config_for_windows(config, window_ids)
    calendar = TradingCalendar.for_config(config)
    paths: list[Path] = []
    windows = training_windows(config, calendar, window_ids)
    if config.label.id == ROUTED:
        results = []
        for window in windows:
            first = routed_config(config, window, "selection")
            final = routed_config(config, window)
            if first.label.id != final.label.id:
                model = replace(first.model, artifact_dir=first.model.artifact_dir / "selection")
                results.extend(train_config(replace(first, model=model), window_ids=[window.window_id]))
            results.extend(train_config(final, window_ids=[window.window_id]))
        return results
    if config.train_sector:
        print(f"ml-alpha train sector={config.train_sector}", flush=True)
    dataset = DatasetBuilder(config)
    progress = _Progress("ml-alpha model train", len(windows))
    for idx, window in enumerate(windows, start=1):
        progress.window(idx, window)
        model = _new_model(config)
        train_bundle, valid_bundle = _load_train_valid(config, dataset, calendar, window, progress)
        context = _context(config, window.window_id, train_bundle.feature_columns)
        progress.step("fit")
        if config.train_sector:
            context = replace(context, artifact_dir=context.artifact_dir / sector_id(config.train_sector))
        _fit_model(model, train_bundle, valid_bundle, context)
        path = window_artifact_path(context.artifact_dir.parent, context.artifact_dir.name)
        if config.diagnostics.enabled:
            progress.step("diagnostics")
            paths.extend(model.write_diagnostics(context))
        progress.step("save")
        model.save(path)
        save_manifest(path, config, window, dataset)
        paths.append(path)
        del model, train_bundle, valid_bundle
        _release_accelerator_memory()
    if window_ids is None and not config.train_sector:
        paths.extend(_aggregate_diagnostics(config))
    dataset.close()
    progress.done()
    return paths


@column_discovery_scope()
def predict_config(config: MlAlphaConfig) -> list[Path]:
    _ensure_model_config(config)
    if config.train_sector is not None:
        raise ValueError("prediction requires all sectors")
    if config.dates.predict is None:
        return []
    calendar = TradingCalendar.for_config(config)
    dataset = DatasetBuilder(config)
    writer = _new_writer(config)
    written: list[Path] = []
    model_class = _model_class(config.model.class_path)
    windows = build_windows(config, calendar)
    all_predict_dates = _predict_dates(config, calendar)
    covered_dates: set[int] = set()
    progress = _Progress("ml-alpha model predict", len(windows))
    for idx, window in enumerate(windows, start=1):
        progress.window(idx, window)
        progress.step("load_model")
        if config.train_group == "future_sector":
            model = SectorModel(config, window, dataset, model_class)
        else:
            path = window_artifact_path(config.model.artifact_dir, window.window_id)
            validate_manifest(path, config, window, dataset)
            model = model_class.load(path)
        written.extend(
            _predict_write_window(
                config,
                dataset,
                writer,
                model,
                window,
                progress,
                calendar,
                schema_dates=all_predict_dates,
            )
        )
        covered_dates.update(window.predict_dates)
        del model
        _release_accelerator_memory()
    written.extend(_write_missing_coverage(writer, all_predict_dates, covered_dates, config.key_columns))
    dataset.close()
    progress.done()
    return written


def _new_writer(config: MlAlphaConfig) -> AlphaWriter:
    if config.output.kind != "signal":
        raise ValueError(f"model pipeline requires output.kind='signal', got {config.output.kind!r}")
    return AlphaWriter(
        config.output.root,
        config.output.id,
        base_root=config.output.base_root,
        key_columns=config.key_columns,
    )


def _load_model_config(config_path: str | Path) -> MlAlphaConfig:
    config = load_config(config_path)
    _ensure_model_config(config)
    return config


def _ensure_model_config(config: MlAlphaConfig) -> None:
    if config.factor_id is not None or config.output.kind == "factor":
        raise ValueError("model pipeline requires a model config without factor_id or factor output")
    if config.output.kind != "signal":
        raise ValueError(f"model pipeline requires output.kind='signal', got {config.output.kind!r}")


@column_discovery_scope()
def predict_sector_dates(config, window_id, dates):
    """Use a frozen sector window for a disjoint shard of later trading dates."""
    from yq_ml_alpha.pipelines.training_tasks import training_windows
    calendar = TradingCalendar.for_config(config)
    window, = training_windows(config, calendar, [window_id])
    dates = list(dates)
    if (config.train_group != "future_sector" or config.train_sector or not dates
            or dates != sorted(set(dates)) or dates[0] < window.predict_dates[0]
            or not set(dates).issubset(calendar.dates)):
        raise ValueError("invalid sector prediction shard")
    dataset = DatasetBuilder(config)
    try:
        model = SectorModel(config, window, dataset, _model_class(config.model.class_path))
        return _predict_write_window(
            config, dataset, _new_writer(config), model, replace(window, predict_dates=dates),
            _Progress("frozen sector prediction", 1), calendar, schema_dates=dates,
        )
    finally:
        dataset.close()
