from __future__ import annotations
from yq_ml_alpha.output import artifact_io as data_io
from yq_ml_alpha.output import artifact_io

import subprocess
from pathlib import Path

from yq_ml_alpha.calendar import TradingCalendar
from yq_ml_alpha.config import MlAlphaConfig, PROJECT_ROOT, load_config
from yq_ml_alpha.data.dataset import DatasetBuilder
from yq_ml_alpha.data.column_catalog import column_discovery_scope
from yq_ml_alpha.output.artifacts import window_artifact_path, save_manifest, validate_manifest
from yq_ml_alpha.output.daily_wide_writer import DailyWideWriter
from yq_ml_alpha.output.factor_metadata import write_factor_metadata
from yq_ml_alpha.pipelines.runtime import (
    _Progress,
    _aggregate_diagnostics,
    _capture_prediction_weights,
    _context,
    _fit_model,
    _load_train_valid,
    _model_class,
    _new_model,
    _predict_dates,
    _predict_write_window,
    _release_accelerator_memory,
    TrainingWindow,
    build_windows,
)


def run(config_path: str | Path, *, resume: bool = False) -> list[Path]:
    return run_config(_load_factor_config(config_path), resume=resume)


def train_only(config_path: str | Path, *, resume: bool = False, window_ids=None) -> list[Path]:
    return train_config(_load_factor_config(config_path), resume=resume, window_ids=window_ids)


def predict_only(config_path: str | Path) -> list[Path]:
    return predict_config(_load_factor_config(config_path))


def metadata_only(config_paths: list[str | Path] | None = None, config_dir: str | Path | None = None) -> list[Path]:
    paths = _metadata_config_paths(config_paths, config_dir)
    from yq_ml_alpha.output.factor_metadata import write_factor_metadata_many
    return write_factor_metadata_many(
        [_load_factor_config(path, allow_deprecated=True) for path in paths],
        replace_all=not config_paths and config_dir is None,
    )


def all_metadata(
    config_paths: list[str | Path] | None = None,
    config_dir: str | Path | None = None,
    rust_manifest: str | Path | None = None,
) -> list[Path]:
    manifest = _project_path(rust_manifest or PROJECT_ROOT / "factor_engine" / "Cargo.toml")
    subprocess.run(
        ["cargo", "run", "--release", "--manifest-path", str(manifest), "--", "metadata"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    return metadata_only(config_paths, config_dir)


@column_discovery_scope()
def run_config(config: MlAlphaConfig, *, resume: bool = False) -> list[Path]:
    _ensure_factor_config(config)
    cls = _model_class(config.model.class_path)
    workflow = getattr(cls, "run_factor_workflow", None)
    if callable(workflow):
        return workflow(config, train=True, predict=True, resume=resume)
    if callable(getattr(cls, "prepare_prediction", None)):
        from yq_ml_alpha.pipelines.grouped_predict import predict_many_configs

        paths = train_config(config, resume=resume)
        targets = None
        if resume:
            calendar = TradingCalendar.for_config(config)
            targets = _new_writer(config).dates_missing_output_column(_predict_dates(config, calendar))
            if not targets:
                return paths
        return paths + predict_many_configs([config], target_dates=targets)
    calendar = TradingCalendar.for_config(config)
    dataset = DatasetBuilder(config)
    writer = _new_writer(config)
    written: list[Path] = []
    metadata_path = write_factor_metadata(config)
    if metadata_path is not None:
        written.append(metadata_path)
    windows = build_windows(config, calendar)
    all_predict_dates = _predict_dates(config, calendar)
    progress = _Progress("ml-alpha factor run", len(windows))
    model_class = _model_class(config.model.class_path) if resume else None
    for idx, window in enumerate(windows, start=1):
        progress.window(idx, window)
        resume_predict_dates: list[int] | None = None
        artifact_path = window_artifact_path(config.model.artifact_dir, window.window_id)
        if resume:
            if artifact_io.exists(artifact_path):
                validate_manifest(artifact_path, config, window, dataset)
            resume_predict_dates = writer.dates_missing_output_column(window.predict_dates)
            if not resume_predict_dates:
                validate_manifest(artifact_path, config, window, dataset)
                progress.step("resume_skip output_complete")
                continue
            if artifact_io.exists(artifact_path):
                progress.step(f"resume_load_model missing_predict={len(resume_predict_dates)}")
                model = model_class.load(artifact_path)
                resume_window = _window_with_predict_dates(window, resume_predict_dates)
                written.extend(
                    _predict_write_window(
                        config,
                        dataset,
                        writer,
                        model,
                        resume_window,
                        progress,
                        calendar,
                        schema_dates=all_predict_dates,
                    )
                )
                progress.step("cleanup")
                del model
                _release_accelerator_memory()
                continue
        model = _new_model(config)
        train_bundle, valid_bundle = _load_train_valid(config, dataset, calendar, window, progress)
        if train_bundle.frame.empty:
            del model, train_bundle, valid_bundle
            _release_accelerator_memory()
            continue
        context = _context(config, window.window_id, train_bundle.feature_columns)
        progress.step("fit")
        _fit_model(model, train_bundle, valid_bundle, context)
        _capture_prediction_weights(model, dataset, window, progress)
        if config.diagnostics.enabled:
            progress.step("diagnostics")
            written.extend(model.write_diagnostics(context))
        progress.step("save")
        model.save(artifact_path)
        save_manifest(artifact_path, config, window, dataset)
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
        progress.step("cleanup")
        del model, context
        _release_accelerator_memory()
    progress.step("ensure_output_column")
    written.extend(writer.ensure_output_column(all_predict_dates))
    written.extend(_aggregate_diagnostics(config))
    dataset.close()
    progress.done()
    return written


@column_discovery_scope()
def train_config(config: MlAlphaConfig, *, resume: bool = False, window_ids=None) -> list[Path]:
    _ensure_factor_config(config)
    from yq_ml_alpha.pipelines.training_tasks import training_windows, training_config_for_windows
    config = training_config_for_windows(config, window_ids)
    workflow = getattr(_model_class(config.model.class_path), "run_factor_workflow", None)
    if callable(workflow):
        return workflow(config, train=True, predict=False, resume=resume, window_ids=window_ids)
    calendar = TradingCalendar.for_config(config)
    paths: list[Path] = []
    windows = training_windows(config, calendar, window_ids)
    dataset = DatasetBuilder(config)
    plan_inputs = getattr(dataset.feature_provider, "plan_training_windows", None)
    if callable(plan_inputs):
        plan_inputs(calendar, windows)
    progress = _Progress("ml-alpha factor train", len(windows))
    for idx, window in enumerate(windows, start=1):
        progress.window(idx, window)
        path = window_artifact_path(config.model.artifact_dir, window.window_id)
        if resume and artifact_io.exists(path):
            validate_manifest(path, config, window, dataset)
            progress.step("resume_skip artifact_exists")
            continue
        model = _new_model(config)
        train_bundle, valid_bundle = _load_train_valid(config, dataset, calendar, window, progress)
        context = _context(config, window.window_id, train_bundle.feature_columns)
        progress.step("fit")
        _fit_model(model, train_bundle, valid_bundle, context)
        _capture_prediction_weights(model, dataset, window, progress)
        if config.diagnostics.enabled:
            progress.step("diagnostics")
            paths.extend(model.write_diagnostics(context))
        progress.step("save")
        model.save(path)
        save_manifest(path, config, window, dataset)
        paths.append(path)
        del model, train_bundle, valid_bundle
        _release_accelerator_memory()
    if window_ids is None:
        paths.extend(_aggregate_diagnostics(config))
    dataset.close()
    progress.done()
    return paths


@column_discovery_scope()
def predict_config(config: MlAlphaConfig) -> list[Path]:
    _ensure_factor_config(config)
    cls = _model_class(config.model.class_path)
    workflow = getattr(cls, "run_factor_workflow", None)
    if callable(workflow):
        return workflow(config, train=False, predict=True)
    if config.dates.predict is None:
        return []
    if callable(getattr(cls, "prepare_prediction", None)):
        from yq_ml_alpha.pipelines.grouped_predict import predict_many_configs
        return predict_many_configs([config])
    calendar = TradingCalendar.for_config(config)
    dataset = DatasetBuilder(config)
    writer = _new_writer(config)
    written: list[Path] = []
    metadata_path = write_factor_metadata(config)
    if metadata_path is not None:
        written.append(metadata_path)
    model_class = _model_class(config.model.class_path)
    windows = build_windows(config, calendar)
    all_predict_dates = _predict_dates(config, calendar)
    progress = _Progress("ml-alpha factor predict", len(windows))
    for idx, window in enumerate(windows, start=1):
        progress.window(idx, window)
        path = window_artifact_path(config.model.artifact_dir, window.window_id)
        progress.step("load_model")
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
        progress.step("cleanup")
        del model
        _release_accelerator_memory()
    progress.step("ensure_output_column")
    written.extend(writer.ensure_output_column(all_predict_dates))
    dataset.close()
    progress.done()
    return written


def _window_with_predict_dates(window: TrainingWindow, predict_dates: list[int]) -> TrainingWindow:
    return TrainingWindow(
        window_id=window.window_id,
        train_dates=window.train_dates,
        valid_dates=window.valid_dates,
        predict_dates=predict_dates,
    )


def _metadata_config_paths(config_paths: list[str | Path] | None, config_dir: str | Path | None) -> list[Path]:
    if config_paths:
        return [Path(path) for path in config_paths]
    if config_dir is None:
        from yq_ml_alpha.factor_registry import factor_registry
        return [entry.config for entry in factor_registry().values()]
    root = Path(config_dir)
    paths = sorted(data_io.glob(root, "*.toml"))
    if not paths:
        raise FileNotFoundError(f"no factor TOML files found under {root}")
    return paths


def _project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _new_writer(config: MlAlphaConfig) -> DailyWideWriter:
    if config.output.asset != "stock" or config.output.frequency != "daily":
        raise ValueError("factor output currently supports asset='stock' and frequency='daily'")
    return DailyWideWriter(
        config.output.root,
        config.output.id,
        layout="standard",
        asset=config.output.asset,
        frequency=config.output.frequency,
        base_root=config.output.base_root,
        file_suffix="_ml",
    )


def _load_factor_config(config_path: str | Path, *, allow_deprecated: bool = False) -> MlAlphaConfig:
    config = load_config(config_path)
    _ensure_factor_config(config, allow_deprecated=allow_deprecated)
    return config


def _ensure_factor_config(config: MlAlphaConfig, *, allow_deprecated: bool = False) -> None:
    if "deprecated" in config.tags and not allow_deprecated:
        raise ValueError(f"deprecated factor cannot be generated: {config.factor_id}")
    if config.output.kind != "factor" or config.factor_id is None:
        raise ValueError("factor pipeline requires factor_id and output.kind='factor'")
    if config.output.id != config.factor_id:
        raise ValueError("factor pipeline requires output.id to match factor_id")
    if config.run_id.startswith("mdl_") or config.alpha_id.startswith("mdl_"):
        raise ValueError("factor pipeline must not use mdl_* run_id or alpha_id")
    if config.factor_id.startswith("e2e_fct_"):
        raise ValueError("factor pipeline requires semantic factor_id, not e2e_fct_*")
