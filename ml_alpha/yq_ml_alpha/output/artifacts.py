from __future__ import annotations
from yq_ml_alpha.output import artifact_io as data_io

from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import os
from yq_ml_alpha.output import artifact_io


def window_artifact_path(artifact_dir: str | Path, window_id: str) -> Path:
    path = Path(artifact_dir) / window_id / "model.pkl"
    artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
    return path


def artifact_identity(config, window, dataset, *, future_sector_ic=None) -> dict:
    label_identity = asdict(config.label)
    if config.label.neutralize == "none":
        label_identity.pop("neutralize")
    # Keep existing single-label model fingerprints unchanged.
    if not config.label.auxiliary:
        label_identity.pop("auxiliary", None)
    filters = asdict(config.filters)
    if not config.filters.exclude_new_listings:
        filters.pop("exclude_new_listings")
    if not filters.pop("future_liquidity_enabled"):
        filters.pop("future_pool_id")
    else:
        filters["future_liquidity_enabled"] = True
    preprocess = asdict(config.preprocess)
    if not preprocess.pop("future_sector_ic_align"):
        preprocess.pop("future_sector_ic_summary_root")
        preprocess.pop("future_sector_map")
    else:
        preprocess["future_sector_ic_align"] = True
    feature_config_identity = getattr(dataset.feature_provider, "feature_config_identity", None)
    identity = {
        "pipeline_version": 3,
        "training_information_cutoff": window.training_cutoff_date,
        "label_maturity_policy": "label_end_at_or_before_training_close",
        "model": {"class": config.model.class_path, "params": config.model.params, "search": config.model.search},
        "features": feature_config_identity() if callable(feature_config_identity) else asdict(config.features),
        "feature_columns": list(dataset.feature_provider.feature_columns),
        "preprocess": preprocess,
        "label": label_identity,
        "filters": filters,
        "universe": asdict(config.universe),
        "data_root": artifact_io.identity_path(config.data_root),
        "data_version": config.data_version,
        "train_dates": window.train_dates,
        "valid_dates": window.valid_dates,
    }
    if config.train_sector is not None:
        identity["train_sector"] = config.train_sector
        identity["sector_products"] = sorted(
            symbol for symbol, name in dataset.sectors.items() if name == config.train_sector
        )
    if config.preprocess.future_sector_ic_align:
        if future_sector_ic is None:
            raise ValueError("missing fitted futures sector IC directions")
        identity["future_sector_ic"] = future_sector_ic
    if getattr(window, "label_date_splits", None) is not None:
        identity["label_date_splits"] = window.label_date_splits
    if config.calendar_exchange != "SSE":
        identity["calendar_exchange"] = config.calendar_exchange
    if getattr(window, "activation_date", None) is not None:
        identity["prediction_activation"] = {
            "policy": config.train_scheme.prediction_activation,
            "training_cutoff_date": window.training_cutoff_date,
            "activation_date": window.activation_date,
        }
    auxiliary = config.features.params.get("supervision_lookahead_days", 0)
    if auxiliary:
        identity["auxiliary_supervision"] = {
            "lookahead_days": auxiliary,
            "policy": "max_label_and_auxiliary_horizon_at_training_close_and_split",
        }
    if config.train_scheme.validation_unit == "rows":
        identity["validation_split"] = {
            "unit": "rows", "ratio": config.train_scheme.validation_ratio,
            "sort_columns": ["trade_date", "ts_code"],
            "boundary": "floor(total_rows * (1 - ratio))",
            "after": "filters_and_missing_label_removal",
        }
    dataset_identity = getattr(dataset.feature_provider, "dataset_identity", None)
    if callable(dataset_identity):
        identity["derived_dataset"] = dataset_identity()
    return artifact_io.identity_values(identity)


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def _without_history_runtime_options(identity: dict) -> dict:
    features = identity["features"]
    params = {key: value for key, value in features["params"].items()
              if key not in {"memory_budget_mb", "future_memory_budget_mb", "max_cache_sessions",
                             "max_cache_days", "cache_days", "history_read_workers", "history_prefetch_mb",
                             "reuse_daily_tensor_sessions"}}
    # Legacy multi-frequency checkpoints also stored the cache policy per panel.
    if features.get("type") == "multi_bar_panel" and "panels" in params:
        params["panels"] = {
            name: {key: value for key, value in panel.items() if key != "max_cache_sessions"}
            for name, panel in params["panels"].items()
        }
    return {**identity, "features": {**features, "params": params}}


def save_manifest(path: Path, config, window, dataset) -> None:
    identity = artifact_identity(config, window, dataset,
                                 future_sector_ic=getattr(dataset, "future_sector_ic", None))
    payload = {"identity": identity, "fingerprint": hashlib.sha256(_canonical(identity).encode()).hexdigest()}
    row_split = getattr(dataset, "row_split_info", None)
    if config.train_scheme.validation_unit == "rows" and row_split and row_split["window_id"] == window.window_id:
        payload["row_split"] = row_split
    destination = path.with_suffix(".manifest.json")
    if artifact_io.backend(destination):
        artifact_io.write_text(destination, _canonical(payload), encoding="utf-8")
        return
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    data_io.write_text(temporary, _canonical(payload), encoding="utf-8")
    data_io.replace(temporary, destination)


def validate_manifest(path: Path, config, window, dataset) -> None:
    manifest = path.with_suffix(".manifest.json")
    if not artifact_io.exists(path) or not artifact_io.exists(manifest):
        raise ValueError(f"missing model/manifest; retrain before resume or predict: {path}")
    payload = json.loads(artifact_io.read_text(manifest, encoding="utf-8"))
    saved = payload.get("identity")
    sector_ic = saved.get("future_sector_ic") if isinstance(saved, dict) else None
    select_columns = getattr(dataset.feature_provider, "select_checkpoint_columns", None)
    if select_columns is not None and isinstance(saved, dict):
        if payload.get("fingerprint") != hashlib.sha256(_canonical(saved).encode()).hexdigest():
            raise ValueError(f"invalid model manifest fingerprint: {path}")
        select_columns(saved.get("feature_columns"))
    identity = artifact_identity(config, window, dataset, future_sector_ic=sector_ic)
    expected = hashlib.sha256(_canonical(identity).encode()).hexdigest()
    if payload.get("fingerprint") != expected:
        # History loading options do not change the input schema of an existing checkpoint.
        if not (isinstance(saved, dict)
                and isinstance(saved.get("features"), dict)
                and isinstance(saved["features"].get("params"), dict)
                and payload.get("fingerprint") == hashlib.sha256(_canonical(saved).encode()).hexdigest()
                and _canonical(_without_history_runtime_options(saved)) ==
                    _canonical(_without_history_runtime_options(identity))):
            raise ValueError(f"model config/features/data version changed; retrain: {path}")
    if config.preprocess.future_sector_ic_align:
        dataset.future_sector_ic = sector_ic
