"""Common output format for model training diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from yq_ml_alpha.output import artifact_io


def diagnostic_options(context) -> dict[str, bool]:
    raw = context.diagnostics or {}
    enabled = bool(raw.get("enabled", False))
    return {
        "enabled": enabled,
        "print_epoch": enabled and bool(raw.get("print_epoch", False)),
        "write_loss_history": enabled and bool(raw.get("write_loss_history", False)),
        "write_model_info": enabled and bool(raw.get("write_model_info", False)),
    }


def write_training_diagnostics(context, *, loss_history, model_info) -> list[Path]:
    options = diagnostic_options(context)
    if not options["enabled"]:
        return []
    artifact_io.mkdir(context.artifact_dir, parents=True, exist_ok=True)
    written = []
    if options["write_loss_history"] and loss_history:
        path = context.artifact_dir / "loss_history.parquet"
        artifact_io.write_parquet(pd.DataFrame(loss_history), path, index=False)
        written.append(path)
    if options["write_model_info"] and model_info:
        path = context.artifact_dir / "model_info.json"
        with artifact_io.open_file(path, "w", encoding="utf-8") as file:
            json.dump(model_info, file, ensure_ascii=False, indent=2)
        written.append(path)
    return written
