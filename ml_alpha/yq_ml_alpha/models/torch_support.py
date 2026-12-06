"""Torch runtime helpers, diagnostics and shared model state."""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from yq_ml_alpha.models.base import AlphaModel, ModelContext
from yq_ml_alpha.output.diagnostics import diagnostic_options as _diagnostics
from yq_ml_alpha.output.diagnostics import write_training_diagnostics


def _torch_modules():
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - depends on optional local package
        raise ImportError("PyTorch alpha models require installing the optional torch package") from exc
    return torch, nn


def _release_torch_memory(torch) -> None:
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        return


def _device(torch, value: str):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _set_seed(torch, seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cpu_state_dict(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


class TorchAlphaModel(AlphaModel):
    """Model state and diagnostics shared by PyTorch estimators."""

    def __init__(self) -> None:
        self.model = None
        self.input_dim: int | None = None
        self.params: dict[str, Any] = {}
        self.loss_history: list[dict[str, Any]] = []
        self.model_info: dict[str, Any] = {}

    def write_diagnostics(self, context: ModelContext) -> list[Path]:
        return write_training_diagnostics(
            context, loss_history=self.loss_history, model_info=self.model_info,
        )
