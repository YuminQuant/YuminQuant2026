"""Train-fitted MAD clipping and relative bar scaling for date-wise sequence models."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.data.tensor_storage import ChunkedTensor
from yq_ml_alpha.features.market_bar_normalization import fit_market_bar_normalization, normalize_market_bars
from yq_ml_alpha.models.cross_section_bar_model import CrossSectionBarAlphaModel


class RelativeBarICModel(CrossSectionBarAlphaModel):
    """Prepare fixed normalized snapshots before training the stock encoder."""

    def _normalize_params(self, raw):
        params = super()._normalize_params(raw)
        for key in ("base_factors", "ffn_multiplier"):
            params[key] = int(params[key])
        for key in ("grad_clip", "mad_multiple"):
            params[key] = float(params[key])
            if not np.isfinite(params[key]) or params[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        params["scale_denominators"] = [int(index) for index in params["scale_denominators"]]
        if (len(params["scale_denominators"]) != params["input_size"]
                or any(index < -1 or index >= params["input_size"] for index in params["scale_denominators"])):
            raise ValueError("scale_denominators must specify one final-step column or -1 per input")
        if any(params[key] < 1 for key in ("batch_size", "base_factors", "hidden_size", "ffn_multiplier", "epochs")):
            raise ValueError("invalid relative bar model dimensions")
        if not isinstance(params["gradient_checkpointing"], bool):
            raise ValueError("gradient_checkpointing must be a boolean")
        return params

    def _prepare_labels(self, frame, context):
        observed = frame[context.label_column].where(np.isfinite(frame[context.label_column]))
        dates = frame["trade_date"]
        ranks = observed.groupby(dates).rank(method="average")
        by_date = ranks.groupby(dates)
        mean, std = by_date.transform("mean"), by_date.transform("std", ddof=0)
        return ((ranks - mean) / std.where(std > 0)).to_numpy(dtype="float32", na_value=np.nan)

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        params = self._normalize_params(context.model_params)
        if train_data.empty or valid_data.empty:
            raise ValueError("relative bar networks require non-empty train and validation panels")
        self.normalization, prepared = fit_market_bar_normalization(
            _chunks(train_tensor), params["mad_multiple"], params["scale_denominators"],
        )
        valid = self._prepare_tensor(valid_tensor, params)
        super()._fit(train_data, valid_data, context, train_tensor=_wrap(prepared), valid_tensor=valid)
        self.model_info["label_transform"] = "average_rank_then_zscore_per_date"
        self.model_info["input_transform"] = "train_mad_clip_final_step_ratio_train_zscore"

    def _predict_tensor(self, data, tensor, context, *, with_components=False):
        if self.model is None:
            raise RuntimeError("model is not fitted")
        prepared = self._prepare_tensor(tensor, self.params)
        return super()._predict_tensor(data, prepared, context, with_components=with_components)

    def _prepare_tensor(self, tensor, params):
        return _wrap([normalize_market_bars(values, self.normalization, params["scale_denominators"])
                      for values in _chunks(tensor)])

    def checkpoint(self, *, include_diagnostics=True):
        return {
            **super().checkpoint(include_diagnostics=include_diagnostics),
            "input_normalization": [value.tolist() for value in self.normalization],
        }

    @classmethod
    def from_checkpoint(cls, checkpoint):
        model = super().from_checkpoint(checkpoint)
        model.normalization = tuple(np.asarray(value, dtype=np.float32) for value in checkpoint["input_normalization"])
        return model


def _chunks(tensor):
    return tensor.chunks if isinstance(tensor, ChunkedTensor) else (tensor,)


def _wrap(chunks):
    return chunks[0] if len(chunks) == 1 else ChunkedTensor(chunks)
