"""Training-only MAD and z-score fitting for adjusted daily bar histories."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.data.tensor_storage import ChunkedTensor
from yq_ml_alpha.features.market_bar_normalization import fit_market_bar_normalization, normalize_market_bars
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, normalize_bar_params, _negative_ic_loss
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.torch_support import _device, _release_torch_memory, _torch_modules


class PreparedRawBarAlphaModel(BarPanelAlphaModel):
    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        params["mad_multiple"] = float(raw["mad_multiple"])
        if not np.isfinite(params["mad_multiple"]) or params["mad_multiple"] <= 0 or params["batch_size"] <= 1:
            raise ValueError("raw-bar MAD multiple must be positive and batch_size must exceed one")
        return params

    @staticmethod
    def _windows(bundle, frame, params):
        source = bundle.tensor_source
        if frame.empty:
            return
        if source.length != params["sequence_length"] or len(source.columns) != params["input_size"]:
            raise ValueError("raw-bar sequence history does not match the model dimensions")
        with source.prefetch_targets(frame.trade_date.unique().tolist()):
            for date, section in frame.groupby("trade_date", sort=False):
                yield section.index, source.get(int(date), section.ts_code.to_numpy())

    def fit_bundle(self, train_bundle, valid_bundle, context):
        params = self._normalize_params(context.model_params)
        started = perf_counter()
        train_frame = train_bundle.frame.sort_values("trade_date", kind="stable", ignore_index=True)
        valid_frame = valid_bundle.frame.sort_values("trade_date", kind="stable", ignore_index=True)
        train = [values for _, values in self._windows(train_bundle, train_frame, params)]
        if not train:
            raise ValueError("raw-bar training has no eligible windows")
        denominators = tuple(range(params["input_size"]))
        stats, train = fit_market_bar_normalization(train, params["mad_multiple"], denominators, copy=False)
        valid = [normalize_market_bars(values, stats, denominators, copy=False)
                 for _, values in self._windows(valid_bundle, valid_frame, params)]
        prepared_train = ChunkedTensor(train)
        prepared_valid = ChunkedTensor(valid) if valid else None
        if context.diagnostics.get("enabled"):
            memory = prepared_train.nbytes + (prepared_valid.nbytes if prepared_valid is not None else 0)
            print(f"raw-bar prepared train_dates={len(train)} valid_dates={len(valid)} "
                  f"memory_mib={memory / 2**20:.1f} elapsed_s={perf_counter() - started:.2f}", flush=True)
        self._fit(train_frame, valid_frame, context, train_tensor=prepared_train, valid_tensor=prepared_valid)
        self.params["panel_normalization"] = [values.tolist() for values in stats]

    def fit(self, train_data, valid_data, context):
        raise ValueError("prepared raw-bar training requires daily sequence bundles")

    def _training_loss(self, torch, inputs, target):
        return _negative_ic_loss(torch, self._forward_chunks(torch, inputs, self.model), target)

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        fit_bar_panel(
            self, train_data, valid_data, context, train_tensor=train_tensor, valid_tensor=valid_tensor,
            validation_loss=_negative_ic_loss, loss_name="negative_datewise_pearson_ic",
            train_loss_log_key="train_negative_ic", missing_loss_error="No usable daily raw-bar IC",
            require_valid_loss=True, prepared_inputs=True, train_full_date=True,
        )

    def predict(self, data, context):
        raise ValueError("prepared raw-bar prediction requires daily sequence bundles")

    def _forward_chunks(self, torch, inputs, forward):
        batch = self.params["batch_size"]
        if len(inputs) <= batch:
            return forward(inputs)
        return torch.cat([forward(chunk) for chunk in inputs.split(batch)], dim=0)

    def predict_bundle(self, bundle, context):
        if self.model is None:
            raise RuntimeError("model is not fitted")
        torch, _ = _torch_modules()
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        stats = [np.asarray(values, dtype=np.float32) for values in self.params["panel_normalization"]]
        denominators = tuple(range(self.params["input_size"]))
        result = pd.Series(index=bundle.frame.index, dtype=np.float32)
        try:
            with torch.no_grad():
                for rows, values in self._windows(bundle, bundle.frame, self.params):
                    normalize_market_bars(values, stats, denominators, copy=False)
                    batch = self.params["batch_size"]
                    scores = [self.model(torch.from_numpy(values[start:start + batch]).to(device)).cpu()
                              for start in range(0, len(values), batch)]
                    result.loc[rows] = torch.cat(scores).numpy()
            return result
        finally:
            if not getattr(self, "_prediction_active", False):
                self.model.to("cpu")
                _release_torch_memory(torch)
