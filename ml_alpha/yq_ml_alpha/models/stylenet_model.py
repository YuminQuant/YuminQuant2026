"""StyleNet with implicit style portfolios and cross-sectional return forecasts."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.models.bar_panel_model import (
    BarPanelAlphaModel, _bar_tensor_batch, _date_groups, normalize_bar_params,
)
from yq_ml_alpha.models.rawbar_training import (
    _fit_panel_stats, _normalize_panel, _prepare_panel, _register_panel_stats,
)
from yq_ml_alpha.models.torch_support import (
    _cpu_state_dict, _device, _diagnostics, _release_torch_memory, _set_seed, _torch_modules,
)


class StyleNetAlphaModel(BarPanelAlphaModel):
    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        for key in ("style_count", "head_width"):
            params[key] = int(raw[key])
        for key in ("panel_clip_sigma", "style_loss_weight"):
            params[key] = float(raw[key])
            if not np.isfinite(params[key]) or params[key] <= 0:
                raise ValueError(f"StyleNet requires positive finite {key}")
        if (params["input_size"] != 6 or params["hidden_size"] < 2
                or min(params["style_count"], params["head_width"], params["batch_size"], params["epochs"]) <= 0):
            raise ValueError("StyleNet requires six RawBar inputs and valid network and batch widths")
        return params

    def _build_regressor(self, nn, stats=None):
        import torch
        from torch.nn import functional as F

        params = self.params
        width, styles = params["hidden_size"], params["style_count"]

        def head(outputs):
            return nn.Sequential(nn.Linear(width, params["head_width"]), nn.ReLU(),
                                 nn.Linear(params["head_width"], outputs))

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                _register_panel_stats(self, stats)
                self.encoder = nn.GRU(
                    params["input_size"], width, num_layers=params["num_layers"], batch_first=True,
                    dropout=params["dropout"] if params["num_layers"] > 1 else 0.0,
                )
                self.alpha_head = head(1)
                self.exposure_head = head(styles)
                self.portfolio_head = head(styles)
                self.key = nn.Linear(width, width, bias=False)
                self.value = nn.Linear(width, width, bias=False)
                self.style_vectors = nn.Parameter(torch.empty(styles, width))
                nn.init.xavier_uniform_(self.style_vectors)
                self.return_head = head(1)

            def encode(self, blocks, device, *, normalized=False):
                encoded = []
                for block in blocks:
                    values = block.to(device)
                    if not normalized:
                        values = _normalize_panel(torch, self, values)
                    encoded.append(self.encoder(values)[1][-1])
                return encoded[0] if len(encoded) == 1 else torch.cat(encoded)

            def stock_terms(self, hidden):
                return self.alpha_head(hidden).squeeze(-1), self.exposure_head(hidden)

            def realized_returns(self, labeled_hidden, target):
                weights = self.portfolio_head(labeled_hidden).relu()
                total = weights.sum(dim=0)
                denominator = torch.where(total > 0, total, torch.ones_like(total))
                return (weights.T @ target) / denominator

            def forecast_returns(self, hidden):
                # Pearson similarities between each style vector and stock key.
                keys = self.key(hidden)
                keys = F.normalize(keys - keys.mean(dim=1, keepdim=True), dim=1)
                styles = self.style_vectors
                queries = F.normalize(styles - styles.mean(dim=1, keepdim=True), dim=1)
                pooled = (queries @ keys.T) @ self.value(hidden)
                return self.return_head(pooled).squeeze(-1)

            def forward(self, hidden):
                alpha, exposures = self.stock_terms(hidden)
                return alpha + exposures @ self.forecast_returns(hidden)

        return Network()

    def _prepare_split(self, torch, frame, tensor, context, stats):
        groups = {}
        supervision = []
        row_index = frame.index.to_numpy()
        labels = frame[context.label_column].to_numpy(dtype=np.float64, na_value=np.nan)
        for date, positions in frame.groupby("trade_date", sort=True).indices.items():
            target = labels[positions]
            observed = np.flatnonzero(np.isfinite(target))
            values = target[observed]
            if len(values) < 2:
                continue
            scale = values.std()
            if scale == 0:
                continue
            groups[date] = row_index[positions]
            target = ((values - values.mean()) / scale).astype(np.float32)
            supervision.append((torch.from_numpy(observed), torch.from_numpy(target)))
        if not groups:
            raise ValueError("StyleNet requires cross-sections with usable return labels in both splits")
        prepared = _prepare_panel(frame, context.feature_columns, self.params, tensor,
                                  stats, date_groups=groups)
        blocks = iter(prepared.chunks)
        batch_size = self.params["batch_size"]
        return [
            (tuple(torch.from_numpy(next(blocks)) for _ in range(0, len(rows), batch_size)), *targets)
            for rows, targets in zip(groups.values(), supervision)
        ]

    def _epoch(self, torch, sections, device, order, optimizer=None):
        training = optimizer is not None
        self.model.train(training)
        totals = torch.zeros(3, device=device)
        with torch.set_grad_enabled(training):
            for index in order:
                blocks, observed, target = sections[index]
                observed, target = observed.to(device), target.to(device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                hidden = self.model.encode(blocks, device, normalized=True)
                labeled = hidden.index_select(0, observed)
                alpha, exposures = self.model.stock_terms(labeled)
                realized = self.model.realized_returns(labeled, target)
                forecast = self.model.forecast_returns(hidden)
                stock_mse = (alpha + exposures @ realized - target).square().mean()
                # The second objective supervises the predictor. The portfolio
                # head learns through the stock reconstruction objective.
                style_mse = (forecast - realized.detach()).square().mean()
                if training:
                    (stock_mse + self.params["style_loss_weight"] * style_mse).backward()
                    optimizer.step()
                totals[:2] += torch.stack((stock_mse.detach(), style_mse.detach()))
                if not training:
                    totals[2] += (alpha + exposures @ forecast - target).square().mean()
        return (totals / len(sections)).tolist()

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        if train_data.empty or valid_data.empty or context.model_search:
            raise ValueError("StyleNet requires training and validation dates and fixed parameters")
        torch, nn = _torch_modules()
        params = self.params = self._normalize_params(context.model_params)
        stats = _fit_panel_stats(train_data, context.feature_columns, params, train_tensor)
        train = self._prepare_split(torch, train_data, train_tensor, context, stats)
        valid = self._prepare_split(torch, valid_data, valid_tensor, context, stats)
        diagnostics = _diagnostics(context)
        _set_seed(torch, params["seed"])
        device = _device(torch, params["device"])
        self.model = self._build_regressor(nn, stats).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
        self.loss_history = []
        best_loss, best_epoch, stale = float("inf"), 0, 0
        best_state = None
        started = perf_counter()
        for epoch in range(1, params["epochs"] + 1):
            order = np.random.default_rng(params["seed"] + epoch).permutation(len(train))
            train_stock, train_style, _ = self._epoch(torch, train, device, order, optimizer)
            valid_stock, valid_style, predict_mse = self._epoch(torch, valid, device, range(len(valid)))
            if not np.isfinite([train_stock, train_style, valid_stock, valid_style, predict_mse]).all():
                raise ValueError(f"Nonfinite StyleNet metrics at epoch {epoch}")
            improved = predict_mse < best_loss
            if improved:
                best_loss, best_epoch, stale = predict_mse, epoch, 0
                best_state = _cpu_state_dict(self.model)
            else:
                stale += 1
            self.loss_history.append(dict(
                window_id=context.artifact_dir.name, epoch=epoch, train_stock_mse=train_stock,
                train_style_mse=train_style, valid_stock_mse=valid_stock, valid_style_mse=valid_style,
                valid_predict_mse=predict_mse, best_loss=best_loss, is_best=improved,
                stale_epochs=stale, elapsed_seconds=perf_counter() - started,
            ))
            if diagnostics["enabled"] and diagnostics["print_epoch"]:
                print(f"stylenet window={context.artifact_dir.name} epoch={epoch} "
                      f"train_stock_mse={train_stock:.6g} train_style_mse={train_style:.6g} "
                      f"valid_stock_mse={valid_stock:.6g} valid_style_mse={valid_style:.6g} "
                      f"valid_predict_mse={predict_mse:.6g} patience={stale}/{params['patience']}", flush=True)
            if params["patience"] > 0 and stale >= params["patience"]:
                break
        self.model.load_state_dict(best_state)
        self.model.to("cpu").eval()
        _release_torch_memory(torch)
        self.model_info = dict(window_id=context.artifact_dir.name, epochs_run=len(self.loss_history),
                               best_epoch=best_epoch, best_valid_predict_mse=best_loss,
                               train_dates=len(train), valid_dates=len(valid),
                               style_count=params["style_count"], device=str(device))

    def predict(self, data, context):
        return self._predict_tensor(data, None, context)

    def _predict_tensor(self, data, tensor, context):
        if self.model is None:
            raise RuntimeError("StyleNet is not fitted")
        torch, _ = _torch_modules()
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        scores = pd.Series(index=data.index, dtype=np.float32)
        batch_size = self.params["batch_size"]
        try:
            with torch.inference_mode():
                for rows in _date_groups(data).values():
                    blocks = (
                        torch.from_numpy(_bar_tensor_batch(data, context.feature_columns,
                                                          rows[start:start + batch_size], self.params, tensor))
                        for start in range(0, len(rows), batch_size)
                    )
                    scores.loc[rows] = self.model(self.model.encode(blocks, device)).cpu().numpy()
            return scores
        finally:
            if not getattr(self, "_prediction_active", False):
                self.model.to("cpu")
                _release_torch_memory(torch)
