"""Changjiang Securities' 64-output causal TCN for daily bars."""
from __future__ import annotations

import math

import numpy as np

from yq_ml_alpha.features.tcn_daily_panel import TCNDailyPanelProvider
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel


class RawBarTCNAlphaModel(BarPanelAlphaModel):
    @classmethod
    def make_feature_provider(cls, config):
        features = config.features
        if features.type != "bar_panel" or config.materialize.tensor_storage != "memory":
            raise ValueError("daily TCN requires a memory-backed bar panel")
        return TCNDailyPanelProvider(features.root, features.columns, features.params)

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        for key in ("kernel_size", "dilation_base", "factor_count"):
            params[key] = int(params[key])
        for key in ("ensemble_ic_weight", "correlation_weight"):
            params[key] = float(params[key])
            if not math.isfinite(params[key]) or params[key] < 0:
                raise ValueError(f"daily TCN {key} must be finite and nonnegative")
        if (params["sequence_length"], params["input_size"], params["factor_count"]) != (63, 7, 64):
            raise ValueError("daily TCN requires 63 sessions, seven inputs and 64 factor outputs")
        if (params["num_layers"], params["kernel_size"], params["dilation_base"]) != (5, 2, 2):
            raise ValueError("daily TCN requires five residual blocks with kernel 2 and dilation base 2")
        if min(params["hidden_size"], params["batch_size"], params["epochs"], params["patience"]) < 1:
            raise ValueError("daily TCN width, batch size, epochs and patience must be positive")
        if not 0 <= params["dropout"] < 1:
            raise ValueError("daily TCN dropout must be in [0, 1)")
        return params

    def _build_regressor(self, nn):
        params = self.params
        width = params["hidden_size"]
        kernel = params["kernel_size"]

        class ResidualBlock(nn.Module):
            def __init__(self, inputs, dilation):
                super().__init__()
                self.trim = 2 * (kernel - 1) * dilation
                self.conv = nn.Sequential(
                    nn.utils.weight_norm(nn.Conv1d(inputs, width, kernel, dilation=dilation)),
                    nn.ReLU(), nn.Dropout(params["dropout"]),
                    nn.utils.weight_norm(nn.Conv1d(width, width, kernel, dilation=dilation)),
                    nn.ReLU(), nn.Dropout(params["dropout"]),
                )
                self.skip = nn.Identity() if inputs == width else nn.Conv1d(inputs, width, 1)

            def forward(self, values):
                # The complete receptive field is present. Valid convolution
                # drops only early states that cannot reach the final step.
                return self.conv(values) + self.skip(values[:, :, self.trim:])

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.Sequential(*[
                    ResidualBlock(params["input_size"] if level == 0 else width,
                                  params["dilation_base"] ** level)
                    for level in range(params["num_layers"])
                ])
                self.head = nn.Linear(width, params["factor_count"])

            def components(self, inputs):
                hidden = self.blocks(inputs.transpose(1, 2))
                return self.head(hidden[:, :, -1])

            def forward(self, inputs):
                return self.components(inputs).mean(dim=1)

        return Network()

    def _loss(self, torch, components, target):
        observed = torch.isfinite(target)
        if not bool(observed.all()):
            components, target = components[observed], target[observed]
        if len(target) < 2:
            return None

        def unit_centered(values):
            centered = values - values.mean(dim=0, keepdim=True)
            norm = centered.square().sum(dim=0, keepdim=True).clamp_min(1e-12).sqrt()
            return centered / norm

        target_unit = unit_centered(target)
        factor_unit = unit_centered(components)
        individual_ic = (factor_unit.T @ target_unit).mean()
        ensemble_ic = unit_centered(components.mean(dim=1)) @ target_unit
        redundancy = (factor_unit.T @ factor_unit).square().mean()
        loss = (-individual_ic - self.params["ensemble_ic_weight"] * ensemble_ic
                + self.params["correlation_weight"] * redundancy)
        if not bool(torch.isfinite(loss)):
            raise ValueError("daily TCN produced a nonfinite objective")
        return loss

    def _backward_batch(self, torch, inputs, target):
        batch_size = self.params["batch_size"]
        if len(inputs) <= batch_size:
            components = self.model.components(inputs)
        else:
            # Keep the correlation loss on the entire date while bounding
            # activation memory. Checkpoint preserves dropout RNG on replay.
            from torch.utils.checkpoint import checkpoint

            components = torch.cat([
                checkpoint(self.model.components, chunk, use_reentrant=False)
                for chunk in inputs.split(batch_size)
            ])
        loss = self._loss(torch, components, target)
        if loss is not None:
            loss.backward()
        return loss

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        def rank_targets(frame):
            if frame.empty:
                raise ValueError("daily TCN requires separate nonempty train and validation splits")
            labels = frame[context.label_column]
            groups = labels.where(np.isfinite(labels)).groupby(frame.trade_date, sort=False)
            ranks = groups.rank(method="average", pct=True).where(groups.transform("nunique").gt(1))
            if not ranks.notna().any():
                raise ValueError("daily TCN requires variable finite returns in each split")
            return frame.assign(**{context.label_column: ranks.astype("float32")})

        fit_bar_panel(
            self, rank_targets(train_data), rank_targets(valid_data), context,
            train_tensor=train_tensor, valid_tensor=valid_tensor,
            validation_loss=self._loss, validation_forward=lambda model: model.components,
            train_full_date=True, require_valid_loss=True,
            loss_name="individual_and_ensemble_negative_pearson_ic_plus_squared_factor_correlation",
            train_loss_log_key="rawbar_tcn_train_loss",
            missing_loss_error="daily TCN requires finite training and validation objectives",
        )
        self.model_info.update(
            factor_count=self.params["factor_count"], receptive_field=self.params["sequence_length"],
            ensemble_ic_weight=self.params["ensemble_ic_weight"],
            correlation_weight=self.params["correlation_weight"],
            label_transform="date_cross_section_percentile_rank",
            prediction="equal_weight_component_mean",
        )
