"""Changjiang five-day ensemble of independent intraday TCNs, with Loss4."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.features.tcn_minute_sequence import MINUTE_COLUMNS, TCNMinuteHistory, TCNMinuteSequenceProvider
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.training_losses import rank_return_targets, unit_centered


class _MinuteWindowTensor:
    """Stock-row indexing over cached daily bars, with no expanded dataset."""

    def __init__(self, bundle, params):
        source = bundle.tensor_source
        expected = (params["sessions"], params["bars_per_session"])
        if not isinstance(source, TCNMinuteHistory) or (source.length, source.bars_per_session) != expected:
            raise ValueError("minute TCN requires matching five-session minute histories")
        self.source = source
        self.dates = bundle.frame.trade_date.to_numpy()
        self.symbols = bundle.frame.ts_code.to_numpy()
        self.shape = (len(bundle.frame), params["sequence_length"], params["input_size"])
        self.ndim = len(self.shape)

    def __getitem__(self, rows):
        dates = self.dates[rows]
        unique_dates = np.unique(dates)
        if len(unique_dates) == 1:
            values = self.source.get(int(unique_dates[0]), self.symbols[rows])
            return values.reshape(-1, *self.shape[1:])
        output = np.empty((len(rows), *self.shape[1:]), dtype=np.float32)
        for date in unique_dates:
            selected = dates == date
            values = self.source.get(int(date), self.symbols[rows[selected]])
            output[selected] = values.reshape(-1, *self.shape[1:])
        return output


class RawBarTCN1mAlphaModel(BarPanelAlphaModel):
    @classmethod
    def make_feature_provider(cls, config):
        if config.features.type == "tcn_minute_sequence":
            return TCNMinuteSequenceProvider(config)
        return None

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        for key in ("sessions", "bars_per_session", "kernel_size", "dilation_base"):
            params[key] = int(params[key])
        if (params["sessions"], params["bars_per_session"], params["input_size"]) != (5, 240, len(MINUTE_COLUMNS)):
            raise ValueError("minute TCN requires five 240-minute sessions of six inputs")
        if params["sequence_length"] != params["sessions"] * params["bars_per_session"]:
            raise ValueError("minute TCN sequence_length must match sessions times bars_per_session")
        if (params["num_layers"], params["kernel_size"], params["dilation_base"]) != (5, 3, 3):
            raise ValueError("minute TCN requires five residual blocks with kernel 3 and dilation base 3")
        if min(params["hidden_size"], params["batch_size"], params["epochs"], params["patience"]) < 1:
            raise ValueError("minute TCN width, batch size, epochs and patience must be positive")
        if not 0 <= params["dropout"] < 1:
            raise ValueError("minute TCN dropout must be in [0, 1)")
        return params

    def _build_regressor(self, nn):
        import torch
        from torch.nn.functional import pad
        from torch.nn.utils.parametrizations import weight_norm

        params = self.params
        width = params["hidden_size"]
        kernel = params["kernel_size"]
        dilations = [params["dilation_base"] ** layer for layer in range(params["num_layers"])]
        steps = params["bars_per_session"]
        # Work backwards from the last step. Ignore intermediate positions
        # that cannot contribute to it, while preserving causal zero-padding.
        spans = []
        needed = 1
        for dilation in reversed(dilations):
            padding = (kernel - 1) * dilation
            spans.append((min(steps, needed + padding), needed))
            needed = min(steps, needed + 2 * padding)
        spans.reverse()

        class ResidualBlock(nn.Module):
            def __init__(self, inputs, dilation, lengths):
                super().__init__()
                self.padding = (kernel - 1) * dilation
                self.first_length, self.last_length = lengths
                self.first = weight_norm(nn.Conv1d(inputs, width, kernel, dilation=dilation))
                self.second = weight_norm(nn.Conv1d(width, width, kernel, dilation=dilation))
                self.skip = nn.Identity() if inputs == width else nn.Conv1d(inputs, width, 1)
                self.dropout = nn.Dropout(params["dropout"])

            def convolve(self, values, convolution, length):
                size = length + self.padding
                values = values[..., -size:]
                if values.shape[-1] < size:
                    values = pad(values, (size - values.shape[-1], 0))
                return self.dropout(convolution(values).relu())

            def forward(self, values):
                hidden = self.convolve(values, self.first, self.first_length)
                hidden = self.convolve(hidden, self.second, self.last_length)
                return hidden + self.skip(values[..., -self.last_length:])

        class IntradayBranch(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.Sequential(*[
                    ResidualBlock(params["input_size"] if level == 0 else width, dilation, spans[level])
                    for level, dilation in enumerate(dilations)
                ])
                self.head = nn.Linear(width, 1)

            def forward(self, bars):
                hidden = self.blocks(bars.transpose(1, 2))
                return self.head(hidden[:, :, -1]).squeeze(1)

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.branches = nn.ModuleList(IntradayBranch() for _ in range(params["sessions"]))

            def components(self, values, *, replay=False):
                days = values.reshape(len(values), params["sessions"], steps, params["input_size"])
                if replay:
                    from torch.utils.checkpoint import checkpoint

                    return torch.stack([
                        checkpoint(branch, days[:, i], use_reentrant=False)
                        for i, branch in enumerate(self.branches)
                    ], dim=1)
                return torch.stack([branch(days[:, i]) for i, branch in enumerate(self.branches)], dim=1)

            def forward(self, values):
                return self.components(values).mean(dim=1)

        return Network()

    @staticmethod
    def _loss(torch, components, target):
        keep = torch.isfinite(target)
        if not bool(keep.all()):
            components, target = components[keep], target[keep]
        if len(target) < 2:
            return None
        truth = unit_centered(target)
        branch_ic = (unit_centered(components).T @ truth).mean()
        ensemble_ic = unit_centered(components.mean(dim=1)) @ truth
        loss = -branch_ic - ensemble_ic
        if not bool(torch.isfinite(loss)):
            raise ValueError("minute TCN produced nonfinite Loss4")
        return loss

    def _backward_batch(self, torch, inputs, target):
        width = self.params["batch_size"]
        if len(inputs) <= width:
            components = self.model.components(inputs)
        else:
            components = torch.cat([self.model.components(chunk, replay=True) for chunk in inputs.split(width)])
        loss = self._loss(torch, components, target)
        if loss is not None:
            loss.backward()
        return loss

    def fit_bundle(self, train_bundle, valid_bundle, context):
        params = self._normalize_params(context.model_params)
        train = rank_return_targets(train_bundle.frame, context.label_column)
        valid = rank_return_targets(valid_bundle.frame, context.label_column)
        fit_bar_panel(
            self, train, valid, context,
            train_tensor=_MinuteWindowTensor(train_bundle, params),
            valid_tensor=_MinuteWindowTensor(valid_bundle, params),
            validation_loss=self._loss, validation_forward=lambda model: model.components,
            train_full_date=True, require_valid_loss=True, loss_name="loss4_negative_branch_and_ensemble_pearson_ic",
            train_loss_log_key="rawbar_tcn_1m_train_loss",
            missing_loss_error="minute TCN requires finite training and validation objectives",
        )
        self.model_info.update(sessions=params["sessions"], bars_per_session=params["bars_per_session"],
                               receptive_field=485, label_transform="date_cross_section_percentile_rank",
                               prediction="equal_weight_intraday_branch_mean")

    def predict_bundle(self, bundle, context):
        return self._predict_tensor(bundle.frame, _MinuteWindowTensor(bundle, self.params), context)
