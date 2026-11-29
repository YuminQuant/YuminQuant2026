"""Single-score temporal convolution over Changjiang-style chip statistics."""
from __future__ import annotations

from yq_ml_alpha.features.chip_dist_panel import CHIP_DIST_COLUMNS, ChipDistPanelProvider
from yq_ml_alpha.models.bar_panel_model import BarPanelAlphaModel, _negative_ic_loss, normalize_bar_params
from yq_ml_alpha.models.bar_training import fit_bar_panel


class ChipDistTCNAlphaModel(BarPanelAlphaModel):
    @classmethod
    def make_feature_provider(cls, config):
        if config.features.type != "bar_panel" or config.materialize.tensor_storage != "memory":
            raise ValueError("chip distribution TCN requires memory-backed bar tensors")
        return ChipDistPanelProvider(config)

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        for key in ("kernel_size", "dilation_base"):
            params[key] = int(params[key])
        if (params["sequence_length"], params["input_size"]) != (20, len(CHIP_DIST_COLUMNS)):
            raise ValueError("chip distribution TCN requires 20 steps and 30 statistics")
        if (params["num_layers"], params["kernel_size"], params["dilation_base"]) != (4, 2, 2):
            raise ValueError("chip distribution TCN requires four blocks, kernel 2 and dilation base 2")
        if min(params["hidden_size"], params["batch_size"], params["epochs"], params["patience"]) < 1:
            raise ValueError("chip distribution TCN width, batch size, epochs and patience must be positive")
        if not 0 <= params["dropout"] < 1:
            raise ValueError("chip distribution TCN dropout must be in [0, 1)")
        return params

    def _build_regressor(self, nn):
        from torch.nn.functional import pad
        from torch.nn.utils.parametrizations import weight_norm

        params = self.params
        width = params["hidden_size"]
        kernel = params["kernel_size"]

        class ResidualBlock(nn.Module):
            def __init__(self, input_size, dilation):
                super().__init__()
                self.left = (kernel - 1) * dilation
                self.first = weight_norm(nn.Conv1d(input_size, width, kernel, dilation=dilation))
                self.second = weight_norm(nn.Conv1d(width, width, kernel, dilation=dilation))
                self.skip = nn.Identity() if input_size == width else nn.Conv1d(input_size, width, 1)
                self.dropout = nn.Dropout(params["dropout"])

            def forward(self, inputs):
                values = self.dropout(self.first(pad(inputs, (self.left, 0))).relu())
                values = self.dropout(self.second(pad(values, (self.left, 0))).relu())
                return values + self.skip(inputs)

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.Sequential(*[
                    ResidualBlock(params["input_size"] if level == 0 else width,
                                  params["dilation_base"] ** level)
                    for level in range(params["num_layers"])
                ])
                self.head = nn.Linear(width, 1)

            def forward(self, inputs):
                return self.head(self.blocks(inputs.transpose(1, 2))[:, :, -1]).squeeze(1)

        return Network()

    def _backward_batch(self, torch, inputs, target):
        scores = torch.cat([self.model(chunk) for chunk in inputs.split(self.params["batch_size"])])
        loss = _negative_ic_loss(torch, scores, target)
        if loss is not None:
            loss.backward()
        return loss

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        fit_bar_panel(
            self, train_data, valid_data, context,
            train_tensor=train_tensor, valid_tensor=valid_tensor,
            validation_loss=_negative_ic_loss, train_full_date=True, require_valid_loss=True,
            loss_name="negative_datewise_pearson_ic",
            train_loss_log_key="chip_dist_tcn_train_loss",
            missing_loss_error="chip distribution TCN requires finite training and validation IC",
        )
