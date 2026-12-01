"""Huachuang daily GRU with liquidity GroupDRO or style-correlation penalties."""
from contextlib import closing

import numpy as np
import pandas as pd

from yq_ml_alpha.config import _project_path
from yq_ml_alpha.features.ai_hi_style import BarraStyleSource, read_citic_membership
from yq_ml_alpha.features.neutralization import industry_size_residual
from yq_ml_alpha.models.bar_panel_model import _negative_ic_loss
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.prepared_rawbar_training import PreparedRawBarAlphaModel


class AIHIStyleGRUAlphaModel(PreparedRawBarAlphaModel):
    def _normalize_params(self, raw):
        params = super()._normalize_params(raw)
        params["objective"] = str(raw["objective"])
        for key in ("conv_kernel", "conv_stride", "mlp_size", "liquidity_groups"):
            params[key] = int(raw[key])
        for key in ("group_update_rate", "group_min_weight", "style_threshold", "style_penalty"):
            params[key] = float(raw[key])
        if params["objective"] not in {"dro", "const"}:
            raise ValueError("unknown AI+HI style GRU objective")
        if not 1 <= params["conv_kernel"] <= params["sequence_length"] or params["conv_stride"] < 1:
            raise ValueError("AI+HI style GRU requires valid convolution dimensions")
        if (params["liquidity_groups"] < 2
                or not 0 <= params["group_min_weight"] <= 1 / params["liquidity_groups"]):
            raise ValueError("invalid liquidity group weight floor")
        return params

    def _build_regressor(self, nn):
        params = self.params

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(params["input_size"], params["hidden_size"],
                                      params["conv_kernel"], stride=params["conv_stride"])
                self.gru = nn.GRU(params["hidden_size"], params["hidden_size"], batch_first=True,
                                  num_layers=params["num_layers"])
                self.head = nn.Sequential(nn.Linear(params["hidden_size"], params["mlp_size"]),
                                          nn.ReLU(), nn.Linear(params["mlp_size"], 1))

            def forward(self, x):
                embedded = self.conv(x.transpose(1, 2)).transpose(1, 2)
                return self.head(self.gru(embedded)[0][:, -1]).squeeze(1)

        return Network()

    def _training_loss(self, torch, inputs, target):
        predictions = self._forward_chunks(torch, inputs, self.model)
        returns = target[:, 0]
        if self.params["objective"] == "const":
            loss = _negative_ic_loss(torch, predictions, returns)
            if loss is None:
                return None
            penalties = []
            for exposure in target[:, 1:].unbind(dim=1):
                correlation = _negative_ic_loss(torch, predictions, exposure)
                if correlation is not None:
                    penalties.append((correlation.abs() - self.params["style_threshold"]).relu())
            if penalties:
                loss = loss + self.params["style_penalty"] * torch.stack(penalties).mean()
            return loss

        n_groups = self.params["liquidity_groups"]
        losses = [_negative_ic_loss(torch, predictions.masked_fill(target[:, 1] != group, torch.nan),
                                    returns) for group in range(n_groups)]
        active = [group for group, loss in enumerate(losses) if loss is not None]
        if not active:
            return None
        losses = torch.stack([losses[group] for group in active])
        if self._log_group_weights is None:
            self._log_group_weights = predictions.new_zeros(n_groups)
        with torch.no_grad():
            self._log_group_weights[active] += self.params["group_update_rate"] * losses.detach()
            self._log_group_weights -= self._log_group_weights.max()
            floor = self.params["group_min_weight"]
            weights = self._log_group_weights.softmax(dim=0) * (1 - floor * n_groups) + floor
            weights = weights[active]
            weights /= weights.sum()
        return weights @ losses

    @staticmethod
    def _targets(frame, context, params, styles, industry, *, training):
        names = ["LIQUIDITY", "Residual_Volatility"] if params["objective"] == "const" else ["liquidity_group"]
        result = np.full((len(frame), 1 + len(names)), np.nan, dtype=np.float32)
        with styles.prefetch(frame.trade_date.unique().tolist()):
            for date, rows in frame.groupby("trade_date", sort=False).indices.items():
                section = frame.iloc[rows]
                symbols = section.ts_code.to_numpy()
                day = styles.day(date).reindex(symbols)
                returns = section[context.label_column].to_numpy(dtype=np.float32, na_value=np.nan)
                residual = industry_size_residual(returns, day.SIZE.to_numpy(), industry.indices(symbols, date))
                result[rows, 0] = pd.Series(residual).rank(pct=True).to_numpy(dtype=np.float32)
                if not training:
                    continue
                if params["objective"] == "const":
                    result[rows, 1:] = day[names].to_numpy(dtype=np.float32)
                else:
                    liquidity = day.LIQUIDITY.to_numpy()
                    observed = np.flatnonzero(np.isfinite(liquidity) & np.isfinite(residual))
                    sorted_rows = observed[np.argsort(liquidity[observed], kind="stable")]
                    for group, members in enumerate(np.array_split(sorted_rows, params["liquidity_groups"])):
                        result[rows[members], 1] = group
        names = ["neutralized_return_rank", *names]
        return frame.assign(**dict(zip(names, result.T))), names

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        params = self._normalize_params(context.model_params)
        columns = ["SIZE", "LIQUIDITY"]
        if params["objective"] == "const":
            columns.append("Residual_Volatility")
        industry = read_citic_membership(_project_path(params["industry_path"]))
        with closing(BarraStyleSource(_project_path(params["barra_root"]), columns)) as styles:
            train_data, targets = self._targets(train_data, context, params, styles, industry, training=True)
            valid_data, _ = self._targets(valid_data, context, params, styles, industry, training=False)
        self._log_group_weights = None
        try:
            fit_bar_panel(
                self, train_data, valid_data, context, train_tensor=train_tensor, valid_tensor=valid_tensor,
                validation_loss=lambda torch, pred, target: _negative_ic_loss(torch, pred, target[:, 0]),
                loss_name=params["objective"], train_loss_log_key="train_loss",
                missing_loss_error="No finite AI+HI style GRU validation IC", require_valid_loss=True,
                target_columns=targets, train_full_date=True, prepared_inputs=True,
            )
        finally:
            del self._log_group_weights
