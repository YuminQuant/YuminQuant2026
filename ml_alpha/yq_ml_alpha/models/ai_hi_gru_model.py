"""Huachuang AI+HI return IC, path classification and two-stage GRU."""
import numpy as np

from yq_ml_alpha.models.bar_panel_model import _negative_ic_loss
from yq_ml_alpha.models.bar_training import fit_bar_panel
from yq_ml_alpha.models.prepared_rawbar_training import PreparedRawBarAlphaModel


class AIHIGRUAlphaModel(PreparedRawBarAlphaModel):
    def fit_bundle(self, train_bundle, valid_bundle, context):
        if context.model_params["objective"] != "ic":
            label = self._barrier_label(context)
            for bundle in (train_bundle, valid_bundle):
                classes = bundle.frame.get(label)
                if classes is None or not classes.notna().any():
                    raise ValueError(f"GRU classification requires {label} in the label store")
                observed = classes.dropna().to_numpy()
                if not np.isin(observed, (0, 1, 2)).all():
                    raise ValueError(f"{label} must contain 0, 1 or 2")
        super().fit_bundle(train_bundle, valid_bundle, context)

    @staticmethod
    def _barrier_label(context):
        labels = [label for label in context.label_columns if label != context.label_column]
        if len(labels) != 1:
            raise ValueError("GRU classification requires one auxiliary barrier label")
        return labels[0]

    def _normalize_params(self, raw):
        params = super()._normalize_params(raw)
        params["objective"] = str(raw["objective"])
        params["base_factors"] = int(raw["base_factors"])
        params["ic_warmup_epochs"] = int(raw["ic_warmup_epochs"])
        if params["objective"] not in {"ic", "classification", "two_stage"}:
            raise ValueError("unknown AI+HI GRU objective")
        if params["base_factors"] < 1 or params["hidden_size"] < 1:
            raise ValueError("AI+HI GRU widths must be positive")
        if params["objective"] == "two_stage" and not 0 < params["ic_warmup_epochs"] < params["epochs"]:
            raise ValueError("AI+HI two-stage GRU needs at least one epoch in each stage")
        return params

    def _build_regressor(self, nn):
        params = self.params

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.mode = params["objective"]
                self.gru = nn.GRU(params["input_size"], params["hidden_size"], batch_first=True,
                                  num_layers=params["num_layers"])
                self.normalization = nn.BatchNorm1d(params["hidden_size"])
                if self.mode != "classification":
                    self.regression = nn.Linear(params["hidden_size"], params["base_factors"])
                if self.mode != "ic":
                    self.classification = nn.Linear(params["hidden_size"], 3)

            def recurrent_state(self, x):
                return self.gru(x)[0][:, -1]

            def encode(self, x):
                return self.normalization(self.recurrent_state(x))

            def return_score(self, state):
                return self.regression(state).mean(dim=1)

            def forward(self, x):
                state = self.encode(x)
                if self.mode == "ic":
                    return self.return_score(state)
                probabilities = self.classification(state).softmax(dim=1)
                class_score = probabilities[:, 2] - probabilities[:, 0]
                if self.mode == "two_stage":
                    return (class_score + self.return_score(state)) / 2
                return class_score

        return Network()

    @staticmethod
    def _classification_loss(torch, logits, target):
        valid = torch.isfinite(target)
        if not valid.any():
            return None
        return torch.nn.functional.cross_entropy(logits[valid], target[valid].long())

    def _training_loss(self, torch, inputs, target):
        state = self.model.normalization(self._forward_chunks(torch, inputs, self.model.recurrent_state))
        if self._classification_stage:
            return self._classification_loss(torch, self.model.classification(state), target[:, -1])
        returns = target if target.ndim == 1 else target[:, 0]
        return _negative_ic_loss(torch, self.model.return_score(state), returns)

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        params = self._normalize_params(context.model_params)
        mode = params["objective"]
        warmup = params["ic_warmup_epochs"] if mode == "two_stage" else 0
        targets = context.label_column if mode == "ic" else [context.label_column, self._barrier_label(context)]

        def start_epoch(epoch):
            self._classification_stage = mode == "classification" or (mode == "two_stage" and epoch > warmup)

        def valid_forward(model):
            if mode == "classification":
                return lambda inputs: model.classification(model.encode(inputs))
            if mode == "two_stage" and not self._classification_stage:
                return lambda inputs: model.return_score(model.encode(inputs))
            return model

        def validation_loss(torch, prediction, target):
            if mode == "classification":
                return self._classification_loss(torch, prediction, target[:, 1])
            return _negative_ic_loss(torch, prediction, target if mode == "ic" else target[:, 0])

        try:
            fit_bar_panel(
                self, train_data, valid_data, context, train_tensor=train_tensor, valid_tensor=valid_tensor,
                validation_forward=valid_forward, validation_loss=validation_loss,
                loss_name=mode, train_loss_log_key="train_loss",
                missing_loss_error="No finite AI+HI GRU validation loss", require_valid_loss=True,
                start_epoch=start_epoch, first_selection_epoch=warmup + 1, target_columns=targets,
                train_full_date=True, prepared_inputs=True,
            )
        finally:
            self.__dict__.pop("_classification_stage", None)
