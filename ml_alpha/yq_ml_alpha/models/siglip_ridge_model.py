"""Frozen image embeddings with an industry-relative Ridge readout."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.features.siglip_embeddings import SiglipEmbeddingProvider
from yq_ml_alpha.features.neutralization import industry_return_percentile
from yq_ml_alpha.models.regularized_linear_training import _RegularizedLinearAlphaModel


class SiglipRidgeModel(_RegularizedLinearAlphaModel):
    prediction_replay_safe = True
    prediction_inputs_readonly = True
    prediction_cpu_parallel = True
    estimator_name = "Ridge"

    @staticmethod
    def make_feature_provider(config):
        return SiglipEmbeddingProvider(config)

    def fit(self, train_data, valid_data, context):
        def target(frame):
            values = industry_return_percentile(frame, frame[context.label_column], context.data_root)
            keep = np.isfinite(values.to_numpy())
            return frame.loc[keep].assign(**{context.label_column: values.loc[keep]})

        training, validation = target(train_data), target(valid_data)
        if training.empty or validation.empty:
            raise ValueError("SigLIP Ridge needs training and validation labels with valid SW L1 membership")
        super().fit(training, validation, context)
