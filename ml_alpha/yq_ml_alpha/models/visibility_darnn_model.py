"""Full-market visibility-node DA-RNN with cross-asset attention."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.features.visibility_graph import COLUMNS, NODE_FEATURES, VisibilityNodeProvider
from yq_ml_alpha.models.bar_panel_model import normalize_bar_params
from yq_ml_alpha.models.cross_section_bar_model import CrossSectionBarAlphaModel


class VisibilityDARNNAlphaModel(CrossSectionBarAlphaModel):
    validation_loss_name = "full_date_upside_binary_cross_entropy"

    @staticmethod
    def make_feature_provider(config):
        length = config.features.params["lookback_sessions"]
        if length != 20 or config.model.params.get("sequence_length") != length:
            raise ValueError("visibility DA-RNN requires a matching 20-session graph and encoder")
        return VisibilityNodeProvider(config)

    def _normalize_params(self, raw):
        params = normalize_bar_params(raw)
        dimensions = ("node_width", "attention_width", "query_block_size")
        for key in dimensions:
            params[key] = int(raw[key])
        params["attention_checkpointing"] = raw.get("attention_checkpointing", params["gradient_checkpointing"])
        if not isinstance(params["attention_checkpointing"], bool):
            raise ValueError("visibility DA-RNN attention_checkpointing must be boolean")
        if (params["sequence_length"] != 20
                or params["input_size"] != len(COLUMNS) * len(NODE_FEATURES)
                or min(params[key] for key in (*dimensions, "hidden_size", "batch_size", "epochs")) <= 0):
            raise ValueError("invalid visibility DA-RNN dimensions")
        return params

    def _input_shape(self):
        return len(COLUMNS), self.params["sequence_length"], len(NODE_FEATURES)

    def _gather_host_rows(self, frame, tensor, rows, context):
        values = np.array(tensor[rows], dtype=np.float32, order="C", copy=True)
        if not np.isfinite(values).all():
            raise ValueError("visibility DA-RNN requires finite node features")
        return values

    def _build_regressor(self, nn):
        import torch
        from torch.nn.functional import scaled_dot_product_attention
        from torch.utils.checkpoint import checkpoint

        params = self.params
        length = params["sequence_length"]
        width, nodes, attention = (params[key] for key in ("hidden_size", "node_width", "attention_width"))

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.node_encoder = nn.Sequential(nn.Linear(3, nodes), nn.GELU(), nn.Linear(nodes, nodes))
                self.feature_key = nn.Linear(length, attention, bias=False)
                self.encoder_query = nn.Linear(2 * width, attention)
                self.input_attention = nn.Linear(attention, 1, bias=False)
                self.encoder = nn.LSTMCell(nodes, width)
                self.temporal_key = nn.Linear(width, attention, bias=False)
                self.decoder_query = nn.Linear(2 * width, attention)
                self.temporal_attention = nn.Linear(attention, 1, bias=False)
                self.decoder = nn.LSTMCell(width + 2, width)
                self.qkv = nn.Linear(width, 3 * width, bias=False)
                self.output = nn.Linear(width, 1)

            def encode(self, values):
                # Six channels share weights and run as independent series until fusion.
                series = values.flatten(0, 1)
                embedding = self.node_encoder(series[..., :3])
                feature_key = self.feature_key(embedding.transpose(1, 2))
                zero = values.new_zeros((len(series), width))
                h = c = zero
                states = []
                for step in range(length):
                    query = self.encoder_query(torch.cat((h, c), dim=1))
                    weights = self.input_attention(torch.tanh(feature_key + query[:, None])).squeeze(-1)
                    h, c = self.encoder(embedding[:, step] * weights.softmax(dim=1), (h, c))
                    states.append(h)
                history = torch.stack(states, dim=1)
                temporal_key = self.temporal_key(history)
                h = c = zero
                for step in range(length):
                    query = self.decoder_query(torch.cat((h, c), dim=1))
                    weights = self.temporal_attention(torch.tanh(temporal_key + query[:, None])).transpose(1, 2)
                    context = torch.bmm(weights.softmax(dim=-1), history).squeeze(1)
                    h, c = self.decoder(torch.cat((series[:, step, 3:], context), dim=1), (h, c))
                return h.reshape(len(values), len(COLUMNS), width).sum(dim=1)

            def forward_encoded(self, encoded):
                query, keys, values = (x[None, None].contiguous() for x in self.qkv(encoded).chunk(3, dim=1))

                def mix(block, keys, values):
                    return scaled_dot_product_attention(block, keys, values, scale=1.0)

                recompute = self.training and params["attention_checkpointing"]
                pooled = [
                    checkpoint(mix, block, keys, values, use_reentrant=False)
                    if recompute else mix(block, keys, values)
                    for block in query.split(params["query_block_size"], dim=2)
                ]
                return self.output(torch.cat(pooled, dim=2)[0, 0]).squeeze(-1)

        return Network()

    def _prepare_labels(self, frame, context):
        returns = super()._prepare_labels(frame, context)
        return np.where(np.isfinite(returns), returns > 0, np.nan).astype(np.float32)

    def _training_loss_encoded(self, torch, encoded, target):
        return self._validation_loss(torch, self.model.forward_encoded(encoded), target)

    def _validation_loss(self, torch, score, target):
        valid = torch.isfinite(target)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            score, torch.where(valid, target, 0.0), reduction="none",
        )
        return torch.where(valid, loss, 0.0).sum() / valid.sum().clamp_min(1)

    def _prediction_scores(self, values):
        return values.sigmoid()
