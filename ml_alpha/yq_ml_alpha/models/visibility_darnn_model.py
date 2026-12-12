"""Full-market visibility-node DA-RNN with cross-asset attention."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.data.tensor_storage import ChunkedTensor
from yq_ml_alpha.features.visibility_graph import COLUMNS, NODE_FEATURES, VisibilityNodeProvider, role_dimensions
from yq_ml_alpha.models.bar_panel_model import normalize_bar_params
from yq_ml_alpha.models.cross_section_bar_model import CrossSectionBarAlphaModel
from yq_ml_alpha.models.torch_support import _device, _torch_modules


def _representatives(tensor, dimensions, batch_size, rng):
    """Uniformly sample one training occurrence per role, keeping its whole graph."""
    length = dimensions[0]
    best = np.full(np.prod(dimensions), np.inf)
    chosen = np.full(len(best), -1, dtype=np.int64)
    # The shared data loader keeps dates in separate arrays. Scan each in
    # place and gather only the selected stock/channel pairs at the end.
    offset = 0
    for day in tensor.chunks if isinstance(tensor, ChunkedTensor) else (tensor,):
        graphs = day.reshape(-1, length, len(NODE_FEATURES))
        for start in range(0, len(graphs), batch_size):
            roles = graphs[start:start + batch_size, :, 1].astype(np.int32).ravel()
            draws = rng.random(len(roles))
            np.minimum.at(best, roles, draws)
            selected = np.flatnonzero(draws == best[roles])
            chosen[roles[selected]] = offset + start + selected // length
        offset += len(graphs)
    vocabulary = np.flatnonzero(chosen >= 0)
    if not len(vocabulary):
        raise ValueError("no training graphs for structural embeddings")
    rows, channels = np.divmod(np.unique(chosen[vocabulary]), len(COLUMNS))
    representatives = tensor[rows][np.arange(len(rows)), channels]
    codes = representatives[..., 0].astype(np.int32)
    edges = ((codes[..., None] >> np.arange(length)) & 1).astype(np.uint8)
    tokens = np.searchsorted(vocabulary, representatives[..., 1].astype(np.int32))
    return edges, tokens, vocabulary


def _degree_dtw(a, b, costs):
    """Batched DTW on descending degree sequences padded with trailing zeros."""
    n, m = np.count_nonzero(a, axis=1), np.count_nonzero(b, axis=1)
    distances = np.empty(len(a))
    infinity = np.full(len(a), np.inf)
    previous = [np.zeros(len(a))] + [infinity] * m.max()
    for i in range(n.max()):
        current = [infinity]
        for j in range(m.max()):
            best = np.minimum(np.minimum(current[-1], previous[j]), previous[j + 1])
            value = costs[a[:, i], b[:, j]] + best
            current.append(value)
            done = (n == i + 1) & (m == j + 1)
            distances[done] = value[done]
        previous = current
    return distances


def _walk_layers(edges):
    """Build struc2vec horizontal CDFs and upward weights through each diameter."""
    count, length, _ = edges.shape
    left, right = np.triu_indices(length, 1)
    degree = edges.sum(axis=2, dtype=np.int32)
    values = np.maximum(1, np.arange(length))
    costs = np.maximum.outer(values, values) / np.minimum.outer(values, values) - 1
    distance = np.zeros((count, len(left)))
    shell = np.broadcast_to(np.eye(length, dtype=bool), edges.shape)
    visited = shell.copy()
    levels, ascent = [], []
    while shell.any():
        rings = np.sort(np.where(shell, degree[:, None, :], 0), axis=2)[..., ::-1]
        present = rings[..., 0] > 0
        g, pair = np.nonzero(present[:, left] & present[:, right])
        if not len(g):
            break
        i, j = left[pair], right[pair]
        distance[g, pair] += _degree_dtw(rings[g, i], rings[g, j], costs)
        weights = np.zeros(edges.shape)
        weights[g, i, j] = weights[g, j, i] = np.exp(-distance[g, pair])
        mean = weights.sum(axis=(1, 2)) / (length * (length - 1))
        strong = (weights > mean[:, None, None]).sum(axis=2)
        total = weights.sum(axis=2, keepdims=True)
        ascent.append(np.where(total[..., 0] > 0, np.log(np.e + strong), 0))
        cdf = np.cumsum(weights / np.where(total > 0, total, 1), axis=2)
        cdf[..., -1] = 1.0
        levels.append(cdf)
        shell = ((shell.astype(np.uint8) @ edges) > 0) & ~visited
        visited |= shell
    up = np.stack(ascent)
    up[:-1] *= up[1:] > 0
    up[-1] = 0
    return np.stack(levels), up


def _walk_counts(edges, tokens, params, rng):
    """A vertical step changes resolution; only horizontal moves emit a token."""
    cdf, up = _walk_layers(edges)
    size = int(tokens.max()) + 1
    shape = (*tokens.shape, params["walks_per_node"])
    graph = np.arange(len(edges))[:, None, None]
    node = np.broadcast_to(np.arange(shape[1])[None, :, None], shape).copy()
    level = np.zeros_like(node)
    path = [tokens[graph, node]]
    counts = np.zeros(size * size, dtype=np.int64)
    for _ in range(1, params["walk_length"]):
        # Draw a geometric number of between-layer moves before each token.
        changes = rng.geometric(params["horizontal_probability"], size=shape) - 1
        for _ in range(changes.max()):
            moving = changes > 0
            weight = up[level, graph, node]
            higher = rng.random(shape) * (weight + (level > 0)) < weight
            level += np.where(moving, np.where(higher, 1, -(level > 0).astype(int)), 0)
            changes -= 1
        node = (rng.random(shape)[..., None] >= cdf[level, graph, node]).sum(axis=-1)
        current = tokens[graph, node]
        for prior in path[-params["context_window"]:]:
            counts += np.bincount((prior * size + current).ravel(), minlength=len(counts))
        path.append(current)
    counts = counts.reshape(size, size)
    return counts + counts.T


def _fit_roles(tensor, params):
    """Pretrain one shared Skip-Gram space on training graphs without labels."""
    torch, _ = _torch_modules()
    from scipy.spatial import cKDTree

    dimensions = role_dimensions(params["sequence_length"])
    rng = np.random.default_rng(params["seed"])
    edges, tokens, observed = _representatives(
        tensor, dimensions, params["batch_size"] * len(COLUMNS), rng,
    )
    counts = _walk_counts(edges, tokens, params, rng)
    device = _device(torch, params["device"])
    mass = torch.as_tensor(counts / counts.sum(), dtype=torch.float32, device=device)
    shape = (len(observed), params["node_width"])
    generator = torch.Generator().manual_seed(params["seed"])
    center = (torch.randn(shape, generator=generator) / np.sqrt(shape[1])).to(device).requires_grad_()
    context = torch.zeros_like(center, requires_grad=True)
    optimizer = torch.optim.Adam([center, context], lr=params["skipgram_lr"])
    for _ in range(params["skipgram_epochs"]):
        optimizer.zero_grad(set_to_none=True)
        loss = -(mass * (center @ context.T).log_softmax(dim=1)).sum()
        loss.backward()
        optimizer.step()
    # Extend the vocabulary once. No new embeddings are fitted on validation
    # or inference graphs, even when a new structural role appears.
    all_ids = np.arange(np.prod(dimensions))
    coordinates = np.stack(np.unravel_index(all_ids, dimensions), axis=1)
    nearest = cKDTree(coordinates[observed]).query(coordinates)[1]
    return center.detach().cpu()[nearest], len(observed), len(edges)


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
        dimensions = ("node_width", "attention_width", "query_block_size", "walks_per_node",
                      "walk_length", "context_window", "skipgram_epochs")
        for key in dimensions:
            params[key] = int(raw[key])
        params["attention_checkpointing"] = raw.get("attention_checkpointing", params["gradient_checkpointing"])
        if not isinstance(params["attention_checkpointing"], bool):
            raise ValueError("visibility DA-RNN attention_checkpointing must be boolean")
        if (params["sequence_length"] != 20 or params["context_window"] >= params["walk_length"]
                or not 0 < params["horizontal_probability"] <= 1 or params["skipgram_lr"] <= 0
                or params["input_size"] != len(COLUMNS) * len(NODE_FEATURES)
                or min(params[key] for key in (*dimensions, "hidden_size", "batch_size", "epochs")) <= 0):
            raise ValueError("invalid visibility DA-RNN dimensions")
        return params

    def _fit(self, train_data, valid_data, context, *, train_tensor, valid_tensor):
        params = self._normalize_params(context.model_params)
        self._role_table, roles, graphs = _fit_roles(train_tensor, params)
        try:
            super()._fit(train_data, valid_data, context, train_tensor=train_tensor, valid_tensor=valid_tensor)
        finally:
            del self._role_table
        self.model_info.update(structure_roles=roles, representative_graphs=graphs)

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
                self.node_encoder = nn.Embedding(int(np.prod(role_dimensions(length))), nodes)
                self.node_encoder.requires_grad_(False)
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
                embedding = self.node_encoder(series[..., 1].long())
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
                    h, c = self.decoder(torch.cat((series[:, step, 2:], context), dim=1), (h, c))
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

        network = Network()
        if hasattr(self, "_role_table"):
            network.node_encoder.weight.copy_(self._role_table)
        return network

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
