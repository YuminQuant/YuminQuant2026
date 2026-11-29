"""Unit-edge-weight, symmetric hypergraph propagation without an N x N matrix."""
from __future__ import annotations

from yq_ml_alpha.data.graph_inputs import BinaryIncidence, binary_incidence


def propagate_hypergraph(x, incidence):
    """D_v^-1/2 H D_e^-1 H.T D_v^-1/2 X for fixed sparse or learned dense incidence."""
    if isinstance(incidence, tuple):
        incidence = binary_incidence(*incidence, len(x), x.dtype)
    if isinstance(incidence, BinaryIncidence):
        stocks, edges, count = incidence.stocks, incidence.groups, incidence.count
        if count == 0 or stocks.numel() == 0:
            return x * 0
        inv_node = incidence.node_scale
        messages = x.new_zeros((count, x.shape[1])).index_add(
            0, edges, (x * inv_node[:, None])[stocks])
        messages = messages / incidence.group_degree[:, None]
        return x.new_zeros(x.shape).index_add(0, stocks, messages[edges]) * inv_node[:, None]
    node_degree = incidence.sum(dim=1).clamp_min(1e-8)
    edge_degree = incidence.sum(dim=0).clamp_min(1e-8)
    inv_node = node_degree.rsqrt()
    messages = incidence.T @ (x * inv_node[:, None])
    return (incidence @ (messages / edge_degree[:, None])) * inv_node[:, None]
