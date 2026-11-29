"""Window-local graph inputs whose edges do not depend on model weights."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class SectionGraphCache:
    """Cache prepared graphs for a date and the exact ordered node list."""

    def __init__(self):
        self._sections = {}

    def get(self, date, symbols, prepare):
        nodes = tuple(symbols)
        if date not in self._sections or self._sections[date][0] != nodes:
            self._sections[date] = nodes, prepare(date, nodes)
        return self._sections[date][1]


@dataclass(frozen=True)
class BinaryIncidence:
    stocks: torch.Tensor
    groups: torch.Tensor
    count: int
    node_scale: torch.Tensor
    group_degree: torch.Tensor

    def to(self, device):
        if self.stocks.device == device:
            return self
        return BinaryIncidence(self.stocks.to(device), self.groups.to(device), self.count,
                               self.node_scale.to(device), self.group_degree.to(device))

    def subset(self, selected):
        """Keep historical edges for the selected stocks and renormalize their degrees."""
        import torch

        mapping = self.stocks.new_full((len(self.node_scale),), -1)
        mapping[selected] = torch.arange(len(selected), device=mapping.device)
        local = mapping[self.stocks]
        keep = local >= 0
        return binary_incidence(local[keep], self.groups[keep], self.count, len(selected), self.node_scale.dtype)


def binary_incidence(stocks, groups, count, node_count, dtype):
    import torch

    node_scale = torch.bincount(stocks, minlength=node_count).clamp_min_(1).to(dtype).rsqrt()
    group_degree = torch.bincount(groups, minlength=count).clamp_min_(1).to(dtype)
    return BinaryIncidence(stocks, groups, count, node_scale, group_degree)


def normalized_csr(offsets, columns, dtype):
    """Prepare D^-1/2 A D^-1/2 from a binary symmetric CSR graph."""
    import torch

    degree = offsets.diff()
    scale = degree.clamp_min(1).to(dtype).rsqrt()
    values = torch.repeat_interleave(scale, degree.long(), output_size=len(columns)) * scale[columns.long()]
    size = len(degree)
    return torch.sparse_csr_tensor(offsets, columns, values, size=(size, size))
