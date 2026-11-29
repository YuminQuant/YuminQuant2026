"""Sparse stock/group incidence; weighted stock pairs are never stored densely."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from yq_ml_alpha.data.graph_inputs import SectionGraphCache
from yq_ml_alpha.data.stores import daily_path
from yq_ml_alpha.output import artifact_io as data_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables

if TYPE_CHECKING:
    import torch


RELATIONS = ("industry", "fund", "analyst")
VERSION = "stock_relations_v1"


class StockRelations:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = None
        self._graphs = SectionGraphCache()

    def identity(self):
        if self.manifest is None:
            path = self.root / "manifest.json"
            if not data_io.exists(path):
                raise FileNotFoundError(f"Missing stock relations: {path}; run derive-stock-relations")
            manifest = json.loads(data_io.read_text(path, encoding="utf-8"))
            if manifest.get("version") != VERSION or tuple(manifest.get("relations", [])) != RELATIONS:
                raise ValueError("stock relation dataset version/schema mismatch")
            self.manifest = manifest
        return self.manifest

    def _prepare(self, date, symbols):
        self.identity()
        path = daily_path(self.root, date)
        try:
            with transient_parquet_tables():
                frame = data_io.read_parquet(path, columns=["trade_date", "relation", "group_id", "ts_code"])
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing stock relations for {date}: {path}") from error
        if (frame.isna().any().any() or not frame.trade_date.eq(date).all()
                or frame.duplicated(["relation", "group_id", "ts_code"]).any()
                or not set(frame.relation).issubset(RELATIONS)):
            raise ValueError(f"invalid stock relation memberships: {path}")
        return build_relations(frame, symbols, "cpu")

    def load(self, date, symbols, device):
        return tuple(graph.to(device) for graph in self._graphs.get(date, symbols, self._prepare))


def build_relations(frame, symbols, device):
    return _graphs(_relation_indices(frame, symbols), len(symbols), device)


def _relation_indices(frame, symbols):
    if len(set(symbols)) != len(symbols):
        raise ValueError("duplicate graph nodes")
    positions = {symbol: i for i, symbol in enumerate(symbols)}
    selected = frame.loc[frame.ts_code.isin(positions)]
    result = []
    for relation in RELATIONS:
        rows = selected.loc[selected.relation.eq(relation)]
        if rows.duplicated(["group_id", "ts_code"]).any():
            raise ValueError("duplicate stock/group membership")
        group_codes, groups = pd.factorize(rows.group_id, sort=True)
        node_codes = rows.ts_code.map(positions).to_numpy(dtype="int64")
        result.append((np.array([node_codes, group_codes], dtype=np.int32), len(groups)))
    return result


def _graphs(memberships, count, device):
    import torch

    result = []
    for rows, groups in memberships:
        indices = torch.as_tensor(rows, dtype=torch.long, device=device)
        incidence = torch.sparse_coo_tensor(
            indices, torch.ones(rows.shape[1], device=device), (count, groups), device=device,
        ).coalesce()
        result.append(IncidenceGraph.prepare(incidence))
    return result


@dataclass(frozen=True)
class IncidenceGraph:
    """D^-1/2 (B B' - diag(B 1)) D^-1/2, without self-loops."""

    incidence: torch.Tensor
    transpose: torch.Tensor
    counts: torch.Tensor
    connected: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def prepare(cls, incidence):
        import torch

        transpose = incidence.transpose(0, 1).coalesce()
        ones = torch.ones((incidence.shape[0], 1), device=incidence.device)
        counts = torch.sparse.sum(incidence, dim=1).to_dense().reshape(-1, 1)
        degree = torch.sparse.mm(incidence, torch.sparse.mm(transpose, ones)) - counts
        connected = degree > 0
        scale = torch.where(connected, degree.clamp(min=1).rsqrt(), torch.zeros_like(degree))
        return cls(incidence, transpose, counts, connected, scale)

    def to(self, device):
        if self.incidence.device == device:
            return self
        return IncidenceGraph(self.incidence.to(device), self.transpose.to(device),
                              self.counts.to(device), self.connected.to(device), self.scale.to(device))

    def aggregate(self, features):
        import torch

        scaled = features * self.scale
        summed = torch.sparse.mm(self.incidence, torch.sparse.mm(self.transpose, scaled))
        return (summed - self.counts * scaled) * self.scale
