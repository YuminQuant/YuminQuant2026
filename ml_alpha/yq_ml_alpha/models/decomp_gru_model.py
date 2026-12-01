"""DecompGRU with SIZE-group demeaning on the recurrent trend branch."""
from __future__ import annotations

from yq_ml_alpha.models.size_grouped_training import SizeGroupedAlphaModel, demean_stock_groups


class DecompGruAlphaModel(SizeGroupedAlphaModel):
    checkpoint_kind = "decomp_gru"

    @staticmethod
    def _optimizer(torch, parameters, params):
        return torch.optim.Adam(parameters, lr=params["lr"], weight_decay=params["weight_decay"])

    @staticmethod
    def _network(torch, nn, params):
        from torch.nn import functional as F

        input_width, hidden = params["input_width"], params["hidden_width"]
        patch, average = params["patch_size"], params["trend_width"]
        block_size = params["batch_size"]

        class DecompGRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.trend_patch = nn.Conv1d(input_width, hidden, kernel_size=patch, stride=patch)
                self.trend_norm = nn.LayerNorm(hidden)
                self.trend_gru = nn.GRU(hidden, hidden, batch_first=True)
                self.residual_patch = nn.Sequential(
                    nn.Conv1d(input_width, input_width, kernel_size=patch, stride=patch, groups=input_width),
                    nn.Conv1d(input_width, hidden, kernel_size=1),
                )
                self.fusion_norm = nn.LayerNorm(hidden)
                self.fusion_gru = nn.GRU(hidden, hidden, batch_first=True)
                self.head = nn.Linear(hidden, 1)

            def _branches(self, market):
                market = market.transpose(1, 2)
                trend = F.avg_pool1d(F.pad(market, (average - 1, 0), mode="replicate"), average, stride=1)
                patches = self.trend_patch(trend).transpose(1, 2)
                encoded, _ = self.trend_gru(self.trend_norm(patches))
                residual = self.residual_patch(market - trend).transpose(1, 2)
                return encoded, residual

            def forward(self, market, group_ids, group_counts):
                branches = [self._branches(block) for block in market.split(block_size)]
                trend, residual = branches[0] if len(branches) == 1 else tuple(
                    torch.cat(parts, dim=0) for parts in zip(*branches))
                fused = demean_stock_groups(trend, group_ids, group_counts) + residual
                scores = []
                for block in fused.split(block_size):
                    _, state = self.fusion_gru(self.fusion_norm(block))
                    scores.append(self.head(state[-1]).squeeze(1))
                return scores[0] if len(scores) == 1 else torch.cat(scores)

        return DecompGRU()
