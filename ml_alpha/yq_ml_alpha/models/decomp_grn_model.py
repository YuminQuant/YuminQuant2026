"""DecompGRN v1 with a SIZE-aware gated linear recurrence."""
from __future__ import annotations

from yq_ml_alpha.models.size_grouped_training import SizeGroupedAlphaModel, demean_stock_groups


def _scan_linear_states(torch, forget, update):
    """Inclusive associative scan of h[t] = forget[t] * h[t-1] + update[t]."""
    steps = forget.shape[1]
    pairs = steps // 2
    if not pairs:
        return update
    first, second = slice(0, 2 * pairs, 2), slice(1, 2 * pairs, 2)
    follow = forget[:, second]
    odd_states = _scan_linear_states(torch, follow * forget[:, first],
                                     update[:, second] + follow * update[:, first])
    remaining = (steps - 1) // 2
    even_updates = update[:, 2::2] + forget[:, 2::2] * odd_states[:, :remaining]
    even_states = torch.cat((update[:, :1], even_updates), dim=1)
    paired = torch.stack((even_states[:, :pairs], odd_states), dim=2).flatten(1, 2)
    return torch.cat((paired, even_states[:, -1:]), dim=1) if steps % 2 else paired


class DecompGrnAlphaModel(SizeGroupedAlphaModel):
    checkpoint_kind = "decomp_grn"

    @staticmethod
    def _optimizer(torch, parameters, params):
        return torch.optim.AdamW(parameters, lr=params["lr"], weight_decay=params["weight_decay"])

    @staticmethod
    def _network(torch, nn, params):
        from torch.nn import functional as F

        input_width, hidden = params["input_width"], params["hidden_width"]
        patch, average = params["patch_size"], params["trend_width"]
        block_size = params["batch_size"]

        class DecompGRN(nn.Module):
            def __init__(self):
                super().__init__()
                self.trend_patch = nn.Conv1d(input_width, hidden, kernel_size=patch, stride=patch)
                self.trend_norm = nn.LayerNorm(hidden)
                self.trend_recurrence = nn.Linear(hidden, 3 * hidden)
                self.residual_patch = nn.Sequential(
                    nn.Conv1d(input_width, input_width, kernel_size=patch, stride=patch, groups=input_width),
                    nn.Conv1d(input_width, hidden, kernel_size=1),
                )
                self.fusion_norm = nn.LayerNorm(hidden)
                self.fusion_recurrence = nn.Linear(hidden, 2 * hidden)
                self.fusion_context = nn.Linear(hidden, hidden, bias=False)
                self.fusion_output = nn.Linear(2 * hidden, hidden)
                self.head = nn.Linear(hidden, 1)

            def _branches(self, market):
                market = market.transpose(1, 2)
                trend = F.avg_pool1d(F.pad(market, (average - 1, 0), mode="replicate"), average, stride=1)
                patches = self.trend_norm(self.trend_patch(trend).transpose(1, 2))
                forget, output, candidate = self.trend_recurrence(patches).chunk(3, dim=-1)
                forget = forget.sigmoid()
                trend_states = _scan_linear_states(torch, forget, (1 - forget) * F.silu(candidate))
                residual = self.residual_patch(market - trend).transpose(1, 2)
                return self.fusion_norm(output.sigmoid() * trend_states + residual)

            def _readout(self, fused, context):
                forget, candidate = self.fusion_recurrence(fused).chunk(2, dim=-1)
                forget = (forget + self.fusion_context(context)).sigmoid()
                candidate = (1 - forget) * F.silu(candidate)
                # For the final state only, weight each update by the product of later forget gates.
                future = forget[:, 1:].flip((1,)).cumprod(dim=1).flip((1,))
                last = (candidate[:, :-1] * future).sum(dim=1) + candidate[:, -1]
                output = self.fusion_output(torch.cat((fused[:, -1], context[:, -1]), dim=-1)).sigmoid()
                return self.head(output * last).squeeze(1)

            def forward(self, market, group_ids, group_counts):
                parts = [self._branches(block) for block in market.split(block_size)]
                fused = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                context = demean_stock_groups(fused, group_ids, group_counts)
                scores = [self._readout(block, peer) for block, peer in
                          zip(fused.split(block_size), context.split(block_size))]
                return scores[0] if len(scores) == 1 else torch.cat(scores)

        return DecompGRN()
