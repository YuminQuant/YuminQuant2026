"""Date-wise ranking losses with bounded working memory over complete stock lists."""
from __future__ import annotations

import math


def _discount(torch, count, scores):
    return (torch.arange(count, device=scores.device, dtype=scores.dtype) + 2).log2().reciprocal()


def discounted_pair_loss(torch, scores, gains, *, objective, block_size, margin, sigma):
    """DCG swap-weighted hinge or LambdaLoss NDCG2, without a pairwise backward tape."""
    scores = scores.float()
    need_gradient = scores.requires_grad and torch.is_grad_enabled()
    with torch.no_grad():
        values = scores.detach()
        size = len(values)
        position = values.argsort(descending=True, stable=True).argsort()
        discount = _discount(torch, size, values)
        prediction_discount = discount[position]
        ideal = (gains.sort(descending=True).values * discount).sum().clamp_min(1e-12)
        if objective == "lambda_ndcg2":
            separation_discount = (discount[:-1] - discount[1:]).abs()
            separation_discount = torch.cat((discount.new_zeros(1), separation_discount))
        total, weight = scores.new_zeros(()), scores.new_zeros(())
        gradient = torch.zeros_like(values) if need_gradient else None
        for start in range(0, size, block_size):
            stop = start + block_size
            relevant = (gains[start:stop, None] - gains).clamp_min(0)
            if objective == "dcg_hinge":
                drop = (prediction_discount[start:stop, None] - prediction_discount).abs()
            else:
                distance = (position[start:stop, None] - position).abs()
                drop = separation_discount[distance]
            weights = relevant * drop / ideal
            gaps = values[start:stop, None] - values
            if objective == "dcg_hinge":
                penalty = (margin - gaps).clamp_min(0)
                if need_gradient:
                    pair_gradient = -(gaps < margin).to(gaps.dtype)
            else:
                penalty = torch.nn.functional.softplus(-sigma * gaps)
                if need_gradient:
                    pair_gradient = -sigma * (-sigma * gaps).sigmoid()
            total += (weights * penalty).sum()
            weight += weights.sum()
            if need_gradient:
                pair_gradient.mul_(weights)
                gradient[start:stop] += pair_gradient.sum(dim=1)
                gradient -= pair_gradient.sum(dim=0)
        weight = weight.clamp_min(1e-12)
        total = total / weight
    return total if not need_gradient else total + ((scores - values) * (gradient / weight)).sum()


def neural_ndcg_loss(torch, scores, gains, *, block_size, temperature, top_fraction):
    """NeuralSort row probabilities over all stocks, discounted over the leading ranks."""
    scores = scores.float()
    need_gradient = scores.requires_grad and torch.is_grad_enabled()
    with torch.no_grad():
        detached = scores.detach()
        values = (detached - detached.mean()).contiguous()
        size = len(values)
        top = min(size, max(1, math.ceil(size * top_fraction)))
        discount = _discount(torch, top, values)
        ideal = (gains.topk(top).values * discount).sum().clamp_min(1e-12)
        ordered, order = values.sort()
        prefix = torch.cat((ordered.new_zeros(1), ordered.cumsum(0)))
        left = torch.searchsorted(ordered, values)
        right = torch.searchsorted(ordered, values, right=True)
        balance = (left + right - size).to(values.dtype)
        absolute_sum = values * balance + prefix[-1] - prefix[left] - prefix[right]
        total = values.new_zeros(())
        if need_gradient:
            linear = torch.zeros_like(values)
            mass = torch.zeros_like(values)
        for start in range(0, top, block_size):
            ranks = torch.arange(start, min(top, start + block_size), device=values.device)
            coefficients = (size - 1 - 2 * ranks).to(values.dtype)
            logits = (coefficients[:, None] * values - absolute_sum) / temperature
            probabilities = logits.softmax(dim=1)
            expectation = probabilities @ gains
            scale = -discount[ranks] / ideal
            total += (scale * expectation).sum()
            if need_gradient:
                grad = probabilities * (gains - expectation[:, None]) * scale[:, None]
                mass += grad.sum(dim=0)
                linear += (grad * coefficients[:, None]).sum(dim=0)
        if need_gradient:
            weighted = torch.cat((mass.new_zeros(1), mass[order].cumsum(0)))
            absolute_gradient = balance * mass + weighted[left] + weighted[right] - weighted[-1]
            gradient = (linear - absolute_gradient) / temperature
            gradient -= gradient.mean()
        loss = 1 + total
    return loss if not need_gradient else loss + ((scores - detached) * gradient).sum()
