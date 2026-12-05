"""Daily forward-return terciles and their classification loss."""

import numpy as np


def return_terciles(frame, label):
    values = frame[label].replace([np.inf, -np.inf], np.nan)
    by_date = values.groupby(frame["trade_date"], sort=False)
    ranks = (by_date.rank(method="average") - 0.5) / by_date.transform("count")
    labels = np.floor(ranks * 3).where(values.notna())
    return frame.assign(**{label: labels.astype(np.float32)})


def tercile_cross_entropy(torch, logits, labels):
    # Ignore invalid return labels, including rows retained by a direct caller.
    target = labels.nan_to_num(nan=-100, posinf=-100, neginf=-100).long()
    losses = torch.nn.functional.cross_entropy(logits, target, reduction="sum", ignore_index=-100)
    return losses / (target != -100).sum().clamp_min(1)
