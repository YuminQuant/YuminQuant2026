"""Prepare immutable date-wise supervision and stock alignment before fitting."""

import numpy as np


def labeled_sections(bundle, target_column, transform, *, eps=None):
    """Keep the original stock order and filter supervision without dropping graph nodes."""
    sections = {}
    for date, frame in bundle.frame.groupby("trade_date", sort=True):
        target = transform(frame, target_column)
        observed = np.isfinite(target)
        labels = target[observed]
        if len(labels) >= 2 and (eps is None or labels.std() > eps):
            sections[int(date)] = (frame[["ts_code"]], observed, labels)
    return sections


def materialize_sections(sections, get):
    """Assemble compact fixed-shape inputs once for reuse across passes in RAM."""
    return {date: get(date, stocks) for date, stocks in sections}
