"""Shared date selection for market-state specialist models."""
from dataclasses import dataclass

import numpy as np


@dataclass
class RegimeSplit:
    base_train: list[int]
    base_valid: list[int]
    specialists: list[tuple[list[int], list[int]]]
    counts: dict

    def load_dates(self):
        train, valid = set(self.base_train), set(self.base_valid)
        for specialist_train, specialist_valid in self.specialists:
            train.update(specialist_train)
            valid.update(specialist_valid)
        # A backfilled validation date is in the settled training pool.
        supplemental = set().union(*(row['backfilled_dates'] for row in self.counts.values()))
        train.update(supplemental)
        return sorted(train), sorted(valid - supplemental)


def plan_regime_split(train, valid, states, params, state_names):
    """Keep the default date grid and add only as many dates as a state needs."""
    stride = params['sample_stride']
    base_train, base_valid = train[::stride], valid[::stride]
    train_grid, valid_grid = set(base_train), set(base_valid)
    min_train, min_valid = params['min_state_train_dates'], params['min_state_valid_dates']
    specialists, counts = [], {}
    for i, name in enumerate(state_names):
        all_train = [date for date in train if states.get(date) == i]
        all_valid = [date for date in valid if states.get(date) == i]
        train_sample = [date for date in all_train if date in train_grid]
        valid_sample = [date for date in all_valid if date in valid_grid]
        n_train, n_valid = len(train_sample), len(valid_sample)
        deficit = max(0, min_valid - len(all_valid))
        backfilled = []
        if (not deficit or params['allow_validation_backfill']) and len(all_train) >= min_train + deficit:
            if deficit:
                reserved = [d for d in reversed(all_train) if d not in train_grid]
                reserved.extend(d for d in reversed(all_train) if d in train_grid)
                backfilled = sorted(reserved[:deficit])
            held_out = set(backfilled)
            train_sample = _add_dates([d for d in train_sample if d not in held_out],
                                      [d for d in all_train if d not in held_out], min_train)
            valid_sample = _add_dates(valid_sample, all_valid, min_valid) + backfilled
        else:
            train_sample, valid_sample = [], []
        specialists.append((train_sample, sorted(valid_sample)))
        counts[name] = dict(train_daily=len(all_train), valid_daily=len(all_valid), train_default=n_train,
                            valid_default=n_valid, train_selected=len(train_sample), valid_selected=len(valid_sample),
                            backfilled_dates=backfilled, backfilled_seen_by_base=sum(d in train_grid for d in backfilled))
    return RegimeSplit(base_train, base_valid, specialists, counts)


def _add_dates(selected, candidates, minimum):
    needed = minimum - len(selected)
    if needed <= 0:
        return selected
    chosen = set(selected)
    remaining = [date for date in candidates if date not in chosen]
    count = min(needed, len(remaining))
    if not count:
        return selected
    # Spread additional dates across the available observations of this state.
    positions = (np.arange(count) * 2 + 1) * len(remaining) // (2 * count)
    return sorted([*selected, *(remaining[i] for i in positions)])
