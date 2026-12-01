"""Training-fitted MAD, final-bar ratios and z-scores for market sequences."""
import numpy as np


def _mad_bounds(chunks, multiple):
    width = chunks[0].shape[-1]
    lower, upper = np.empty(width, dtype=np.float32), np.empty(width, dtype=np.float32)
    # Gather one channel at a time and partition it in place.
    scratch = np.empty(sum(chunk.shape[0] * chunk.shape[1] for chunk in chunks), dtype=np.float32)
    for column in range(width):
        offset = 0
        for chunk in chunks:
            values = chunk[:, :, column]
            keep = np.isfinite(values)
            if keep.all():
                scratch[offset:offset + values.size].reshape(values.shape)[:] = values
                offset += values.size
            else:
                observed = values[keep]
                scratch[offset:offset + len(observed)] = observed
                offset += len(observed)
        if offset == 0:
            lower[column], upper[column] = -np.inf, np.inf
            continue
        sample = scratch[:offset]
        median = np.median(sample, overwrite_input=True)
        sample -= median
        np.abs(sample, out=sample)
        radius = multiple * 1.4826 * np.median(sample, overwrite_input=True)
        lower[column], upper[column] = median - radius, median + radius
    return lower, upper


def _clip_and_scale(values, lower, upper, denominators, *, copy):
    output = np.clip(values, lower, upper, out=None if copy else values)
    final = output[:, -1, :].copy()
    if denominators == tuple(range(output.shape[-1])):
        divisor = final[:, None, :]
        observed = np.isfinite(divisor) & (divisor != 0)
        np.divide(output, divisor, out=output, where=observed)
        np.copyto(output, np.nan, where=~observed)
    else:
        for column, denominator in enumerate(denominators):
            if denominator >= 0:
                divisor = final[:, denominator, None]
                observed = np.isfinite(divisor) & (divisor != 0)
                channel = output[:, :, column]
                np.divide(channel, divisor, out=channel, where=observed)
                np.copyto(channel, np.nan, where=~observed)
    return output


def _standardize(values, mean, std):
    values -= mean
    values /= std
    return np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def fit_market_bar_normalization(chunks, multiple, denominators, *, copy=True):
    lower, upper = _mad_bounds(chunks, multiple)
    calibrated = []
    count, total, square = (np.zeros_like(lower, dtype=np.float64) for _ in range(3))
    denominators = tuple(denominators)
    for values in chunks:
        relative = _clip_and_scale(values, lower, upper, denominators, copy=copy)
        flat = relative.reshape(-1, len(lower))
        finite = np.isfinite(flat)
        observed = np.where(finite, flat, 0)
        count += finite.sum(axis=0)
        total += observed.sum(axis=0, dtype=np.float64)
        square += np.einsum("ij,ij->j", observed, observed, dtype=np.float64)
        calibrated.append(relative)
    divisor = count.clip(min=1)
    mean = (total / divisor).astype(np.float32)
    variance = np.maximum(square / divisor - (total / divisor) ** 2, 0)
    std = np.where(variance > 1e-12, np.sqrt(variance), 1).astype(np.float32)
    for values in calibrated:
        _standardize(values, mean, std)
    return (lower, upper, mean, std), calibrated


def normalize_market_bars(values, statistics, denominators, *, copy=True):
    lower, upper, mean, std = statistics
    return _standardize(_clip_and_scale(values, lower, upper, tuple(denominators), copy=copy), mean, std)
