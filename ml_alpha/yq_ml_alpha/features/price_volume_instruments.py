"""Daily price and volume instruments used by the XNZQ sequence factors."""

import numpy as np


PRICE_VOLUME_COLUMNS = (
    "pvo", "sse", "liq", "skew", "gap", "vts", "vcll", "rvr", "csl", "rev", "vclb", "kurtosis", "lip",
)
PRICE_VOLUME_SESSIONS = 60


def price_volume_ema_weights():
    weights = (1 / 3 * np.power(2 / 3, np.arange(PRICE_VOLUME_SESSIONS - 1, -1, -1))).astype(np.float32)
    weights[0] *= 3
    return weights


def _ratio(value, denominator):
    return np.divide(value, denominator, where=np.abs(denominator) > 0,
                     out=np.full_like(value, np.nan))


def price_volume_instruments(history, ema_weights, liquidity_weights):
    close, returns, gap, volume = np.moveaxis(history[:, :, :4], -1, 0)
    last20 = returns[:, -20:]
    dispersion = last20.std(axis=1)
    z_returns = _ratio(last20 - last20.mean(axis=1, keepdims=True), dispersion[:, None])
    latest_volume = volume[:, -1]
    avg_volume = volume[:, -20:].mean(axis=1)
    shock = np.column_stack([
        _ratio(np.abs(volume[:, end - 1] - volume[:, end - 2]), volume[:, end - 20:end].std(axis=1))
        for end in range(volume.shape[1], volume.shape[1] - 3, -1)
    ])
    lagged = returns[:, -21:-1]
    lag_cov = ((last20 - last20.mean(axis=1, keepdims=True))
               * (lagged - lagged.mean(axis=1, keepdims=True))).mean(axis=1)
    return np.column_stack((
        _ratio(close[:, -1] - close @ ema_weights, avg_volume),
        _ratio(np.ptp(close[:, -20:], axis=1), avg_volume), shock[:, 0],
        np.power(z_returns, 3).mean(axis=1), gap[:, -1],
        _ratio(returns[:, -10:].std(axis=1), returns[:, -30:].std(axis=1)),
        _ratio(latest_volume, avg_volume), _ratio(returns[:, -1], dispersion),
        _ratio(close[:, -1], close.mean(axis=1)) - 1,
        _ratio(lag_cov, dispersion * lagged.std(axis=1)), _ratio(returns[:, -5:].std(axis=1), dispersion),
        np.power(z_returns, 4).mean(axis=1), shock @ liquidity_weights,
    )), dispersion
