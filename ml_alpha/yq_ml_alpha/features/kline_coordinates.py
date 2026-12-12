"""Window-relative coordinates for the daily candlestick image model."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.features.bar_panel import _feature_columns
from yq_ml_alpha.features.rawbar import RawBarProvider


CHART_DAYS = 20
IMAGE_SIZE = 200
PRICE_BOTTOM = 119
VOLUME_BOTTOM = 154
MACD_ZERO = 177
COORDINATES = ("open", "high", "low", "close", "ma5", "ma10", "volume", "dif", "dea", "histogram")


def _price_coordinates(prices):
    low = prices.min(axis=(1, 2), keepdims=True)
    high = prices.max(axis=(1, 2), keepdims=True)
    span = high - low
    scaled = (high - prices) / np.where(span > 0, span, 1.0)
    return np.rint(2 + np.where(span > 0, scaled, 0.5) * (PRICE_BOTTOM - 4))


def _moving_average(close, length):
    return np.lib.stride_tricks.sliding_window_view(close, length, axis=1)[:, -CHART_DAYS:].mean(axis=-1)


def _macd(close, periods):
    fast, slow, signal = (np.full(len(close), np.nan) for _ in range(3))
    output = np.empty((len(close), CHART_DAYS, 3), dtype=np.float64)
    first = close.shape[1] - CHART_DAYS
    alpha_fast, alpha_slow, alpha_signal = (2.0 / (period + 1.0) for period in periods)
    for step, daily in enumerate(close.T):
        fast = np.where(np.isfinite(fast), fast + alpha_fast * (daily - fast), daily)
        slow = np.where(np.isfinite(slow), slow + alpha_slow * (daily - slow), daily)
        diff = fast - slow
        signal = np.where(np.isfinite(signal), signal + alpha_signal * (diff - signal), diff)
        if step >= first:
            output[:, step - first, 0] = diff
            output[:, step - first, 1] = signal
            output[:, step - first, 2] = 2 * (diff - signal)
    scale = np.abs(output).max(axis=(1, 2), keepdims=True)
    return np.rint(MACD_ZERO - 20 * output / np.where(scale > 0, scale, 1.0))


def _encode_coordinates(prices, volume, close, periods):
    averages = np.stack([_moving_average(close, length) for length in (5, 10)], axis=-1)
    prices = _price_coordinates(np.concatenate([prices, averages], axis=-1))
    volume = volume[:, :, None]
    peak = volume.max(axis=1, keepdims=True)
    volume_y = np.rint(VOLUME_BOTTOM + 1 - 32 * volume / np.where(peak > 0, peak, 1.0))
    macd_y = _macd(close, periods)
    return np.concatenate((prices, volume_y, macd_y), axis=2).astype(np.float32)


def chart_coordinates(tensor, periods, *, volume_column=5):
    """Filter complete charts and encode their window-relative coordinates."""
    close = tensor[:, :, 3]
    chart = tensor[:, -CHART_DAYS:]
    prices, volume = chart[:, :, :4], chart[:, :, volume_column]
    ma_close = close[:, -(CHART_DAYS + 9):]
    keep = (np.isfinite(prices).all(axis=(1, 2)) & (prices > 0).all(axis=(1, 2))
            & np.isfinite(volume).all(axis=1) & (volume >= 0).all(axis=1)
            & (volume.sum(axis=1) > 0)
            & (np.isfinite(ma_close) & (ma_close > 0)).all(axis=1))
    if not keep.any():
        return keep, np.empty((0, CHART_DAYS, len(COORDINATES)), dtype=np.float32)
    # MACD alone needs the warmup history. Avoid copying entire OHLCV windows.
    close = close[keep]
    close[~np.isfinite(close) | (close <= 0)] = np.nan
    return keep, _encode_coordinates(prices[keep], volume[keep], close, periods)


def rasterize(torch, coordinates, rows, phase):
    # Each session has ten pixel columns. Use the center for the wick and
    # interpolate line coordinates between successive session centers.
    coords = coordinates.round()
    opening, high, low, close, ma5, ma10, volume, dif, dea, hist = coords.unbind(dim=-1)
    rising = close <= opening
    wick = (rows >= high[:, None]) & (rows <= low[:, None])
    top, bottom = torch.minimum(opening, close), torch.maximum(opening, close)
    body = (rows >= top[:, None]) & (rows <= bottom[:, None])
    volume_mask = (rows >= volume[:, None]) & (rows <= VOLUME_BOTTOM)
    body |= volume_mask
    hist_mask = (rows >= hist.clamp(max=MACD_ZERO)[:, None]) & (rows <= hist.clamp(min=MACD_ZERO)[:, None])
    image = coordinates.new_zeros((len(coords), 3, IMAGE_SIZE, CHART_DAYS, IMAGE_SIZE // CHART_DAYS))
    for channel, direction, macd_sign in ((0, rising, hist < MACD_ZERO), (1, ~rising, hist > MACD_ZERO)):
        image[:, channel, :, :, 5] = wick & direction[:, None]
        bars = (body & direction[:, None]) | (hist_mask & macd_sign[:, None])
        image[:, channel, :, :, 3:8].masked_fill_(bars.unsqueeze(-1), 1.0)
    image = image.flatten(3)
    # Interpolate four traces together. Each RGB plane receives three curves.
    lines = torch.stack((ma5, ma10, dif, dea), dim=1)
    start = lines[:, :, :-1, None]
    interpolated = start + (lines[:, :, 1:, None] - start) * phase
    ys = torch.cat((interpolated.flatten(2), lines[:, :, -1:]), dim=2).round().long()
    a, b, c, d = ys.unbind(dim=1)
    rgb = torch.stack((a, c, d, a, b, d, b, c, d), dim=1).unflatten(1, (3, 3))
    image[:, :, :, 5:5 + ys.shape[2]].scatter_(2, rgb, 1.0)
    return image


class KlineCoordinateProvider(RawBarProvider):
    """Reuse each adjusted daily array and keep coordinates instead of image tensors."""

    def __init__(self, config):
        params = config.features.params
        self.macd_periods = tuple(int(params[key]) for key in ("macd_fast", "macd_slow", "macd_signal"))
        fast, slow, signal = self.macd_periods
        warmup = int(params["warmup_sessions"])
        if not 0 < fast < slow or signal < 1 or warmup < slow + signal:
            raise ValueError("K-line coordinates require valid MACD periods and sufficient warmup")
        super().__init__(config.features.root, config.features.columns,
                         {**params, "lookback_sessions": warmup + CHART_DAYS})
        # New listings can lack early EMA history. The chart and both MAs still need consecutive bars.
        self.strict = False
        self.feature_columns = _feature_columns(list(COORDINATES), CHART_DAYS)

    def dataset_identity(self):
        return {"kline_coordinate_version": 1, "days": CHART_DAYS, "image_size": IMAGE_SIZE}

    def empty_tensor_window(self, trade_date=None, *, tensor_key="bar"):
        window = super().empty_tensor_window(trade_date, tensor_key=tensor_key)
        window.tensors[tensor_key] = np.empty((0, CHART_DAYS, len(COORDINATES)), dtype=np.float32)
        return window

    def _finalize_tensor_window(self, trade_date, symbols, tensor, tensor_key):
        keep, coordinates = chart_coordinates(tensor, self.macd_periods)
        window = self.empty_tensor_window(trade_date, tensor_key=tensor_key)
        window.skipped_incomplete = int((~keep).sum())
        window.frame = window.frame.assign(
            trade_date=np.full(len(coordinates), trade_date),
            ts_code=np.asarray(symbols)[keep],
        )
        window.tensors[tensor_key] = coordinates
        return window
