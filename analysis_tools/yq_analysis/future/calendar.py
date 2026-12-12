import pandas as pd


def trading_clock(minute_bars: pd.DataFrame) -> pd.DataFrame:
    """Count completed market minutes separately for each contract."""
    clock = minute_bars[["symbol", "trade_time"]].rename(columns={"trade_time": "fill_time"})
    clock["fill_time"] = pd.to_datetime(clock.fill_time, errors="raise")
    clock = clock.drop_duplicates().sort_values(["symbol", "fill_time"])
    timestamp = clock.fill_time
    gap = clock.groupby("symbol", sort=False).fill_time.diff().ne(pd.Timedelta(minutes=1))
    # The source includes some exact open labels alongside minute-end bars.
    # The opening label itself contributes zero elapsed trading minutes.
    time_of_day = timestamp.dt.hour * 60 + timestamp.dt.minute
    opening = gap & time_of_day.isin([540, 555, 570, 630, 780, 810, 1260])
    clock["trading_minute"] = (~opening).groupby(clock.symbol, sort=False).cumsum()
    return clock
