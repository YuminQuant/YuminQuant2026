from __future__ import annotations
from yq_ml_alpha.output import artifact_io as data_io

from pathlib import Path

import pandas as pd

from yq_ml_alpha.config import FiltersConfig


class TradeFilters:
    def __init__(self, config: FiltersConfig, data_root: str | Path = "data", calendar=None) -> None:
        self.config = config
        self.data_root = Path(data_root)
        if config.exclude_new_listings:
            from yq_ml_alpha.calendar import TradingCalendar
            dates = (calendar or TradingCalendar.load(self.data_root)).dates
            # The listing session itself is day one, regardless of subsequent suspensions.
            self.listing_cutoffs = dict(zip(dates[119:], dates))
            basic = data_io.read_parquet(self.data_root / "chn_stock_data/info/stock_basic.parquet",
                                         columns=["ts_code", "list_date"])
            self.listed = pd.to_numeric(basic.set_index("ts_code")["list_date"], errors="coerce")

    def apply(self, frame: pd.DataFrame, trade_date: int) -> pd.DataFrame:
        output = frame
        if self.config.exclude_new_listings:
            cutoff = self.listing_cutoffs.get(trade_date)
            if cutoff is None:
                raise ValueError(f"Insufficient trading calendar for listing age on {trade_date}")
            listed = self.listed.reindex(frame["ts_code"].to_numpy())
            output = frame.loc[listed.le(cutoff).fillna(False).to_numpy(dtype=bool)]
        if self.config.exclude_bj:
            output = output.loc[~output["ts_code"].str.upper().str.endswith(".BJ")]
        if not self.config.exclude_limit and not self.config.exclude_st:
            return output.copy()

        path = (
            self.data_root
            / "chn_stock_data"
            / "daily"
            / "trade_filter"
            / str(trade_date // 10000)
            / f"{trade_date}.parquet"
        )
        if not data_io.exists(path):
            raise FileNotFoundError(f"missing trade_filter for {trade_date}: {path}")
        filter_columns = ["ts_code"]
        if self.config.exclude_limit:
            filter_columns.append("is_limit")
        if self.config.exclude_st:
            filter_columns.append("is_st")
        mask = data_io.read_parquet(path, columns=filter_columns)
        output = output.merge(mask, on="ts_code", how="left")
        keep = pd.Series(True, index=output.index)
        if self.config.exclude_limit:
            keep &= ~output["is_limit"].fillna(False).astype(bool)
        if self.config.exclude_st and trade_date >= 20160101:
            keep &= ~output["is_st"].fillna(False).astype(bool)
        drop_cols = [column for column in ["is_limit", "is_st"] if column in output.columns]
        return output.loc[keep].drop(columns=drop_cols).copy()
