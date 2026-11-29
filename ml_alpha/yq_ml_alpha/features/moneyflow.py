"""Shared four-bucket daily stock money-flow features."""
import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence, shared_prediction_day
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


FLOW_BUCKETS = ('sm', 'md', 'lg', 'elg')
FLOW_FIELDS = [f'{side}_{bucket}_amount' for side in ('buy', 'sell') for bucket in FLOW_BUCKETS]
FLOW_COLUMNS = [f'{feature}_{bucket}' for feature in ('imbalance', 'share') for bucket in FLOW_BUCKETS]


def _flow_values(amounts):
    buy, sell = np.split(amounts, 2, axis=1)
    turnover = buy + sell
    total = turnover.sum(axis=1, keepdims=True)
    imbalance = np.divide(buy - sell, turnover, out=np.zeros_like(turnover), where=turnover > 0)
    shares = np.divide(turnover, total, out=np.zeros_like(turnover), where=total > 0)
    return np.concatenate((imbalance, shares), axis=1).astype(np.float32)


class MoneyFlowHistory(DailyTensorSequence):
    def __init__(self, root, length):
        super().__init__(root, FLOW_COLUMNS, (len(FLOW_COLUMNS),), length=length)

    def _load_day(self, date):
        return shared_prediction_day(('moneyflow', self.root, date), lambda: self._read_day(date))

    def _read_day(self, date):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.root, date, FLOW_FIELDS).set_index('ts_code')
        amounts = frame[FLOW_FIELDS].to_numpy(dtype=np.float64, na_value=np.nan)
        present = np.isfinite(amounts).all(axis=1) & (amounts >= 0).all(axis=1)
        return pd.DataFrame(_flow_values(amounts[present]), index=frame.index[present], columns=self.columns)
