"""Read the daily candlestick and technical states produced by the Rust engine."""
from dataclasses import replace
import json

import numpy as np

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import daily_path, read_keyed_daily
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


SHAPE_STATES = ("direction", "body_dominant", "upper_gt_body", "lower_gt_body", "shadow_direction")
TECHNICAL_STATES = (
    "close_gt_ma5", "close_gt_ma10", "close_gt_ma20",
    "ma5_gt_ma10", "ma5_gt_ma20", "ma10_gt_ma20",
    "dif_positive", "dea_positive", "dif_gt_dea", "rsi_le30", "rsi_ge70",
    "volume_gt_ma5", "volume_gt_ma20", "volume_ma5_gt_ma20", "is_limit_up", "is_limit_down",
)
STATE_COLUMNS = [f"k{days:02}_{name}" for days in range(1, 21) for name in SHAPE_STATES] + list(TECHNICAL_STATES)
MANIFEST = {
    "version": "lstm_graph_states_v1", "raw_history": 60, "candle_scales": 20, "columns": STATE_COLUMNS,
}


class LstmGraphHistory(DailyTensorSequence):
    daily_array_dtype = np.dtype("int8")
    prewarm_bundle_rows = False

    def __init__(self, config):
        super().__init__(config.features.root, STATE_COLUMNS, (len(STATE_COLUMNS),),
                         length=config.model.params["sequence_length"])
        self.history_start = int(config.features.params["history_start_date"])

    def window_dates(self, date):
        dates = super().window_dates(date)
        return dates if dates and dates[0] >= self.history_start else []

    def _load_day(self, date):
        with transient_parquet_tables():
            frame = read_keyed_daily(self.root, date, self.columns).set_index("ts_code")
        states = frame[self.columns]
        if not np.isin(states.to_numpy(dtype=np.float32, na_value=np.nan), (-1, 0, 1)).all():
            raise ValueError(f"invalid LSTM graph state in {daily_path(self.root, date)}")
        return states.astype(self.daily_array_dtype, copy=False)


class LstmGraphProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(LstmGraphHistory(config))
        self.filters = TradeFilters(config.filters, config.data_root)
        self.early_filters = TradeFilters(replace(config.filters, exclude_st=False), config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)
        self._manifest = None

    def set_calendar_dates(self, dates):
        self.dataset_identity()
        super().set_calendar_dates(dates)

    def dataset_identity(self):
        if self._manifest is None:
            path = self.sequence.root / "manifest.json"
            if not artifact_io.exists(path):
                raise FileNotFoundError(f"missing LSTM graph manifest: {path}; run derive-lstm-graph")
            definition = json.loads(artifact_io.read_text(path, encoding="utf-8"))
            if definition != MANIFEST:
                raise ValueError(f"incompatible LSTM graph state definition: {path}")
            self._manifest = definition
        return self._manifest

    def load(self, trade_date):
        frame = super().load(trade_date)
        if frame.empty:
            return frame
        filters = self.filters if trade_date >= 20160101 else self.early_filters
        return filters.apply(self.universe.filter(frame, trade_date), trade_date)
