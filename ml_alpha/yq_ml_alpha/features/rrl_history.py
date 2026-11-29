"""Daily factor cross-sections and causally available IC for RRL."""
from collections import defaultdict
from contextlib import closing

import numpy as np
from scipy.stats import rankdata

from yq_ml_alpha.data.stores import is_all_column_request, read_keyed_daily
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.graph_factor_frame import FactorHistory
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


def _column_rank_ic(values, target, minimum):
    """Pairwise Spearman correlations, including reranking returns after missing-value masking."""
    available = np.isfinite(values)
    result = np.full(values.shape[1], np.nan, dtype=np.float32)
    columns = np.flatnonzero(available.sum(axis=0) >= minimum)
    if not len(columns):
        return result
    observed = available[:, columns]
    x = rankdata(np.where(observed, values[:, columns], np.nan), axis=0, nan_policy="omit")
    y = rankdata(np.where(observed, target[:, None], np.nan), axis=0, nan_policy="omit")
    x = np.where(observed, x - np.nanmean(x, axis=0), 0)
    y = np.where(observed, y - np.nanmean(y, axis=0), 0)
    denominator = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    correlations = np.full(len(columns), np.nan, dtype=np.float32)
    np.divide((x * y).sum(axis=0), denominator, out=correlations, where=denominator > 0)
    result[columns] = correlations
    return result


class RRLHistory(FactorHistory):
    def __init__(self, config, provider):
        super().__init__(config, provider, sequence_length=1)
        self.fill_value = np.nan
        self.label_root = config.label.root
        self.horizons = tuple(config.features.params["state_horizons"])
        self.lookback = config.features.params["icir_lookback"]
        self.minimum = config.features.params["minimum_ic_stocks"]
        if (len(self.horizons) != 3 or any(type(h) is not int or h < 1 for h in self.horizons)
                or len(set(self.horizons)) != 3 or type(self.lookback) is not int
                or self.lookback < 2 * self.horizons[-1]
                or type(self.minimum) is not int or self.minimum < 2):
            raise ValueError("RRL requires two RankIC horizons and at least two ICIR observations")
        self._ic = {}
        self._states = {}

    def _observations(self, date):
        position = self.positions[date]
        result = []
        for index, horizon in enumerate(self.horizons):
            offsets = (range(0, self.lookback, horizon) if index == 2 else (0,))
            result.append([(self.dates[pos], horizon) for offset in offsets
                           if (pos := position - horizon - 1 - offset) >= 0
                           and self.dates[pos] >= self.first_date])
        return result

    def _read_labels(self, date, horizons):
        names = [f"future_vwap_return_{h}d" for h in horizons]
        with transient_parquet_tables():
            return read_keyed_daily(self.label_root, date, names).set_index("ts_code")

    def _rank_ic(self, date, horizons, frame, labels):
        labels = labels.reindex(frame.index)
        values = frame.to_numpy(copy=False)
        result = {}
        for horizon in horizons:
            target = labels[f"future_vwap_return_{horizon}d"].to_numpy(dtype=np.float64, na_value=np.nan)
            keep = np.isfinite(target)
            result[date, horizon] = _column_rank_ic(values[keep], target[keep], self.minimum)
        return result

    def prepare_states(self, dates):
        observations = {date: self._observations(date) for date in sorted(set(dates) - self._states.keys())}
        pending = defaultdict(set)
        for metrics in observations.values():
            for keys in metrics:
                for date, horizon in keys:
                    if (date, horizon) not in self._ic:
                        pending[date].add(horizon)
        source_dates = sorted(pending)
        def load_labels(date):
            horizons = sorted(pending[date])
            return horizons, self._read_labels(date, horizons)

        label_reads = artifact_io.ordered_io_map(load_labels, source_dates, root=self.label_root)
        with closing(self._days(source_dates)) as frames, closing(label_reads) as labels:
            for (date, frame), (horizons, label_frame) in zip(frames, labels):
                self._ic.update(self._rank_ic(date, horizons, frame, label_frame))
        missing = np.full(len(self.columns), np.nan, dtype=np.float32)
        for date, (long, short, ir) in observations.items():
            order = [self._ic[keys[0]] if keys else missing for keys in (long, short)]
            ratio = missing
            if len(ir) >= 2:
                series = np.stack([self._ic[key] for key in ir])
                observed = np.isfinite(series)
                count = observed.sum(axis=0).clip(min=1)
                center = np.where(observed, series, 0).sum(axis=0) / count
                variance = np.where(observed, (series - center) ** 2, 0).sum(axis=0) / count
                ratio = np.divide(center, np.sqrt(variance), out=missing.copy(),
                                  where=(count >= 2) & (variance > 0))
            values = np.stack([*order, ratio])
            present = np.isfinite(values)
            self._states[date] = np.vstack((np.where(present, values, 0), present)).astype(np.float32).ravel()

    def trajectory(self, dates):
        return np.stack([self._states[date] for date in dates])

    def close(self):
        super().close()
        self._ic.clear()
        self._states.clear()


class RRLFactorProvider(DailySequenceProvider):
    def __init__(self, config, provider):
        super().__init__(RRLHistory(config, provider))
        self.use_checkpoint_schema = is_all_column_request(config.features.columns)

    def select_checkpoint_columns(self, columns):
        if not self.use_checkpoint_schema or columns == self.feature_columns:
            return
        if (not isinstance(columns, list) or not columns or not all(isinstance(c, str) for c in columns)
                or len(set(columns)) != len(columns)):
            raise ValueError("RRL checkpoint has invalid factor columns")
        source = self.sequence
        source.close()
        self.feature_columns = source.columns = source.provider.feature_columns = list(columns)
        source.shape = (len(columns),)

    def dataset_identity(self):
        return {"rrl": "mature_vwap_rank_ic_v1", "state_horizons": self.sequence.horizons,
                "icir_lookback": self.sequence.lookback, "minimum_ic_stocks": self.sequence.minimum,
                "factors": "mad5_zscore_observed"}
