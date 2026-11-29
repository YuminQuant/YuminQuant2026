"""Single-date factor inputs normalized within the visible analyst-covered universe."""
from __future__ import annotations

from threading import Lock

from yq_ml_alpha.data.analyst_coverage import AnalystCoverage
from yq_ml_alpha.features.graph_factor_frame import FactorHistory, FactorSequenceProvider


class AnalystFactorHistory(FactorHistory):
    def __init__(self, config, provider, coverage):
        if config.features.params.get("sequence_length", 1) != 1:
            raise ValueError("analyst_factor_sequence requires sequence_length=1")
        super().__init__(config, provider, sequence_length=1)
        self.coverage = coverage
        self._coverage_lock = Lock()

    def set_calendar_dates(self, dates):
        super().set_calendar_dates(dates)
        self.coverage.set_calendar_dates(dates)

    def _filter_frame(self, frame, date):
        with self._coverage_lock:
            symbols = self.coverage.covered_symbols(date)
        return frame.loc[frame.ts_code.isin(symbols)].copy()


class AnalystFactorFrameProvider(FactorSequenceProvider):
    requires_full_cross_section = True

    def __init__(self, config, provider):
        params = config.features.params
        self.feature_columns = list(provider.feature_columns)
        self.coverage = AnalystCoverage(
            params.get("coverage_root", config.data_root / "derived/stock/analyst_coverage"),
            params.get("coverage_window_months", 6),
        )
        self.sequence = AnalystFactorHistory(config, provider, self.coverage)

    def dataset_identity(self):
        identity = super().dataset_identity()
        identity.update(
            coverage=self.coverage.identity(),
            membership="visible_analyst_coverage_before_normalization_and_label_join",
        )
        input_identity = getattr(self.sequence.provider, "dataset_identity", None)
        if callable(input_identity):
            identity["input_dataset"] = input_identity()
        return identity

    def load(self, trade_date):
        self.coverage.identity()
        require_date = getattr(self.sequence.provider, "require_date", None)
        if callable(require_date) and trade_date < self.sequence.first_date:
            require_date(trade_date)
        return super().load(trade_date)
