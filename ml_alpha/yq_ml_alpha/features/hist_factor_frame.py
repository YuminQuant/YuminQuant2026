"""HIST factor histories; label availability never defines graph membership."""
from yq_ml_alpha.config import _project_path
from yq_ml_alpha.data.hist_concepts import HistConcepts
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.graph_factor_frame import FactorSequenceProvider
from yq_ml_alpha.features.diversify_sequence import DiversifyHistory, DiversifySequenceProvider


class HistFactorFrameProvider(FactorSequenceProvider):
    def __init__(self, config, provider):
        super().__init__(config, provider)
        self.concepts = HistConcepts(
            _project_path(config.model.params.get("concept_root", "data/derived/stock/hist_concepts")),
            _project_path(config.model.params.get("basic_root", config.data_root / "chn_stock_data/daily/basic")),
        )

    def dataset_identity(self):
        return {"factor_history": super().dataset_identity()["factor_history"], "concepts": self.concepts.identity(),
                "market_cap": "daily_basic_total_mv"}

    def load(self, trade_date):
        self.concepts.identity()
        frame = super().load(trade_date)
        if not frame.empty:
            self.concepts.snapshot_date(trade_date)
        return frame


class HistDailyPriceVolumeHistory(DiversifyHistory):
    def __init__(self, config):
        super().__init__(config)
        self.concepts = HistConcepts(
            config.data_root / "derived" / "stock" / "hist_concepts",
            self.daily_root / "basic",
        )
        self._eligible = {}

    def _read_basic(self, date):
        basic = read_keyed_daily(self.daily_root / "basic", date, ["turnover_rate_f", "total_mv"])
        basic = basic.set_index("ts_code")
        self.concepts.remember_market_caps(date, basic.total_mv)
        return basic

    def symbols(self, date):
        symbols = super().symbols(date)
        if symbols and date not in self._eligible:
            self._eligible[date] = self.concepts.valid_market_cap_symbols(date, symbols)
        return self._eligible.get(date, [])

    def close(self):
        super().close()
        self._eligible.clear()
        self.concepts = HistConcepts(self.concepts.root, self.concepts.basic_root)


class HistDailyPriceVolumeProvider(DiversifySequenceProvider):
    """Daily price/volume with the same point-in-time graph as HIST."""

    def __init__(self, config):
        super().__init__(config, history=HistDailyPriceVolumeHistory(config))

    def dataset_identity(self):
        return {**super().dataset_identity(), "concepts": self.sequence.concepts.identity(),
                "market_cap": "daily_basic_positive_total_mv"}
