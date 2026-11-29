"""Fixed dual-path GSM and contemporaneous CNE6 stock risk exposures."""
import numpy as np
import pandas as pd

from yq_ml_alpha.data.daily_tensor_sequence import shared_prediction_day
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.features.gsm_alpha import DEFINITION_VERSION, GsmHistory
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


class GsmRiskHistory(GsmHistory):
    def __init__(self, config):
        self.risk_columns = list(config.features.params['barra_columns'])
        if len(self.risk_columns) != 9 or len(set(self.risk_columns)) != 9:
            raise ValueError('GSM risk inputs require nine distinct Barra style columns')
        super().__init__(config, extra_columns=self.risk_columns)
        if self.branches != ['5m', 'daily']:
            raise ValueError('GSM risk inputs require both the minute and daily branches')
        self.barra_root = config.data_root / 'barra' / 'stock' / 'daily' / 'CNE6'

    def _load_day(self, date):
        key = ('gsm_risk_section', self.market_key, self.barra_root, tuple(self.risk_columns), date)
        return shared_prediction_day(key, lambda: self._load_risk_section(date))

    def _load_risk_section(self, date):
        gsm = super()._load_day(date)
        if gsm.empty:
            return gsm.reindex(columns=self.columns).astype(np.float32)
        with transient_parquet_tables():
            barra = read_keyed_daily(self.barra_root, date, self.risk_columns).set_index('ts_code')
        risk = barra.reindex(gsm.index)[self.risk_columns].to_numpy(dtype=np.float64, na_value=np.nan)
        values = np.empty((len(gsm), len(self.columns)), dtype=np.float32)
        values[:, :len(self.gsm_columns)] = gsm.to_numpy(copy=False)
        values[:, len(self.gsm_columns):] = zscore_observed(risk)
        return pd.DataFrame(values, index=gsm.index, columns=self.columns, copy=False)


class GsmRiskProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(GsmRiskHistory(config))

    def dataset_identity(self):
        return {'kind': 'gsm_dual_with_barra_v1', 'gsm_definition_version': DEFINITION_VERSION,
                'branches': self.sequence.branches, 'risk_normalization': 'section_zscore_then_zero'}
