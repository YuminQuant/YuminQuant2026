"""Read 48-point amount-bar window vectors in aligned daily cross-sections."""
import numpy as np
import pandas as pd
import pyarrow as pa

from yq_ml_alpha.data.daily_tensor_sequence import DailyTensorSequence
from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import daily_path
from yq_ml_alpha.data.universe import Universe
from yq_ml_alpha.features.daily_sequence import DailySequenceProvider
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


BAR_COUNT = 48
WINDOWS = (10, 20, 40)
WIDTH = 1200
DEFINITION_VERSION = 3
FEATURE_COLUMN = f'logsig_{BAR_COUNT}'
COLUMNS = [FEATURE_COLUMN]


def _matrix(column, path):
    array = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
    width = len(WINDOWS) * WIDTH
    if (not pa.types.is_fixed_size_list(array.type) or array.type.list_size != width
            or array.type.value_type != pa.float32() or array.null_count):
        raise ValueError(f'invalid amount-bar Logsig shape or null vectors: {path}')
    values = array.values.slice(array.offset * width, len(array) * width)
    if values.null_count:
        raise ValueError(f'null amount-bar Logsig feature: {path}')
    return values.to_numpy(zero_copy_only=True).reshape(len(array), len(WINDOWS), WIDTH)


class AmountBarHistory(DailyTensorSequence):
    prediction_day_only = True

    def __init__(self, config):
        super().__init__(config.features.root, COLUMNS, (len(COLUMNS),), length=1)
        self.filters = TradeFilters(config.filters, config.data_root)
        self.universe = Universe(config.universe.id, config.data_root)
        self.ram_dtype = np.dtype(config.features.params['ram_dtype'])
        self.eps = config.model.params['eps']
        self.values = {}

    def _load_day(self, date):
        path = daily_path(self.root, date)
        with transient_parquet_tables():
            table = artifact_io.read_arrow_table(path, columns=['trade_date', 'ts_code', 'definition_version', *self.columns])
        keys = table.select(['trade_date', 'ts_code', 'definition_version']).to_pandas()
        if (keys.isna().any().any() or keys.ts_code.duplicated().any() or not keys.trade_date.eq(date).all()
                or not keys.definition_version.eq(DEFINITION_VERSION).all()):
            raise ValueError(f'invalid amount-bar feature keys or definition: {path}')
        frame = keys[['trade_date', 'ts_code']].assign(row=np.arange(len(keys)))
        selected = self.filters.apply(self.universe.filter(frame, date), date).sort_values('ts_code')
        symbols = pd.Index(selected.ts_code, name='ts_code')
        rows = selected.row.to_numpy(dtype=np.intp)
        return symbols, rows, _matrix(table[FEATURE_COLUMN], path)

    def _remember(self, date, loaded):
        symbols, rows, source = loaded
        values = source[rows]  # writable float32, independent of the Arrow buffers
        if not np.isfinite(values).all():
            raise ValueError(f'nonfinite amount-bar Logsig values on {date}')
        if len(values):
            values -= values.mean(axis=0, dtype=np.float64).astype(np.float32)
            std = np.sqrt(np.einsum('ijk,ijk->jk', values, values, dtype=np.float64) / len(values))
            values /= np.where(std > self.eps, std, 1).astype(np.float32)
            values[:, std <= self.eps] = 0
        normalized = values.astype(self.ram_dtype, copy=False)
        self.values[date] = normalized
        frame = super()._remember(date, pd.DataFrame(index=symbols))
        self.cache[date] = frame, self.cache[date][1] + normalized.nbytes
        return frame

    def inputs(self, date, symbols):
        frame = self.day(date)
        if not np.array_equal(frame.index.to_numpy(copy=False), symbols):
            raise ValueError(f'amount-bar model requires the full ordered cross-section on {date}')
        return self.values[date]

    def close(self):
        super().close()
        self.values.clear()


class AmountBarProvider(DailySequenceProvider):
    def __init__(self, config):
        super().__init__(AmountBarHistory(config))

    def dataset_identity(self):
        return {'kind': 'amount_bar_multiwindow', 'definition_version': DEFINITION_VERSION,
                'bar_count': BAR_COUNT, 'windows': WINDOWS,
                'logsig_width': WIDTH, 'normalization': 'date_cross_section_zscore',
                'ram_dtype': self.sequence.ram_dtype.name}
