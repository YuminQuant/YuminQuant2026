"""Point-in-time style and industry inputs shared by AI+HI stock models."""
from contextlib import closing, contextmanager
from pathlib import Path

from yq_ml_alpha.data.daily_tensor_sequence import shared_prediction_day
from yq_ml_alpha.data.stores import read_keyed_daily
from yq_ml_alpha.features.industry_membership import IndustryMembership
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.parquet_reader import transient_parquet_tables


class BarraStyleSource:
    def __init__(self, root, columns):
        self.root = Path(root)
        self.columns = list(columns)
        self.days = {}

    def _load_day(self, date):
        with transient_parquet_tables():
            return read_keyed_daily(self.root, date, self.columns).set_index("ts_code")[self.columns]

    def _shared_day(self, date):
        key = ("barra_style", self.root, tuple(self.columns), date)
        return shared_prediction_day(key, lambda: self._load_day(date))

    def day(self, date):
        if date not in self.days:
            self.days[date] = self._shared_day(date)
        return self.days[date]

    @contextmanager
    def prefetch(self, dates):
        missing = [date for date in dict.fromkeys(dates) if date not in self.days]
        if artifact_io.backend(self.root) and missing:
            with closing(artifact_io.ordered_io_map(self._shared_day, missing, root=self.root)) as reads:
                self.days.update(zip(missing, reads))
        yield

    def close(self):
        self.days.clear()


def read_citic_membership(path):
    columns = ["ts_code", "l1_code", "in_date", "out_date"]
    frame = artifact_io.read_projected_frame(Path(path), columns, required=columns)
    return IndustryMembership(frame, sorted(frame["l1_code"].dropna().unique()))
