"""Local analyst-report events; forecasts are labels, never text-model inputs."""
from __future__ import annotations
from yq_ml_alpha.output import artifact_io as data_io

from contextlib import contextmanager
from contextvars import ContextVar
import re
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.data.filters import TradeFilters
from yq_ml_alpha.data.stores import daily_path
from yq_ml_alpha.data.universe import Universe


EVENT_KEY = ["report_date", "ts_code", "org_name", "report_title"]
TEXT_COLUMNS = [*EVENT_KEY, "name", "report_type"]
_prediction_inputs = ContextVar("report_prediction_inputs", default=None)


@contextmanager
def report_prediction_inputs():
    """Share read-only events and eligible stocks for the current prediction batch."""
    token = _prediction_inputs.set(({}, {}))
    try:
        yield
    finally:
        _prediction_inputs.reset(token)


def clean_report_titles(frame):
    for title, name, code in frame[["report_title", "name", "ts_code"]].itertuples(index=False, name=None):
        text = str(title)
        if name:
            text = text.replace(str(name), "")
        text = text.replace(str(code), "").replace(str(code).split(".")[0], "")
        yield re.sub(r"[\x00-\x1f]+", " ", text).strip(" ：:，,（）()")


def revision_quantiles(target):
    """Empirical CDF with midpoint ranks for duplicate revisions."""
    values, counts = np.unique(target, return_counts=True)
    return values, (np.cumsum(counts) - counts / 2) / counts.sum()


class AnalystReportDataset:
    """Read annual report_rc files without writing a derived table or disk cache."""

    feature_columns = ["report_title"]

    def __init__(self, config, calendar):
        self.config = config
        self.calendar = calendar
        self.feature_provider = self
        self.universe = Universe(config.universe.id, config.data_root)
        self.filters = TradeFilters(config.filters, config.data_root)
        self.files = {int(p.stem): p for p in data_io.glob(config.features.root, "*.parquet")
                      if p.stem.isdigit()}
        if not self.files:
            raise FileNotFoundError(f"no annual analyst reports: {config.features.root}")
        self.revision_months = int(config.features.params.get("revision_lookback_months", 12))
        if self.revision_months <= 0:
            raise ValueError("revision_lookback_months must be positive")

    def dataset_identity(self):
        return {
            "format": "report_rc_title_v2",
            "availability": "strict_next_open_after_report_date",
            "label": "current_calendar_year_Q4_np_vs_previous_distinct_report_day",
            "revision_lookback_months": self.revision_months,
            "conflicting_forecast": "earliest_create_time",
            "ambiguous_previous_day": "missing_label",
            "event_key": EVENT_KEY,
        }

    def prediction_events(self, dates):
        inputs = _prediction_inputs.get()
        if inputs is None:
            return self.load(dates, include_label=False, split_name="predict")
        frames, _ = inputs
        key = (self.config.features.root, tuple(dates))
        if key not in frames:
            frames[key] = self.load(dates, include_label=False, split_name="predict")
        return frames[key]

    def prediction_stock_pool(self, date):
        inputs = _prediction_inputs.get()
        if inputs is None:
            return self._prediction_stock_pool(date)
        _, pools = inputs
        key = (self.config.output.base_root, self.config.data_root, self.config.universe, self.config.filters, date)
        if key not in pools:
            pools[key] = self._prediction_stock_pool(date)
        return pools[key]

    def _prediction_stock_pool(self, date):
        base = daily_path(self.config.output.base_root, date)
        listed = data_io.read_parquet(base, columns=["ts_code"])
        return frozenset(self.filter(listed, date)["ts_code"])

    def load(self, dates, *, include_label, split_name):
        started = perf_counter()
        if not dates:
            return pd.DataFrame(columns=[*TEXT_COLUMNS, "trade_date", self.config.label.id])
        # The previous open itself is included: its reports become visible on dates[0].
        lower = self.calendar.previous_open(min(dates))
        if lower is None:
            raise ValueError("report events require calendar history before the first sample")
        read_lower = pd.to_datetime(str(lower))
        if include_label:
            read_lower -= pd.DateOffset(months=self.revision_months)
        columns = TEXT_COLUMNS + (["quarter", "np", "create_time"] if include_label else [])
        parts = []
        rows = 0
        def read_year(year):
            if year not in self.files:
                raise FileNotFoundError(f"missing analyst report year: {year}")
            table = data_io.read_parquet(self.files[year], columns=columns)
            table = table.loc[
                (table.report_date >= int(read_lower.strftime("%Y%m%d")))
                & (table.report_date < max(dates))
            ].copy()
            return year, table

        years = range(max(read_lower.year, min(self.files)), max(dates) // 10000 + 1)
        for year, table in data_io.ordered_io_map(read_year, years, root=self.config.features.root):
            parts.append(table)
            rows += len(table)
            print(f"ml-alpha reports {split_name} year={year} rows={len(table)} "
                  f"loaded_rows={rows} elapsed_s={perf_counter() - started:.1f}", flush=True)
        if not parts:
            raise ValueError(f"no source files cover {split_name}")
        frame = pd.concat(parts, ignore_index=True)
        for column in TEXT_COLUMNS:
            if column != "report_date":
                frame[column] = frame[column].fillna("").astype(str).str.strip()
        frame = frame.loc[
            frame.ts_code.ne("") & frame.org_name.ne("") & frame.report_title.ne("")
            & frame.report_type.ne("非个股")
        ].copy()
        if include_label:
            frame = self._attach_revision(frame)
        else:
            frame = frame.drop_duplicates(EVENT_KEY)
        # Publication dates have no intraday timestamps. A weekend/holiday report
        # maps to the next session too; no reports are lost to daily sampling.
        opens = np.asarray(self.calendar.dates, dtype=np.int64)
        positions = np.searchsorted(opens, frame.report_date.to_numpy(), side="right")
        frame = frame.loc[positions < len(opens)].copy()
        frame["trade_date"] = opens[positions[positions < len(opens)]]
        frame = frame.loc[frame.trade_date.isin(dates)].copy()
        if include_label:
            frame = frame.loc[np.isfinite(frame[self.config.label.id])].copy()
            filtered = []
            for date, daily in frame.groupby("trade_date", sort=True):
                filtered.append(self.filter(daily, int(date)))
            if filtered:
                frame = pd.concat(filtered, ignore_index=True)
        frame = frame.sort_values(["trade_date", *EVENT_KEY], kind="mergesort").reset_index(drop=True)
        print(f"ml-alpha reports {split_name} events={len(frame)} "
              f"elapsed_s={perf_counter() - started:.1f}", flush=True)
        return frame

    def _attach_revision(self, frame):
        events = frame.drop_duplicates(EVENT_KEY)[TEXT_COLUMNS].copy()
        forecasts = frame.loc[
            frame.quarter.fillna("").str.match(r"^\d{4}Q4$")
        ].copy()
        forecasts["forecast_year"] = forecasts.quarter.str[:4].astype(int)
        forecasts["np"] = pd.to_numeric(forecasts["np"], errors="coerce")
        forecasts.loc[~np.isfinite(forecasts["np"]), "np"] = np.nan
        keys = [*EVENT_KEY, "forecast_year"]
        conflicts = forecasts.groupby(keys)["np"].nunique()
        conflict_keys = conflicts.index[conflicts.gt(1)]
        if len(conflict_keys):
            conflicting = pd.MultiIndex.from_frame(forecasts[keys]).isin(conflict_keys)
            candidates = forecasts.loc[conflicting & forecasts.np.notna(), keys + ["np", "create_time"]].copy()
            candidates["create_time"] = pd.to_datetime(candidates.create_time, errors="coerce", utc=True)
            earliest = candidates.groupby(keys)["create_time"].transform("min")
            candidates = candidates.loc[candidates.create_time.eq(earliest)]
            # If no timestamp is usable or the earliest rows still disagree, that forecast is unknown.
            agreed = candidates.groupby(keys)["np"].transform("nunique").eq(1)
            forecasts.loc[conflicting, "np"] = np.nan
            forecasts.loc[candidates.index[agreed], "np"] = candidates.loc[agreed, "np"]
            print(f"ml-alpha reports conflicting_forecasts={len(conflict_keys)} "
                  f"resolved_earliest={len(candidates.loc[agreed, keys].drop_duplicates())}", flush=True)
        forecasts = forecasts.sort_values("np", na_position="last").drop_duplicates(keys)
        group = ["ts_code", "org_name", "forecast_year"]
        day_key = [*group, "report_date"]
        # Several reports on the same date have no reliable publication order.
        # Only an unambiguous preceding day may supply the comparison forecast.
        daily = forecasts.groupby(day_key)["np"].agg(["first", "nunique"]).reset_index()
        daily.loc[daily["nunique"] != 1, "first"] = np.nan
        daily = daily.sort_values(day_key)
        prior = daily.groupby(group)
        daily["previous_np"] = prior["first"].shift(1)
        daily["previous_date"] = prior["report_date"].shift(1)
        forecasts = forecasts.merge(daily[day_key + ["previous_np", "previous_date"]],
                                    on=day_key, how="left", validate="many_to_one")
        lower = pd.to_datetime(forecasts.report_date.astype(str)) - pd.DateOffset(months=self.revision_months)
        prior_dates = pd.to_datetime(
            forecasts.previous_date.fillna(0).astype("int64").astype(str),
            format="%Y%m%d", errors="coerce",
        )
        usable = ((forecasts.forecast_year == forecasts.report_date // 10000)
                  & forecasts.previous_np.notna() & forecasts.previous_np.ne(0)
                  & prior_dates.ge(lower))
        forecasts[self.config.label.id] = np.nan
        forecasts.loc[usable, self.config.label.id] = (
            (forecasts.loc[usable, "np"] - forecasts.loc[usable, "previous_np"])
            / forecasts.loc[usable, "previous_np"].abs()
        )
        current = forecasts.loc[
            forecasts.forecast_year == forecasts.report_date // 10000,
            [*EVENT_KEY, self.config.label.id],
        ]
        return events.merge(current, on=EVENT_KEY, how="left", validate="one_to_one")

    def filter(self, frame, date):
        return self.filters.apply(self.universe.filter(frame, date), date)
