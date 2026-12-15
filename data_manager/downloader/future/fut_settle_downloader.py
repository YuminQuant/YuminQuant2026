from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data_manager.core import BaseDownloader, ConfigManager
from data_manager.core.daily_storage import daily_file_path


class FutureSettleDownloader(BaseDownloader):
    """Store daily futures settlement parameters by exchange."""

    EXCHANGES = ("SHFE", "DCE", "CZCE", "CFFEX", "INE", "GFEX")
    VALUE_COLUMNS = (
        "settle",
        "trading_fee_rate",
        "trading_fee",
        "delivery_fee",
        "b_hedging_margin_rate",
        "s_hedging_margin_rate",
        "long_margin_rate",
        "short_margin_rate",
        "offset_today_fee",
    )
    COLUMNS = ("ts_code", "trade_date", *VALUE_COLUMNS, "exchange")

    def __init__(self):
        config = ConfigManager().config
        api = config["api"]
        rate_limit = int(api["rate_limits"].get("fut_settle", 480))
        self.page_limit = int(api.get("page_limits", {}).get("fut_settle", 1600))
        if rate_limit <= 0 or self.page_limit <= 0:
            raise ValueError("fut_settle rate and page limits must be positive")
        super().__init__(rate_limit=rate_limit)
        paths = self.config["paths"]
        root = Path(self.base_data_dir)
        self.save_dir = root / paths.get("fut_settle_dir", "future_data/basic/settle")
        self.daily_dir = root / paths.get("fut_daily_dir", "future_data/daily")
        self.calendar_dir = root / paths.get("calendar_dir", "calendar")

    def _request_page(self, exchange, trade_date, offset):
        for attempt in range(1, 4):
            self.safe_sleep()
            try:
                return self.pro.fut_settle(
                    exchange=exchange,
                    trade_date=trade_date,
                    fields=",".join(self.COLUMNS),
                    limit=self.page_limit,
                    offset=offset,
                )
            except Exception as exc:
                self.logger.warning(
                    f"fut_settle {exchange} {trade_date} offset={offset} attempt={attempt}/3: {exc}"
                )
                if attempt == 3:
                    raise

    def _fetch_day(self, exchange, trade_date):
        pages = []
        seen_codes = set()
        offset = 0
        scope = f"fut_settle {exchange} {trade_date}"
        # A server-side cap can produce a short page even if there are more rows.
        while True:
            page = self._request_page(exchange, trade_date, offset)
            if not isinstance(page, pd.DataFrame) or len(page) > self.page_limit:
                raise ValueError(f"{scope}: invalid page at offset={offset}")
            if page.empty:
                break
            missing = set(self.COLUMNS).difference(page.columns)
            if missing:
                raise ValueError(f"{scope}: missing fields {sorted(missing)}")
            valid_date = page["trade_date"].astype(str).eq(trade_date).all()
            valid_exchange = page["exchange"].eq(exchange).all()
            if not valid_date or not valid_exchange:
                raise ValueError(f"{scope}: unexpected date or exchange at offset={offset}")
            codes = page["ts_code"]
            if codes.isna().any() or codes.astype(str).str.strip().eq("").any():
                raise ValueError(f"{scope}: missing contract code at offset={offset}")
            if codes.duplicated().any() or seen_codes.intersection(codes):
                raise ValueError(f"{scope}: repeated contract at offset={offset}")
            seen_codes.update(codes)
            pages.append(page.loc[:, list(self.COLUMNS)])
            offset += len(page)

        if not pages:
            return pd.DataFrame()
        frame = pd.concat(pages, ignore_index=True)
        frame["trade_date"] = frame["trade_date"].astype("int32")
        for column in self.VALUE_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
        return frame.sort_values("ts_code", ignore_index=True)

    SUFFIX = {"CFFEX": "CFX", "SHFE": "SHF", "CZCE": "ZCE", "DCE": "DCE", "GFEX": "GFE", "INE": "INE"}
    COSTS = ("long_margin_rate", "short_margin_rate", "trading_fee", "trading_fee_rate", "offset_today_fee")

    @classmethod
    def _usable(cls, frame, exchange):
        margins = frame[["long_margin_rate", "short_margin_rate"]]
        ceiling = 100 if exchange in ("CFFEX", "CZCE") else 1
        valid = (margins.gt(0) & margins.le(ceiling)).all(axis=1)
        amount, rate = frame.trading_fee, frame.trading_fee_rate
        fixed = amount.ge(0) & np.isfinite(amount)
        proportional = rate.ge(0) & np.isfinite(rate)
        if exchange == "CFFEX":
            equity = frame.ts_code.str.match(r"^(IF|IH|IC|IM)\d")
            return valid & ((equity & proportional) | (~equity & fixed))
        return valid & (fixed | proportional)

    def _snapshot(self, exchange, day, path, previous):
        def read(file, date):
            if not file.is_file():
                return pd.DataFrame(columns=self.COLUMNS)
            data = pd.read_parquet(file)
            if (not data.trade_date.eq(date).all() or not data.exchange.eq(exchange).all()
                    or data.ts_code.isna().any() or data.ts_code.duplicated().any()):
                raise ValueError(f"Invalid settlement keys in {file}")
            return data

        def actual(data, date):
            if data.empty:
                return set()
            valid = self._usable(data, exchange)
            if "cost_source_date" in data:
                valid &= data.cost_source_date.eq(date)
            return set(data.loc[valid, "ts_code"])

        daily = Path(daily_file_path(self.daily_dir, day))
        old = read(path, day)
        expected = set(old.ts_code)
        if daily.is_file():
            codes = pd.read_parquet(daily, columns=["ts_code"]).ts_code
            expected.update(codes[codes.str.fullmatch(r"[A-Z]+(?<!TAS)[0-9]{3,4}\." + self.SUFFIX[exchange], na=False)])
        if not old.empty and expected <= actual(old, day) and daily.is_file():
            return None

        # Retry the primary source first. Keep good rows if the new page is partial.
        fresh = self._fetch_day(exchange, str(day))
        pieces = [x for x in (old, fresh) if not x.empty]
        if pieces:
            combined = pd.concat(pieces, ignore_index=True)
            if "cost_source_date" in combined:
                combined["cost_source_date"] = combined.cost_source_date.fillna(day)
            else:
                combined["cost_source_date"] = day
            combined["_primary"] = self._usable(combined, exchange) & combined.cost_source_date.eq(day)
            frame = combined.sort_values("_primary", kind="stable").drop_duplicates("ts_code", keep="last")
            frame = frame.drop(columns="_primary").set_index("ts_code")
        else:
            frame = pd.DataFrame(columns=[*self.COLUMNS, "cost_source_date"]).set_index("ts_code")
        expected.update(frame.index)
        good = actual(frame.reset_index(), day)
        if previous is not None and (expected - good or not daily.is_file() or frame.empty):
            prior = read(Path(daily_file_path(self.save_dir / exchange, previous)), previous)
            if prior.empty:
                prior = self._fetch_day(exchange, str(previous))
            available = actual(prior, previous)
            if not daily.is_file() or not expected:
                expected.update(available)
            fallback = sorted((expected - good) & available)
            if fallback:
                # Copy only contract costs. Never carry forward the settlement price.
                frame = frame.reindex(frame.index.union(fallback))
                frame.loc[fallback, list(self.COSTS)] = prior.set_index("ts_code").loc[fallback, list(self.COSTS)]
                frame.loc[fallback, "cost_source_date"] = previous
                self.logger.warning(f"fut_settle {exchange} {day}: costs from {previous}: {fallback}")
                good.update(fallback)
        if expected - good:
            self.logger.warning(f"fut_settle {exchange} {day}: unavailable {sorted(expected - good)}")
        if not good:
            raise ValueError(f"fut_settle {exchange} {day}: no usable snapshot")
        frame.index.name = "ts_code"
        frame["trade_date"] = np.int32(day)
        frame["exchange"] = exchange
        frame["cost_source_date"] = frame.cost_source_date.astype("int32")
        frame[list(self.VALUE_COLUMNS)] = frame[list(self.VALUE_COLUMNS)].astype("float64")
        return frame.sort_index().reset_index()

    def sync(self, start_date=None, target_end_date=None):
        end = target_end_date or datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d")
        start = start_date or end
        if datetime.strptime(start, "%Y%m%d") > datetime.strptime(end, "%Y%m%d"):
            raise ValueError("fut_settle start_date must be on or before end_date")

        for exchange in self.EXCHANGES:
            calendar = pd.read_parquet(
                self.calendar_dir / f"trade_cal_{exchange}.parquet",
                columns=["cal_date", "is_open"],
            )
            dates = sorted(calendar.loc[calendar.is_open.eq(1), "cal_date"].astype(int).unique())
            for index, day in enumerate(dates):
                if not int(start) <= day <= int(end):
                    continue
                trade_date = str(day)
                path = Path(daily_file_path(self.save_dir / exchange, day))
                frame = self._snapshot(exchange, day, path, dates[index - 1] if index else None)
                if frame is None:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
                try:
                    table = pa.Table.from_pandas(frame, preserve_index=False)
                    schema = pa.schema([(name, pa.string() if name in ("ts_code", "exchange") else field.type)
                                        for name, field in zip(table.column_names, table.schema)])
                    pq.write_table(table.cast(schema), temp)
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
                self.logger.info(f"fut_settle {exchange} {trade_date}: saved {len(frame)} rows to {path}")
