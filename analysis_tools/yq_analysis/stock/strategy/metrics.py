"""Stock portfolio diagnostics."""
from pathlib import Path

import numpy as np
import pandas as pd


def diagnose_stock_cash(report: dict, *, data_root: str | Path, signal_root: str | Path,
                        signal_id: str, top_n: int, rebalance_days: int = 5,
                        lot_size: int = 100, buy_cost_bps: float = 7,
                        threshold: float = .05) -> pd.DataFrame:
    """Explain high-cash holding periods for the full, unsliced stock strategy run.

    Reconstructs selected names using the preceding session's signal and the
    strict Top-N universe. Missing quotes do not promote lower-ranked stocks.
    This diagnostic follows the deliberately daily
    close-based pessimistic limit flags, rather than claiming a real order book.
    """
    data_root, signal_root = Path(data_root), Path(signal_root)
    daily = report["daily"]
    calendar = pd.read_parquet(data_root / "calendar/trade_cal_SSE.parquet")
    dates = sorted(calendar.loc[calendar.is_open == 1, "cal_date"].astype(int))
    records = []
    for i in range(0, len(daily), rebalance_days):
        period = daily.iloc[i:i + rebalance_days]
        if period.cash_ratio.max() <= threshold:
            continue
        row = period.iloc[0]
        date = int(row.trade_date)
        prior = max(d for d in dates if d < date)
        signal = pd.read_parquet(signal_root / str(prior // 10000) / f"{prior}.parquet",
                                 columns=["ts_code", signal_id])
        pv = pd.read_parquet(data_root / "chn_stock_data/daily/pv" / str(date // 10000) / f"{date}.parquet",
                             columns=["ts_code", "open", "high", "low", "close"])
        pv = pv.loc[np.isfinite(pv[["open", "high", "low", "close"]]).all(axis=1)
                    & pv[["open", "high", "low", "close"]].gt(0).all(axis=1)]
        selected = signal.loc[np.isfinite(signal[signal_id]) & ~signal.ts_code.str.upper().str.endswith(".BJ")]
        selected = selected.sort_values([signal_id, "ts_code"], ascending=[False, True]).head(top_n).merge(pv, on="ts_code", how="left")
        flags = pd.read_parquet(data_root / "chn_stock_data/daily/trade_filter" / str(date // 10000) / f"{date}.parquet",
                                columns=["ts_code", "is_limit_up"])
        selected = selected.merge(flags, on="ts_code", how="left")
        buyable = selected.loc[~selected.is_limit_up.fillna(False).astype(bool) & selected.open.notna()]
        minimum = buyable.open.min() * lot_size * (1 + buy_cost_bps / 10000)
        reason = ("all selected stocks limit-up" if selected.is_limit_up.fillna(False).all() else
                  "unfilled Top-N slots: limits / missing quotes" if len(buyable) < len(selected) else
                  "cash below cheapest executable lot" if row.cash < minimum + .05 else
                  "per-slot lot rounding / frozen prior holdings (no redistribution)")
        records.append({"rebalance_date": date, "signal_date": prior,
                        "selected": len(selected), "buyable": len(buyable),
                        "cash_after_rebalance": row.cash, "cheapest_lot_with_cost": minimum,
                        "max_cash_ratio(%)": period.cash_ratio.max() * 100, "reason": reason})
    return pd.DataFrame(records, columns=["rebalance_date", "signal_date", "selected", "buyable",
                                          "cash_after_rebalance", "cheapest_lot_with_cost",
                                          "max_cash_ratio(%)", "reason"])
