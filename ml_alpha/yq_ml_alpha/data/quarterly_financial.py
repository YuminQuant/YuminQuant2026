"""Versioned PIT event format for the DWZQ raw-financial factors."""
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from yq_ml_alpha.output import artifact_io as io


INCOME = (
    "operate_profit", "total_profit", "n_income_attr_p", "n_income",
    "t_compr_income", "compr_inc_attr_p", "non_oper_income", "non_oper_exp", "income_tax",
    "revenue", "total_revenue", "oper_cost", "total_cogs", "sell_exp", "admin_exp",
    "fin_exp", "biz_tax_surchg",
)
BALANCE = (
    "money_cap", "accounts_receiv", "accounts_receiv_bill", "oth_rcv_total", "inventories",
    "prepayment", "accounts_pay", "oth_pay_total", "payroll_payable", "taxes_payable",
    "total_assets", "total_liab_hldr_eqy", "total_cur_assets", "total_nca", "total_liab",
    "total_cur_liab", "fix_assets_total", "intan_assets", "defer_tax_assets", "total_hldr_eqy_inc_min_int",
    "total_hldr_eqy_exc_min_int", "total_share", "cap_rese", "surplus_rese", "undistr_porfit",
)
CASHFLOW = (
    "c_fr_sale_sg", "c_paid_goods_s", "c_paid_to_for_empl", "c_paid_for_taxes",
    "c_fr_oth_operate_a", "oth_cash_pay_oper_act", "c_inf_fr_operate_a", "st_cash_out_act",
    "n_cashflow_act", "c_cash_equ_beg_period", "c_cash_equ_end_period", "n_incr_cash_cash_equ",
    "c_pay_acq_const_fiolta", "stot_out_inv_act", "n_cashflow_inv_act",
    "stot_cashout_fnc_act", "n_cash_flows_fnc_act",
)
METRICS = INCOME + BALANCE + CASHFLOW
DEBT_FIELDS = ("st_borr", "st_bonds_payable", "non_cur_liab_due_1y", "lt_borr", "bond_payable")
FIELDS = METRICS + DEBT_FIELDS
FORMAL_EXTRA_FIELDS = ("basic_eps", "ebit")
KEYS = ["ts_code", "end_date", "available", "basis", "priority"]
DATASET = "derived/stock/financial_pit_quarterly"
VERSION = "financial_pit_quarterly_v1"
FLOW_STOCKS = ("c_cash_equ_beg_period", "c_cash_equ_end_period")
FORMAL = ("income", "balancesheet", "cashflow")
LOW_PRIORITY = ("forecast", "express")
# Same source-specific precedence as factor_engine's ReportTypePreference.
NATIVE_QUARTER_TYPES = {"income": (3, 2), "balancesheet": (1, 4), "cashflow": (3, 2)}


def _date(values):
    if pd.api.types.is_datetime64_any_dtype(values):
        values = values.dt.strftime("%Y%m%d")
    elif not pd.api.types.is_numeric_dtype(values):
        values = values.astype("string").str.replace("-", "", regex=False)
    dates = pd.to_numeric(values, errors="coerce").astype("Int32")
    return dates.where(dates.between(19000101, 21001231))


def _source_columns(source):
    if source == "income":
        return list(INCOME)
    if source == "balancesheet":
        return [*BALANCE, *DEBT_FIELDS]
    if source == "cashflow":
        return list(CASHFLOW)
    if source == "express":
        return ["revenue", "operate_profit", "total_profit", "n_income", "total_assets", "total_hldr_eqy_exc_min_int"]
    return ["net_profit_min", "net_profit_max"]


def _selected_source_columns(source, fields):
    columns = _source_columns(source)
    if fields is None:
        return columns
    if source == "income":
        columns.extend(FORMAL_EXTRA_FIELDS)
    return [column for column in columns if column in fields]


def _forecast_profit(frame):
    # Forecast bounds are in ten-thousand yuan, statements and express are in yuan.
    bounds = frame[["net_profit_min", "net_profit_max"]]
    return bounds.mean(axis=1) * 10_000


def _event_rows(frame, source, fields=None):
    frame = frame.copy()
    frame["available"] = _date(frame["ann_date"])
    frame["end_date"] = _date(frame["end_date"])
    frame["update"] = pd.to_numeric(frame.get("update_flag", 0), errors="coerce")
    values = _selected_source_columns(source, fields)
    frame[values] = frame[values].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if source in FORMAL:
        actual = _date(frame["f_ann_date"])
        # Both dates can be supplied for amendments. Use the later disclosure
        # rather than allowing a corrected value to appear in an earlier version.
        frame["available"] = actual.where(
            actual.notna() & (frame["available"].isna() | actual.gt(frame["available"])),
            frame["available"],
        )
        kind = pd.to_numeric(frame["report_type"], errors="coerce")
        # Tushare: 1/4 consolidated YTD, 2/3 consolidated single quarter.
        frame = frame.loc[kind.isin([1, 4] if source == "balancesheet" else [1, 2, 3, 4])].copy()
        kind = kind.loc[frame.index]
        frame["priority"] = np.where(kind.isin([3, 4]), 4, 3)
        frame["basis"] = np.where(kind.isin([2, 3]) | (source == "balancesheet"), "direct", "cumulative")
    else:
        frame["priority"] = 2 if source == "express" else 1
        frame["basis"] = "cumulative"
        if source == "express":
            frame["n_income_attr_p"] = frame.pop("n_income")
        else:
            frame["n_income_attr_p"] = _forecast_profit(frame)
            frame.drop(columns=values, inplace=True)
    frame = frame.dropna(subset=["ts_code", "end_date", "available"])
    frame = frame.loc[frame.end_date.mod(10000).isin([331, 630, 930, 1231])]
    return frame.reindex(columns=[*KEYS, "update", *(FIELDS if fields is None else fields)])


def _read_statement(root, year, name, fields=None):
    path = root / "chn_stock_data" / name / f"{year}.parquet"
    base = ["ts_code", "end_date", "ann_date"]
    values = _selected_source_columns(name, fields)
    columns = [*base, "update_flag", *values]
    if name in FORMAL:
        columns.extend(["f_ann_date", "report_type"])
        base.append("report_type")
    if name in LOW_PRIORITY and not io.exists(path):
        print(f"derive-financial-pit year={year} optional={name} missing", flush=True)
        return None
    try:
        frame = io.read_projected_frame(path, columns, required=base).reindex(columns=columns)
    except FileNotFoundError:
        if name not in LOW_PRIORITY:
            raise
        print(f"derive-financial-pit year={year} optional={name} missing", flush=True)
        return None
    return frame


def _read_source(root, year, name, fields=None):
    frame = _read_statement(root, year, name, fields)
    return None if frame is None else _event_rows(frame, name, fields)


def load_native_quarterly_events(root, first_year, last_year, fields):
    """Read original single-quarter flows and consolidated balance-sheet versions."""
    fields = tuple(fields)
    if not fields or not set(fields).issubset((*FIELDS, *FORMAL_EXTRA_FIELDS)):
        raise ValueError("invalid native quarterly financial field selection")
    jobs = [(year, name) for year in range(first_year, last_year + 1) for name in NATIVE_QUARTER_TYPES
            if _selected_source_columns(name, fields)]

    def read(job):
        year, name = job
        frame = _read_statement(root, year, name, fields)
        kind = pd.to_numeric(frame["report_type"], errors="coerce")
        frame = frame.loc[kind.isin(NATIVE_QUARTER_TYPES[name])].copy()
        announcement = _date(frame["ann_date"])
        actual = _date(frame["f_ann_date"])
        # Match FinancialPitIndex: the actual disclosure date takes precedence.
        frame["available"] = actual.fillna(announcement)
        frame["end_date"] = _date(frame["end_date"])
        frame["report_type"] = kind.loc[frame.index].astype("int8")
        frame["update"] = pd.to_numeric(frame["update_flag"], errors="coerce").fillna(0)
        frame["statement"] = name
        frame = frame.dropna(subset=["ts_code", "end_date", "available"])
        frame = frame.loc[frame.end_date.mod(10000).isin([331, 630, 930, 1231])]
        columns = _selected_source_columns(name, fields)
        frame[columns] = frame[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        return frame[["ts_code", "end_date", "available", "statement", "report_type", "update", *columns]]

    return pd.concat(io.ordered_io_map(read, jobs, root=root), ignore_index=True)


def load_formal_financial_events(root, first_year, last_year, fields):
    """Read only the required official statement fields, preserving announcement versions."""
    fields = tuple(fields)
    if not fields or not set(fields).issubset((*FIELDS, *FORMAL_EXTRA_FIELDS)):
        raise ValueError("invalid formal financial field selection")
    jobs = [(year, name) for year in range(first_year, last_year + 1) for name in FORMAL
            if _selected_source_columns(name, fields)]
    def read(job):
        return _read_source(root, *job, fields=fields)
    rows = pd.concat(io.ordered_io_map(read, jobs, root=root), ignore_index=True)
    rows = rows.sort_values("update", kind="stable", na_position="first")
    rows = rows.groupby(KEYS, as_index=False, sort=False, observed=True)[list(fields)].last()
    return rows.dropna(subset=list(fields), how="all")


def derive_quarterly_financial(data_root, start_year, end_year):
    """Write one independent partition per source announcement year."""
    if not 1900 <= start_year <= end_year <= 2100:
        raise ValueError("invalid financial PIT annual range")
    root = Path(data_root)
    output = root / DATASET
    io.mkdir(output, parents=True, exist_ok=True)
    for year in range(start_year, end_year + 1):
        pieces = [data for name in (*FORMAL, *LOW_PRIORITY)
                  if (data := _read_source(root, year, name)) is not None and not data.empty]
        if not pieces:
            raise ValueError(f"no financial PIT records for {year}")
        rows = pd.concat(pieces, ignore_index=True).sort_values("update", kind="stable", na_position="first")
        # Take the latest populated cell, including across statement types on the same date.
        rows = rows.groupby(KEYS, as_index=False, sort=False, observed=True)[list(FIELDS)].last()
        rows = rows.dropna(subset=list(FIELDS), how="all").sort_values(KEYS, kind="stable")
        rows["available"] = rows["available"].astype("int32")
        rows["end_date"] = rows["end_date"].astype("int32")
        rows["priority"] = rows["priority"].astype("int8")
        rows[list(FIELDS)] = rows[list(FIELDS)].astype("float64")
        path = output / f"{year}.parquet"
        if io.backend(path):
            io.write_parquet(rows, path, index=False)
        else:
            temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
            try:
                io.write_parquet(rows, temporary, index=False)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"derive-financial-pit year={year} events={len(rows)} path={path}", flush=True)
        yield path
