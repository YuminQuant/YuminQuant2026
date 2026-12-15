import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from data_manager import (
    AnalystReportDownloader,
    BalanceSheetDownloader,
    CalendarDownloader,
    ConfigManager,
    CashFlowDownloader,
    DividendDownloader,
    ETFAdjFactorDownloader,
    ETFBasicDownloader,
    ETFDailyPVDownloader,
    ETFIndexDownloader,
    ETFMinuteDownloader,
    ETFShareSizeDownloader,
    ExpressDownloader,
    ForecastDownloader,
    FutureBasicDownloader,
    FutureDailyDownloader,
    FutureLimitDownloader,
    FutureMappingDownloader,
    FutureMinuteDownloader,
    FutureSettleDownloader,
    FutureTradeParamDownloader,
    FundBasicDownloader,
    FundPortfolioDownloader,
    FundCompanyDownloader,
    FundManagerDownloader,
    FundBenchmarkDownloader,
    FundShareDownloader,
    FundNavDownloader,
    FundDividendDownloader,
    FundFactorProDownloader,
    HKBasicDownloader,
    HKCalendarDownloader,
    IncomeDownloader,
    MainBusinessDownloader,
    CIMemberDownloader,
    CIDailyDownloader,
    IndexDailyDownloader,
    IndexWeightDownloader,
    IndexBasicDownloader,
    IndexClassifyDownloader,
    OptionBasicDownloader,
    OptionDailyDownloader,
    OptionMinuteDownloader,
    QuantLogger,
    StDownloader,
    StockAdjFactorDownloader,
    StockBasicDownloader,
    StockDailyBasicDownloader,
    StockDailyLimitDownloader,
    StockDailyPVDownloader,
    StockMinuteDownloader,
    StockMoneyflowDownloader,
    StockSuspendDownloader,
    SWDailyDownloader,
    SWMemberDownloader,
    USBasicDownloader,
    USCalendarDownloader,
)
from data_manager.processor import StockTradeFilterBuilder
from scripts.data_update_storage import compact_index_daily, hdfs_deployment, publish_stage


DEFAULT_START_DATES = {
    "calendar": "20090101",
    "stock": "20090101",
    "stock_st": "20160101",
    "stock_alt": "20100101",
    "future": "20090101",
    "future_minute": "20100101",
    "etf": "20090101",
    "index_daily": "20090101",
    "index_weight": "20090101",
    "index_industry_daily": "20090101",
    "option": "20150209",
    "hk_calendar_year": 2000,
    "us_calendar_year": 1980,
}


def bj_today():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d")


def iter_calendar_dates(start_date, end_date):
    start = datetime.strptime(start_date, "%Y%m%d")
    end = datetime.strptime(end_date, "%Y%m%d")
    current = start
    while current <= end:
        yield current.strftime("%Y%m%d")
        current += timedelta(days=1)


FINANCIAL_STATEMENT_SUFFIXES = {"0331", "0630", "0930", "1231"}
MAINBZ_CHECKPOINT_SUFFIXES = {"0430", "0831", "1031"}


def report_periods(start, end, preceding=0):
    periods = [f"{year}{suffix}" for year in range(int(start[:4]) - 1, int(end[:4]) + 1)
               for suffix in sorted(FINANCIAL_STATEMENT_SUFFIXES)]
    prior = [period for period in periods if period < start]
    return (prior[-preceding:] if preceding else []) + [p for p in periods if start <= p <= end]


def mainbz_periods_for_check_date(date):
    if len(date) != 8 or date[4:] not in MAINBZ_CHECKPOINT_SUFFIXES:
        return []
    year = int(date[:4])
    suffix = date[4:]
    if suffix == "0430":
        return [f"{year - 1}1231", f"{year}0331"]
    if suffix == "0831":
        return [f"{year}0630"]
    if suffix == "1031":
        return [f"{year}0930"]
    return []


def run_task(logger, name, fn):
    logger.info(f">>> 开始任务: {name}")
    fn()
    logger.info(f"<<< 完成任务: {name}")


def update_calendar(args, logger):
    end_date = args.calendar_end_date or f"{bj_today()[:4]}1231"
    start_date = DEFAULT_START_DATES["calendar"] if args.factor_inputs else (args.start_date or DEFAULT_START_DATES["calendar"])
    end_date = max(end_date, args.end_date or end_date)
    run_task(
        logger,
        "calendar",
        lambda: CalendarDownloader().sync(
            start_date=start_date,
            target_end_date=end_date,
        ),
    )


def update_stock_static(logger):
    run_task(logger, "stock_static", lambda: StockBasicDownloader().sync())


def update_index_static(logger):
    tasks = [
        ("index_basic", lambda: IndexBasicDownloader().sync()),
        ("index_classify", lambda: IndexClassifyDownloader().sync()),
        ("sw_member", lambda: SWMemberDownloader().sync()),
        ("ci_member", lambda: CIMemberDownloader().sync()),
    ]
    for name, fn in tasks:
        run_task(logger, name, fn)


def update_index_daily(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["index_daily"]
    end_date = args.end_date or bj_today()
    downloader = IndexDailyDownloader()
    if args.ts_code:
        run_task(
            logger,
            f"index_daily_{args.ts_code.strip().upper()}",
            lambda: downloader.sync(
                args.ts_code.strip().upper(),
                start_date=start_date,
                target_end_date=end_date,
                list_date=args.list_date,
            ),
        )
    else:
        run_task(
            logger,
            "index_daily",
            lambda: downloader.sync_many(
                start_date=start_date,
                target_end_date=end_date,
            ),
        )


def update_index_weight(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["index_weight"]
    end_date = args.end_date
    downloader = IndexWeightDownloader()
    if args.ts_code:
        run_task(
            logger,
            f"index_weight_{args.ts_code.strip().upper()}",
            lambda: downloader.sync(
                args.ts_code.strip().upper(),
                start_date=start_date,
                target_end_date=end_date,
            ),
        )
    else:
        for spec in IndexDailyDownloader.DEFAULT_BROAD_BASE_INDEXES:
            code = spec["ts_code"]
            list_date = spec.get("list_date", start_date)
            run_task(
                logger,
                f"index_weight_{code}",
                lambda code=code, list_date=list_date: downloader.sync(
                    code,
                    start_date=max(start_date, list_date),
                    target_end_date=end_date,
                ),
            )


def update_index_industry_daily(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["index_industry_daily"]
    end_date = args.end_date or bj_today()
    tasks = [
        ("sw_daily", lambda: SWDailyDownloader().sync(start_date, end_date)),
        ("ci_daily", lambda: CIDailyDownloader().sync(start_date, end_date)),
    ]
    for name, fn in tasks:
        run_task(logger, name, fn)


def update_etf_static(logger):
    tasks = [
        ("etf_basic", lambda: ETFBasicDownloader().sync()),
        ("etf_index", lambda: ETFIndexDownloader().sync()),
    ]
    for name, fn in tasks:
        run_task(logger, name, fn)


def update_option_static(logger):
    run_task(logger, "option_basic", lambda: OptionBasicDownloader().sync())


def update_hk_static(logger):
    tasks = [
        ("hk_basic", lambda: HKBasicDownloader().sync()),
        (
            "hk_calendar",
            lambda: HKCalendarDownloader().sync(
                start_year=DEFAULT_START_DATES["hk_calendar_year"]
            ),
        ),
    ]
    for name, fn in tasks:
        run_task(logger, name, fn)


def update_us_static(logger):
    tasks = [
        ("us_basic", lambda: USBasicDownloader().sync()),
        (
            "us_calendar",
            lambda: USCalendarDownloader().sync(
                start_year=DEFAULT_START_DATES["us_calendar_year"]
            ),
        ),
    ]
    for name, fn in tasks:
        run_task(logger, name, fn)


def update_static_all(logger):
    update_calendar(argparse.Namespace(start_date=None, end_date=None, calendar_end_date=None, factor_inputs=False), logger)
    update_stock_static(logger)
    update_future_static(logger)
    update_etf_static(logger)
    update_option_static(logger)
    update_index_static(logger)
    update_hk_static(logger)
    update_us_static(logger)


def update_stock_daily(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["stock"]
    end_date = args.end_date or bj_today()
    tasks = [
        ("stock_daily_pv", lambda: StockDailyPVDownloader().sync(start_date, end_date)),
        ("stock_adj_factor", lambda: StockAdjFactorDownloader().sync(start_date, end_date)),
        ("stock_daily_limit", lambda: StockDailyLimitDownloader().sync(start_date, end_date)),
        ("stock_daily_basic", lambda: StockDailyBasicDownloader().sync(start_date, end_date)),
        ("stock_suspend", lambda: StockSuspendDownloader().sync(start_date, end_date)),
        ("stock_moneyflow", lambda: StockMoneyflowDownloader().sync(start_date, end_date)),
        ("stock_st", lambda: StDownloader().sync(args.start_date or DEFAULT_START_DATES["stock_st"], end_date)),
        ("stock_trade_filter", lambda: StockTradeFilterBuilder().sync(start_date, end_date)),
    ]
    if getattr(args, "skip_trade_filter", False):
        tasks.pop()
    for name, fn in tasks:
        run_task(logger, name, fn)


def update_stock_trade_filter(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["stock"]
    end_date = args.end_date or bj_today()
    run_task(
        logger,
        "stock_trade_filter",
        lambda: StockTradeFilterBuilder().sync(start_date, end_date, dates=getattr(args, "trade_filter_dates", None)),
    )


def update_stock_minute(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["stock"]
    end_date = args.end_date or bj_today()
    run_task(
        logger,
        "stock_minute",
        lambda: StockMinuteDownloader().sync(start_date=start_date, target_end_date=end_date),
    )


def update_stock_derived_bar(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["stock"]
    end_date = args.end_date or bj_today()
    sizes = [
        int(value)
        for value in args.derived_bar_sizes.split(",")
        if value.strip()
    ]
    for bar_size in sizes:
        run_task(
            logger,
            f"stock_derived_bar_{bar_size}m",
            lambda bar_size=bar_size: run_derivation(args, "derive-bar", ["--asset", "stock",
                "--source", "minute", "--bar-size", str(bar_size)], start_date, end_date),
        )


def update_stock_financial(args, logger):
    start_date = args.start_date or bj_today()
    end_date = args.end_date or bj_today()

    periods = report_periods(start_date, end_date, preceding=2 if args.mode == "incremental" else 0)
    for cls in (IncomeDownloader, BalanceSheetDownloader, CashFlowDownloader):
        run_task(logger, cls.__name__, lambda cls=cls: cls().sync_periods(periods, end_date))


def update_stock_earnings(args, logger):
    start = args.start_date or bj_today()
    end = args.end_date or bj_today()
    queries = ([{"period": p} for p in report_periods(start, end)] if args.mode == "historical"
               else [{"ann_date": d} for d in iter_calendar_dates(start, end)])
    for cls in (ForecastDownloader, ExpressDownloader):
        run_task(logger, cls.__name__, lambda cls=cls: cls().sync_queries(queries, cutoff=end))


def update_stock_mainbz(args, logger):
    start_date = args.start_date or bj_today()
    end_date = args.end_date or bj_today()

    periods = (report_periods(start_date, end_date) if args.mode == "historical" else
               [p for d in iter_calendar_dates(start_date, end_date) for p in mainbz_periods_for_check_date(d)])
    if periods:
        downloader = MainBusinessDownloader()
        for period in periods:
            run_task(logger, f"mainbz_{period}", lambda p=period: downloader.sync(mode="incremental", target_date=p))


def update_stock_dividend(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["stock"]
    end_date = args.end_date or bj_today()
    run_task(
        logger,
        "stock_dividend",
        lambda: DividendDownloader().sync(
            start_date=start_date,
            target_end_date=end_date,
            rebuild=args.rebuild,
        ),
    )


def update_stock_alt(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["stock_alt"]
    end_date = args.end_date or bj_today()
    run_task(
        logger,
        "analyst_report",
        lambda: AnalystReportDownloader().sync(start_date=start_date, target_end_date=end_date),
    )


def update_future_static(logger):
    run_task(logger, "future_static", lambda: FutureBasicDownloader().sync())


def update_future_daily(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["future"]
    end_date = args.end_date or bj_today()
    tasks = [
        ("future_daily", lambda: FutureDailyDownloader().sync(start_date, end_date)),
        ("future_limit", lambda: FutureLimitDownloader().sync(start_date, end_date)),
    ]
    for name, fn in tasks:
        run_task(logger, name, fn)
    if not args.hdfs_deployment:
        run_derivation(args, "derive-future-main-oi", ["--include-next-trading-day", "true"], start_date, end_date)


def update_future_minute(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["future_minute"]
    end_date = args.end_date or bj_today()
    run_task(
        logger,
        "future_minute",
        lambda: FutureMinuteDownloader().sync(start_date=start_date, target_end_date=end_date),
    )


def update_future_trade_param(args, logger):
    run_task(
        logger,
        "future_trade_param",
        lambda: FutureTradeParamDownloader().sync(args.start_date, args.end_date),
    )
    from data_manager.processor.future_order_limits import FutureOrderLimitsBuilder
    run_task(logger, "future_order_limits",
             lambda: FutureOrderLimitsBuilder().sync(args.start_date, args.end_date))


def update_future_settle(args, logger):
    run_task(
        logger,
        "future_settle",
        lambda: FutureSettleDownloader().sync(args.start_date, args.end_date),
    )


def update_future_mapping(args, logger):
    run_task(
        logger,
        "future_mapping",
        lambda: FutureMappingDownloader().sync(args.start_date, args.end_date),
    )


def update_etf(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["etf"]
    end_date = args.end_date or bj_today()
    update_etf_static(logger)
    tasks = [
        ("etf_daily_pv", lambda: ETFDailyPVDownloader().sync(start_date, end_date)),
        ("etf_adj_factor", lambda: ETFAdjFactorDownloader().sync(start_date, end_date)),
        ("etf_share_size", lambda: ETFShareSizeDownloader().sync(start_date, end_date)),
        ("etf_minute", lambda: ETFMinuteDownloader().sync(start_date, end_date)),
    ]
    for name, fn in tasks:
        run_task(logger, name, fn)


def update_option(args, logger):
    start_date = args.start_date or DEFAULT_START_DATES["option"]
    end_date = args.end_date or bj_today()
    update_option_static(logger)
    tasks = [
        ("option_daily", lambda: OptionDailyDownloader().sync(start_date, end_date)),
        ("option_minute", lambda: OptionMinuteDownloader().sync()),
    ]
    for name, fn in tasks:
        run_task(logger, name, fn)


def update_fund_basic(args, logger):
    run_task(logger, "fund_basic", lambda: FundBasicDownloader().sync())


def update_fund_portfolio(args, logger):
    start_date = args.start_date or bj_today()
    end_date = args.end_date or bj_today()
    downloader = FundPortfolioDownloader()
    if args.mode == "historical":
        run_task(logger, "fund_portfolio_historical", lambda: downloader.sync(
            mode="historical", start_date=start_date, end_date=end_date))
    else:
        for period in report_periods(start_date, end_date, preceding=1):
            run_task(logger, f"fund_portfolio_incremental_{period}", lambda p=period: downloader.sync(
                mode="incremental", target_date=p, end_date=end_date))


def update_fund_dated(args, logger, downloader_class):
    end_date = args.end_date or bj_today()
    run_task(logger, downloader_class.__name__, lambda: downloader_class().sync(
        mode="incremental", start_date=args.start_date or end_date,
        end_date=end_date, lookback_days=args.fund_ann_lookback_days,
    ))


GROUPS = {
    "fund_basic": update_fund_basic,
    "fund_portfolio": update_fund_portfolio,
    "fund_company": lambda args, logger: run_task(logger, "fund_company", lambda: FundCompanyDownloader().sync()),
    "fund_benchmark": lambda args, logger: run_task(logger, "fund_benchmark", lambda: FundBenchmarkDownloader().sync()),
    "fund_manager": lambda args, logger: update_fund_dated(args, logger, FundManagerDownloader),
    "fund_share": lambda args, logger: update_fund_dated(args, logger, FundShareDownloader),
    "fund_nav": lambda args, logger: update_fund_dated(args, logger, FundNavDownloader),
    "fund_div": lambda args, logger: update_fund_dated(args, logger, FundDividendDownloader),
    "fund_factor_pro": lambda args, logger: update_fund_dated(args, logger, FundFactorProDownloader),
    "calendar": update_calendar,
    "static": lambda args, logger: update_static_all(logger),
    "stock_static": lambda args, logger: update_stock_static(logger),
    "index_static": lambda args, logger: update_index_static(logger),
    "index_daily": update_index_daily,
    "index_weight": update_index_weight,
    "index_industry_daily": update_index_industry_daily,
    "etf_static": lambda args, logger: update_etf_static(logger),
    "option_static": lambda args, logger: update_option_static(logger),
    "hk_static": lambda args, logger: update_hk_static(logger),
    "us_static": lambda args, logger: update_us_static(logger),
    "stock_daily": update_stock_daily,
    "stock_trade_filter": update_stock_trade_filter,
    "stock_minute": update_stock_minute,
    "stock_derived_bar": update_stock_derived_bar,
    "stock_financial": update_stock_financial,
    "stock_earnings": update_stock_earnings,
    "stock_mainbz": update_stock_mainbz,
    "stock_dividend": update_stock_dividend,
    "stock_alt": update_stock_alt,
    "future_static": lambda args, logger: update_future_static(logger),
    "future_daily": update_future_daily,
    "future_minute": update_future_minute,
    "future_trade_param": update_future_trade_param,
    "future_settle": update_future_settle,
    "future_mapping": update_future_mapping,
    "etf": update_etf,
    "option": update_option,
}

DEFAULT_GROUPS = [
    "calendar",
    "stock_static",
    "fund_basic",
    "fund_portfolio",
    "stock_daily",
    "stock_minute",
    "stock_derived_bar",
    "future_static",
    "future_daily",
    "future_settle",
    "future_minute",
]

FACTOR_INPUT_GROUPS = [
    "calendar", "stock_static", "index_static", "fund_basic", "index_daily", "index_weight",
    "stock_daily", "stock_minute", "stock_financial", "stock_earnings", "stock_dividend",
    "stock_mainbz", "stock_alt", "fund_portfolio",
]
FUTURE_INPUT_GROUPS = ["calendar", "future_static", "future_daily", "future_mapping", "future_settle", "future_minute"]
DERIVED_GROUPS = {
    "stock_consensus": ("derive-consensus", []),
    "stock_barra": ("barra-run", ["--asset", "stock", "--frequency", "daily"]),
    **{name: (f"derive-{name}", ["--asset", "stock"]) for name in (
        "gfzq-intraday-daily", "market-difficulty", "fundamental-lfq", "analyst-coverage",
        "analyst-gat-inputs", "hist-concepts", "lstm-graph", "stock-events", "stock-relations",
        "chip-age", "chip-dist-tcn", "logsigrnn", "minute-logsig", "logsig-price", "gsm-alpha",
        "amount-bar-multiwindow", "logsig",
    )},
}
HDFS_DOWNLOAD_GROUPS = set(FACTOR_INPUT_GROUPS + FUTURE_INPUT_GROUPS) | {"stock_trade_filter", "index_industry_daily"}


def run_derivation(args, command, options, start, end):
    if args.hdfs_deployment:
        runner = [str(Path(args.hdfs_deployment).resolve() / "submit.sh"), "--executor", "direct"]
    else:
        runner = [sys.executable, str(Path(project_root) / "scripts/yq.py")]
    subprocess.run([*runner, command, *options, "--start-date", start, "--end-date", end],
                   cwd=project_root, check=True)


def execute_hdfs(args, groups, logger):
    config = ConfigManager().config
    paths = config["paths"]
    for key, value in paths.items():
        if key != "base_data_dir" and key.endswith("_dir") and (
            Path(value).is_absolute() or ":" in value or ".." in Path(value).parts or "\\" in value
        ):
            raise ValueError(f"HDFS staging requires a relative POSIX paths.{key}")
    previous = paths["base_data_dir"]
    if "stock_daily" in groups and "stock_trade_filter" not in groups:
        groups = list(groups)
        groups.insert(groups.index("stock_daily") + 1, "stock_trade_filter")
    try:
        with hdfs_deployment(args.hdfs_deployment, Path(project_root) / "tmp") as (fs, prefix, stage):
            for group in groups:
                if group not in HDFS_DOWNLOAD_GROUPS:
                    continue
                windows = [(args.start_date, args.end_date)]
                if group in {"stock_daily", "stock_minute", "stock_trade_filter", "future_daily", "future_settle", "future_minute"}:
                    windows = date_windows(args.start_date, args.end_date, 31)
                for start, end in windows:
                    paths["base_data_dir"] = str(stage)
                    seeded = []
                    trade_filter_dates = []

                    def seed(relative, required=True, publish=False):
                        key = f"{prefix}/{relative}"
                        if fs.exists(key):
                            local = stage / relative
                            fs.download(key, local)
                            if not publish:
                                seeded.append(local)
                        elif required:
                            raise FileNotFoundError(key)

                    dependent = {"stock_daily", "stock_minute", "stock_trade_filter", "stock_dividend", "stock_alt"}
                    if group == "calendar":
                        for exchange in config["exchanges"]["supported"]:
                            seed(f"{paths['calendar_dir']}/trade_cal_{exchange}.parquet", required=False, publish=True)
                    if group in dependent:
                        seed(f"{paths['calendar_dir']}/trade_cal_SSE.parquet")
                    if group in {"future_daily", "future_mapping"}:
                        seed(f"{paths['calendar_dir']}/trade_cal_SHFE.parquet")
                    original_settlements = {}
                    if group == "future_settle":
                        import pandas as pd
                        from data_manager.core.daily_storage import daily_file_path

                        quote_days = set()
                        for exchange in FutureSettleDownloader.EXCHANGES:
                            cal_path = f"{paths['calendar_dir']}/trade_cal_{exchange}.parquet"
                            seed(cal_path)
                            cal = pd.read_parquet(stage / cal_path)
                            dates = sorted(cal.loc[cal.is_open.eq(1), "cal_date"].astype(int).unique())
                            requested = [day for day in dates if int(start) <= day <= int(end)]
                            if not requested:
                                continue
                            quote_days.update(requested)
                            root = Path(paths["fut_settle_dir"]) / exchange
                            earlier = [day for day in dates if day < requested[0]]
                            if earlier:
                                seed(daily_file_path(root, earlier[-1]), required=False)
                            for day in requested:
                                relative = daily_file_path(root, day)
                                seed(relative, required=False, publish=True)
                                local = stage / relative
                                if local.is_file():
                                    original_settlements[local] = local.stat().st_ino
                        for day in sorted(quote_days):
                            seed(daily_file_path(paths["fut_daily_dir"], day), required=False)
                    if group == "future_minute":
                        import pandas as pd
                        from data_manager.core.daily_storage import daily_file_path

                        seed(f"{paths['calendar_dir']}/trade_cal_SSE.parquet")
                        cal = pd.read_parquet(seeded[0])
                        days = cal.loc[cal.is_open.eq(1) & cal.cal_date.between(int(start), int(end)), "cal_date"].tolist()
                        for day in days:
                            minute = daily_file_path(paths["fut_minute_dir"], day)
                            if fs.exists(f"{prefix}/{minute}"):
                                marker = stage / minute
                                marker.parent.mkdir(parents=True, exist_ok=True)
                                marker.touch()
                                seeded.append(marker)
                            else:
                                seed(daily_file_path(paths["fut_daily_dir"], day))
                    if group in {"stock_daily", "stock_minute", "stock_trade_filter"}:
                        from data_manager.core.daily_storage import daily_file_path
                        import pandas as pd
                        cal = pd.read_parquet(seeded[0])
                        cal_dates = cal["cal_date"].astype(str).str.replace("-", "", regex=False)
                        if not {start, end} <= set(cal_dates):
                            raise ValueError(f"SSE calendar does not cover {start}..{end}")
                        days = cal.loc[cal.is_open.eq(1), "cal_date"].astype(str).str.replace("-", "", regex=False)
                        days = days[days.between(start, end)].tolist()
                        primary = ("stock_daily_pv_dir", "stock_adj_factor_dir", "stock_daily_limit_dir",
                                   "stock_daily_basic_dir", "stock_moneyflow_dir")
                        if group == "stock_daily":
                            # These downloaders only inspect the names when skipping existing days.
                            for key in (*primary, "stock_suspend_dir", "st_list_dir"):
                                for day in days:
                                    relative = daily_file_path(paths[key], day)
                                    if fs.exists(f"{prefix}/{relative}"):
                                        marker = stage / relative
                                        marker.parent.mkdir(parents=True, exist_ok=True)
                                        marker.touch()
                                        seeded.append(marker)
                        for day in days if group != "stock_daily" else ():
                            if group == "stock_trade_filter" and fs.exists(f"{prefix}/{daily_file_path(paths['stock_trade_filter_dir'], day)}"):
                                continue
                            if group == "stock_minute" and fs.exists(f"{prefix}/{daily_file_path(paths['stock_minute_dir'], day)}"):
                                placeholder = stage / daily_file_path(paths["stock_minute_dir"], day)
                                placeholder.parent.mkdir(parents=True, exist_ok=True)
                                placeholder.touch()
                                seeded.append(placeholder)
                                continue
                            seed(daily_file_path(paths["stock_daily_pv_dir"], day))
                            if group == "stock_trade_filter":
                                trade_filter_dates.append(day)
                                seed(daily_file_path(paths["stock_daily_limit_dir"], day))
                                seed(daily_file_path(paths["st_list_dir"], day), required=False)
                        if group == "stock_minute":
                            seed(f"{paths['stock_info_dir']}/stock_basic.parquet")
                    if group == "calendar":
                        args_for_window = argparse.Namespace(**vars(args))
                    else:
                        args_for_window = argparse.Namespace(**{**vars(args), "start_date": start, "end_date": end,
                                                               "trade_filter_dates": trade_filter_dates,
                                                               "skip_trade_filter": group == "stock_daily"})
                    GROUPS[group](args_for_window, logger)
                    required = {
                        "stock_daily": primary if group == "stock_daily" else (),
                        "stock_minute": ("stock_minute_dir",),
                        "stock_trade_filter": ("stock_trade_filter_dir",),
                        "future_minute": ("fut_minute_dir",),
                    }.get(group, ())
                    for key in required:
                        missing = [day for day in days if not (stage / daily_file_path(paths[key], day)).is_file()
                                   and not fs.exists(f"{prefix}/{daily_file_path(paths[key], day)}")]
                        if missing:
                            raise ValueError(f"{group}: incomplete {key}; missing dates {missing[:8]}")
                    # The downloader replaces repaired snapshots atomically.
                    for local, inode in original_settlements.items():
                        if local.stat().st_ino == inode:
                            local.unlink()
                    for local in seeded:
                        local.unlink()
                    publish_stage(fs, prefix, stage, paths)
                    if stage.exists():
                        shutil.rmtree(stage)
    finally:
        paths["base_data_dir"] = previous


def date_windows(start, end, length):
    current = datetime.strptime(start, "%Y%m%d")
    stop = datetime.strptime(end, "%Y%m%d")
    while current <= stop:
        last = min(stop, current + timedelta(days=length - 1))
        yield current.strftime("%Y%m%d"), last.strftime("%Y%m%d")
        current = last + timedelta(days=1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Incrementally update local parquet data from Tushare."
    )
    parser.add_argument("--fund-ann-lookback-days", type=int, default=None,
                        help="Extra lookback for other dated fund sources; not used by period-based fund_portfolio.")
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=sorted(set(GROUPS) | set(DERIVED_GROUPS) | {"all", "factor_inputs", "future_inputs"}),
        default=None,
        help="Task groups to run. Defaults to the main A-share and futures pipeline.",
    )
    parser.add_argument(
        "--start-date",
        help="YYYYMMDD. Financial statements and fund_portfolio default to today and select quarter-end periods in the range.",
    )
    parser.add_argument(
        "--end-date",
        help="YYYYMMDD. Defaults to today's date in Beijing time, except index_weight defaults to the previous complete month end.",
    )
    parser.add_argument(
        "--calendar-end-date",
        help="YYYYMMDD. Defaults to the current Beijing year end, e.g. 20261231.",
    )
    parser.add_argument(
        "--ts-code",
        help="Optional single index ts_code for --groups index_daily/index_weight, e.g. 000016.SH. If omitted, downloads default broad-based indexes.",
    )
    parser.add_argument(
        "--list-date",
        help="Optional YYYYMMDD list date for --ts-code; effective start is max(start-date, list-date).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild supported groups from scratch for the requested date range, e.g. stock_dividend.",
    )
    parser.add_argument(
        "--derived-bar-sizes",
        default="5,15,30",
        help="Comma-separated stock derived minute bar sizes; default: 5,15,30.",
    )
    parser.add_argument("--mode", choices=["incremental", "historical"], default="incremental")
    parser.add_argument("--with-derived", action="store_true", help="Also generate stock derived datasets after raw updates.")
    parser.add_argument("--hdfs-deployment", help="External deployment directory containing cluster.toml and submit.sh.")
    parser.add_argument("--plan", action="store_true", help="Print the task plan without API calls or writes.")
    parser.add_argument("--compact-index-daily", action="store_true", help="Merge legacy index day files into annual files, then delete the verified day directories. No API calls.")
    args = parser.parse_args()
    if args.compact_index_daily and (args.groups or args.plan or args.start_date or args.end_date):
        parser.error("--compact-index-daily is a standalone storage migration")
    selected = args.groups or (["factor_inputs"] if args.start_date or args.end_date else DEFAULT_GROUPS)
    args.factor_inputs = bool({"factor_inputs", "future_inputs"} & set(selected))
    args.groups = list(dict.fromkeys(group for name in selected for group in (
        FACTOR_INPUT_GROUPS if name == "factor_inputs" else FUTURE_INPUT_GROUPS if name == "future_inputs"
        else list(GROUPS) if name == "all" else [name])))
    if args.with_derived:
        args.groups = list(dict.fromkeys([*args.groups, "stock_derived_bar", *DERIVED_GROUPS]))
    if args.factor_inputs or args.mode == "historical" or (args.hdfs_deployment and not args.compact_index_daily) or set(args.groups) & set(DERIVED_GROUPS):
        if not args.start_date or not args.end_date:
            parser.error("this update requires both --start-date and --end-date")
    for value in (args.start_date, args.end_date, args.calendar_end_date):
        if value is not None:
            try:
                if datetime.strptime(value, "%Y%m%d").strftime("%Y%m%d") != value:
                    raise ValueError()
            except ValueError:
                parser.error(f"invalid YYYYMMDD date: {value}")
    if args.start_date and args.end_date and args.start_date > args.end_date:
        parser.error("--start-date must not be after --end-date")
    if args.hdfs_deployment and not args.compact_index_daily:
        if args.rebuild:
            parser.error("--rebuild is for local datasets; use --mode historical to merge HDFS history")
        unsupported = set(args.groups) - HDFS_DOWNLOAD_GROUPS - set(DERIVED_GROUPS) - {"stock_derived_bar"}
        if unsupported:
            parser.error(f"groups not routed to HDFS: {', '.join(sorted(unsupported))}")
    return args


def main():
    args = parse_args()
    if args.compact_index_daily:
        paths = ConfigManager().config["paths"]
        index = paths.get("index_daily_dir", "index_data/daily")
        if args.hdfs_deployment:
            with hdfs_deployment(args.hdfs_deployment, Path(project_root) / "tmp") as (fs, prefix, _):
                years, days = compact_index_daily(f"{prefix}/{index}", fs=fs)
        else:
            years, days = compact_index_daily(Path(paths["base_data_dir"]) / index)
        print(f"index migration complete: annual partitions={years}, daily files removed={days}")
        return
    if args.plan:
        print(f"{args.mode} {args.start_date}..{args.end_date}: {', '.join(args.groups)}")
        return
    logger = QuantLogger()
    derived = [group for group in args.groups if group in DERIVED_GROUPS or group == "stock_derived_bar"]
    download = [group for group in args.groups if group not in derived]
    logger.info(f">>> {args.mode} 数据更新开始，任务组: {args.groups}")
    if args.hdfs_deployment and download:
        # The compute deployment may only configure engine paths; fill downloader defaults.
        import tomllib

        with (Path(project_root) / "config.example.toml").open("rb") as stream:
            defaults = tomllib.load(stream)
        config = ConfigManager().config
        for section in ("paths", "exchanges"):
            config[section] = {**defaults[section], **config.get(section, {})}
        api = config.setdefault("api", {})
        for key in ("rate_limits", "page_limits"):
            api[key] = {**defaults["api"].get(key, {}), **api.get(key, {})}
        execute_hdfs(args, download, logger)
        if "future_daily" in download:
            run_derivation(args, "derive-future-main-oi", ["--include-next-trading-day", "true"], args.start_date, args.end_date)
    elif download:
        for group in download:
            GROUPS[group](args, logger)
    for group in derived:
        if group == "stock_derived_bar":
            update_stock_derived_bar(args, logger)
        else:
            command, options = DERIVED_GROUPS[group]
            run_derivation(args, command, options, args.start_date, args.end_date)
    logger.info(">>> 增量更新结束")


if __name__ == "__main__":
    main()
