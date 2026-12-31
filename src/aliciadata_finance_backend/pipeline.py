"""
One backend run: download (or load cached) prices, ARIMA forecasts (or load
cached), forecast metrics, portfolio optimization, a walk-forward portfolio
backtest, then upload all eight frontend files (the seven results and the
tickers' display names).

The time series settings (training window, scored days), the portfolio
optimization settings (weight cap, frontier points, random portfolios, seed),
and the backtest settings (training window, scored days, rebalance interval)
come from the configuration file, passed in as a TimeSeriesConfig, a
PortfolioOptimizationConfig, and a PortfolioBacktestConfig (see config.py).
The forecasts and the backtest each have their own number of scored days.

Order of operations:
1. Price data: one download of price_download_sessions() trading days,
   cached per run date in input/annual/. A cached download too short for the
   steps below is downloaded again once. With an as-of date (as_of_date), the
   prices are cut off after that session before any step below sees them, so
   the run is the one that data ending that day would give; the as-of date
   names the date folder and the download also covers the sessions after it.
   The daily Treasury yields are loaded once, cached per run date in input/,
   back to before the first date either the optimizations or the forecasts
   need (load_risk_free_history(), treasury_yields_first_date()).
   The exogenous variables (the ARIMAX regressors, such as the S&P 500
   index) are downloaded with the tickers over the same range, cached apart
   from them in input/exogenous/, or, for a Treasury yield, taken from the
   yields just loaded; they are cut off at the as-of date the same way, and
   checked against the sessions the forecasts use (load_exogenous()).
   The names of the tickers and the exogenous variables are fetched from
   Massive.com's ticker details (a Treasury yield is named from its series),
   cached per run date in input/ticker_information/, and written as
   output/portfolio_optimization/<as-of date>/ticker_names.yml
   (load_ticker_names()); a symbol without a name is named by its symbol,
   and one whose type cannot be described is named "<name> (unknown)", each
   with a warning.
2. ARIMA, and one ARIMAX model per exogenous variable (regressed on that
   variable, lagged): trained on the last TimeSeriesConfig.arima_window_sessions
   of that data, cached as
   output/time_series/<as-of date>/all_forecasts.csv, with the settings it
   was trained with in all_forecasts_settings.yml next to it (local only). A
   cached CSV whose rows do not match the data, that lacks a model's
   forecasts, or whose saved settings differ from the current ones or are
   missing, is retrained. Metrics on those forecasts are written next to it
   as all_forecasts_metadata.yml, and the models' skill against the naive
   forecast, one row per ticker and model, as forecast_skill.csv.
3. Optimization: on the last PortfolioBacktestConfig.training_window_closes
   sessions, with the last 3-month Treasury yield (Massive.com's
   yield_3_month, from step 1) dated before the as-of date as
   the risk-free rate, written to
   output/portfolio_optimization/<as-of date>/. Its invariants are checked
   before the files are written, and the written .h5 and .yml files are read
   back and checked against each other before any upload.
4. Backtest: the max Sharpe ratio portfolio against equal weights over the
   last PortfolioBacktestConfig.evaluation_window_length scored days, which
   are set independently of the forecasts' scored days, on the last
   PortfolioBacktestConfig.sessions_needed sessions, which must be complete
   consecutive NYSE sessions. Written to the same folder as the optimization
   and checked the same way. Its metadata also records step 3's result as
   final_optimization, and that record is checked against step 3's two files.
5. Upload, only after every step above succeeded, to the one frontend bucket
   under <folder>/<as-of date>/: all_forecasts.csv, all_forecasts_metadata.yml,
   forecast_skill.csv, portfolio_optimization_plot_data.h5, portfolio_backtest_daily.csv,
   portfolio_backtest_metadata.yml, ticker_names.yml, then
   optimization_metadata.yml last, so
   the metadata file marks a complete date (see docs/INTERFACE_CONTRACT.md).

Network, S3, and model training are passed in as dependencies so the
orchestration can be tested without them.
"""

import datetime
import os
from dataclasses import dataclass
from typing import Callable, Protocol
import numpy as np
import pandas as pd
from aliciadata_finance_backend.config import (
    EXOGENOUS_SOURCE_AGGREGATES,
    EXOGENOUS_SOURCE_TREASURY_YIELDS,
    ExogenousVariable,
    PortfolioBacktestConfig,
    PortfolioOptimizationConfig,
    TimeSeriesConfig,
)
from aliciadata_finance_backend.data.date_manager import (
    DateManager,
    nyse_sessions_ending,
)
from aliciadata_finance_backend.data.prices import (
    exogenous_gaps,
    last_n_sessions,
    pivot_close_wide,
    sessions_through,
    treasury_yields_wide,
    weekdays_after,
)
from aliciadata_finance_backend.data.ticker_download_manager import (
    TickerDownloadManager,
)
from aliciadata_finance_backend.data.ticker_names import (
    build_ticker_names,
    missing_names,
    unknown_kinds,
    verify_ticker_names_file,
    write_ticker_names,
)
from aliciadata_finance_backend.forecasting.ticker_predict import (
    ARIMA_SUFFIX,
    ArimaWalkForward,
    ForecastTrainer,
    forecast_cache_settings,
    load_or_train_forecasts,
)
from aliciadata_finance_backend.forecasting.metrics import (
    build_forecast_metadata,
    forecast_skill_table,
    verify_forecast_skill_file,
    write_forecast_metadata,
    write_forecast_skill,
)
from aliciadata_finance_backend.optimization.backtest import (
    build_backtest_metadata,
    build_final_optimization,
    run_portfolio_backtest,
    verify_backtest_files,
    verify_final_optimization,
    write_backtest_daily,
    write_backtest_metadata,
)
from aliciadata_finance_backend.optimization.portfolio import (
    RISK_FREE_SERIES,
    OptimizationError,
    has_rate_before,
    risk_free_history_start,
    risk_free_rate_before,
    solve_max_sharpe,
)
from aliciadata_finance_backend.optimization.problem import PortfolioProblem
from aliciadata_finance_backend.optimization.workflow import (
    build_optimization_metadata,
    run_portfolio_optimization,
    verify_optimization_files,
    write_optimization_metadata,
    write_plot_data_h5,
)
from aliciadata_finance_backend.run_progress import (
    STAGE_BACKTEST,
    STAGE_DATA,
    STAGE_FORECASTS,
    STAGE_OPTIMIZATION,
    STAGE_UPLOAD,
    RunProgress,
)
from aliciadata_finance_backend.storage.layout import (
    ALL_FORECASTS_FILENAME,
    ALL_FORECASTS_METADATA_FILENAME,
    ALL_FORECASTS_SETTINGS_FILENAME,
    CONTRACT_VERSION,
    FORECAST_SKILL_FILENAME,
    OPTIMIZATION_METADATA_FILENAME,
    OPTIMIZATION_PLOT_DATA_FILENAME,
    OUTPUT_ROOT,
    PORTFOLIO_BACKTEST_DAILY_FILENAME,
    PORTFOLIO_BACKTEST_METADATA_FILENAME,
    PORTFOLIO_OPTIMIZATION,
    TICKER_NAMES_FILENAME,
    TIME_SERIES,
    as_of_date_str,
    ensure_parent_dir,
    local_output_path,
    object_key,
)
from aliciadata_finance_backend.storage.s3_uploader import BUCKET_NAME_ENV, S3Uploader

# Extra sessions requested from the API beyond required_sessions(), so that an
# off-by-one in counting sessions, or a session missing from the data, does
# not leave the run short.
PRICE_DOWNLOAD_MARGIN_SESSIONS = 5


def required_sessions(
    ts_config: TimeSeriesConfig, bt_config: PortfolioBacktestConfig
) -> int:
    """
    Trading sessions every run needs: enough for the walk-forward ARIMA
    (TimeSeriesConfig.arima_window_sessions) and the backtest
    (PortfolioBacktestConfig.sessions_needed), whichever is larger. The
    optimization's window is the last part of the backtest's. Pure function.
    """
    return max(ts_config.arima_window_sessions, bt_config.sessions_needed)


def first_rebalance_date(
    wide_df: pd.DataFrame, bt_config: PortfolioBacktestConfig
) -> pd.Timestamp:
    """
    The backtest's first rebalance date for prices ending on their last
    session: the close that ends the first training window of the last
    PortfolioBacktestConfig.sessions_needed sessions. It is the run's
    earliest optimization date, so the risk-free rate history must reach
    back before it. Pure function.
    """
    backtest_prices = last_n_sessions(wide_df, bt_config.sessions_needed)
    return backtest_prices.index[bt_config.training_window_returns]


def treasury_yields_first_date(
    wide_df: pd.DataFrame,
    ts_config: TimeSeriesConfig,
    bt_config: PortfolioBacktestConfig,
) -> pd.Timestamp:
    """
    The earliest date a run needs Treasury yields for, for prices ending on
    their last session: the earlier of the backtest's first rebalance
    (first_rebalance_date(), the earliest optimization, which takes the last
    3-month yield dated before it as its risk-free rate) and the first
    session of the forecasts' data (the last
    TimeSeriesConfig.arima_window_sessions sessions), from which an ARIMAX
    model on a Treasury yield builds its first training window. Pure
    function.
    """
    forecast_sessions = last_n_sessions(wide_df, ts_config.arima_window_sessions)
    return min(first_rebalance_date(wide_df, bt_config), forecast_sessions.index[0])


def utc_timestamp(now: datetime.datetime | None = None) -> str:
    """
    A UTC time as YYYY-MM-DDTHH:MM:SSZ: now, if given (a naive datetime is
    taken to be UTC), otherwise the current time.
    """
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    elif now.tzinfo is not None:
        now = now.astimezone(datetime.timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def with_provenance(metadata: dict, computed_at: str) -> dict:
    """
    A metadata file's contents with its provenance added: computed_at (when
    the run computed it, UTC) and contract_version (the version of
    docs/INTERFACE_CONTRACT.md it follows, layout.CONTRACT_VERSION). Both
    say when and how a date folder was made, which matters because a run
    for a past date makes it after that date. Pure function; the input is
    not modified.
    """
    return {
        **metadata,
        "computed_at": computed_at,
        "contract_version": CONTRACT_VERSION,
    }


def price_download_sessions(
    ts_config: TimeSeriesConfig, bt_config: PortfolioBacktestConfig
) -> int:
    """
    Trading sessions requested from the API: required_sessions() plus
    PRICE_DOWNLOAD_MARGIN_SESSIONS. Pure function.
    """
    return required_sessions(ts_config, bt_config) + PRICE_DOWNLOAD_MARGIN_SESSIONS


PRICE_DOWNLOAD_FOLDER = os.path.join("input", "annual")
# The exogenous variables' cache, apart from the tickers being modeled.
EXOGENOUS_DOWNLOAD_FOLDER = os.path.join("input", "exogenous")


def load_exogenous(
    tdm: TickerDownloadManager,
    variables: tuple[ExogenousVariable, ...],
    *,
    days_in_past: int,
    refresh_data: bool,
    as_of_date: pd.Timestamp | None,
    sessions: pd.DatetimeIndex,
    treasury_yields: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Get the exogenous variables' values (the ARIMAX regressors) for a run,
    and check them against the sessions the forecasts use.

    1. Variables from Massive.com's daily aggregates (source "massive", such
       as I:SPX and I:VIX): today's cached download in
       EXOGENOUS_DOWNLOAD_FOLDER, or a new one over days_in_past business
       days, the same range as the tickers'
       (TickerDownloadManager.get_latest_exogenous()). If the cache lacks one
       of them or starts after the first of sessions (for example, one
       written for a later as-of date), it is downloaded again once. A
       session missing inside the range is not downloaded again: a new
       download would normally have the same gap.
    2. Treasury yield series (source "massive_treasury_yields", such as
       yield_3_month): taken from treasury_yields, the yields already loaded
       for the risk-free rate (load_risk_free_history()), so they are not
       downloaded twice.
    3. Values after as_of_date are cut off, as for the tickers.
    4. Each symbol's missing sessions are printed (for a yield, the bond
       market's holidays that are NYSE sessions, and on a live run often the
       latest session, whose yield is published the next day). A symbol with
       no value on any of sessions fails the run.

    Parameters
    ----------
    tdm : TickerDownloadManager
        Downloads and caches the aggregates.

    variables : tuple[ExogenousVariable, ...]
        The exogenous variables (ModelingConfig.exogenous_variables).

    days_in_past : int
        Business days to download, as for the tickers' download.

    refresh_data : bool
        If True, download even if today's file is cached.

    as_of_date : pd.Timestamp or None
        The run's as-of date, or None for the latest session.

    sessions : pd.DatetimeIndex
        The sessions of the tickers' prices that the forecasts use.

    treasury_yields : pd.DataFrame, optional
        As returned by TickerDownloadManager.get_treasury_yields(), reaching
        back before the first of sessions. Required if any variable is a
        Treasury yield, ignored otherwise.

    Returns
    -------
    pd.DataFrame
        The values, one column per symbol, indexed like pivot_close_wide(),
        up to the as-of date.

    Raises
    ------
    ValueError
        If a symbol has no value on any of sessions, or a variable is a
        Treasury yield and treasury_yields is None.
    """
    symbols = [v.symbol for v in variables]
    aggregate_symbols = [
        v.symbol for v in variables if v.source == EXOGENOUS_SOURCE_AGGREGATES
    ]
    yield_symbols = [
        v.symbol for v in variables if v.source == EXOGENOUS_SOURCE_TREASURY_YIELDS
    ]

    def load(use_cache: bool) -> tuple[pd.DataFrame, object, object]:
        long_df, start, end = tdm.get_latest_exogenous(
            aggregate_symbols,
            EXOGENOUS_DOWNLOAD_FOLDER,
            days_in_past=days_in_past,
            use_cache=use_cache,
        )
        wide = pivot_close_wide(long_df)
        if as_of_date is not None:
            wide = sessions_through(wide, as_of_date)
        return wide, start, end

    first_session = pd.DatetimeIndex(sessions).min().normalize()
    parts = []
    if aggregate_symbols:
        aggregates_df, start, end = load(use_cache=not refresh_data)
        covers = (
            all(symbol in aggregates_df.columns for symbol in aggregate_symbols)
            and len(aggregates_df) > 0
            and aggregates_df.index.min().normalize() <= first_session
        )
        if not covers and not refresh_data:
            print(
                "Cached exogenous values do not cover every variable from "
                f"{first_session:%Y-%m-%d}; downloading again."
            )
            aggregates_df, start, end = load(use_cache=False)
        parts.append(aggregates_df)
        print(
            f"Loaded exogenous variables {', '.join(aggregate_symbols)} from "
            f"{start} to {end}"
        )
    if yield_symbols:
        if treasury_yields is None:
            raise ValueError(
                f"The exogenous variables {', '.join(yield_symbols)} are Treasury "
                "yields, but no Treasury yields were given."
            )
        yields_df = treasury_yields_wide(treasury_yields, yield_symbols)
        if as_of_date is not None:
            yields_df = sessions_through(yields_df, as_of_date)
        parts.append(yields_df)
        print(f"Loaded exogenous variables {', '.join(yield_symbols)} (Treasury yields)")
    exogenous_df = (
        pd.concat(parts, axis=1, sort=True).sort_index() if parts else pd.DataFrame()
    )
    gaps = exogenous_gaps(exogenous_df, symbols, sessions)
    for symbol, missing in gaps.items():
        if len(missing) == len(sessions):
            raise ValueError(
                f"The exogenous variable {symbol} has no value on any of the "
                f"{len(sessions)} sessions the forecasts use."
            )
        if missing:
            print(
                f"Warning: the exogenous variable {symbol} has no value on "
                f"{len(missing)} of the {len(sessions)} sessions the forecasts use "
                f"(the first on {missing[0]:%Y-%m-%d})."
            )
    return exogenous_df


# The folder of the treasury yields cache, from which the risk-free rate is
# taken (TickerDownloadManager.get_treasury_yields()).
TREASURY_YIELDS_FOLDER = "input"


def load_risk_free_history(
    tdm: TickerDownloadManager,
    first_date: pd.Timestamp,
    *,
    refresh_data: bool = False,
) -> pd.DataFrame:
    """
    Get the daily U.S. Treasury yields from which every optimization of a
    run takes its risk-free rate (portfolio.risk_free_rate_before()), and
    any Treasury yield exogenous variable its values (load_exogenous()),
    reaching back before first_date, the earliest date the run needs them
    for (treasury_yields_first_date()).

    1. Today's cached yields in TREASURY_YIELDS_FOLDER, or a new download
       from portfolio.risk_free_history_start(first_date) until today
       (TickerDownloadManager.get_treasury_yields()).
    2. If they have no 3-month yield dated before first_date (a cache
       written by a run that needed less history), they are downloaded
       again once.

    Parameters
    ----------
    tdm : TickerDownloadManager
        Downloads and caches the yields.

    first_date : pd.Timestamp
        The earliest date the yields are needed for. Any time of day is
        ignored.

    refresh_data : bool, optional
        If True, download even if today's file is cached.

    Returns
    -------
    pd.DataFrame
        As returned by TickerDownloadManager.get_treasury_yields().

    Raises
    ------
    ValueError
        If no 3-month yield is dated before first_date, including when
        Massive.com returned no yields at all.
    """
    start = risk_free_history_start(first_date)
    history = tdm.get_treasury_yields(
        TREASURY_YIELDS_FOLDER, start, use_cache=not refresh_data
    )
    if not has_rate_before(history, first_date) and not refresh_data:
        print(
            "Cached treasury yields have no 3-month yield before "
            f"{first_date.date()}; downloading again."
        )
        history = tdm.get_treasury_yields(TREASURY_YIELDS_FOLDER, start, use_cache=False)
    if not has_rate_before(history, first_date):
        raise ValueError(
            f"No non-missing {RISK_FREE_SERIES} (3-month Treasury yield) dated "
            f"before {first_date.date()} from Massive.com."
        )
    return history


# The cache of the Massive.com details (name, type, and market) of the
# tickers and exogenous variables, from which ticker_names.yml is built.
TICKER_DETAILS_FOLDER = os.path.join("input", "ticker_information")


def load_ticker_names(
    tdm: TickerDownloadManager,
    exogenous_variables: tuple[ExogenousVariable, ...],
    *,
    refresh_data: bool,
) -> dict[str, str]:
    """
    Get the display name of every ticker and exogenous variable of a run,
    for ticker_names.yml.

    1. Today's cached details in TICKER_DETAILS_FOLDER, or a new download of
       the tickers and the exogenous variables from Massive.com's daily
       aggregates (TickerDownloadManager.get_ticker_details()). Treasury
       yield series have no ticker details: they are named by
       data.ticker_names.treasury_yield_name().
    2. If the cache lacks one of them (for example, one added since it was
       written), it is downloaded again once.
    3. The names are built by data.ticker_names.build_ticker_names(), which
       fails the run if a symbol is both a ticker and an exogenous variable.
    4. A symbol with no name is named by the symbol itself, and one whose
       type code TYPE_DESCRIPTIONS does not know, or that has neither a type
       code nor a market, is named "<name> (unknown)". A warning naming each
       is printed (data.ticker_names.missing_names(), unknown_kinds()).

    Parameters
    ----------
    tdm : TickerDownloadManager
        Downloads and caches the details; its tickers are the run's.

    exogenous_variables : tuple[ExogenousVariable, ...]
        The exogenous variables (ModelingConfig.exogenous_variables).

    refresh_data : bool
        If True, download even if today's file is cached.

    Returns
    -------
    dict[str, str]
        Symbol to display name, one key per ticker and per exogenous
        variable.

    Raises
    ------
    ValueError
        As raised by build_ticker_names().
    """
    tickers = list(tdm.tickers)
    exogenous_symbols = tuple(
        v.symbol for v in exogenous_variables if v.source == EXOGENOUS_SOURCE_AGGREGATES
    )
    yield_symbols = tuple(
        v.symbol
        for v in exogenous_variables
        if v.source == EXOGENOUS_SOURCE_TREASURY_YIELDS
    )
    symbols = tickers + [s for s in exogenous_symbols if s not in tickers]
    details = tdm.get_ticker_details(
        TICKER_DETAILS_FOLDER, symbols, use_cache=not refresh_data
    )
    if not refresh_data and any(s not in details for s in symbols):
        print(
            "Cached ticker details do not cover every ticker and exogenous "
            "variable; downloading again."
        )
        details = tdm.get_ticker_details(TICKER_DETAILS_FOLDER, symbols, use_cache=False)
    # Only the run's symbols: a cache written for a longer list is fine.
    details = {s: details[s] for s in symbols if s in details}
    names = build_ticker_names(details, tickers, exogenous_symbols, yield_symbols)
    for symbol in missing_names(details):
        print(
            f"Warning: Massive.com gave no name for {symbol}; its name is "
            f"{names[symbol]!r}."
        )
    for symbol, (type_code, market) in unknown_kinds(details).items():
        print(
            f"Warning: {symbol} has type {type_code!r} and market {market!r}, "
            f"which cannot be described; its name is {names[symbol]!r}. Add "
            "the type to TYPE_DESCRIPTIONS in data/ticker_names.py."
        )
    return names


# Environment variables holding the names of the two top-level folders inside
# the one frontend S3 bucket. Dev and production share the bucket and differ only
# in these folder names.
PORTFOLIO_FOLDER_ENV = "S3_PORTFOLIO_OPTIMIZATION_FOLDER"
TIME_SERIES_FOLDER_ENV = "S3_TIME_SERIES_FOLDER"


class Uploader(Protocol):
    """
    Anything that uploads a local file to a full object key in the frontend
    bucket, e.g. S3Uploader.
    """

    def upload_file(self, local_filename: str, object_key: str) -> None: ...


@dataclass(frozen=True)
class PipelineResult:
    """
    What a run produced: the as-of date, the local files written, whether
    ARIMA models were trained (False when the cached forecasts were reused),
    and the object keys uploaded, in upload order (empty when uploads were
    skipped).
    """

    as_of: str
    forecasts_path: str
    forecasts_metadata_path: str
    forecast_skill_path: str
    plot_data_path: str
    metadata_path: str
    backtest_daily_path: str
    backtest_metadata_path: str
    ticker_names_path: str
    trained_arima: bool
    uploaded: tuple[str, ...]


def _recording_optimizer(
    progress: RunProgress,
) -> Callable[[PortfolioProblem], np.ndarray]:
    """
    The backtest's optimizer, portfolio.max_sharpe_weights(), also adding each
    solve's number of attempts to progress.solve_attempts, failed or not.
    """

    def optimize(problem: PortfolioProblem) -> np.ndarray:
        try:
            solution = solve_max_sharpe(problem)
        except OptimizationError as error:
            progress.solve_attempts.append(error.details.get("attempts", 1))
            raise
        progress.solve_attempts.append(solution.attempts)
        return solution.weights

    return optimize


def upload_folders() -> tuple[str, str]:
    """
    Check the environment for everything an upload needs, and return the
    time series and portfolio optimization folder names. Raises RuntimeError
    naming every variable that is not set: the bucket name and both folders.
    """
    envs = (BUCKET_NAME_ENV, TIME_SERIES_FOLDER_ENV, PORTFOLIO_FOLDER_ENV)
    values = {env: os.getenv(env) for env in envs}
    missing = [env for env, value in values.items() if not value]
    if missing:
        raise RuntimeError(
            f"Missing environment variable(s) {', '.join(missing)}; set them in .env "
            "or run with --no-upload."
        )
    return values[TIME_SERIES_FOLDER_ENV], values[PORTFOLIO_FOLDER_ENV]


def _prices_through(
    all_prices: pd.DataFrame, as_of_date: pd.Timestamp | None
) -> pd.DataFrame:
    """
    The prices a run may use: all of them when as_of_date is None, otherwise
    only the sessions on or before it (data.prices.sessions_through()).
    Raises ValueError if as_of_date is after the latest session in the data,
    which no longer download can fix.
    """
    if as_of_date is None:
        return all_prices
    latest = all_prices.index.max()
    if len(all_prices) and as_of_date.normalize() > latest.normalize():
        raise ValueError(
            f"The as-of date {as_of_date:%Y-%m-%d} is after the latest session in "
            f"the price data ({latest:%Y-%m-%d})."
        )
    return sessions_through(all_prices, as_of_date)


def _check_as_of_is_a_session(
    wide_df: pd.DataFrame, as_of_date: pd.Timestamp | None
) -> None:
    """
    Raise ValueError unless as_of_date (when given) is the last session of
    wide_df, the prices already cut off at it: otherwise it is a weekend, an
    NYSE holiday, or a session missing from the data, and the run would
    silently use an earlier date.
    """
    if as_of_date is None:
        return
    last = wide_df.index.max()
    if last.normalize() != as_of_date.normalize():
        raise ValueError(
            f"The as-of date {as_of_date:%Y-%m-%d} is not a session in the price "
            f"data (a weekend, an NYSE holiday, or a session missing from the "
            f"data); the last session before it is {last:%Y-%m-%d}."
        )


def run_pipeline(
    upload: bool = True,
    retrain_arima: bool = False,
    refresh_data: bool = False,
    arima_workers: int | None = None,
    *,
    ts_config: TimeSeriesConfig,
    po_config: PortfolioOptimizationConfig,
    bt_config: PortfolioBacktestConfig,
    tdm: TickerDownloadManager | None = None,
    trainer: ForecastTrainer | None = None,
    uploader: Uploader | None = None,
    risk_free_history_getter: Callable[..., pd.DataFrame] = load_risk_free_history,
    sessions_getter: Callable[
        [pd.Timestamp, int], pd.DatetimeIndex
    ] = nyse_sessions_ending,
    dm: DateManager | None = None,
    output_root: str = OUTPUT_ROOT,
    as_of_date: pd.Timestamp | None = None,
    cache_date: str | None = None,
    computed_at: str | None = None,
    progress: RunProgress | None = None,
    exogenous_variables: tuple[ExogenousVariable, ...],
) -> PipelineResult:
    """
    Run the whole backend: prices, ARIMA forecasts, portfolio optimization,
    and uploads. Nothing is uploaded unless every computation succeeded. If
    an upload fails, the error propagates immediately; because
    optimization_metadata.yml is uploaded last, a partially uploaded date is
    never marked complete, and re-running uploads it again.

    The bucket name (S3_BUCKET_NAME) and the two top-level folder names are
    read from the environment (load .env before calling). When upload is
    True they, and the endpoint, region, and credentials (via S3Uploader),
    are checked before any work starts, so a configuration error fails fast
    instead of after a long ARIMA run.

    Parameters
    ----------
    upload : bool, optional
        If False, write the local output files but upload nothing.

    retrain_arima : bool, optional
        If True, retrain ARIMA models even if the as-of date's forecasts CSV
        already exists, and overwrite it. Even when False, a cached CSV that
        does not match the data (see ticker_predict.cached_forecasts_match())
        or whose saved settings (the training window length, candidate
        orders, and exogenous variables; see
        ticker_predict.forecast_cache_settings()) differ or are missing is
        retrained. Only a change to the models' code needs this flag.

    refresh_data : bool, optional
        If True, download prices (and the exogenous variables, ticker
        details, and treasury yields) again even if today's download is
        cached. Even when False, a cached download with fewer than
        required_sessions() sessions up to the as-of date (e.g. one written
        before the ARIMA window grew, or too short for a past as_of_date) is
        downloaded again once.

    arima_workers : int, optional
        Number of worker processes for ARIMA training. Defaults to None,
        which means half the logical CPUs (see default_worker_count() in
        forecasting/ticker_predict.py). Ignored when trainer is given.

    ts_config : TimeSeriesConfig
        Time series settings from the configuration file: the training
        window length and the number of scored forecast days. Required; it
        has no default, so the configuration file is the one source of
        truth.

    po_config : PortfolioOptimizationConfig
        Portfolio optimization settings from the configuration file: the
        weight cap, the number of efficient-frontier points and random
        portfolios, and the random seed. Required, like ts_config.

    bt_config : PortfolioBacktestConfig
        Portfolio backtest settings from the configuration file: the
        training window, which the optimization uses too, the number of
        scored backtest days, and the rebalance interval. Required, like
        ts_config. The backtest uses po_config's weight cap.

    tdm, trainer, uploader, risk_free_history_getter, sessions_getter, dm : optional
        Dependencies, defaulting to the real implementations. Tests pass
        doubles here to avoid network, S3, and model training.
        risk_free_history_getter is called once, as
        risk_free_history_getter(tdm, first_date, refresh_data=...), like
        load_risk_free_history(), with treasury_yields_first_date() as
        first_date; its yields give the risk-free rates and any Treasury
        yield exogenous variable.

    output_root : str, optional
        Root of the local output folder. Defaults to "output".

    as_of_date : pd.Timestamp, optional
        Run as if the price data ended on this NYSE session: every later
        price is removed (data.prices.sessions_through()) before any step
        uses the data, so the forecasts, optimization, backtest, risk-free
        rate, and date folder are exactly those of a run on data ending that
        day, with no look-ahead. The download is lengthened to cover the
        sessions after it. Defaults to None, the latest session in the data.
        A date equal to that latest session gives the same run as None.

    cache_date : str, optional
        A fixed "today", YYYY-MM-DD, for the default DateManager (and so for
        the default TickerDownloadManager), which names the price and
        treasury yield caches in input/. A backfill passes the day it
        downloaded on, so every one of its runs reads those files. Ignored
        for any dependency passed in. Defaults to None, the current date.

    computed_at : str, optional
        When the run computed its results, written as computed_at to the
        three metadata files with contract_version (see with_provenance()).
        Defaults to None, the current UTC time when the run starts, as
        YYYY-MM-DDTHH:MM:SSZ; tests pass a fixed value.

    progress : RunProgress, optional
        Updated as the run goes: the current stage, the time of each finished
        stage, and the attempts of each portfolio solve. The caller keeps it,
        so it can report where a failed run stopped. Defaults to None, a new
        one that is discarded.

    exogenous_variables : tuple[ExogenousVariable, ...]
        The ARIMAX regressors from the configuration file
        (ModelingConfig.exogenous_variables). Their values are loaded and
        checked by load_exogenous(), then passed to the trainer, which
        forecasts with one ARIMAX model per variable next to ARIMA. Required,
        like ts_config.

    Returns
    -------
    PipelineResult
        Summary of the run.

    Raises
    ------
    ValueError
        If the prices cover fewer than required_sessions() sessions up to
        the as-of date, or as_of_date is after the latest session in the
        data or is not a session in it (a weekend, an NYSE holiday, or a
        session missing from the data).
    """
    progress = progress if progress is not None else RunProgress()
    if upload:
        time_series_folder, portfolio_folder = upload_folders()
        uploader = uploader if uploader is not None else S3Uploader()
    if computed_at is None:
        computed_at = utc_timestamp()

    # 1. Prices. For a past as-of date, every later session is cut off here,
    # before any step sees the data, and the download also covers the
    # sessions after it.
    progress.start(STAGE_DATA)
    n_required = required_sessions(ts_config, bt_config)
    n_download = price_download_sessions(ts_config, bt_config)
    arima_sessions = ts_config.arima_window_sessions
    backtest_sessions = bt_config.sessions_needed
    dm = dm if dm is not None else DateManager(today=cache_date)
    if tdm is None:
        tdm = TickerDownloadManager(PRICE_DOWNLOAD_FOLDER, dm=dm)
    long_df, start_date, end_date = tdm.get_latest_tickers(
        days_in_past=n_download, use_cache=not refresh_data
    )
    all_prices = pivot_close_wide(long_df)
    wide_df = _prices_through(all_prices, as_of_date)
    n_requested = n_download
    if len(wide_df) < n_required:
        # A past as-of date needs the sessions after it too. Counting
        # weekdays up to the latest session overestimates them slightly,
        # which only lengthens the download.
        n_needed = n_download
        if as_of_date is not None and len(all_prices):
            n_needed += weekdays_after(as_of_date, all_prices.index.max())
        if not refresh_data or n_needed > n_download:
            print(
                f"Prices cover {len(wide_df)} sessions up to the as-of date, fewer "
                f"than the {n_required} needed; downloading again."
            )
            n_requested = n_needed
            long_df, start_date, end_date = tdm.get_latest_tickers(
                days_in_past=n_needed, use_cache=False
            )
            all_prices = pivot_close_wide(long_df)
            wide_df = _prices_through(all_prices, as_of_date)
    if len(wide_df) < n_required:
        raise ValueError(
            f"Downloaded prices cover {len(wide_df)} sessions up to the as-of date, "
            f"fewer than the {n_required} needed for ARIMA ({arima_sessions}) and "
            f"the backtest ({backtest_sessions})."
        )
    _check_as_of_is_a_session(wide_df, as_of_date)
    print(f"Loaded data from {start_date} to {end_date}")
    # 1b. Treasury yields: the risk-free rate of every optimization (step 3
    # and 4) and, for a Treasury yield exogenous variable, its values. Loaded
    # once, back to before the earlier of the two needs.
    arima_window_df = last_n_sessions(wide_df, arima_sessions)
    yields_df = risk_free_history_getter(
        tdm,
        treasury_yields_first_date(wide_df, ts_config, bt_config),
        refresh_data=refresh_data,
    )
    # 1c. Exogenous variables (the ARIMAX regressors): indices downloaded
    # with the tickers over the same range, yields taken from step 1b, all
    # cut off at the as-of date like the tickers, and checked against the
    # sessions the forecasts use.
    exogenous_df = load_exogenous(
        tdm,
        exogenous_variables,
        days_in_past=n_requested,
        refresh_data=refresh_data,
        as_of_date=as_of_date,
        sessions=arima_window_df.index,
        treasury_yields=yields_df,
    )
    # 1d. Ticker names, fetched before the long steps below so a failure
    # stops the run early.
    ticker_names = load_ticker_names(
        tdm,
        exogenous_variables,
        refresh_data=refresh_data,
    )
    as_of = as_of_date_str(wide_df.index)
    print(f"Results will be stored under {as_of}/")
    ticker_names_path = ensure_parent_dir(
        local_output_path(
            PORTFOLIO_OPTIMIZATION, as_of, TICKER_NAMES_FILENAME, output_root
        )
    )
    write_ticker_names(ticker_names, ticker_names_path)
    verify_ticker_names_file(ticker_names_path, ticker_names)
    print(f"Saved {ticker_names_path}")

    # 2. ARIMA and ARIMAX forecasts (cached per as-of date). A cached CSV
    # without ARIMAX forecasts, or trained with other settings, is retrained.
    # The settings file is local only; it is not in the upload list below.
    progress.start(STAGE_FORECASTS)
    forecasts_path = local_output_path(
        TIME_SERIES, as_of, ALL_FORECASTS_FILENAME, output_root
    )
    forecasts_settings_path = local_output_path(
        TIME_SERIES, as_of, ALL_FORECASTS_SETTINGS_FILENAME, output_root
    )
    if trainer is None:
        trainer = ArimaWalkForward(
            training_window_returns=ts_config.training_window_returns,
            n_workers=arima_workers,
            exogenous_variables=exogenous_variables,
        )
    trained_arima = load_or_train_forecasts(
        arima_window_df,
        forecasts_path,
        retrain=retrain_arima,
        trainer=trainer,
        training_window_returns=ts_config.training_window_returns,
        exogenous_df=exogenous_df,
        model_suffixes=(ARIMA_SUFFIX, *(v.model_key for v in exogenous_variables)),
        settings=forecast_cache_settings(
            ts_config.training_window_returns, exogenous_variables
        ),
        settings_path=forecasts_settings_path,
    )
    progress.forecasts_trained = trained_arima

    # 2b. Forecast metrics, from the CSV exactly as written (also for cached
    # forecasts). The live forecast's training window is the last window.
    forecasts_df = pd.read_csv(forecasts_path, index_col="pred_date", parse_dates=True)
    window_start, window_end = ArimaWalkForward.training_window_start_end(
        arima_window_df.index, ts_config.training_window_returns
    )[-1]
    forecasts_metadata_path = ensure_parent_dir(
        local_output_path(
            TIME_SERIES, as_of, ALL_FORECASTS_METADATA_FILENAME, output_root
        )
    )
    write_forecast_metadata(
        with_provenance(
            build_forecast_metadata(
                forecasts_df,
                tdm.tickers,
                window_start,
                window_end,
                eval_days=ts_config.evaluation_window_length,
                training_window_returns=ts_config.training_window_returns,
                exogenous_variables=exogenous_variables,
            ),
            computed_at,
        ),
        forecasts_metadata_path,
    )
    print(f"Saved {forecasts_metadata_path}")
    # 2c. Every model's skill against naive, on days shared by all of a
    # ticker's models, read back and checked before any upload.
    forecast_skill = forecast_skill_table(
        forecasts_df,
        tdm.tickers,
        ts_config.evaluation_window_length,
        exogenous_variables,
    )
    forecast_skill_path = ensure_parent_dir(
        local_output_path(TIME_SERIES, as_of, FORECAST_SKILL_FILENAME, output_root)
    )
    write_forecast_skill(forecast_skill, forecast_skill_path)
    verify_forecast_skill_file(forecast_skill_path, forecast_skill)
    print(f"Saved {forecast_skill_path}")

    # 3. Portfolio optimization, with the risk-free rate from the yields of
    # step 1b, which reach back before the backtest's first rebalance, the
    # earliest optimization date.
    progress.start(STAGE_OPTIMIZATION)
    backtest_prices = last_n_sessions(wide_df, backtest_sessions)
    risk_free_rate_data = risk_free_rate_before(yields_df, wide_df.index[-1])
    print(risk_free_rate_data)
    optimization_prices = last_n_sessions(wide_df, bt_config.training_window_closes)
    result = run_portfolio_optimization(
        optimization_prices,
        risk_free_rate_data["daily_risk_free_rate"],
        po_config,
    )
    progress.solve_attempts += [
        result.min_var_solution.attempts,
        result.max_sharpe_solution.attempts,
    ]
    plot_data_path = ensure_parent_dir(
        local_output_path(
            PORTFOLIO_OPTIMIZATION, as_of, OPTIMIZATION_PLOT_DATA_FILENAME, output_root
        )
    )
    write_plot_data_h5(result, plot_data_path)
    print(f"Saved {plot_data_path}")
    metadata_path = ensure_parent_dir(
        local_output_path(
            PORTFOLIO_OPTIMIZATION, as_of, OPTIMIZATION_METADATA_FILENAME, output_root
        )
    )
    write_optimization_metadata(
        with_provenance(
            build_optimization_metadata(result, tdm.tickers, risk_free_rate_data),
            computed_at,
        ),
        metadata_path,
    )
    print(f"Saved {metadata_path}")
    # The two optimization files must agree before either is uploaded.
    verify_optimization_files(plot_data_path, metadata_path)

    # 4. Portfolio backtest
    progress.start(STAGE_BACKTEST)
    backtest_result = run_portfolio_backtest(
        backtest_prices,
        yields_df,
        training_window_returns=bt_config.training_window_returns,
        evaluation_days=bt_config.evaluation_window_length,
        rebalance_interval=bt_config.rebalance_interval_sessions,
        weight_cap_multiple=po_config.weight_cap_multiple,
        expected_sessions=sessions_getter(backtest_prices.index[-1], backtest_sessions),
        optimizer=_recording_optimizer(progress),
    )
    backtest_daily_path = ensure_parent_dir(
        local_output_path(
            PORTFOLIO_OPTIMIZATION, as_of, PORTFOLIO_BACKTEST_DAILY_FILENAME, output_root
        )
    )
    write_backtest_daily(backtest_result, backtest_daily_path)
    print(f"Saved {backtest_daily_path}")
    backtest_metadata_path = ensure_parent_dir(
        local_output_path(
            PORTFOLIO_OPTIMIZATION,
            as_of,
            PORTFOLIO_BACKTEST_METADATA_FILENAME,
            output_root,
        )
    )
    write_backtest_metadata(
        with_provenance(
            build_backtest_metadata(
                backtest_result,
                tdm.tickers,
                build_final_optimization(
                    result, risk_free_rate_data, optimization_prices.index
                ),
            ),
            computed_at,
        ),
        backtest_metadata_path,
    )
    print(f"Saved {backtest_metadata_path}")
    verify_backtest_files(backtest_daily_path, backtest_metadata_path)
    # The backtest's final optimization must be the optimization just written.
    verify_final_optimization(backtest_metadata_path, metadata_path, plot_data_path)

    # 5. Uploads, optimization metadata last (it marks the date as complete)
    uploaded: list[str] = []
    if not upload:
        print("Skipping uploads (--no-upload).")
    else:
        progress.start(STAGE_UPLOAD)
        for local_path, folder, filename in (
            (forecasts_path, time_series_folder, ALL_FORECASTS_FILENAME),
            (
                forecasts_metadata_path,
                time_series_folder,
                ALL_FORECASTS_METADATA_FILENAME,
            ),
            (forecast_skill_path, time_series_folder, FORECAST_SKILL_FILENAME),
            (plot_data_path, portfolio_folder, OPTIMIZATION_PLOT_DATA_FILENAME),
            (
                backtest_daily_path,
                portfolio_folder,
                PORTFOLIO_BACKTEST_DAILY_FILENAME,
            ),
            (
                backtest_metadata_path,
                portfolio_folder,
                PORTFOLIO_BACKTEST_METADATA_FILENAME,
            ),
            (ticker_names_path, portfolio_folder, TICKER_NAMES_FILENAME),
            (metadata_path, portfolio_folder, OPTIMIZATION_METADATA_FILENAME),
        ):
            key = object_key(folder, as_of, filename)
            uploader.upload_file(local_path, key)
            uploaded.append(key)
    progress.finish()

    return PipelineResult(
        as_of=as_of,
        forecasts_path=forecasts_path,
        forecasts_metadata_path=forecasts_metadata_path,
        forecast_skill_path=forecast_skill_path,
        plot_data_path=plot_data_path,
        metadata_path=metadata_path,
        backtest_daily_path=backtest_daily_path,
        backtest_metadata_path=backtest_metadata_path,
        ticker_names_path=ticker_names_path,
        trained_arima=trained_arima,
        uploaded=tuple(uploaded),
    )
