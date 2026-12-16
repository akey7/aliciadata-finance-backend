"""
Settings for the backend's models and optimization, read from a YAML file
(by default config/modeling_and_optimization.yml, relative to the working
directory, like input/ and output/).

The file is read once by the entry script, which passes the parsed settings
down explicitly; nothing reads it at import time. Validation is strict:
every key is required and unknown keys are rejected, so the file is the one
source of truth and a typo fails the run instead of falling back to a
default.

File layout:

    time_series_models:
      training_window_length: <int>    # closes per ARIMA training window
      evaluation_window_length: <int>  # forecast days scored
    portfolio_optimization:
      weight_cap_multiple: <number>     # cap = multiple / number of tickers
      efficient_frontier_points: <int>  # target returns on the frontier
      simulated_portfolios: <int>       # random feasible portfolios
      random_seed: <int>                # seed for the random portfolios
      near_frontier_tolerance: <number> # pp of return counted as "near" the frontier
    portfolio_backtest:
      training_window_returns: <int>     # daily returns per optimization, live too
      evaluation_window_length: <int>    # backtest days scored
      rebalance_interval_sessions: <int> # trading sessions between rebalances
    exogenous_variables:                 # a list of one or more of:
      - symbol: <str>                    # e.g. I:SPX, or yield_3_month
        source: <str>                    # where it is downloaded from
        transform: <str>                 # how its values become a regressor
        lag: <int>                       # trading sessions it is lagged by
        model_key: <str>                 # e.g. arimax, arimax_vix, arimax_yield3m

Each exogenous variable is the one regressor of its own ARIMAX model, so
there is one ARIMAX model per variable, each named by its model_key (the
suffix of its forecast columns in all_forecasts.csv and its key in
all_forecasts_metadata.yml). Index values are downloaded and cached apart
from the tickers being modeled (input/exogenous/); Treasury yields come from
the same cache as the risk-free rate. Only values from lag sessions before
each forecast date are used.

The backtest scores its own number of days
(portfolio_backtest.evaluation_window_length), independent of the forecasts'
(time_series_models.evaluation_window_length), and uses the same weight cap as
the optimization (portfolio_optimization.weight_cap_multiple).

The current values are in the file itself.
"""

import math
import os
import re
from dataclasses import dataclass
import yaml

DEFAULT_CONFIG_PATH = os.path.join("config", "modeling_and_optimization.yml")
# Smallest training window accepted, in closes. ARIMA(1, 0, 1) with a
# constant estimates four parameters, so far fewer returns than this would
# make the fits meaningless.
MIN_TRAINING_WINDOW_LENGTH = 30
# Smallest backtest training window accepted, in daily returns. Far fewer than
# this would leave the covariance matrix of the tickers singular or meaningless.
MIN_BACKTEST_TRAINING_RETURNS = 30
# Smallest backtest accepted, in scored days: the realized volatility is a
# standard deviation, which needs at least two daily returns.
MIN_BACKTEST_EVALUATION_DAYS = 2

EXOGENOUS_SECTION = "exogenous_variables"
# Where an exogenous variable can be downloaded from: massive is Massive.com's
# daily aggregates, like the tickers (indices use symbols such as I:SPX);
# massive_treasury_yields is Massive.com's daily Treasury yields
# (/fed/v1/treasury-yields), the risk-free rate's source, whose symbols are
# the series in TREASURY_YIELD_SERIES.
EXOGENOUS_SOURCE_AGGREGATES = "massive"
EXOGENOUS_SOURCE_TREASURY_YIELDS = "massive_treasury_yields"
EXOGENOUS_SOURCES = (EXOGENOUS_SOURCE_AGGREGATES, EXOGENOUS_SOURCE_TREASURY_YIELDS)
# The Treasury yield series Massive.com gives, one per maturity, in percent
# per year. TickerDownloadManager.get_treasury_yields() downloads all of them.
TREASURY_YIELD_SERIES = (
    "yield_1_month",
    "yield_3_month",
    "yield_6_month",
    "yield_1_year",
    "yield_2_year",
    "yield_3_year",
    "yield_5_year",
    "yield_7_year",
    "yield_10_year",
    "yield_20_year",
    "yield_30_year",
)
# How an exogenous variable's daily values become a regressor:
# - log_return: log(v_t) - log(v_{t-1}), for price-like series such as an index;
# - log_level: log(v_t), for a positive level that does not trend, such as
#   the VIX index;
# - difference: v_t - v_{t-1}, for a rate in percent, such as a Treasury
#   yield (in percentage points).
EXOGENOUS_TRANSFORMS = ("log_return", "log_level", "difference")
# Lags supported, in trading sessions. A lag of 1 regresses the forecast for
# session t + 1 on the variable's value at the close of t, already known when
# the forecast is made; a lag of 0 would be look-ahead. A lag of 2 uses the
# value at the close of t - 1, for a series published the day after its date
# (such as the Treasury yields), so the live forecast does not depend on a
# value that may not be published yet.
EXOGENOUS_LAGS = (1, 2)
# A model key: "arimax", optionally followed by words of lowercase letters
# and digits, each starting with a letter and at least two characters long
# (e.g. arimax_vix), so f"{ticker}_{model_key}" never ends like an order
# column (_p, _d, _q) or another model's suffix.
MODEL_KEY_PATTERN = re.compile(r"arimax(_[a-z][a-z0-9]+)*")


class ConfigError(ValueError):
    """The configuration file is missing, unreadable, or invalid."""


def _require_int(
    name: str, value: object, minimum: int, section: str = "time_series_models"
) -> None:
    # bool is a subclass of int, so `True` must be rejected explicitly.
    if type(value) is not int:
        raise ConfigError(f"{section}.{name} must be an integer, got {value!r}.")
    if value < minimum:
        raise ConfigError(f"{section}.{name} must be at least {minimum}, got {value}.")


def _require_number_above(name: str, value: object, lower: float, section: str) -> None:
    # An int or a float (not a bool), finite and strictly greater than lower.
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ConfigError(f"{section}.{name} must be a number, got {value!r}.")
    if not value > lower:
        raise ConfigError(f"{section}.{name} must be greater than {lower}, got {value}.")


@dataclass(frozen=True)
class TimeSeriesConfig:
    """
    Settings for the walk-forward time series models. Validated on
    construction.

    Attributes
    ----------
    training_window_length : int
        Closing prices (NYSE trading sessions) in each training window,
        ending on the session before the forecast date. At least
        MIN_TRAINING_WINDOW_LENGTH.

    evaluation_window_length : int
        Most recent trading days with an actual close whose forecasts are
        scored: one forecast each, plus the live forecast. At least 1. The
        portfolio backtest has its own length
        (PortfolioBacktestConfig.evaluation_window_length).
    """

    training_window_length: int
    evaluation_window_length: int

    def __post_init__(self) -> None:
        _require_int(
            "training_window_length",
            self.training_window_length,
            MIN_TRAINING_WINDOW_LENGTH,
        )
        _require_int("evaluation_window_length", self.evaluation_window_length, 1)

    @property
    def training_window_returns(self) -> int:
        """Daily log returns in each training window: one fewer than closes."""
        return self.training_window_length - 1

    @property
    def arima_window_sessions(self) -> int:
        """
        Most recent trading sessions the walk-forward ARIMA needs: one
        training window's closes plus one session per scored day, giving
        evaluation_window_length forecasts with actuals plus the live
        forecast: training_window_length + evaluation_window_length.
        """
        return self.training_window_length + self.evaluation_window_length


PORTFOLIO_SECTION = "portfolio_optimization"


@dataclass(frozen=True)
class PortfolioOptimizationConfig:
    """
    Settings for the portfolio optimization and its plot data. Validated on
    construction.

    Attributes
    ----------
    weight_cap_multiple : int or float
        Each weight is at most weight_cap_multiple / (number of tickers),
        for both optimized portfolios, the efficient frontier, and the
        random portfolios. Greater than 1: at 1 the only feasible portfolio
        is equal weights.

    efficient_frontier_points : int
        Target returns on the efficient frontier. At least 2.

    simulated_portfolios : int
        Random feasible portfolios drawn for the plot. At least 1.

    random_seed : int
        Seed of the random number generator for those portfolios. At least 0.

    near_frontier_tolerance : int or float
        A random portfolio counts as near the efficient frontier when its
        annualized return is within this many percentage points of the
        frontier's return at the same volatility. Reported in
        optimization_metadata.yml. Greater than 0.
    """

    weight_cap_multiple: int | float
    efficient_frontier_points: int
    simulated_portfolios: int
    random_seed: int
    near_frontier_tolerance: int | float

    def __post_init__(self) -> None:
        _require_number_above(
            "weight_cap_multiple", self.weight_cap_multiple, 1, PORTFOLIO_SECTION
        )
        _require_int(
            "efficient_frontier_points",
            self.efficient_frontier_points,
            2,
            PORTFOLIO_SECTION,
        )
        _require_int(
            "simulated_portfolios", self.simulated_portfolios, 1, PORTFOLIO_SECTION
        )
        _require_int("random_seed", self.random_seed, 0, PORTFOLIO_SECTION)
        _require_number_above(
            "near_frontier_tolerance", self.near_frontier_tolerance, 0, PORTFOLIO_SECTION
        )


BACKTEST_SECTION = "portfolio_backtest"


@dataclass(frozen=True)
class PortfolioBacktestConfig:
    """
    Settings for the walk-forward backtest of the max Sharpe ratio portfolio
    against equal weights. Validated on construction.

    Attributes
    ----------
    training_window_returns : int
        Daily simple returns in each optimization's training window, ending
        on the rebalance date. The live optimization uses the same length,
        so the two can be compared. The window holds one more close than
        this. At least MIN_BACKTEST_TRAINING_RETURNS.

    evaluation_window_length : int
        Most recent trading days scored by the backtest: the wealth series
        has one more value than this. Independent of the forecasts' scored
        days (TimeSeriesConfig.evaluation_window_length), so the two
        evaluations can cover different periods. At least
        MIN_BACKTEST_EVALUATION_DAYS, and a multiple of
        rebalance_interval_sessions, so the scored days fall into whole
        holding periods.

    rebalance_interval_sessions : int
        Trading sessions between rebalances, and so in each holding period.
        At least 1.
    """

    training_window_returns: int
    evaluation_window_length: int
    rebalance_interval_sessions: int

    def __post_init__(self) -> None:
        _require_int(
            "training_window_returns",
            self.training_window_returns,
            MIN_BACKTEST_TRAINING_RETURNS,
            BACKTEST_SECTION,
        )
        _require_int(
            "evaluation_window_length",
            self.evaluation_window_length,
            MIN_BACKTEST_EVALUATION_DAYS,
            BACKTEST_SECTION,
        )
        _require_int(
            "rebalance_interval_sessions",
            self.rebalance_interval_sessions,
            1,
            BACKTEST_SECTION,
        )
        if self.evaluation_window_length % self.rebalance_interval_sessions != 0:
            raise ConfigError(
                f"{BACKTEST_SECTION}.evaluation_window_length "
                f"({self.evaluation_window_length}) must be a multiple of "
                f"{BACKTEST_SECTION}.rebalance_interval_sessions "
                f"({self.rebalance_interval_sessions})."
            )

    @property
    def training_window_closes(self) -> int:
        """Closes in each training window: one more than daily returns."""
        return self.training_window_returns + 1

    @property
    def sessions_needed(self) -> int:
        """
        Most recent trading sessions the backtest needs: one training
        window's closes, ending on the first rebalance date, plus one
        session per scored day: training_window_closes +
        evaluation_window_length.
        """
        return self.training_window_closes + self.evaluation_window_length


def _require_choice(name: str, value: object, choices: tuple, section: str) -> None:
    if value not in choices:
        allowed = ", ".join(map(repr, choices))
        raise ConfigError(f"{section}.{name} must be one of {allowed}, got {value!r}.")


@dataclass(frozen=True)
class ExogenousVariable:
    """
    One exogenous variable, the one regressor of its own ARIMAX model.
    Validated on construction.

    Attributes
    ----------
    symbol : str
        Its symbol at the source, e.g. "I:SPX" (the S&P 500 index on
        Massive.com), or, for Treasury yields, the series, e.g.
        "yield_3_month" (one of TREASURY_YIELD_SERIES). Kept apart from the
        tickers being modeled.

    source : str
        Where it is downloaded from, one of EXOGENOUS_SOURCES.

    transform : str
        How its daily values become a regressor, one of
        EXOGENOUS_TRANSFORMS.

    lag : int
        Trading sessions it is lagged by, one of EXOGENOUS_LAGS: the forecast
        for a session uses the variable's value from this many sessions
        before it, never the same session's.

    model_key : str, optional
        The key of its ARIMAX model, matching MODEL_KEY_PATTERN: the suffix
        of the model's forecast columns (f"{ticker}_{model_key}") in
        all_forecasts.csv and its key in all_forecasts_metadata.yml.
        Defaults to "arimax", the key of the S&P 500 model since contract
        v54; the configuration file always gives it.
    """

    symbol: str
    source: str
    transform: str
    lag: int
    model_key: str = "arimax"

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ConfigError(
                f"{EXOGENOUS_SECTION} symbol must be a non-empty string, "
                f"got {self.symbol!r}."
            )
        section = f"{EXOGENOUS_SECTION}[{self.symbol}]"
        _require_choice("source", self.source, EXOGENOUS_SOURCES, section)
        _require_choice("transform", self.transform, EXOGENOUS_TRANSFORMS, section)
        _require_int("lag", self.lag, 1, section)
        _require_choice("lag", self.lag, EXOGENOUS_LAGS, section)
        if self.source == EXOGENOUS_SOURCE_TREASURY_YIELDS:
            _require_choice("symbol", self.symbol, TREASURY_YIELD_SERIES, section)
        if not isinstance(self.model_key, str) or not MODEL_KEY_PATTERN.fullmatch(
            self.model_key
        ):
            raise ConfigError(
                f"{section}.model_key must be 'arimax', optionally followed by "
                "words of lowercase letters and digits, each starting with a "
                "letter, at least two characters long, and joined by "
                f"underscores (e.g. arimax_vix), got {self.model_key!r}."
            )


@dataclass(frozen=True)
class ModelingConfig:
    """
    The whole configuration file: one field per section. Each section
    validates itself on construction; exogenous_variables must name each
    symbol once and each model_key once.
    """

    time_series_models: TimeSeriesConfig
    portfolio_optimization: PortfolioOptimizationConfig
    portfolio_backtest: PortfolioBacktestConfig
    exogenous_variables: tuple[ExogenousVariable, ...]

    def __post_init__(self) -> None:
        if not self.exogenous_variables:
            raise ConfigError(f"{EXOGENOUS_SECTION} must list at least one variable.")
        symbols = [variable.symbol for variable in self.exogenous_variables]
        duplicates = sorted({s for s in symbols if symbols.count(s) > 1})
        if duplicates:
            raise ConfigError(
                f"{EXOGENOUS_SECTION} lists {', '.join(duplicates)} more than once."
            )
        keys = [variable.model_key for variable in self.exogenous_variables]
        duplicate_keys = sorted({k for k in keys if keys.count(k) > 1})
        if duplicate_keys:
            raise ConfigError(
                f"{EXOGENOUS_SECTION} uses the model_key "
                f"{', '.join(duplicate_keys)} more than once."
            )

    @property
    def exogenous_symbols(self) -> tuple[str, ...]:
        """The exogenous variables' symbols, in the file's order."""
        return tuple(variable.symbol for variable in self.exogenous_variables)


def _check_keys(section: str, mapping: object, expected: set[str]) -> dict:
    if not isinstance(mapping, dict):
        raise ConfigError(f"{section} must be a mapping, got {mapping!r}.")
    # YAML keys need not be strings, so sort and join them as strings.
    missing = sorted(map(str, expected - set(mapping)))
    unknown = sorted(map(str, set(mapping) - expected))
    if missing:
        raise ConfigError(f"{section} is missing required key(s): {', '.join(missing)}.")
    if unknown:
        raise ConfigError(f"{section} has unknown key(s): {', '.join(unknown)}.")
    return mapping


def parse_config(raw: object) -> ModelingConfig:
    """
    Validate a parsed YAML document and build the configuration. Pure
    function.

    Parameters
    ----------
    raw : object
        The document as returned by yaml.safe_load().

    Returns
    -------
    ModelingConfig
        The validated settings.

    Raises
    ------
    ConfigError
        If a section or key is missing or unknown, or a value has the wrong
        type or is out of range.
    """
    top = _check_keys(
        "The configuration file",
        raw,
        {
            "time_series_models",
            PORTFOLIO_SECTION,
            BACKTEST_SECTION,
            EXOGENOUS_SECTION,
        },
    )
    exogenous = top[EXOGENOUS_SECTION]
    if not isinstance(exogenous, list):
        raise ConfigError(f"{EXOGENOUS_SECTION} must be a list, got {exogenous!r}.")
    exogenous_entries = [
        _check_keys(
            f"{EXOGENOUS_SECTION}[{i}]",
            entry,
            {"symbol", "source", "transform", "lag", "model_key"},
        )
        for i, entry in enumerate(exogenous)
    ]
    ts = _check_keys(
        "time_series_models",
        top["time_series_models"],
        {"training_window_length", "evaluation_window_length"},
    )
    po = _check_keys(
        PORTFOLIO_SECTION,
        top[PORTFOLIO_SECTION],
        {
            "weight_cap_multiple",
            "efficient_frontier_points",
            "simulated_portfolios",
            "random_seed",
            "near_frontier_tolerance",
        },
    )
    bt = _check_keys(
        BACKTEST_SECTION,
        top[BACKTEST_SECTION],
        {
            "training_window_returns",
            "evaluation_window_length",
            "rebalance_interval_sessions",
        },
    )
    return ModelingConfig(
        time_series_models=TimeSeriesConfig(
            training_window_length=ts["training_window_length"],
            evaluation_window_length=ts["evaluation_window_length"],
        ),
        portfolio_optimization=PortfolioOptimizationConfig(
            weight_cap_multiple=po["weight_cap_multiple"],
            efficient_frontier_points=po["efficient_frontier_points"],
            simulated_portfolios=po["simulated_portfolios"],
            random_seed=po["random_seed"],
            near_frontier_tolerance=po["near_frontier_tolerance"],
        ),
        portfolio_backtest=PortfolioBacktestConfig(
            training_window_returns=bt["training_window_returns"],
            evaluation_window_length=bt["evaluation_window_length"],
            rebalance_interval_sessions=bt["rebalance_interval_sessions"],
        ),
        exogenous_variables=tuple(
            ExogenousVariable(
                symbol=entry["symbol"],
                source=entry["source"],
                transform=entry["transform"],
                lag=entry["lag"],
                model_key=entry["model_key"],
            )
            for entry in exogenous_entries
        ),
    )


def load_config(path: str = DEFAULT_CONFIG_PATH) -> ModelingConfig:
    """
    Read and validate the configuration file.

    Parameters
    ----------
    path : str, optional
        Path of the YAML file, relative to the working directory. Defaults
        to DEFAULT_CONFIG_PATH.

    Returns
    -------
    ModelingConfig
        The validated settings.

    Raises
    ------
    ConfigError
        If the file is missing, is not valid YAML, or fails parse_config().
        The message names the file.
    """
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    except FileNotFoundError:
        raise ConfigError(
            f"Configuration file not found: {path} (run from the repository root, "
            "or pass --config)."
        ) from None
    except yaml.YAMLError as error:
        raise ConfigError(f"Configuration file {path} is not valid YAML: {error}") from None
    try:
        return parse_config(raw)
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from None
