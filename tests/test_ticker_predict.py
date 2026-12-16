"""
Tests for ArimaWalkForward.train_arima_models() date handling.

ARIMA fitting is replaced by a stub that keeps the real date logic
(ArimaModels.next_trading_day, i.e. the NYSE calendar) and
returns a dummy forecast, so these tests run fast and check only how forecast
rows are dated and assembled. The stub replaces ArimaModels only in this
process, so the default worker count is forced to 1 (no worker processes).
In-memory only.
"""

import os

import numpy as np
import pandas as pd
import pytest
import yaml

from aliciadata_finance_backend.config import ExogenousVariable, TimeSeriesConfig
from aliciadata_finance_backend.data.date_manager import DateManager, nyse_holidays
from aliciadata_finance_backend.forecasting import ticker_predict
from aliciadata_finance_backend.forecasting.arima_models import ArimaModels
from aliciadata_finance_backend.forecasting.ticker_predict import ArimaWalkForward


STUB_UPLIFT = 1.01  # Stub ARIMA forecast = 1 % above the last observed close.


def stub_order(last_date: pd.Timestamp) -> tuple[int, int]:
    """A (p, q) that varies from window to window, never (0, 0)."""
    return (1, 0) if last_date.day % 2 else (0, 1)


class StubArimaModels:
    """
    Real pred_date logic, dummy forecast (STUB_UPLIFT x last observed price,
    deliberately different from the naive forecast), and an order
    that depends on the window (stub_order). Records every series passed to
    fit() in StubArimaModels.fitted, and (ticker, pred_date, order) for every
    forecast in StubArimaModels.orders.
    """

    fitted: list[pd.Series] = []
    orders: list[tuple[str, pd.Timestamp, tuple[int, int]]] = []

    def __init__(self):
        self._dates = ArimaModels()
        self.order_tie_broken = False

    def fit(self, original_ts, max_p=5, max_q=5):
        StubArimaModels.fitted.append(original_ts)
        pred_date = self._dates.next_trading_day(original_ts.index[-1])
        order = stub_order(original_ts.index[-1])
        StubArimaModels.orders.append((original_ts.name, pred_date, order))
        return pred_date, STUB_UPLIFT * float(original_ts.dropna().iloc[-1]), order


STUB_ARIMAX_UPLIFT = 0.98  # Stub ARIMAX forecast = 2 % below the last close.


class StubArimaxModels:
    """
    Like StubArimaModels, for ARIMAX: real pred_date logic, a dummy
    forecast (STUB_ARIMAX_UPLIFT x the last close), and order (0, 0), which
    ARIMA never has. Records every ArimaxWindow passed to fit_arimax() in
    StubArimaxModels.fitted.
    """

    fitted: list = []

    def __init__(self):
        self._dates = ArimaModels()
        self.order_tie_broken = False

    def fit_arimax(self, window, max_p=2, max_q=2):
        StubArimaxModels.fitted.append(window)
        prices = window.prices
        pred_date = self._dates.next_trading_day(prices.index[-1])
        return pred_date, STUB_ARIMAX_UPLIFT * float(prices.iloc[-1]), (0, 0)


@pytest.fixture(autouse=True)
def stub_arima(monkeypatch):
    StubArimaModels.fitted = []
    StubArimaModels.orders = []
    StubArimaxModels.fitted = []
    monkeypatch.setattr(ticker_predict, "ArimaModels", StubArimaModels)
    monkeypatch.setattr(ticker_predict, "ArimaxModels", StubArimaxModels)
    # Worker processes would import the real ArimaModels, not the stub.
    monkeypatch.setattr(ticker_predict, "default_worker_count", lambda: 1)


# Most tests check dates and row assembly, not the window length, so they use
# 40 sessions of prices and a 20-return window. The configured one-year window
# is tested separately below.
SHORT_WINDOW_RETURNS = 20


class ShortWindowWalkForward(ArimaWalkForward):
    def __init__(self, n_workers: int | None = None):
        super().__init__(training_window_returns=SHORT_WINDOW_RETURNS, n_workers=n_workers)


def nyse_prices(last_session: str, n_sessions: int = 40) -> pd.DataFrame:
    """Wide prices on the n_sessions NYSE sessions ending at last_session (17:00)."""
    sessions = pd.date_range(
        end=pd.Timestamp(last_session), periods=n_sessions, freq=DateManager().cbd
    )
    index = pd.DatetimeIndex([d.replace(hour=17) for d in sessions])
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "AAA": 100 + rng.normal(0, 1, n_sessions).cumsum(),
            "BBB": 50 + rng.normal(0, 1, n_sessions).cumsum(),
        },
        index=index,
    )


@pytest.mark.parametrize(
    "last_session, expected_final",
    [
        ("2026-04-02", "2026-04-06 17:00"),  # Skips Good Friday (NYSE closed).
        ("2026-10-09", "2026-10-12 17:00"),  # Columbus Day: NYSE open.
        ("2026-11-25", "2026-11-27 17:00"),  # Skips Thanksgiving.
        ("2026-10-14", "2026-10-15 17:00"),  # Ordinary weekday.
    ],
)
def test_final_row_is_next_nyse_trading_day(last_session, expected_final):
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices(last_session))
    assert forecasts.index[-1] == pd.Timestamp(expected_final)


def test_final_row_has_forecasts_but_no_actuals():
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    last = forecasts.iloc[-1]
    assert last[["AAA", "BBB"]].isna().all()
    assert last[["AAA_arima", "BBB_arima"]].notna().all()
    # Every earlier row has an actual price to compare against.
    assert forecasts.iloc[:-1][["AAA", "BBB"]].notna().all().all()


def test_every_pred_date_is_a_unique_nyse_session_after_the_window():
    prices = nyse_prices("2026-04-02")
    forecasts = ShortWindowWalkForward().train_arima_models(prices)
    dates = forecasts.index.normalize()
    assert forecasts.index.is_unique
    assert forecasts.index.is_monotonic_increasing
    assert (dates.day_of_week < 5).all()
    assert not dates.isin(nyse_holidays()).any()
    # The first forecast comes after the first training window, not inside it.
    assert forecasts.index[0] > prices.index[0]


# The production window: one trading year per forecast


def test_one_trading_year_window_with_twenty_backtest_days():
    # A representative configuration (252 closes, 20 scored days), independent
    # of the values in config/modeling_and_optimization.yml.
    ts_config = TimeSeriesConfig(training_window_length=252, evaluation_window_length=20)
    returns = ts_config.training_window_returns
    eval_days = ts_config.evaluation_window_length
    assert returns == 251
    assert ts_config.arima_window_sessions == 272
    prices = nyse_prices("2026-10-15", n_sessions=ts_config.arima_window_sessions)
    forecasts = ArimaWalkForward(training_window_returns=returns).train_arima_models(prices)
    # 20 backtest rows with actuals plus the live row.
    assert len(forecasts) == eval_days + 1
    assert forecasts.iloc[:-1]["AAA"].notna().all()
    # Every model saw 252 closes (251 returns), ending on its forecast origin.
    assert len(StubArimaModels.fitted) == 2 * (eval_days + 1)
    assert all(len(ts) == ts_config.training_window_length for ts in StubArimaModels.fitted)
    # The live forecast's window is the last 252 sessions of the data.
    live = [ts for ts in StubArimaModels.fitted if ts.name == "AAA"][-1]
    assert live.index[-1] == prices.index[-1]
    assert live.index[0] == prices.index[-ts_config.training_window_length]


# Training windows are resampled to NYSE sessions, not pandas "B" weekdays.
# Data ending 2026-04-02 with 40 sessions starts in early February, so the
# windows span Presidents Day (2026-02-16), an NYSE holiday on a Monday.

PRESIDENTS_DAY = pd.Timestamp("2026-02-16")


def test_training_windows_skip_nyse_holidays():
    prices = nyse_prices("2026-04-02")
    assert prices.index[0].normalize() < PRESIDENTS_DAY  # The data spans it.
    ShortWindowWalkForward().train_arima_models(prices)
    assert StubArimaModels.fitted  # fit() was called.
    spans_holiday = 0
    for ts in StubArimaModels.fitted:
        dates = ts.index.normalize()
        assert not dates.isin(nyse_holidays()).any()
        assert ts.notna().all()  # Complete data: no inserted missing rows.
        if dates[0] < PRESIDENTS_DAY < dates[-1]:
            spans_holiday += 1
    assert spans_holiday > 0  # At least one window actually crossed it.


def test_training_windows_use_the_nyse_session_frequency():
    ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    for ts in StubArimaModels.fitted:
        assert isinstance(ts.index.freq, pd.offsets.CustomBusinessDay)
        # Consecutive entries are consecutive NYSE sessions.
        expected = pd.date_range(ts.index[0], periods=len(ts), freq=DateManager().cbd)
        assert ts.index.equals(expected)


def test_missing_trading_session_still_shows_as_missing():
    # A session absent from the data (e.g. a download gap) must remain
    # visible to the model as a missing value rather than silently vanish.
    prices = nyse_prices("2026-04-02")
    gap = pd.Timestamp("2026-03-10 17:00")  # An ordinary trading Tuesday.
    ShortWindowWalkForward().train_arima_models(prices.drop(index=gap))
    windows_with_gap = [ts for ts in StubArimaModels.fitted if gap in ts.index]
    assert windows_with_gap
    assert all(np.isnan(ts.loc[gap]) for ts in windows_with_gap)


def test_statsmodels_arima_fits_and_forecasts_on_nyse_frequency():
    # The real model: an ARIMA on log returns indexed by NYSE
    # sessions must fit and produce a finite one-step forecast.
    import warnings

    import statsmodels.tsa.api as tsa

    prices = nyse_prices("2026-04-02", n_sessions=30)["AAA"]
    window = prices.asfreq(DateManager().cbd)
    log_returns = ArimaModels().to_log_returns(window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = tsa.ARIMA(endog=log_returns, order=(1, 0, 0)).fit()
        forecast = model.forecast(steps=1)
    assert len(forecast) == 1
    assert np.isfinite(forecast.iloc[0])


# ARIMA order columns: T_arima_p, T_arima_d, and T_arima_q


def test_order_columns_follow_each_forecast_column():
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    assert list(forecasts.columns) == [
        "AAA_arima", "AAA_arima_p", "AAA_arima_d", "AAA_arima_q", "AAA_naive", "AAA",
        "BBB_arima", "BBB_arima_p", "BBB_arima_d", "BBB_arima_q", "BBB_naive", "BBB",
    ]


def test_order_columns_hold_the_order_of_each_rows_model():
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    assert StubArimaModels.orders
    for ticker, pred_date, (p, q) in StubArimaModels.orders:
        assert forecasts.loc[pred_date, f"{ticker}_arima_p"] == p
        assert forecasts.loc[pred_date, f"{ticker}_arima_q"] == q
    # Both stub orders occur, so a constant column would not pass.
    assert set(forecasts["AAA_arima_p"]) == {0, 1}


def test_order_columns_are_integers_on_every_row_including_the_last():
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    order_columns = [c for c in forecasts.columns if c.endswith(("_arima_p", "_arima_d", "_arima_q"))]
    assert len(order_columns) == 6
    for column in order_columns:
        assert pd.api.types.is_integer_dtype(forecasts[column])
        assert forecasts[column].notna().all()


def test_order_columns_round_trip_through_csv_as_integers(tmp_path):
    # The uploaded CSV is written by load_or_train_forecasts().
    path = str(tmp_path / "all_forecasts.csv")
    ticker_predict.load_or_train_forecasts(
        nyse_prices("2026-04-02"),
        path,
        trainer=ShortWindowWalkForward(),
        training_window_returns=SHORT_WINDOW_RETURNS,
    )
    loaded = pd.read_csv(path, index_col="pred_date", parse_dates=True)
    assert pd.api.types.is_integer_dtype(loaded["AAA_arima_p"])
    assert pd.api.types.is_integer_dtype(loaded["BBB_arima_q"])
    # Forecast columns are still found by the "_arima" suffix alone.
    assert [c for c in loaded.columns if c.endswith("_arima")] == ["AAA_arima", "BBB_arima"]


# The forecasts cache: cached_forecasts_match() and load_or_train_forecasts()


class CountingWalkForward(ShortWindowWalkForward):
    """ShortWindowWalkForward that counts its train_arima_models() calls."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def train_arima_models(self, df, **kwargs):
        self.calls += 1
        return super().train_arima_models(df, **kwargs)


def read_forecasts(path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="pred_date", parse_dates=True)


def test_fresh_forecasts_match_their_own_prices(tmp_path):
    prices = nyse_prices("2026-04-02")
    forecasts = ShortWindowWalkForward().train_arima_models(prices)
    assert ticker_predict.cached_forecasts_match(forecasts, prices, SHORT_WINDOW_RETURNS)
    # Also after the round trip through the CSV, as the cache is read.
    path = tmp_path / "all_forecasts.csv"
    forecasts.to_csv(path, index=True)
    assert ticker_predict.cached_forecasts_match(
        read_forecasts(path), prices, SHORT_WINDOW_RETURNS
    )


def test_forecasts_match_with_a_whole_session_missing():
    prices = nyse_prices("2026-04-02").drop(index=pd.Timestamp("2026-03-10 17:00"))
    forecasts = ShortWindowWalkForward().train_arima_models(prices)
    assert ticker_predict.cached_forecasts_match(forecasts, prices, SHORT_WINDOW_RETURNS)


@pytest.mark.parametrize("cached_sessions", [30, 50])
def test_forecasts_with_other_scored_days_do_not_match(cached_sessions):
    # Same last session, fewer or more scored days than the current window.
    cached = ShortWindowWalkForward().train_arima_models(
        nyse_prices("2026-04-02", n_sessions=cached_sessions)
    )
    prices = nyse_prices("2026-04-02")
    assert not ticker_predict.cached_forecasts_match(cached, prices, SHORT_WINDOW_RETURNS)


def test_forecasts_for_other_dates_do_not_match():
    # Same number of rows, but the data ends on a later session.
    cached = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    prices = nyse_prices("2026-04-09")
    assert not ticker_predict.cached_forecasts_match(cached, prices, SHORT_WINDOW_RETURNS)


def test_forecasts_missing_a_ticker_do_not_match():
    prices = nyse_prices("2026-04-02")
    cached = ShortWindowWalkForward().train_arima_models(prices[["AAA"]])
    assert not ticker_predict.cached_forecasts_match(cached, prices, SHORT_WINDOW_RETURNS)


def test_matching_cache_is_reused(tmp_path):
    path = str(tmp_path / "all_forecasts.csv")
    prices = nyse_prices("2026-04-02")
    trainer = CountingWalkForward()
    kwargs = dict(trainer=trainer, training_window_returns=SHORT_WINDOW_RETURNS)
    assert ticker_predict.load_or_train_forecasts(prices, path, **kwargs) is True
    with open(path) as f:
        written = f.read()
    assert ticker_predict.load_or_train_forecasts(prices, path, **kwargs) is False
    assert trainer.calls == 1
    with open(path) as f:
        assert f.read() == written


def test_cache_with_other_scored_days_is_retrained(tmp_path):
    path = str(tmp_path / "all_forecasts.csv")
    trainer = CountingWalkForward()
    kwargs = dict(trainer=trainer, training_window_returns=SHORT_WINDOW_RETURNS)
    ticker_predict.load_or_train_forecasts(
        nyse_prices("2026-04-02", n_sessions=30), path, **kwargs
    )
    prices = nyse_prices("2026-04-02")
    assert ticker_predict.load_or_train_forecasts(prices, path, **kwargs) is True
    assert trainer.calls == 2
    assert len(read_forecasts(path)) == len(prices) - SHORT_WINDOW_RETURNS


def test_unreadable_cache_is_retrained(tmp_path):
    path = tmp_path / "all_forecasts.csv"
    path.write_text("not a forecasts table\n")
    trainer = CountingWalkForward()
    prices = nyse_prices("2026-04-02")
    assert (
        ticker_predict.load_or_train_forecasts(
            prices,
            str(path),
            trainer=trainer,
            training_window_returns=SHORT_WINDOW_RETURNS,
        )
        is True
    )
    assert trainer.calls == 1
    assert ticker_predict.cached_forecasts_match(
        read_forecasts(path), prices, SHORT_WINDOW_RETURNS
    )


# The forecasts cache's settings file: forecast_cache_settings(),
# changed_forecast_settings(), and their use in load_or_train_forecasts()

SPX = ExogenousVariable(symbol="I:SPX", source="massive", transform="log_return", lag=1)
NDX = ExogenousVariable(
    symbol="I:NDX",
    source="massive",
    transform="log_return",
    lag=1,
    model_key="arimax_ndx",
)


def cache_paths(tmp_path) -> tuple[str, str]:
    return str(tmp_path / "all_forecasts.csv"), str(tmp_path / "all_forecasts_settings.yml")


def test_forecast_cache_settings_records_window_orders_and_exogenous():
    settings = ticker_predict.forecast_cache_settings(250, (SPX,))
    orders = {
        "p_values": list(range(ticker_predict.ARIMA_MAX_P)),
        "q_values": list(range(ticker_predict.ARIMA_MAX_Q)),
    }
    assert settings == {
        "training_window_returns": 250,
        "arima": orders,
        "arimax": {
            **orders,
            "exogenous_variables": [
                {
                    "symbol": "I:SPX",
                    "source": "massive",
                    "transform": "log_return",
                    "lag": 1,
                    "model_key": "arimax",
                }
            ],
        },
    }
    assert ticker_predict.forecast_cache_settings(250)["arimax"] is None


def test_forecast_cache_settings_change_with_a_model_key_alone():
    # Renaming a model renames its columns, so the cache must be retrained.
    renamed = ExogenousVariable(
        symbol="I:SPX",
        source="massive",
        transform="log_return",
        lag=1,
        model_key="arimax_spx",
    )
    assert ticker_predict.changed_forecast_settings(
        ticker_predict.forecast_cache_settings(250, (renamed,)),
        ticker_predict.forecast_cache_settings(250, (SPX,)),
    ) == ["arimax"]


def test_forecast_cache_settings_survive_a_yaml_round_trip():
    settings = ticker_predict.forecast_cache_settings(250, (SPX, NDX))
    loaded = yaml.safe_load(yaml.safe_dump(settings))
    assert ticker_predict.changed_forecast_settings(loaded, settings) == []


def test_changed_forecast_settings_names_the_changed_keys():
    current = ticker_predict.forecast_cache_settings(250, (SPX,))
    assert ticker_predict.changed_forecast_settings(current, current) == []
    assert ticker_predict.changed_forecast_settings(
        ticker_predict.forecast_cache_settings(200, (SPX,)), current
    ) == ["training_window_returns"]
    assert ticker_predict.changed_forecast_settings(
        ticker_predict.forecast_cache_settings(250, (NDX,)), current
    ) == ["arimax"]
    # A key only the saved settings have counts as changed too.
    assert ticker_predict.changed_forecast_settings(
        {**current, "extra": 1}, current
    ) == ["extra"]
    # Missing or unreadable settings: everything counts as changed.
    assert ticker_predict.changed_forecast_settings(None, current) == sorted(current)
    assert ticker_predict.changed_forecast_settings(["x"], current) == sorted(current)


def test_cache_with_matching_settings_is_reused(tmp_path):
    path, settings_path = cache_paths(tmp_path)
    prices = nyse_prices("2026-04-02")
    trainer = CountingWalkForward()
    settings = ticker_predict.forecast_cache_settings(SHORT_WINDOW_RETURNS)
    kwargs = dict(
        trainer=trainer,
        training_window_returns=SHORT_WINDOW_RETURNS,
        settings=settings,
        settings_path=settings_path,
    )
    assert ticker_predict.load_or_train_forecasts(prices, path, **kwargs) is True
    with open(settings_path) as f:
        assert yaml.safe_load(f) == settings
    with open(path) as f:
        written = f.read()
    assert ticker_predict.load_or_train_forecasts(prices, path, **kwargs) is False
    assert trainer.calls == 1
    with open(path) as f:
        assert f.read() == written


@pytest.mark.parametrize(
    "changed",
    [
        # The training window length: same rows and dates, so only the
        # settings file shows the change.
        ticker_predict.forecast_cache_settings(SHORT_WINDOW_RETURNS + 5),
        # Exogenous variables added (a different one is tested below).
        ticker_predict.forecast_cache_settings(SHORT_WINDOW_RETURNS, (SPX,)),
    ],
)
def test_cache_with_other_settings_is_retrained(tmp_path, changed):
    path, settings_path = cache_paths(tmp_path)
    prices = nyse_prices("2026-04-02")
    trainer = CountingWalkForward()
    kwargs = dict(trainer=trainer, training_window_returns=SHORT_WINDOW_RETURNS)
    original = ticker_predict.forecast_cache_settings(SHORT_WINDOW_RETURNS)
    ticker_predict.load_or_train_forecasts(
        prices, path, settings=original, settings_path=settings_path, **kwargs
    )
    assert (
        ticker_predict.load_or_train_forecasts(
            prices, path, settings=changed, settings_path=settings_path, **kwargs
        )
        is True
    )
    assert trainer.calls == 2
    with open(settings_path) as f:
        assert yaml.safe_load(f) == changed


def test_cache_with_other_exogenous_variable_is_retrained(tmp_path):
    path, settings_path = cache_paths(tmp_path)
    prices = nyse_prices("2026-04-02")
    trainer = CountingWalkForward()
    kwargs = dict(trainer=trainer, training_window_returns=SHORT_WINDOW_RETURNS)
    for variable, expected_calls in ((SPX, 1), (SPX, 1), (NDX, 2)):
        settings = ticker_predict.forecast_cache_settings(
            SHORT_WINDOW_RETURNS, (variable,)
        )
        ticker_predict.load_or_train_forecasts(
            prices, path, settings=settings, settings_path=settings_path, **kwargs
        )
        assert trainer.calls == expected_calls


@pytest.mark.parametrize("settings_text", [None, "{not: [valid yaml\n", "- a list\n"])
def test_cache_without_readable_settings_is_retrained(tmp_path, settings_text):
    # A CSV cached before settings files existed, or with a broken one.
    path, settings_path = cache_paths(tmp_path)
    prices = nyse_prices("2026-04-02")
    trainer = CountingWalkForward()
    settings = ticker_predict.forecast_cache_settings(SHORT_WINDOW_RETURNS)
    ticker_predict.load_or_train_forecasts(
        prices, path, trainer=trainer, training_window_returns=SHORT_WINDOW_RETURNS
    )
    if settings_text is not None:
        with open(settings_path, "w") as f:
            f.write(settings_text)
    assert (
        ticker_predict.load_or_train_forecasts(
            prices,
            path,
            trainer=trainer,
            training_window_returns=SHORT_WINDOW_RETURNS,
            settings=settings,
            settings_path=settings_path,
        )
        is True
    )
    assert trainer.calls == 2
    with open(settings_path) as f:
        assert yaml.safe_load(f) == settings


class FailingWalkForward(ShortWindowWalkForward):
    def train_arima_models(self, df, **kwargs):
        raise RuntimeError("training failed")


def test_failed_training_leaves_no_settings_file(tmp_path):
    # Old settings must not survive next to a CSV they may not describe.
    path, settings_path = cache_paths(tmp_path)
    prices = nyse_prices("2026-04-02")
    settings = ticker_predict.forecast_cache_settings(SHORT_WINDOW_RETURNS)
    ticker_predict.load_or_train_forecasts(
        prices,
        path,
        trainer=CountingWalkForward(),
        training_window_returns=SHORT_WINDOW_RETURNS,
        settings=settings,
        settings_path=settings_path,
    )
    assert os.path.exists(settings_path)
    with pytest.raises(RuntimeError):
        ticker_predict.load_or_train_forecasts(
            prices,
            path,
            retrain=True,
            trainer=FailingWalkForward(),
            training_window_returns=SHORT_WINDOW_RETURNS,
            settings=settings,
            settings_path=settings_path,
        )
    assert not os.path.exists(settings_path)


def test_settings_and_settings_path_go_together(tmp_path):
    path, settings_path = cache_paths(tmp_path)
    prices = nyse_prices("2026-04-02")
    kwargs = dict(
        trainer=CountingWalkForward(), training_window_returns=SHORT_WINDOW_RETURNS
    )
    with pytest.raises(ValueError):
        ticker_predict.load_or_train_forecasts(
            prices, path, settings_path=settings_path, **kwargs
        )
    with pytest.raises(ValueError):
        ticker_predict.load_or_train_forecasts(
            prices,
            path,
            settings=ticker_predict.forecast_cache_settings(SHORT_WINDOW_RETURNS),
            **kwargs,
        )


# ArimaModels.select_order (pure; no model fitting)


def order_results(bics: dict[tuple[int, int], float]) -> pd.DataFrame:
    """train_arima()-shaped results: (p, q) index and a bic column."""
    index = pd.MultiIndex.from_tuples(list(bics), names=["p", "q"])
    return pd.DataFrame({"bic": list(bics.values())}, index=index)


def test_select_order_picks_lowest_bic_and_returns_ints():
    results = order_results({(0, 1): -50.0, (1, 0): -40.0, (1, 1): -60.0})
    assert ArimaModels().select_order(results) == (1, 1)
    p, q = ArimaModels().select_order(results)
    assert type(p) is int and type(q) is int
    assert not ArimaModels().order_was_tie_broken(results)


def test_select_order_lower_bic_wins_even_with_more_parameters():
    # Parsimony only breaks exact ties; BIC already penalizes parameters.
    results = order_results({(1, 1): -60.0, (0, 1): -59.9, (1, 0): -59.9})
    assert ArimaModels().select_order(results) == (1, 1)


def test_select_order_equal_bic_goes_to_fewer_parameters():
    results = order_results({(1, 1): -50.0, (1, 0): -50.0, (0, 1): -40.0})
    # (1, 1) comes first, but (1, 0) has fewer parameters.
    assert ArimaModels().select_order(results) == (1, 0)
    assert ArimaModels().order_was_tie_broken(results)


def test_select_order_equal_bic_and_parameters_goes_to_lower_p():
    results = order_results({(1, 0): -50.0, (0, 1): -50.0, (1, 1): -40.0})
    assert ArimaModels().select_order(results) == (0, 1)
    assert ArimaModels().order_was_tie_broken(results)


def test_select_order_skips_failed_fits():
    inf = float("inf")
    results = order_results({(0, 1): inf, (1, 1): inf, (1, 0): -10.0})
    assert ArimaModels().select_order(results) == (1, 0)
    assert not ArimaModels().order_was_tie_broken(results)
    # If only failed candidates remain, they tie and the parsimony rule
    # picks one; ArimaModels.fit() then raises because it has no model.
    failed_only = results.drop(index=(1, 0))
    assert ArimaModels().select_order(failed_only) == (0, 1)
    assert ArimaModels().order_was_tie_broken(failed_only)


@pytest.mark.parametrize("seed", range(5))
def test_select_order_does_not_depend_on_row_order(seed):
    results = order_results({(1, 1): -50.0, (1, 0): -50.0, (0, 1): -50.0})
    shuffled = results.sample(frac=1, random_state=seed)
    # Three-way tie: fewer parameters, then lower p.
    assert ArimaModels().select_order(shuffled) == (0, 1)


def test_d_column_is_one_on_every_row_and_survives_csv(tmp_path):
    # ARIMA(p, 0, q) on log returns is ARIMA(p, 1, q) on log prices.
    from aliciadata_finance_backend.forecasting.arima_models import (
        PRICE_DIFFERENCING_ORDER,
    )

    assert PRICE_DIFFERENCING_ORDER == 1
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    for ticker in ("AAA", "BBB"):
        assert (forecasts[f"{ticker}_arima_d"] == 1).all()  # Including the last row.
    path = str(tmp_path / "all_forecasts.csv")
    forecasts.to_csv(path, index=True)
    loaded = pd.read_csv(path, index_col="pred_date", parse_dates=True)
    assert pd.api.types.is_integer_dtype(loaded["AAA_arima_d"])
    assert (loaded["AAA_arima_d"] == 1).all()
    # The suffix rule still finds exactly the forecast columns.
    assert [c for c in loaded.columns if c.endswith("_arima")] == ["AAA_arima", "BBB_arima"]


# Naive baseline: T_naive


def previous_observed_close(prices: pd.Series, pred_date: pd.Timestamp) -> float:
    """The most recent observed close strictly before pred_date."""
    return float(prices[prices.index < pred_date].dropna().iloc[-1])


def test_naive_is_previous_trading_days_close():
    prices = nyse_prices("2026-04-02")
    forecasts = ShortWindowWalkForward().train_arima_models(prices)
    for pred_date, row in forecasts.iterrows():
        previous_session = DateManager().past_business_day(pred_date, 1)
        assert row["AAA_naive"] == pytest.approx(prices.loc[previous_session, "AAA"])
        assert row["BBB_naive"] == pytest.approx(prices.loc[previous_session, "BBB"])


def test_naive_on_final_row_is_last_available_close():
    prices = nyse_prices("2026-04-02")
    forecasts = ShortWindowWalkForward().train_arima_models(prices)
    assert forecasts["AAA_naive"].iloc[-1] == pytest.approx(prices["AAA"].iloc[-1])
    assert forecasts["BBB_naive"].iloc[-1] == pytest.approx(prices["BBB"].iloc[-1])


def test_naive_equals_previous_rows_actual():
    # With complete data, today's naive forecast is yesterday's actual close.
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    np.testing.assert_allclose(
        forecasts["AAA_naive"].iloc[1:].to_numpy(),
        forecasts["AAA"].iloc[:-1].to_numpy(),
    )


def test_naive_uses_most_recent_observed_close_when_a_session_is_missing():
    prices = nyse_prices("2026-04-02")
    gap = pd.Timestamp("2026-03-10 17:00")
    gapped = prices.drop(index=gap)
    forecasts = ShortWindowWalkForward().train_arima_models(gapped)
    for pred_date, row in forecasts.iterrows():
        assert row["AAA_naive"] == pytest.approx(
            previous_observed_close(gapped["AAA"], pred_date)
        )
    # The row forecasting the missing day uses the close before it.
    assert forecasts.loc[gap, "AAA_naive"] == pytest.approx(
        prices.loc[pd.Timestamp("2026-03-09 17:00"), "AAA"]
    )


def test_naive_never_uses_the_forecast_days_own_close():
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    backtest = forecasts.iloc[:-1]
    assert (backtest["AAA_naive"] != backtest["AAA"]).all()


def test_naive_is_independent_of_the_arima_forecast():
    # The stub's ARIMA forecast is STUB_UPLIFT x the last close; naive is the
    # last close itself, so the two columns must differ by exactly that factor.
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    np.testing.assert_allclose(
        forecasts["AAA_arima"].to_numpy(), STUB_UPLIFT * forecasts["AAA_naive"].to_numpy()
    )


def test_naive_is_float_on_every_row_and_survives_csv(tmp_path):
    forecasts = ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    for ticker in ("AAA", "BBB"):
        assert pd.api.types.is_float_dtype(forecasts[f"{ticker}_naive"])
        assert forecasts[f"{ticker}_naive"].notna().all()  # Including the last row.
    path = str(tmp_path / "all_forecasts.csv")
    forecasts.to_csv(path, index=True)
    loaded = pd.read_csv(path, index_col="pred_date", parse_dates=True)
    np.testing.assert_allclose(loaded["AAA_naive"], forecasts["AAA_naive"])
    # Suffix rules still separate the column kinds.
    assert [c for c in loaded.columns if c.endswith("_arima")] == ["AAA_arima", "BBB_arima"]
    assert [c for c in loaded.columns if c.endswith("_naive")] == ["AAA_naive", "BBB_naive"]


# Missing data. A whole session absent from the data, or one ticker's close
# missing on a session that exists for the others.

GAP = pd.Timestamp("2026-03-10 17:00")  # An ordinary trading Tuesday.
AFTER_GAP = pd.Timestamp("2026-03-11 17:00")


def test_training_windows_end_on_observed_dates_only():
    index = nyse_prices("2026-04-02").drop(index=GAP).index
    windows = ArimaWalkForward.training_window_start_end(index, num_days=20)
    ends = [end for _, end in windows]
    starts = [start for start, _ in windows]
    assert ends == list(index[20:])
    assert starts == list(index[:-20])
    assert GAP not in ends
    assert len(set(ends)) == len(ends)


def test_training_windows_on_complete_data_are_one_per_session():
    index = nyse_prices("2026-04-02").index
    windows = ArimaWalkForward.training_window_start_end(index, num_days=20)
    assert len(windows) == len(index) - 20
    for start, end in windows:
        assert len(index[(index >= start) & (index <= end)]) == 21  # 20 returns


def test_training_windows_need_more_dates_than_the_window():
    index = nyse_prices("2026-04-02", n_sessions=20).index
    with pytest.raises(ValueError):
        ArimaWalkForward.training_window_start_end(index, num_days=20)


def test_whole_missing_session_gives_unique_dates_and_no_two_step_row():
    forecasts = ShortWindowWalkForward().train_arima_models(
        nyse_prices("2026-04-02").drop(index=GAP)
    )
    assert forecasts.index.is_unique
    assert GAP in forecasts.index  # Forecast from the close before the gap.
    assert np.isnan(forecasts.loc[GAP, "AAA"])  # No actual for the missing day.
    assert AFTER_GAP not in forecasts.index  # Would need the missing close.


def test_one_tickers_missing_close_leaves_its_arima_and_orders_empty():
    prices = nyse_prices("2026-04-02")
    prices.loc[GAP, "AAA"] = np.nan  # Only AAA is missing on GAP.
    forecasts = ShortWindowWalkForward().train_arima_models(prices)

    # Read single cells, not the whole row: a row mixing float and nullable
    # Int64 columns is upcast to a nullable dtype, turning NaN into pd.NA.
    def cell(column: str):
        return forecasts.loc[AFTER_GAP, column]  # The window ending on GAP.

    assert pd.isna(cell("AAA_arima"))
    assert pd.isna(cell("AAA_arima_p"))
    assert pd.isna(cell("AAA_arima_d"))
    assert pd.isna(cell("AAA_arima_q"))
    # The naive forecast still uses the most recent observed close.
    assert cell("AAA_naive") == pytest.approx(
        prices.loc[pd.Timestamp("2026-03-09 17:00"), "AAA"]
    )
    # BBB is unaffected on the same row.
    assert np.isfinite(cell("BBB_arima"))
    assert cell("BBB_arima_d") == 1
    # Every other AAA row still has a forecast and its order.
    others = forecasts.drop(index=AFTER_GAP)
    assert others["AAA_arima"].notna().all()
    assert others["AAA_arima_d"].notna().all()
    # No model was fit on a window whose last close is missing.
    assert all(pd.notna(ts.iloc[-1]) for ts in StubArimaModels.fitted)


def test_empty_orders_round_trip_through_csv(tmp_path):
    prices = nyse_prices("2026-04-02")
    prices.loc[GAP, "AAA"] = np.nan
    forecasts = ShortWindowWalkForward().train_arima_models(prices)
    assert pd.api.types.is_integer_dtype(forecasts["AAA_arima_p"])  # Nullable Int64.
    path = str(tmp_path / "all_forecasts.csv")
    forecasts.to_csv(path, index=True)
    loaded = pd.read_csv(path, index_col="pred_date", parse_dates=True)
    assert pd.isna(loaded.loc[AFTER_GAP, "AAA_arima_p"])
    filled = loaded["AAA_arima_p"].dropna()
    assert (filled == filled.round()).all()  # Whole numbers everywhere else.
    assert loaded["BBB_arima_p"].notna().all()


# Worker count


@pytest.fixture
def recorded_workers(monkeypatch):
    """Record the n_workers passed to fit_windows, but fit in this process."""
    recorded = []
    in_process_fit_windows = ticker_predict.fit_windows

    def recording_fit_windows(windows, max_p, max_q, n_workers):
        recorded.append(n_workers)
        return in_process_fit_windows(windows, max_p, max_q, n_workers=1)

    monkeypatch.setattr(ticker_predict, "fit_windows", recording_fit_windows)
    return recorded


def test_explicit_worker_count_is_passed_to_the_pool(recorded_workers):
    ShortWindowWalkForward(n_workers=3).train_arima_models(nyse_prices("2026-04-02"))
    assert recorded_workers == [3]


def test_default_worker_count_is_used_when_none_is_given(monkeypatch, recorded_workers):
    monkeypatch.setattr(ticker_predict, "default_worker_count", lambda: 5)
    ShortWindowWalkForward().train_arima_models(nyse_prices("2026-04-02"))
    assert recorded_workers == [5]


def test_all_windows_are_fit_in_one_call_in_output_order(recorded_workers):
    prices = nyse_prices("2026-04-02")
    prices.loc[GAP, "AAA"] = np.nan  # This window is skipped, not fit.
    forecasts = ShortWindowWalkForward().train_arima_models(prices)
    assert len(recorded_workers) == 1  # One pool for the whole run.
    # Each forecast is matched with its own window: the stub's forecast is
    # STUB_UPLIFT x that window's last close, which is the row's naive value.
    for ticker in ("AAA", "BBB"):
        fitted = forecasts[f"{ticker}_arima"].dropna()
        naive = forecasts.loc[fitted.index, f"{ticker}_naive"]
        np.testing.assert_allclose(fitted, STUB_UPLIFT * naive)


# ARIMAX next to ARIMA: T_arimax and its order columns

SPX = ExogenousVariable(symbol="I:SPX", source="massive", transform="log_return", lag=1)


class ArimaxWalkForward(ArimaWalkForward):
    def __init__(self, n_workers: int | None = None):
        super().__init__(
            training_window_returns=SHORT_WINDOW_RETURNS,
            n_workers=n_workers,
            exogenous_variables=(SPX,),
        )


def spx_levels(prices: pd.DataFrame) -> pd.DataFrame:
    """Index levels on the same sessions (and 17:00 labels) as prices."""
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {"I:SPX": 5000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(prices))))},
        index=prices.index,
    )


def test_arimax_columns_follow_the_arima_columns():
    prices = nyse_prices("2026-04-02")
    forecasts = ArimaxWalkForward().train_arima_models(prices, spx_levels(prices))
    assert list(forecasts.columns) == [
        "AAA_arima", "AAA_arima_p", "AAA_arima_d", "AAA_arima_q",
        "AAA_arimax", "AAA_arimax_p", "AAA_arimax_d", "AAA_arimax_q",
        "AAA_naive", "AAA",
        "BBB_arima", "BBB_arima_p", "BBB_arima_d", "BBB_arima_q",
        "BBB_arimax", "BBB_arimax_p", "BBB_arimax_d", "BBB_arimax_q",
        "BBB_naive", "BBB",
    ]


def test_arimax_forecasts_and_orders_fill_every_row():
    prices = nyse_prices("2026-04-02")
    forecasts = ArimaxWalkForward().train_arima_models(prices, spx_levels(prices))
    for ticker in ("AAA", "BBB"):
        np.testing.assert_allclose(
            forecasts[f"{ticker}_arimax"], STUB_ARIMAX_UPLIFT * forecasts[f"{ticker}_naive"]
        )
        for column, value in (("_arimax_p", 0), ("_arimax_d", 1), ("_arimax_q", 0)):
            assert pd.api.types.is_integer_dtype(forecasts[ticker + column])
            assert (forecasts[ticker + column] == value).all()
        # ARIMA is unchanged by ARIMAX.
        np.testing.assert_allclose(
            forecasts[f"{ticker}_arima"], STUB_UPLIFT * forecasts[f"{ticker}_naive"]
        )


def test_arimax_sees_the_same_closes_and_no_later_index_value():
    prices = nyse_prices("2026-04-02")
    ArimaxWalkForward().train_arima_models(prices, spx_levels(prices))
    arima_windows = StubArimaModels.fitted
    arimax_windows = StubArimaxModels.fitted
    assert len(arimax_windows) == len(arima_windows) == 2 * (40 - SHORT_WINDOW_RETURNS)
    for ts, window in zip(arima_windows, arimax_windows):
        pd.testing.assert_series_equal(window.prices, ts)
        assert window.regressors.index.max() == ts.index[-1]
        # One log return fewer than ARIMA's window, for the lag.
        assert len(window.regressors) == SHORT_WINDOW_RETURNS - 1


def test_without_exogenous_variables_there_are_no_arimax_columns():
    prices = nyse_prices("2026-04-02")
    forecasts = ShortWindowWalkForward().train_arima_models(prices, spx_levels(prices))
    assert not [c for c in forecasts.columns if "_arimax" in c]
    assert StubArimaxModels.fitted == []


def test_arimax_needs_the_exogenous_values():
    with pytest.raises(ValueError, match="exogenous variables' values"):
        ArimaxWalkForward().train_arima_models(nyse_prices("2026-04-02"))


def test_missing_index_value_at_the_origin_leaves_only_arimax_empty():
    prices = nyse_prices("2026-04-02")
    levels = spx_levels(prices)
    levels.loc[GAP, "I:SPX"] = np.nan  # The index is missing on GAP only.
    forecasts = ArimaxWalkForward().train_arima_models(prices, levels)
    # The windows ending on GAP and on the session after it need the index's
    # return on that session, so their rows have no ARIMAX forecast.
    empty_rows = [AFTER_GAP, pd.Timestamp("2026-03-12 17:00")]
    for ticker in ("AAA", "BBB"):
        for row in empty_rows:
            assert pd.isna(forecasts.loc[row, f"{ticker}_arimax"])
            assert pd.isna(forecasts.loc[row, f"{ticker}_arimax_p"])
            assert np.isfinite(forecasts.loc[row, f"{ticker}_arima"])
        others = forecasts.drop(index=empty_rows)
        assert others[f"{ticker}_arimax"].notna().all()
        assert others[f"{ticker}_arimax_d"].notna().all()


def test_missing_close_at_the_origin_leaves_arima_and_arimax_empty():
    prices = nyse_prices("2026-04-02")
    prices.loc[GAP, "AAA"] = np.nan
    forecasts = ArimaxWalkForward().train_arima_models(prices, spx_levels(prices))
    assert pd.isna(forecasts.loc[AFTER_GAP, "AAA_arima"])
    assert pd.isna(forecasts.loc[AFTER_GAP, "AAA_arimax"])
    assert pd.isna(forecasts.loc[AFTER_GAP, "AAA_arimax_q"])
    assert np.isfinite(forecasts.loc[AFTER_GAP, "BBB_arimax"])
    assert all(pd.notna(w.prices.iloc[-1]) for w in StubArimaxModels.fitted)


def test_arima_and_arimax_share_one_pool(recorded_workers):
    prices = nyse_prices("2026-04-02")
    ArimaxWalkForward(n_workers=3).train_arima_models(prices, spx_levels(prices))
    assert recorded_workers == [3]


def test_arimax_columns_survive_csv_and_keep_the_suffix_rules(tmp_path):
    prices = nyse_prices("2026-04-02")
    path = str(tmp_path / "all_forecasts.csv")
    ticker_predict.load_or_train_forecasts(
        prices,
        path,
        trainer=ArimaxWalkForward(),
        training_window_returns=SHORT_WINDOW_RETURNS,
        exogenous_df=spx_levels(prices),
        model_suffixes=(ticker_predict.ARIMA_SUFFIX, ticker_predict.ARIMAX_SUFFIX),
    )
    loaded = read_forecasts(path)
    assert pd.api.types.is_integer_dtype(loaded["AAA_arimax_p"])
    # Exact suffixes still tell the forecast columns apart.
    assert [c for c in loaded.columns if c.endswith("_arima")] == ["AAA_arima", "BBB_arima"]
    assert [c for c in loaded.columns if c.endswith("_arimax")] == ["AAA_arimax", "BBB_arimax"]
    assert [c for c in loaded.columns if c.endswith("_arima_p")] == ["AAA_arima_p", "BBB_arima_p"]


def test_cache_without_arimax_does_not_match_when_arimax_is_required():
    prices = nyse_prices("2026-04-02")
    arima_only = ShortWindowWalkForward().train_arima_models(prices)
    both = ArimaxWalkForward().train_arima_models(prices, spx_levels(prices))
    suffixes = (ticker_predict.ARIMA_SUFFIX, ticker_predict.ARIMAX_SUFFIX)
    assert ticker_predict.cached_forecasts_match(arima_only, prices, SHORT_WINDOW_RETURNS)
    assert not ticker_predict.cached_forecasts_match(
        arima_only, prices, SHORT_WINDOW_RETURNS, suffixes
    )
    assert ticker_predict.cached_forecasts_match(both, prices, SHORT_WINDOW_RETURNS, suffixes)


def test_cache_without_arimax_is_retrained(tmp_path):
    prices = nyse_prices("2026-04-02")
    path = str(tmp_path / "all_forecasts.csv")
    ShortWindowWalkForward().train_arima_models(prices).to_csv(path)
    retrained = ticker_predict.load_or_train_forecasts(
        prices,
        path,
        trainer=ArimaxWalkForward(),
        training_window_returns=SHORT_WINDOW_RETURNS,
        exogenous_df=spx_levels(prices),
        model_suffixes=(ticker_predict.ARIMA_SUFFIX, ticker_predict.ARIMAX_SUFFIX),
    )
    assert retrained is True
    assert "AAA_arimax" in read_forecasts(path).columns


# One ARIMAX model per exogenous variable: T_<model_key> columns

VIX = ExogenousVariable(
    symbol="I:VIX",
    source="massive",
    transform="log_level",
    lag=1,
    model_key="arimax_vix",
)


class TwoArimaxWalkForward(ArimaWalkForward):
    def __init__(self, n_workers: int | None = None):
        super().__init__(
            training_window_returns=SHORT_WINDOW_RETURNS,
            n_workers=n_workers,
            exogenous_variables=(SPX, VIX),
        )


def spx_and_vix_levels(prices: pd.DataFrame) -> pd.DataFrame:
    """The S&P 500 levels of spx_levels() and a positive VIX-like level."""
    levels = spx_levels(prices)
    rng = np.random.default_rng(2)
    levels["I:VIX"] = 18.0 + rng.uniform(-3.0, 3.0, len(prices))
    return levels


def test_each_arimax_model_gets_its_own_columns_in_configured_order():
    prices = nyse_prices("2026-04-02")
    forecasts = TwoArimaxWalkForward().train_arima_models(
        prices, spx_and_vix_levels(prices)
    )
    assert list(forecasts.columns) == [
        "AAA_arima", "AAA_arima_p", "AAA_arima_d", "AAA_arima_q",
        "AAA_arimax", "AAA_arimax_p", "AAA_arimax_d", "AAA_arimax_q",
        "AAA_arimax_vix", "AAA_arimax_vix_p", "AAA_arimax_vix_d", "AAA_arimax_vix_q",
        "AAA_naive", "AAA",
        "BBB_arima", "BBB_arima_p", "BBB_arima_d", "BBB_arima_q",
        "BBB_arimax", "BBB_arimax_p", "BBB_arimax_d", "BBB_arimax_q",
        "BBB_arimax_vix", "BBB_arimax_vix_p", "BBB_arimax_vix_d", "BBB_arimax_vix_q",
        "BBB_naive", "BBB",
    ]
    for ticker in ("AAA", "BBB"):
        for key in ("arimax", "arimax_vix"):
            np.testing.assert_allclose(
                forecasts[f"{ticker}_{key}"],
                STUB_ARIMAX_UPLIFT * forecasts[f"{ticker}_naive"],
            )
            assert pd.api.types.is_integer_dtype(forecasts[f"{ticker}_{key}_p"])


def test_each_arimax_model_regresses_on_its_own_variable_only():
    prices = nyse_prices("2026-04-02")
    levels = spx_and_vix_levels(prices)
    TwoArimaxWalkForward().train_arima_models(prices, levels)
    n_windows = 2 * (40 - SHORT_WINDOW_RETURNS)
    windows = StubArimaxModels.fitted
    assert len(windows) == 2 * n_windows  # Two models, every window.
    by_columns = {}
    for window in windows:
        by_columns.setdefault(tuple(window.regressors.columns), []).append(window)
    assert sorted(by_columns) == [("I:SPX",), ("I:VIX",)]
    assert all(len(w) == n_windows for w in by_columns.values())
    # The VIX model's regressor is the previous session's log level.
    for window in by_columns[("I:VIX",)]:
        last = window.prices.index[-1]
        assert window.forecast_regressors["I:VIX"] == pytest.approx(
            np.log(levels.loc[last, "I:VIX"])
        )


def test_a_missing_value_of_one_variable_leaves_only_its_model_empty():
    prices = nyse_prices("2026-04-02")
    levels = spx_and_vix_levels(prices)
    levels.loc[GAP, "I:VIX"] = np.nan
    forecasts = TwoArimaxWalkForward().train_arima_models(prices, levels)
    # A log level needs only that session's value: only the forecast made at
    # the close of GAP (for AFTER_GAP) has no VIX regressor.
    for ticker in ("AAA", "BBB"):
        assert pd.isna(forecasts.loc[AFTER_GAP, f"{ticker}_arimax_vix"])
        assert pd.isna(forecasts.loc[AFTER_GAP, f"{ticker}_arimax_vix_q"])
        assert np.isfinite(forecasts.loc[AFTER_GAP, f"{ticker}_arimax"])
        assert np.isfinite(forecasts.loc[AFTER_GAP, f"{ticker}_arima"])
        others = forecasts.drop(index=[AFTER_GAP])
        assert others[f"{ticker}_arimax_vix"].notna().all()


def test_every_model_is_fit_in_one_pool(recorded_workers):
    prices = nyse_prices("2026-04-02")
    TwoArimaxWalkForward(n_workers=3).train_arima_models(
        prices, spx_and_vix_levels(prices)
    )
    assert recorded_workers == [3]


def test_cache_without_one_arimax_model_does_not_match():
    prices = nyse_prices("2026-04-02")
    spx_only = ArimaxWalkForward().train_arima_models(prices, spx_levels(prices))
    suffixes = (ticker_predict.ARIMA_SUFFIX, "arimax", "arimax_vix")
    assert not ticker_predict.cached_forecasts_match(
        spx_only, prices, SHORT_WINDOW_RETURNS, suffixes
    )
    both = TwoArimaxWalkForward().train_arima_models(
        prices, spx_and_vix_levels(prices)
    )
    assert ticker_predict.cached_forecasts_match(
        both, prices, SHORT_WINDOW_RETURNS, suffixes
    )


def test_model_columns_keep_the_exact_suffix_rules(tmp_path):
    prices = nyse_prices("2026-04-02")
    path = str(tmp_path / "all_forecasts.csv")
    TwoArimaxWalkForward().train_arima_models(
        prices, spx_and_vix_levels(prices)
    ).to_csv(path)
    columns = list(read_forecasts(path).columns)
    assert [c for c in columns if c.endswith("_arimax")] == ["AAA_arimax", "BBB_arimax"]
    assert [c for c in columns if c.endswith("_arimax_p")] == [
        "AAA_arimax_p",
        "BBB_arimax_p",
    ]
    assert [c for c in columns if c.endswith("_arimax_vix")] == [
        "AAA_arimax_vix",
        "BBB_arimax_vix",
    ]
