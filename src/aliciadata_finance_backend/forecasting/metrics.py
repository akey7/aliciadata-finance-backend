"""
Forecast accuracy metrics for all_forecasts_metadata.yml and
forecast_skill.csv (see docs/INTERFACE_CONTRACT.md): how well the ARIMA,
ARIMAX (one model per exogenous variable), and naive forecasts in
all_forecasts.csv did over the most recent days with an actual close.

Everything here is pure except write_forecast_metadata(),
write_forecast_skill(), and verify_forecast_skill_file(). Metrics are
computed from the forecasts table exactly as written to the CSV, so they
describe the same numbers the frontend sees.

Definitions, per ticker T, over the evaluated rows:
- error = forecast - actual close, in US dollars per share.
- RMSE = sqrt(mean(error^2)); MAE = mean(|error|).
- MAPE = mean(|error| / actual) x 100, in percent (scale-free, so it can be
  compared across tickers; RMSE and MAE cannot).
- relative_mae = ARIMA MAE / naive MAE: below 1 means ARIMA was more
  accurate than the naive forecast. skill = 1 - relative_mae: above 0 means
  ARIMA beat naive.
- directional_accuracy (ARIMA only): the fraction of days with a nonzero
  actual move on which ARIMA predicted the direction of the move correctly.
  The move is measured from the naive forecast, the previous close. The naive
  forecast predicts no move, so it has no direction to score.
- ARIMAX has the same error metrics and directional accuracy, scored on the
  rows where ARIMAX, ARIMA, naive, and the actual are all present, and two
  comparisons on those same rows: vs_naive (ARIMAX MAE / naive MAE) and
  vs_arima (ARIMAX MAE / ARIMA MAE), each with its skill, 1 - relative_mae.
  vs_arima below 1 means the exogenous variables helped over ARIMA on those
  days. Each ARIMAX model is scored this way on its own.
- forecast_skill.csv (forecast_skill_table()) compares every model of a
  ticker on one set of days: those on which ARIMA, every ARIMAX model, the
  naive forecast, and the actual are all present. Each model's relative_mae
  there is its MAE / naive MAE on those days, so the ARIMA and ARIMAX rows
  of a ticker are directly comparable. ar_p and ma_q are the order the
  model chose most often on those days (orders are chosen again every day),
  and order_share is the fraction of those days it was chosen.
"""

import math
import numpy as np
import pandas as pd
import yaml
from aliciadata_finance_backend.config import ExogenousVariable
from aliciadata_finance_backend.forecasting.arima_models import PRICE_DIFFERENCING_ORDER
from aliciadata_finance_backend.forecasting.ticker_predict import (
    ARIMA_MAX_P,
    ARIMA_MAX_Q,
)

FORECAST_HORIZON_TRADING_DAYS = 1


def _date_str(timestamp: pd.Timestamp) -> str:
    """YYYY-MM-DD, dropping the fixed 17:00 time label."""
    return pd.Timestamp(timestamp).strftime("%Y-%m-%d")


def _float_or_none(value: float) -> float | None:
    """A plain float for YAML, or None for a missing / non-finite value."""
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def error_metrics(forecast: pd.Series, actual: pd.Series) -> dict:
    """
    RMSE, MAE (US dollars per share) and MAPE (percent) of forecast against
    actual. Both series must already be restricted to the evaluated rows
    (no missing values). Pure function.

    Returns
    -------
    dict
        {"rmse", "mae", "mape"}, each a float, or None when there are no rows.
    """
    if len(actual) == 0:
        return {"rmse": None, "mae": None, "mape": None}
    error = forecast.to_numpy(dtype=float) - actual.to_numpy(dtype=float)
    abs_error = np.abs(error)
    return {
        "rmse": _float_or_none(np.sqrt(np.mean(error**2))),
        "mae": _float_or_none(np.mean(abs_error)),
        "mape": _float_or_none(np.mean(abs_error / actual.to_numpy(dtype=float)) * 100),
    }


def directional_accuracy(
    arima: pd.Series, naive: pd.Series, actual: pd.Series
) -> tuple[float | None, int]:
    """
    Fraction of days on which ARIMA predicted the direction of the actual
    move from the previous close (the naive forecast). Days with no actual
    move are skipped. Pure function.

    Returns
    -------
    tuple[float | None, int]
        The fraction correct (None when no day had a move) and the number of
        days scored.
    """
    actual_move = np.sign(actual.to_numpy(dtype=float) - naive.to_numpy(dtype=float))
    predicted_move = np.sign(arima.to_numpy(dtype=float) - naive.to_numpy(dtype=float))
    moved = actual_move != 0
    n_scored = int(moved.sum())
    if n_scored == 0:
        return None, 0
    return float(np.mean(predicted_move[moved] == actual_move[moved])), n_scored


def relative_mae(model_mae: float | None, baseline_mae: float | None) -> dict:
    """
    {"relative_mae": model MAE / baseline MAE, "skill": 1 - relative_mae}
    for two MAEs over the same days. Both None when either MAE is missing or
    the baseline's is 0. Pure function.
    """
    if model_mae is not None and baseline_mae:
        ratio = model_mae / baseline_mae
        return {
            "relative_mae": _float_or_none(ratio),
            "skill": _float_or_none(1 - ratio),
        }
    return {"relative_mae": None, "skill": None}


def arimax_metrics(
    with_actual: pd.DataFrame, ticker: str, model_key: str = "arimax"
) -> dict:
    """
    Metrics of one ARIMAX model for one ticker over the same candidate rows
    as ticker_metrics() (the last eval_days rows with an actual close),
    scored only where that ARIMAX model, ARIMA, the naive forecast, and the
    actual are all present, so the three models are compared on exactly the
    same days. Other ARIMAX models are ignored. Pure function.

    Those days are normally the same as ARIMA's. They are fewer when an
    exogenous value that a row's ARIMAX forecast needed was missing; then the
    comparisons here use the naive and ARIMA errors on ARIMAX's days, which
    can differ slightly from the ticker's own naive and arima blocks.

    Parameters
    ----------
    with_actual : pd.DataFrame
        The forecasts table restricted to the rows ticker_metrics()
        considers, with T_<model_key>, T_arima, T_naive, and T columns for
        this ticker.

    ticker : str
        The ticker T, as in the column names.

    model_key : str, optional
        The ARIMAX model's key, its column suffix (ExogenousVariable
        model_key). Defaults to "arimax".

    Returns
    -------
    dict
        rmse, mae, mape, directional_accuracy, and n_directional, as for
        ARIMA; n_evaluated, the days scored; and vs_naive and vs_arima, each
        with relative_mae (ARIMAX MAE / the other model's MAE on the same
        days) and skill (1 - relative_mae).
    """
    arimax = with_actual[f"{ticker}_{model_key}"]
    arima = with_actual[f"{ticker}_arima"]
    naive = with_actual[f"{ticker}_naive"]
    actual = with_actual[ticker]
    complete = arimax.notna() & arima.notna() & naive.notna() & actual.notna()
    arimax, arima = arimax[complete], arima[complete]
    naive, actual = naive[complete], actual[complete]
    arimax_errors = error_metrics(arimax, actual)
    naive_mae = error_metrics(naive, actual)["mae"]
    arima_mae = error_metrics(arima, actual)["mae"]
    direction, n_directional = directional_accuracy(arimax, naive, actual)
    return {
        **arimax_errors,
        "directional_accuracy": direction,
        "n_directional": n_directional,
        "n_evaluated": int(complete.sum()),
        "vs_naive": relative_mae(arimax_errors["mae"], naive_mae),
        "vs_arima": relative_mae(arimax_errors["mae"], arima_mae),
    }


def _scored_rows(forecasts_df: pd.DataFrame, ticker: str, eval_days: int) -> pd.DataFrame:
    """
    The rows of the forecasts table a ticker is scored on: its last
    eval_days rows that have an actual close. The live forecast (no actual
    yet) is never among them.
    """
    return forecasts_df.loc[forecasts_df[ticker].notna()].tail(eval_days)


def ticker_metrics(
    forecasts_df: pd.DataFrame,
    ticker: str,
    eval_days: int,
    model_keys: tuple[str, ...] = ("arimax",),
) -> dict:
    """
    Metrics for one ticker over the last eval_days rows that have an actual
    close. Of those, only rows that also have both an ARIMA and a naive
    forecast are scored, so both models are compared on exactly the same
    days. The live forecast (no actual yet) is never scored. Pure function.

    For each ARIMAX model in model_keys whose column T_<model_key> is in
    the table, a block keyed by model_key is added (arimax_metrics()),
    scored on its own complete rows among the same candidate rows. The ARIMA
    and naive metrics do not depend on them.

    Parameters
    ----------
    forecasts_df : pd.DataFrame
        The forecasts table as written to all_forecasts.csv, indexed by
        pred_date, with columns T_arima, T_naive and T for this ticker, and
        optionally T_<model_key> for each ARIMAX model.

    ticker : str
        The ticker T, as in the column names.

    eval_days : int
        Number of most recent days with an actual close to consider
        (TimeSeriesConfig.evaluation_window_length).

    model_keys : tuple[str, ...], optional
        The ARIMAX models' keys (ExogenousVariable.model_key). Defaults to
        ("arimax",).

    Returns
    -------
    dict
        Nested metrics for the YAML file (see docs/INTERFACE_CONTRACT.md).
    """
    with_actual = _scored_rows(forecasts_df, ticker, eval_days)
    arima = with_actual[f"{ticker}_arima"]
    naive = with_actual[f"{ticker}_naive"]
    actual = with_actual[ticker]
    complete = arima.notna() & naive.notna() & actual.notna()
    arima, naive, actual = arima[complete], naive[complete], actual[complete]

    arima_errors = error_metrics(arima, actual)
    naive_errors = error_metrics(naive, actual)
    direction, n_directional = directional_accuracy(arima, naive, actual)

    metrics = {
        "n_evaluated": int(complete.sum()),
        "evaluation_start_date": (
            _date_str(with_actual.index[0]) if len(with_actual) else None
        ),
        "evaluation_end_date": (
            _date_str(with_actual.index[-1]) if len(with_actual) else None
        ),
        **relative_mae(arima_errors["mae"], naive_errors["mae"]),
        "arima": {
            **arima_errors,
            "directional_accuracy": direction,
            "n_directional": n_directional,
        },
        "naive": naive_errors,
    }
    for key in model_keys:
        if f"{ticker}_{key}" in with_actual.columns:
            metrics[key] = arimax_metrics(with_actual, ticker, key)
    return metrics


def arimax_model_block(
    training_window_returns: int, exogenous_variables: tuple[ExogenousVariable, ...]
) -> dict:
    """
    How one ARIMAX model's forecasts are made (see
    forecasting/arimax_models.py), for models.<model_key>. Pure function.

    Parameters
    ----------
    training_window_returns : int
        Daily log returns in each training window.

    exogenous_variables : tuple[ExogenousVariable, ...]
        The model's regressors, in the order they are used. At least one;
        the pipeline gives each model exactly one.
    """
    max_lag = max(v.lag for v in exogenous_variables)
    return {
        "description": (
            "regression of daily log returns on lagged exogenous variables "
            "with ARMA(p, q) errors, which is ARIMAX(p, "
            f"{PRICE_DIFFERENCING_ORDER}, q) on log prices"
        ),
        "d": PRICE_DIFFERENCING_ORDER,
        "p_values": list(range(ARIMA_MAX_P)),
        "q_values": list(range(ARIMA_MAX_Q)),
        "excluded_orders": [],
        "order_selection": (
            "lowest BIC, each candidate order fit once on the same rows of "
            "the training window"
        ),
        "order_selection_tie_break": "fewer parameters (p + q), then lower p",
        # The first max_lag returns of a window have no lagged regressor
        # built from data inside the window.
        "fit_returns": training_window_returns - max_lag,
        "exogenous_variables": [
            {
                "symbol": v.symbol,
                "source": v.source,
                "transform": v.transform,
                "lag_sessions": v.lag,
            }
            for v in exogenous_variables
        ],
        "missing_exogenous_values": (
            "a session whose regressor is missing is skipped in the fit; a "
            "missing regressor for the forecast day leaves that row without "
            "an ARIMAX forecast"
        ),
    }


def models_block(
    training_window_returns: int,
    exogenous_variables: tuple[ExogenousVariable, ...] = (),
) -> dict:
    """
    How the forecasts are made, from the constants and settings the code
    uses, so the metadata file explains itself. Pure function.

    Parameters
    ----------
    training_window_returns : int
        Daily log returns in each training window, on which every candidate
        order is scored.

    exogenous_variables : tuple[ExogenousVariable, ...], optional
        The ARIMAX regressors, one ARIMAX model each. Each adds a block keyed
        by its model_key (arimax_model_block() with that variable alone);
        with none, only arima and naive are described.
    """
    blocks = {
        "arima": {
            "description": (
                f"ARIMA(p, 0, q) on daily log returns, which is "
                f"ARIMA(p, {PRICE_DIFFERENCING_ORDER}, q) on log prices"
            ),
            "d": PRICE_DIFFERENCING_ORDER,
            "p_values": list(range(ARIMA_MAX_P)),
            "q_values": list(range(ARIMA_MAX_Q)),
            "excluded_orders": [[0, 0]],
            "order_selection": (
                "lowest BIC, each candidate order fit once on the whole "
                "training window"
            ),
            # Kept so readers of this key still find an integer: candidates
            # are now scored on one window, the whole training window.
            "order_selection_subwindow_returns": training_window_returns,
            "order_selection_tie_break": "fewer parameters (p + q), then lower p",
        },
        "naive": {
            "description": "the most recent observed close (random walk)",
        },
    }
    for variable in exogenous_variables:
        blocks[variable.model_key] = arimax_model_block(
            training_window_returns, (variable,)
        )
    return blocks


def build_forecast_metadata(
    forecasts_df: pd.DataFrame,
    tickers: list[str],
    training_window_start: pd.Timestamp,
    training_window_end: pd.Timestamp,
    *,
    eval_days: int,
    training_window_returns: int,
    exogenous_variables: tuple[ExogenousVariable, ...] = (),
) -> dict:
    """
    Build the contents of all_forecasts_metadata.yml. Pure function.

    Each ARIMAX model (one per exogenous variable) is described in
    models.<model_key>, and tickers whose forecasts include T_<model_key>
    get a block of its metrics under the same key (see ticker_metrics()).

    Parameters
    ----------
    forecasts_df : pd.DataFrame
        The forecasts table as written to all_forecasts.csv, indexed by
        pred_date. Its last row is the live forecast.

    tickers : list[str]
        Tickers to report. Tickers without T_arima, T_naive and T columns
        in forecasts_df are skipped.

    training_window_start, training_window_end : pd.Timestamp
        First and last session of the live forecast's training window.

    eval_days : int
        Number of most recent days with an actual close to score
        (TimeSeriesConfig.evaluation_window_length).

    training_window_returns : int
        Daily log returns in each training window
        (TimeSeriesConfig.training_window_returns).

    exogenous_variables : tuple[ExogenousVariable, ...], optional
        The ARIMAX regressors (ModelingConfig.exogenous_variables). Defaults
        to none, which describes no ARIMAX model.

    Returns
    -------
    dict
        Nested dictionary ready for yaml.dump(). Ticker keys are lowercase.
    """
    present = [
        t
        for t in tickers
        if {t, f"{t}_arima", f"{t}_naive"}.issubset(forecasts_df.columns)
    ]
    model_keys = tuple(v.model_key for v in exogenous_variables)
    per_ticker = {
        t.lower(): ticker_metrics(forecasts_df, t, eval_days, model_keys)
        for t in present
    }
    starts = [m["evaluation_start_date"] for m in per_ticker.values() if m["evaluation_start_date"]]
    ends = [m["evaluation_end_date"] for m in per_ticker.values() if m["evaluation_end_date"]]
    return {
        "forecast_window": {
            "training_window_start_date": _date_str(training_window_start),
            "training_window_end_date": _date_str(training_window_end),
            "forecast_date": _date_str(forecasts_df.index[-1]),
            "training_window_returns": training_window_returns,
            "horizon_trading_days": FORECAST_HORIZON_TRADING_DAYS,
        },
        "evaluation_window": {
            "target_trading_days": eval_days,
            "start_date": min(starts) if starts else None,
            "end_date": max(ends) if ends else None,
        },
        "units": {
            "rmse": "usd_per_share",
            "mae": "usd_per_share",
            "mape": "percent",
            "relative_mae": "ratio",
            "skill": "ratio",
            "directional_accuracy": "fraction",
        },
        "models": models_block(training_window_returns, exogenous_variables),
        "ticker_metrics": per_ticker,
    }


def write_forecast_metadata(metadata: dict, path: str) -> None:
    """
    Write all_forecasts_metadata.yml (block style, keys sorted). Overwrites
    the file. Its folder must exist.
    """
    with open(path, "w") as f:
        yaml.dump(metadata, f, default_flow_style=False)


# The exogenous_variable value of the ARIMA rows of forecast_skill.csv, which
# have no exogenous variable.
NO_EXOGENOUS_VARIABLE = "n/a"
# Columns of forecast_skill.csv, in order.
FORECAST_SKILL_COLUMNS = [
    "ticker",
    "exogenous_variable",
    "ar_p",
    "ma_q",
    "order_share",
    "relative_mae",
    "n_evaluated",
]
# Columns of forecast_skill.csv holding whole numbers, empty when nothing
# was scored.
_FORECAST_SKILL_INT_COLUMNS = ["ar_p", "ma_q", "n_evaluated"]
_FORECAST_SKILL_FLOAT_COLUMNS = ["order_share", "relative_mae"]


def most_frequent_order(p: pd.Series, q: pd.Series) -> tuple[int, int, float] | None:
    """
    The (p, q) order that occurs most often among paired values, with the
    fraction of pairs that have it. Ties go to fewer parameters (p + q), then
    to the lower p, as in ArimaModels.select_order(), so the result is
    reproducible. Pure function.

    Parameters
    ----------
    p, q : pd.Series
        The orders, one pair per day, on the same index, with no missing
        values.

    Returns
    -------
    tuple[int, int, float] or None
        (p, q, share), or None when there are no pairs.
    """
    if len(p) == 0:
        return None
    pairs = list(zip(p.astype(int), q.astype(int)))
    counts: dict[tuple[int, int], int] = {}
    for pair in pairs:
        counts[pair] = counts.get(pair, 0) + 1
    best = min(counts, key=lambda pq: (-counts[pq], pq[0] + pq[1], pq[0]))
    return best[0], best[1], counts[best] / len(pairs)


def forecast_skill_table(
    forecasts_df: pd.DataFrame,
    tickers: list[str],
    eval_days: int,
    exogenous_variables: tuple[ExogenousVariable, ...] = (),
) -> pd.DataFrame:
    """
    The contents of forecast_skill.csv: one row per ticker and model (ARIMA,
    then one ARIMAX model per exogenous variable, in configured order), each
    model's skill against the naive forecast. Pure function.

    For each ticker, the candidate rows are those ticker_metrics() considers
    (its last eval_days rows with an actual close). Of those, only the days
    on which the actual, the naive forecast, ARIMA, and every ARIMAX model
    of the table are all present are scored, so every model of a ticker is
    scored on exactly the same days. They are normally all the candidate
    rows; a day is dropped when a model has no forecast on it (for example
    because its exogenous variable's value was missing).

    Parameters
    ----------
    forecasts_df : pd.DataFrame
        The forecasts table as written to all_forecasts.csv, indexed by
        pred_date.

    tickers : list[str]
        Tickers to report, in row order. Tickers without T_arima, T_naive
        and T columns are skipped.

    eval_days : int
        Number of most recent days with an actual close to consider
        (TimeSeriesConfig.evaluation_window_length).

    exogenous_variables : tuple[ExogenousVariable, ...], optional
        The ARIMAX models' variables. A model whose column T_<model_key> is
        not in the table is left out for that ticker.

    Returns
    -------
    pd.DataFrame
        Columns FORECAST_SKILL_COLUMNS, one row per ticker and model:
        ticker (uppercase, as configured); exogenous_variable (the variable's
        symbol, or NO_EXOGENOUS_VARIABLE for ARIMA); ar_p and ma_q (the
        order the model chose most often on the scored days, from
        most_frequent_order(); its p is the AR order and its q the MA order,
        of ARMA errors for ARIMAX); order_share (the fraction of the scored
        days on which that order was chosen, 0 to 1); relative_mae (the
        model's MAE / the naive forecast's MAE on the scored days; below 1
        means the model was more accurate); and n_evaluated (the number of
        scored days). When no day is scored, ar_p, ma_q, order_share, and
        relative_mae are missing; relative_mae is also missing when the
        naive MAE is 0.
    """
    rows = []
    for ticker in tickers:
        if not {ticker, f"{ticker}_arima", f"{ticker}_naive"}.issubset(
            forecasts_df.columns
        ):
            continue
        with_actual = _scored_rows(forecasts_df, ticker, eval_days)
        models = [("arima", NO_EXOGENOUS_VARIABLE)] + [
            (v.model_key, v.symbol)
            for v in exogenous_variables
            if f"{ticker}_{v.model_key}" in with_actual.columns
        ]
        actual = with_actual[ticker]
        naive = with_actual[f"{ticker}_naive"]
        complete = actual.notna() & naive.notna()
        for key, _ in models:
            complete &= with_actual[f"{ticker}_{key}"].notna()
        scored = with_actual.loc[complete]
        naive_mae = error_metrics(scored[f"{ticker}_naive"], scored[ticker])["mae"]
        for key, exogenous_variable in models:
            column = f"{ticker}_{key}"
            mae = error_metrics(scored[column], scored[ticker])["mae"]
            order = most_frequent_order(scored[f"{column}_p"], scored[f"{column}_q"])
            p, q, share = order if order is not None else (None, None, None)
            rows.append(
                {
                    "ticker": ticker,
                    "exogenous_variable": exogenous_variable,
                    "ar_p": p,
                    "ma_q": q,
                    "order_share": share,
                    "relative_mae": relative_mae(mae, naive_mae)["relative_mae"],
                    "n_evaluated": len(scored),
                }
            )
    table = pd.DataFrame(rows, columns=FORECAST_SKILL_COLUMNS)
    for column in _FORECAST_SKILL_INT_COLUMNS:
        table[column] = table[column].astype("Int64")
    for column in _FORECAST_SKILL_FLOAT_COLUMNS:
        table[column] = table[column].astype(float)
    return table


def read_forecast_skill(path: str) -> pd.DataFrame:
    """
    Read forecast_skill.csv as written by write_forecast_skill(), keeping
    NO_EXOGENOUS_VARIABLE ("n/a") as text: pandas' default would read it as
    a missing value. Only empty cells are missing.
    """
    table = pd.read_csv(
        path,
        keep_default_na=False,
        na_values=[""],
        dtype={"ticker": str, "exogenous_variable": str},
    )
    for column in _FORECAST_SKILL_INT_COLUMNS:
        table[column] = table[column].astype("Int64")
    for column in _FORECAST_SKILL_FLOAT_COLUMNS:
        table[column] = table[column].astype(float)
    return table


def write_forecast_skill(table: pd.DataFrame, path: str) -> None:
    """
    Write forecast_skill.csv: a header row and one row per ticker and model,
    in the columns of FORECAST_SKILL_COLUMNS, with no index column. Missing
    values are empty cells. Overwrites the file. Its folder must exist.
    """
    table[FORECAST_SKILL_COLUMNS].to_csv(path, index=False)


def verify_forecast_skill_file(path: str, table: pd.DataFrame) -> None:
    """
    Read back a written forecast_skill.csv (read_forecast_skill()) and check
    that it has exactly the columns of FORECAST_SKILL_COLUMNS, in order, and
    the same rows as table, raising ValueError (before anything is uploaded)
    if it does not. Floats are compared to a relative tolerance of 1e-12,
    for the round trip through text.
    """
    loaded = read_forecast_skill(path)
    if list(loaded.columns) != FORECAST_SKILL_COLUMNS or len(loaded) != len(table):
        raise ValueError(f"{path} does not read back as the forecast skill written.")
    expected = table[FORECAST_SKILL_COLUMNS].reset_index(drop=True)
    for column in ["ticker", "exogenous_variable"]:
        if list(loaded[column]) != list(expected[column]):
            raise ValueError(
                f"{path} does not read back as the forecast skill written "
                f"(column {column})."
            )
    for column in _FORECAST_SKILL_INT_COLUMNS:
        if not loaded[column].equals(expected[column].astype("Int64")):
            raise ValueError(
                f"{path} does not read back as the forecast skill written "
                f"(column {column})."
            )
    for column in _FORECAST_SKILL_FLOAT_COLUMNS:
        if not np.allclose(
            loaded[column].to_numpy(dtype=float),
            expected[column].to_numpy(dtype=float),
            rtol=1e-12,
            atol=0.0,
            equal_nan=True,
        ):
            raise ValueError(
                f"{path} does not read back as the forecast skill written "
                f"(column {column})."
            )
