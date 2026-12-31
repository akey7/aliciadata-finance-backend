"""
Portfolio optimizers and the risk-free rate.

Every optimizer takes a problem.PortfolioProblem and uses its bounds(),
constraints(), daily_mean_return(), and daily_variance(), so the max Sharpe
ratio, minimum variance, maximum return, and efficient-frontier solutions
all share one constraint set and one formula for return and volatility. The
optimizers return weights only (solve_max_sharpe() and solve_min_variance()
also return how they were found, as a Solution); the statistics that are
uploaded come from PortfolioProblem.portfolio_stats().

The numerical optimizations use SciPy's SLSQP and work in daily units
(percent per day, daily risk-free rate). The maximum return portfolio has an
exact solution, so it needs no solver.

The solver's own "success" is not trusted for the max Sharpe ratio and
minimum variance portfolios. SLSQP reports success when a step barely changes
the objective, which on a flat objective can happen well short of the
optimum (weights several percentage points off). So these two:

1. use exact gradients and a tight tolerance (SOLVER_OPTIONS);
2. are accepted only when sharpe_improvement_bound() or
   variance_improvement_bound() proves that no feasible portfolio is better
   by more than a small tolerance, whatever the solver reported;
3. are otherwise solved again from a few fixed starting points (the first
   from equal weights, then from the best point so far, and so on), and raise
   OptimizationError if none of the results can be proven optimal.

The proof for the Sharpe ratio needs a Sharpe ratio of at least zero. If no
feasible portfolio returns more than the risk-free rate, the best result of
all starting points is used, unproven, and a note is printed.

The risk-free rate is the 3-month U.S. Treasury yield from Massive.com's
treasury yields (/fed/v1/treasury-yields, column RISK_FREE_SERIES),
downloaded by TickerDownloadManager.get_treasury_yields(). It is the
constant-maturity yield on a bond-equivalent basis, annualized, in percent.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from aliciadata_finance_backend.optimization.problem import (
    TRADING_DAYS_PER_YEAR,
    PortfolioProblem,
)

# Where the risk-free rate comes from: the provider, and the column of its
# treasury yields (TickerDownloadManager.TREASURY_YIELD_COLUMNS) that is used.
# Both are written next to the rate in the metadata files.
RISK_FREE_SOURCE = "massive"
RISK_FREE_SERIES = "yield_3_month"

# Calendar days of treasury yield history downloaded before the earliest
# optimization date. Yields are not published on bond-market holidays, so
# the last rate before a date can be several days older than it; two weeks
# always contains one.
RISK_FREE_HISTORY_MARGIN_DAYS = 14

# SLSQP's stopping tolerance and iteration limit for the max Sharpe ratio and
# minimum variance portfolios. SciPy's default tolerance, 1e-6, is coarse
# next to a daily Sharpe ratio of about 0.1.
SOLVER_OPTIONS = {"ftol": 1e-12, "maxiter": 300}
# A solver result that violates the constraints by more than this (fraction
# of the portfolio) is discarded.
FEASIBILITY_TOLERANCE = 1e-8
# A max Sharpe ratio portfolio is accepted when no feasible portfolio's
# annualized Sharpe ratio can be higher by more than this times (1 + |Sharpe
# ratio|). Half of workflow.SHARPE_TOLERANCE, so an accepted portfolio also
# passes that check.
SHARPE_OPTIMALITY_TOLERANCE = 5e-5
# A minimum variance portfolio is accepted when no feasible portfolio's
# variance can be lower by more than this fraction of it.
VARIANCE_OPTIMALITY_TOLERANCE = 1e-4


class OptimizationError(RuntimeError):
    """
    A portfolio optimization failed, so its result is unusable.

    details holds the values behind the failure (plain numbers and strings,
    keyed by name), for the failure report of a run (see failure_report.py).
    """

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.details = dict(details or {})


@dataclass(frozen=True, eq=False)
class Solution:
    """
    The result of one optimization and how it was found.

    Attributes
    ----------
    weights : np.ndarray
        Weights as fractions, shape (n,), in the order of problem.tickers.

    attempts : int
        Solver runs used; 1 when the first was good enough.

    iterations : int
        Solver iterations over all attempts.

    solver_status, solver_message : int, str
        SciPy's status and message for the last attempt.

    improvement_bound : float or None
        Proven upper limit on how much better any feasible portfolio can be:
        in annualized Sharpe ratio, or in daily variance (percent²). None
        when optimality could not be proven (every Sharpe ratio negative).
    """

    weights: np.ndarray
    attempts: int
    iterations: int
    solver_status: int
    solver_message: str
    improvement_bound: float | None

    def details(self) -> dict:
        """Everything except the weights, for OptimizationError.details."""
        return {
            "attempts": self.attempts,
            "iterations": self.iterations,
            "solver_status": self.solver_status,
            "solver_message": self.solver_message,
            "improvement_bound": self.improvement_bound,
        }


def _minimize(
    problem: PortfolioProblem, objective, extra_constraints=(), start=None, **solver_args
):
    """
    Minimize objective(weights) with SLSQP under the problem's bounds and
    constraints (plus extra_constraints), starting from start (equal weights
    by default). solver_args are passed on to SciPy (jac, options). Returns
    SciPy's OptimizeResult.
    """
    return minimize(
        fun=objective,
        x0=problem.equal_weights() if start is None else start,
        method="SLSQP",
        bounds=problem.bounds(),
        constraints=[*problem.constraints(), *extra_constraints],
        **solver_args,
    )


def variance_improvement_bound(problem: PortfolioProblem, weights: np.ndarray) -> float:
    """
    Upper limit on how much lower than weights' daily variance (percent²)
    any feasible portfolio's can be. Pure function.

    Variance is convex, so it lies above its tangent at weights: for every
    feasible v, var(v) ≥ var(w) + 2 (Σw)·(v − w). The bound is the most that
    the tangent falls over the constraint set, which has a closed form
    (PortfolioProblem.max_linear_gain()). It is zero exactly at the
    optimum.
    """
    return problem.max_linear_gain(-2 * problem.daily_covariances(weights), weights)


def sharpe_improvement_bound(
    problem: PortfolioProblem, weights: np.ndarray, min_daily_volatility: float
) -> float:
    """
    Upper limit on how much higher than weights' annualized Sharpe ratio any
    feasible portfolio's can be. Pure function.

    With S the daily Sharpe ratio of weights w, let f(v) = v·μ − rf − S σ(v),
    so f(w) = 0 and f(v) = (S(v) − S) σ(v). For S ≥ 0, f is concave and lies
    below its tangent at w, so S(v) − S ≤ max over v of ∇f(w)·(v − w), divided
    by σ(v), which is at least min_daily_volatility.

    Parameters
    ----------
    problem : PortfolioProblem
        The assets, estimates, and constraints.

    weights : np.ndarray
        A feasible portfolio, shape (n,).

    min_daily_volatility : float
        A lower limit on every feasible portfolio's daily volatility, in
        percent.

    Returns
    -------
    float
        The bound, or infinity when there is none: a negative Sharpe ratio,
        or a volatility (or its lower limit) of zero.
    """
    volatility = float(np.sqrt(problem.daily_variance(weights)))
    if not (volatility > 0 and min_daily_volatility > 0):
        return float("inf")
    excess = problem.daily_mean_return(weights) - problem.daily_risk_free_rate
    sharpe = excess / volatility
    if not sharpe >= 0:
        return float("inf")
    gradient = problem.daily_mean_returns - sharpe * (
        problem.daily_covariances(weights) / volatility
    )
    gap = problem.max_linear_gain(gradient, weights)
    return float(np.sqrt(problem.periods_per_year) * gap / min_daily_volatility)


def _solve(
    problem: PortfolioProblem,
    objective: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray],
    improvement_bound: Callable[[np.ndarray], float],
    tolerance: Callable[[np.ndarray], float],
    other_starts: Sequence[np.ndarray],
) -> tuple[Solution | None, bool, dict]:
    """
    Minimize objective from equal weights, then from the best point so far,
    then from each of other_starts, stopping at the first feasible result
    whose improvement_bound(weights) is at most tolerance(weights).

    Returns
    -------
    tuple[Solution or None, bool, dict]
        The accepted solution, or, if none was, the feasible one with the
        lowest objective (None if no attempt was feasible); whether it was
        accepted; and details of the attempts, including whether the solver
        ever reported success ("solver_success").
    """
    best: tuple[float, np.ndarray, float] | None = None
    attempts = iterations = 0
    success = False
    result = None
    # None stands for the best point so far, known only after an attempt.
    for start in (problem.equal_weights(), None, *other_starts):
        if start is None:
            if best is None:
                continue
            start = best[1]
        result = _minimize(
            problem, objective, start=start, jac=gradient, options=dict(SOLVER_OPTIONS)
        )
        attempts += 1
        iterations += int(result.get("nit", 0))
        weights = np.asarray(result.x, dtype=float)
        # NaN weights fail this comparison too.
        if not problem.max_constraint_violation(weights) <= FEASIBILITY_TOLERANCE:
            continue
        success = success or bool(result.success)
        bound = improvement_bound(weights)
        accepted = bound <= tolerance(weights)
        value = objective(weights)
        if accepted or best is None or value < best[0]:
            best = (value, weights, bound)
        if accepted:
            break
    else:
        accepted = False
    details = {
        "attempts": attempts,
        "iterations": iterations,
        "solver_status": int(result.status),
        "solver_message": str(result.message),
        "solver_success": success,
        "improvement_bound": None if best is None else best[2],
    }
    if best is None:
        return None, False, details
    solution = Solution(
        weights=best[1],
        attempts=attempts,
        iterations=iterations,
        solver_status=details["solver_status"],
        solver_message=details["solver_message"],
        improvement_bound=best[2] if np.isfinite(best[2]) else None,
    )
    return solution, accepted, details


def _not_converged(name: str, details: dict) -> OptimizationError:
    """The error for an optimization that no attempt could prove optimal."""
    bound = details["improvement_bound"]
    reason = (
        "no attempt satisfied the constraints"
        if bound is None
        else f"the best result may be improvable by up to {bound:.3g}"
    )
    return OptimizationError(
        f"The {name} optimization did not converge: after {details['attempts']} "
        f"attempt(s), {reason} (last solver status {details['solver_status']}: "
        f"{details['solver_message']}).",
        {"check": f"{name} optimality", **details},
    )


def _try_min_variance(problem: PortfolioProblem) -> tuple[Solution | None, bool, dict]:
    """_solve() for the minimum variance portfolio."""
    return _solve(
        problem,
        problem.daily_variance,
        lambda w: 2 * problem.daily_covariances(w),
        lambda w: variance_improvement_bound(problem, w),
        lambda w: VARIANCE_OPTIMALITY_TOLERANCE * problem.daily_variance(w),
        [problem.max_return_weights_closed_form()],
    )


def solve_min_variance(problem: PortfolioProblem) -> Solution:
    """
    The minimum variance portfolio under the problem's constraints, proven
    optimal to within VARIANCE_OPTIMALITY_TOLERANCE.

    Parameters
    ----------
    problem : PortfolioProblem
        The assets, estimates, and constraints.

    Returns
    -------
    Solution
        The weights and how they were found.

    Raises
    ------
    OptimizationError
        If no attempt can be proven optimal, so no unconverged weights are
        returned.
    """
    solution, accepted, details = _try_min_variance(problem)
    if not accepted:
        raise _not_converged("minimum variance", details)
    return solution


def min_variance_weights(problem: PortfolioProblem) -> np.ndarray:
    """
    Weights of the minimum variance portfolio, as fractions, shape (n,), in
    the order of problem.tickers. See solve_min_variance().
    """
    return solve_min_variance(problem).weights


def solve_max_sharpe(
    problem: PortfolioProblem, min_variance: Solution | None = None
) -> Solution:
    """
    The maximum Sharpe ratio (tangency) portfolio under the problem's
    constraints, proven optimal to within SHARPE_OPTIMALITY_TOLERANCE. The
    objective is the daily Sharpe ratio, (w·μ − daily risk-free rate) /
    sqrt(wᵀΣw), which has the same maximizer as the annualized one.

    If no feasible portfolio returns more than the risk-free rate, every
    Sharpe ratio is negative and optimality cannot be proven: the best
    result of all starting points is returned with improvement_bound None,
    and a note is printed.

    Parameters
    ----------
    problem : PortfolioProblem
        The assets, estimates, and constraints.

    min_variance : Solution, optional
        solve_min_variance(problem), if already known. It gives the lowest
        feasible volatility, which the proof needs, and a starting point.
        Defaults to None, which solves it here.

    Returns
    -------
    Solution
        The weights and how they were found. The minimum variance solve is
        not counted in attempts or iterations.

    Raises
    ------
    OptimizationError
        If no attempt can be proven optimal (or, when every Sharpe ratio is
        negative, if the solver never converged), so no unconverged weights
        are returned.
    """
    if min_variance is None:
        min_variance, _, _ = _try_min_variance(problem)
    max_return_w = problem.max_return_weights_closed_form()
    if min_variance is None:
        other_starts = [max_return_w]
        min_volatility = 0.0
    else:
        w = min_variance.weights
        other_starts = [w, max_return_w]
        # A lower limit even if the solve above stopped early.
        lowest = problem.daily_variance(w) - variance_improvement_bound(problem, w)
        min_volatility = float(np.sqrt(max(lowest, 0.0)))

    def sharpe_ratio(weights: np.ndarray) -> float:
        excess = problem.daily_mean_return(weights) - problem.daily_risk_free_rate
        return excess / np.sqrt(problem.daily_variance(weights))

    def negative_gradient(weights: np.ndarray) -> np.ndarray:
        volatility = np.sqrt(problem.daily_variance(weights))
        marginal_volatility = problem.daily_covariances(weights) / volatility
        return (
            sharpe_ratio(weights) * marginal_volatility - problem.daily_mean_returns
        ) / volatility

    annualize = np.sqrt(problem.periods_per_year)
    solution, accepted, details = _solve(
        problem,
        lambda w: -sharpe_ratio(w),
        negative_gradient,
        lambda w: sharpe_improvement_bound(problem, w, min_volatility),
        lambda w: SHARPE_OPTIMALITY_TOLERANCE * (1 + abs(annualize * sharpe_ratio(w))),
        other_starts,
    )
    if accepted:
        return solution
    highest_excess = problem.daily_mean_return(max_return_w) - problem.daily_risk_free_rate
    if highest_excess < 0 and solution is not None and details["solver_success"]:
        print(
            "Note: no feasible portfolio returns more than the risk-free rate, so the "
            "max Sharpe ratio portfolio is the best found, not proven optimal."
        )
        return solution
    raise _not_converged("max Sharpe ratio", details)


def max_sharpe_weights(problem: PortfolioProblem) -> np.ndarray:
    """
    Weights of the maximum Sharpe ratio portfolio, as fractions, shape (n,),
    in the order of problem.tickers. See solve_max_sharpe().
    """
    return solve_max_sharpe(problem).weights


def max_return_weights(problem: PortfolioProblem) -> np.ndarray:
    """
    Weights of the highest-return portfolio under the problem's
    constraints: the top end of the efficient frontier. With the current
    constraints it fills the highest-return assets up to the cap, in order.

    This is PortfolioProblem.max_return_weights_closed_form(), not a solver
    result. The problem is linear, so its solution is exact, while SLSQP can
    stop short of it when assets have nearly equal mean returns: the objective
    is then too flat for its convergence tolerance.

    Parameters
    ----------
    problem : PortfolioProblem
        The assets, estimates, and constraints.

    Returns
    -------
    np.ndarray
        Weights as fractions, shape (n,), in the order of problem.tickers.
    """
    return problem.max_return_weights_closed_form()


def efficient_frontier(
    problem: PortfolioProblem,
    min_daily_return: float,
    max_daily_return: float,
    n_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Points of the efficient frontier: for each of n_points target daily
    returns evenly spaced from min_daily_return to max_daily_return, the
    minimum variance weights whose expected return equals the target,
    under the problem's constraints. A target the optimizer does not reach
    (infeasible, or not converged) gets a row of NaN weights and is printed;
    it is not an error (see docs/INTERFACE_CONTRACT.md).

    Parameters
    ----------
    problem : PortfolioProblem
        The assets, estimates, and constraints.

    min_daily_return, max_daily_return : float
        First and last target, daily return in percent. The pipeline uses
        the minimum variance portfolio's return and the maximum feasible
        return (max_return_weights()).

    n_points : int
        Number of targets.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The target daily returns, shape (n_points,), and the weights,
        shape (n_points, n), with NaN rows for unreached targets.
    """
    print(f"Efficient frontier targets: {min_daily_return:.4f} to {max_daily_return:.4f}")
    targets = np.linspace(min_daily_return, max_daily_return, n_points)
    weights = np.full((n_points, problem.n_assets), np.nan)
    for i, target in enumerate(targets):
        target_constraint = {
            "type": "eq",
            "fun": lambda w, target=target: problem.daily_mean_return(w) - target,
        }
        result = _minimize(problem, problem.daily_variance, [target_constraint])
        if result.success:
            weights[i] = result.x
        else:
            print(f"Unreached target return: {target:.4f}")
    return targets, weights


def latest_risk_free_rate(tb3m_df) -> dict:
    """
    Pick the most recent valid 3-month Treasury yield (column
    RISK_FREE_SERIES) and convert it to the daily rate used by the
    optimizer. Pure function.

    A missing value (NaN) is skipped, so a gap never turns the risk-free
    rate (and with it every Sharpe ratio) into NaN.

    Parameters
    ----------
    tb3m_df : pd.DataFrame
        Treasury yields, as returned by
        TickerDownloadManager.get_treasury_yields(): a DatetimeIndex (the
        observation date) and a RISK_FREE_SERIES column holding the
        annualized yield in percent. Other columns are ignored. Any row
        order.

    Returns
    -------
    dict[str, float | str]
        risk_free_rate (annualized, percent), daily_risk_free_rate
        (risk_free_rate / TRADING_DAYS_PER_YEAR, percent per day),
        risk_free_rate_date (the observation date as a timestamp string,
        such as "2026-10-08 00:00:00"), source (RISK_FREE_SOURCE), and series
        (RISK_FREE_SERIES).

    Raises
    ------
    ValueError
        If there is no non-missing value of RISK_FREE_SERIES.
    """
    valid = tb3m_df.dropna(subset=[RISK_FREE_SERIES]).sort_index(ascending=False)
    if valid.empty:
        raise ValueError(
            f"No non-missing {RISK_FREE_SERIES} (3-month Treasury yield) in the data."
        )
    risk_free_rate = float(valid.iloc[0][RISK_FREE_SERIES])
    return {
        "risk_free_rate": risk_free_rate,
        "daily_risk_free_rate": risk_free_rate / TRADING_DAYS_PER_YEAR,
        "risk_free_rate_date": str(valid.index[0]),
        "source": RISK_FREE_SOURCE,
        "series": RISK_FREE_SERIES,
    }


def risk_free_rate_before(tb3m_df, cutoff) -> dict:
    """
    The most recent valid 3-month Treasury yield dated strictly before
    cutoff, in the form of latest_risk_free_rate(). A yield observed on the
    cutoff itself is excluded: yields are published with a lag, so it may
    not have been available at that day's close. Every optimization uses
    this rule, live and backtest alike. Pure function.

    A yield dated before the cutoff can still be published after a run on
    the cutoff's evening: such a run uses an older yield than a later re-run
    of the same date, whose download includes it.

    Parameters
    ----------
    tb3m_df : pd.DataFrame
        Treasury yields, as for latest_risk_free_rate().

    cutoff : pd.Timestamp
        The optimization date. Any time of day is dropped.

    Returns
    -------
    dict[str, float | str]
        As returned by latest_risk_free_rate().

    Raises
    ------
    ValueError
        If there is no non-missing value of RISK_FREE_SERIES before cutoff.
    """
    return latest_risk_free_rate(tb3m_df[tb3m_df.index.normalize() < cutoff.normalize()])


def has_rate_before(tb3m_df: pd.DataFrame, first_date: pd.Timestamp) -> bool:
    """
    Whether tb3m_df has a non-missing RISK_FREE_SERIES value dated strictly
    before first_date, so that risk_free_rate_before(tb3m_df, first_date)
    succeeds. False when the column is absent. Pure function.
    """
    if RISK_FREE_SERIES not in tb3m_df.columns:
        return False
    valid = tb3m_df.dropna(subset=[RISK_FREE_SERIES])
    return bool((valid.index.normalize() < first_date.normalize()).any())


def risk_free_history_start(first_date: pd.Timestamp) -> str:
    """
    The first observation date, YYYY-MM-DD, of the treasury yields to
    download for optimizations from first_date on:
    RISK_FREE_HISTORY_MARGIN_DAYS calendar days before it, so that a yield
    dated before it exists even after bond-market holidays and a weekend.
    Pure function.
    """
    start = first_date.normalize() - pd.Timedelta(days=RISK_FREE_HISTORY_MARGIN_DAYS)
    return start.strftime("%Y-%m-%d")
