"""
Unit tests for aliciadata_finance_backend.optimization.portfolio: the optimizers
under the shared PortfolioProblem constraints (including a binding weight
cap), proofs of optimality and retries (including a real run on which the
solver stopped early), the maximum return portfolio, the efficient
frontier and its unreached targets, and the risk-free rate.

In-memory only. The treasury yield download is tested in
test_ticker_download_manager.py and test_pipeline.py.
"""

import numpy as np
import pandas as pd
import pytest

from scipy.optimize import OptimizeResult

from aliciadata_finance_backend.optimization import portfolio
from aliciadata_finance_backend.optimization.portfolio import (
    RISK_FREE_SERIES,
    SHARPE_OPTIMALITY_TOLERANCE,
    OptimizationError,
    efficient_frontier,
    has_rate_before,
    latest_risk_free_rate,
    max_return_weights,
    max_sharpe_weights,
    min_variance_weights,
    risk_free_history_start,
    risk_free_rate_before,
    sharpe_improvement_bound,
    solve_max_sharpe,
    solve_min_variance,
    variance_improvement_bound,
)
from aliciadata_finance_backend.optimization.problem import PortfolioProblem

DAILY_RF = 0.01


def make_problem(mean_returns, cov, cap_multiple: float = 4) -> PortfolioProblem:
    n = len(mean_returns)
    return PortfolioProblem(
        tickers=tuple(f"T{i}" for i in range(n)),
        daily_mean_returns=np.asarray(mean_returns, dtype=float),
        daily_cov=np.asarray(cov, dtype=float),
        daily_risk_free_rate=DAILY_RF,
        weight_cap_multiple=cap_multiple,
    )


# Optimizers respect a binding weight cap (8 assets: cap = 4/8 = 50 %)

N_CAPPED = 8
CAP = 4.0 / N_CAPPED


def dominant_asset_problem() -> PortfolioProblem:
    """
    Asset 0 has by far the best return and the lowest variance, so without
    the cap both optimizers would put (nearly) everything in it.
    """
    mean_returns = np.array([0.30] + [0.02] * (N_CAPPED - 1))
    cov = np.diag([0.5] + [4.0] * (N_CAPPED - 1))
    return make_problem(mean_returns, cov)


@pytest.mark.parametrize("optimizer", [max_sharpe_weights, min_variance_weights])
def test_optimizers_respect_binding_cap(optimizer):
    weights = optimizer(dominant_asset_problem())
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (weights >= -1e-8).all()
    assert (weights <= CAP + 1e-6).all()
    assert weights[0] == pytest.approx(CAP, abs=1e-4)  # The cap binds.


def test_optimizers_use_the_problems_bounds_and_constraints(monkeypatch):
    # Every optimizer passes exactly the problem's bounds and its budget
    # constraint to SciPy, so they cannot use different constraint sets.
    problem = dominant_asset_problem()
    seen = []
    real = portfolio.minimize

    def spy(fun, x0, **kwargs):
        seen.append(kwargs)
        return real(fun, x0, **kwargs)

    monkeypatch.setattr(portfolio, "minimize", spy)
    min_variance_weights(problem)
    max_sharpe_weights(problem)
    efficient_frontier(problem, 0.05, 0.1, 3)
    # Minimum variance; max Sharpe, which also needs the minimum variance; and
    # three frontier targets, each solved at the first attempt.
    assert len(seen) == 6
    for kwargs in seen:
        assert kwargs["method"] == "SLSQP"
        assert kwargs["bounds"] == problem.bounds()
        budget = kwargs["constraints"][0]
        assert budget["fun"] is problem.constraints()[0]["fun"]


def test_max_sharpe_is_optimal_among_random_feasible_portfolios():
    problem = dominant_asset_problem()
    stats = problem.portfolio_stats(max_sharpe_weights(problem))
    samples = problem.sample_feasible_weights(5000, np.random.default_rng(3))
    sampled = problem.portfolio_stats(samples)
    assert sampled.sharpe_ratio.max() <= stats.sharpe_ratio + 1e-4


def test_min_variance_is_least_risky_among_random_feasible_portfolios():
    problem = dominant_asset_problem()
    risk = problem.portfolio_stats(min_variance_weights(problem)).risk
    samples = problem.sample_feasible_weights(5000, np.random.default_rng(4))
    assert problem.portfolio_stats(samples).risk.min() >= risk * (1 - 1e-4)


def greedy_max_return(problem: PortfolioProblem) -> float:
    """
    Closed-form maximum return under the current constraints (long-only,
    sum to 1, each weight at most the cap): fill the highest-return assets
    up to the cap, in order.
    """
    remaining, total = 1.0, 0.0
    for mu in sorted(problem.daily_mean_returns, reverse=True):
        w = min(problem.weight_cap, remaining)
        total += w * mu
        remaining -= w
    return total


@pytest.mark.parametrize("cap_multiple", [1.5, 2, 4])
def test_max_return_portfolio_matches_closed_form(cap_multiple):
    mean_returns = np.array([0.05, 0.12, 0.08, 0.20, 0.01])
    problem = make_problem(mean_returns, np.eye(5), cap_multiple)
    weights = max_return_weights(problem)
    assert problem.max_constraint_violation(weights) <= 1e-6
    assert problem.daily_mean_return(weights) == pytest.approx(
        greedy_max_return(problem), abs=1e-6
    )
    # The library's closed form, used by the run-time check, agrees too.
    assert problem.daily_mean_return(
        problem.max_return_weights_closed_form()
    ) == pytest.approx(greedy_max_return(problem), abs=1e-12)


def test_max_return_is_exact_with_nearly_equal_mean_returns():
    # Daily mean returns from a real run on which SLSQP reported success but
    # fell 0.02 percentage points per year short of the maximum, because the
    # last 20 % could go to any of three nearly equal assets.
    mean_returns = np.array(
        [-0.14575, -0.0143, 0.00833, -0.106422, 0.022851, 0.040905, 0.04089, 0.041596]
        + [0.151825, 0.19424]
    )
    problem = make_problem(mean_returns, np.eye(10))
    expected = np.zeros(10)
    expected[[7, 8, 9]] = [0.2, 0.4, 0.4]
    np.testing.assert_allclose(max_return_weights(problem), expected, atol=1e-15)


def test_max_return_needs_no_solver(monkeypatch):
    def no_solver(*args, **kwargs):
        raise AssertionError("minimize must not be called")

    monkeypatch.setattr(portfolio, "minimize", no_solver)
    problem = dominant_asset_problem()
    assert problem.max_constraint_violation(max_return_weights(problem)) <= 1e-12


# Convergence: an unconverged optimization must not return weights


@pytest.fixture
def failing_minimize(monkeypatch):
    """Replace SciPy's minimize with one that never converges."""

    def fake_minimize(fun, x0, **kwargs):
        x = np.asarray(x0, dtype=float)
        return OptimizeResult(
            x=x, fun=fun(x), success=False, status=9, message="Iteration limit reached"
        )

    monkeypatch.setattr(portfolio, "minimize", fake_minimize)


@pytest.mark.parametrize(
    "optimizer, name",
    [
        (min_variance_weights, "minimum variance.*Iteration limit"),
        (max_sharpe_weights, "max Sharpe ratio.*status 9"),
    ],
)
def test_optimizers_raise_if_they_do_not_converge(failing_minimize, optimizer, name):
    with pytest.raises(OptimizationError, match=name):
        optimizer(dominant_asset_problem())


def test_unreached_frontier_targets_stay_nan_instead_of_raising(failing_minimize):
    # The efficient frontier records an unreachable target as NaN (see the
    # contract); only the portfolio optimizations must converge.
    targets, weights = efficient_frontier(dominant_asset_problem(), 0.02, 0.3, 5)
    assert len(targets) == 5
    assert np.isnan(weights).all()


# Optimality: the solver's "success" is checked, not trusted


def real_run_problem() -> PortfolioProblem:
    """
    The estimates of the 2026-12-16 run (as printed, so rounded), on which
    SLSQP with approximate gradients and its default tolerance reported
    success at REAL_RUN_STOPPED_WEIGHTS, short of the optimum.
    """
    tickers = ("ETHA", "FXE", "GLD", "IBIT", "NVDA", "QQQ", "VOO", "VXUS", "XBI", "XLE")
    mean = [-0.237739, -0.037644, -0.047958, -0.224611, -0.087775]
    mean += [0.029472, 0.013356, 0.012595, 0.115421, 0.104990]
    # The upper triangle, row by row.
    upper = [
        [13.882152, 0.342136, 2.809807, 9.876564, 5.593429]
        + [2.772480, 1.859152, 2.192530, 2.406151, -0.327365],
        [0.132733, 0.311864, 0.225420, 0.043781]
        + [0.103332, 0.085966, 0.199521, 0.199384, -0.043491],
        [3.599044, 1.897370, 1.894129, 1.096901, 0.728321, 1.265850, 1.220121, -0.214104],
        [8.587035, 4.129685, 2.130689, 1.448391, 1.596633, 1.948925, -0.082849],
        [11.412378, 3.708517, 2.286351, 2.235876, 2.250288, -0.419965],
        [2.289606, 1.371723, 1.483576, 1.441309, -0.407369],
        [0.933968, 0.988720, 1.007484, -0.211409],
        [1.443471, 1.276916, -0.288422],
        [3.882126, -0.576448],
        [2.298364],
    ]
    cov = np.zeros((10, 10))
    for i, row in enumerate(upper):
        cov[i, i:] = row
        cov[i:, i] = row
    return PortfolioProblem(
        tickers=tickers,
        daily_mean_returns=np.array(mean),
        daily_cov=cov,
        daily_risk_free_rate=4.39 / 252,
        weight_cap_multiple=4,
    )


QQQ, VOO, XBI, XLE = 5, 6, 8, 9
REAL_RUN_STOPPED_WEIGHTS = np.zeros(10)
REAL_RUN_STOPPED_WEIGHTS[[QQQ, VOO, XBI, XLE]] = [0.11026101, 0.08973899, 0.4, 0.4]


def min_daily_volatility(problem: PortfolioProblem) -> float:
    return float(np.sqrt(problem.daily_variance(min_variance_weights(problem))))


def test_max_sharpe_reaches_the_optimum_the_solver_once_missed():
    # Expected values worked out by hand: XBI and XLE at the 40 % cap, and the
    # split of the last 20 % that maximizes the Sharpe ratio.
    problem = real_run_problem()
    weights = max_sharpe_weights(problem)
    assert weights[[XBI, XLE]] == pytest.approx([0.4, 0.4], abs=1e-6)
    assert weights[[QQQ, VOO]] == pytest.approx([0.0683, 0.1317], abs=2e-3)
    assert problem.portfolio_stats(weights).sharpe_ratio == pytest.approx(1.18507, abs=2e-5)


def test_the_old_stopping_point_is_not_accepted_as_optimal():
    problem = real_run_problem()
    stopped = problem.portfolio_stats(REAL_RUN_STOPPED_WEIGHTS).sharpe_ratio
    assert stopped == pytest.approx(1.18463, abs=2e-5)  # As that run printed.
    best = problem.portfolio_stats(max_sharpe_weights(problem)).sharpe_ratio
    bound = sharpe_improvement_bound(
        problem, REAL_RUN_STOPPED_WEIGHTS, min_daily_volatility(problem)
    )
    assert bound >= best - stopped  # A valid limit,
    assert bound > SHARPE_OPTIMALITY_TOLERANCE * (1 + stopped)  # and too large.


def test_improvement_bounds_hold_for_random_portfolios():
    # From any feasible portfolio, no other one improves by more than the bound.
    problem = real_run_problem()
    samples = problem.sample_feasible_weights(3000, np.random.default_rng(5))
    stats = problem.portfolio_stats(samples)
    variances = problem.daily_variance(samples)
    best_sharpe = problem.portfolio_stats(max_sharpe_weights(problem)).sharpe_ratio
    lowest_volatility = min_daily_volatility(problem)
    starts = [*samples[:50], *samples[np.argsort(-stats.sharpe_ratio)[:50]]]
    for w in starts:
        sharpe = problem.portfolio_stats(w).sharpe_ratio
        assert best_sharpe - sharpe <= (
            sharpe_improvement_bound(problem, w, lowest_volatility) + 1e-9
        )
        assert problem.daily_variance(w) - variances.min() <= (
            variance_improvement_bound(problem, w) + 1e-9
        )


def test_solutions_are_proven_optimal_at_the_first_attempt():
    problem = real_run_problem()
    min_variance = solve_min_variance(problem)
    max_sharpe = solve_max_sharpe(problem, min_variance)
    assert min_variance.attempts == max_sharpe.attempts == 1
    sharpe = problem.portfolio_stats(max_sharpe.weights).sharpe_ratio
    assert 0 <= max_sharpe.improvement_bound <= SHARPE_OPTIMALITY_TOLERANCE * (1 + sharpe)
    assert set(max_sharpe.details()) == {
        "attempts",
        "iterations",
        "solver_status",
        "solver_message",
        "improvement_bound",
    }


def minimize_returning(stopped: np.ndarray, times: int, monkeypatch) -> list[np.ndarray]:
    """
    Make SciPy's minimize claim success at stopped for its first calls, then
    work normally. Returns the list that collects each call's starting point.
    """
    real = portfolio.minimize
    starts: list[np.ndarray] = []

    def fake(fun, x0, **kwargs):
        starts.append(np.array(x0))
        if len(starts) <= times:
            return OptimizeResult(
                x=stopped.copy(), fun=fun(stopped), success=True, status=0, message="ok", nit=3
            )
        return real(fun, x0, **kwargs)

    monkeypatch.setattr(portfolio, "minimize", fake)
    return starts


def test_a_false_success_is_solved_again_from_where_it_stopped(monkeypatch):
    problem = real_run_problem()
    min_variance = solve_min_variance(problem)
    starts = minimize_returning(REAL_RUN_STOPPED_WEIGHTS, 1, monkeypatch)
    solution = solve_max_sharpe(problem, min_variance)
    assert solution.attempts == len(starts) == 2
    np.testing.assert_array_equal(starts[0], problem.equal_weights())
    np.testing.assert_array_equal(starts[1], REAL_RUN_STOPPED_WEIGHTS)
    assert problem.portfolio_stats(solution.weights).sharpe_ratio == pytest.approx(
        1.18507, abs=2e-5
    )


def test_a_false_success_on_every_attempt_raises_with_details(monkeypatch):
    problem = real_run_problem()
    min_variance = solve_min_variance(problem)
    starts = minimize_returning(REAL_RUN_STOPPED_WEIGHTS, 100, monkeypatch)
    with pytest.raises(OptimizationError, match="max Sharpe ratio.*after 4 attempt") as info:
        solve_max_sharpe(problem, min_variance)
    # Equal weights, the best so far, minimum variance, and maximum return.
    np.testing.assert_array_equal(starts[2], min_variance.weights)
    np.testing.assert_array_equal(starts[3], problem.max_return_weights_closed_form())
    details = info.value.details
    assert details["attempts"] == len(starts) == 4
    assert details["iterations"] == 12
    assert details["solver_status"] == 0
    assert details["improvement_bound"] > 0


def test_an_infeasible_solver_result_is_never_used(monkeypatch):
    problem = dominant_asset_problem()
    infeasible = np.zeros(N_CAPPED)
    infeasible[0] = 1.0  # Better on both objectives, but above the cap.
    minimize_returning(infeasible, 100, monkeypatch)
    for optimizer in (min_variance_weights, max_sharpe_weights):
        with pytest.raises(OptimizationError, match="no attempt satisfied the constraints"):
            optimizer(problem)


def test_optimality_counts_even_if_the_solver_reports_failure(monkeypatch):
    problem = real_run_problem()
    min_variance = solve_min_variance(problem)
    best = solve_max_sharpe(problem, min_variance).weights

    def fake(fun, x0, **kwargs):
        return OptimizeResult(
            x=best.copy(), fun=fun(best), success=False, status=8, message="Linesearch"
        )

    monkeypatch.setattr(portfolio, "minimize", fake)
    solution = solve_max_sharpe(problem, min_variance)
    assert (solution.attempts, solution.solver_status) == (1, 8)


def test_negative_sharpe_ratios_give_the_best_found_unproven(capsys):
    # Every asset returns less than the risk-free rate.
    problem = make_problem([-0.05, -0.02, -0.08, -0.04], np.diag([1.0, 2.0, 1.5, 3.0]), 2)
    solution = solve_max_sharpe(problem)
    assert solution.improvement_bound is None
    assert problem.max_constraint_violation(solution.weights) <= 1e-8
    sharpe = problem.portfolio_stats(solution.weights).sharpe_ratio
    assert sharpe < 0
    assert sharpe >= problem.portfolio_stats(problem.equal_weights()).sharpe_ratio
    assert "not proven optimal" in capsys.readouterr().out


def test_optimization_error_is_a_runtime_error():
    assert issubclass(OptimizationError, RuntimeError)


# efficient_frontier


def test_efficient_frontier_marks_unreachable_targets_as_nan():
    # Three assets, cap 4/3 (not binding): the highest reachable return is
    # max(mean_returns) = 0.3, so targets up to 0.6 are partly infeasible.
    problem = make_problem([0.1, 0.2, 0.3], np.diag([1.0, 2.0, 3.0]))
    min_var = min_variance_weights(problem)
    targets, weights = efficient_frontier(
        problem, problem.daily_mean_return(min_var), 0.6, 50
    )
    risks = problem.portfolio_stats(weights).risk
    assert weights.shape == (50, 3)
    assert np.isnan(risks[targets > 0.3 + 1e-6]).all()
    # Stay clear of the corner w = (0, 0, 1), where SLSQP may legitimately stop.
    feasible = risks[targets < 0.3 - 0.02]
    assert np.isfinite(feasible).all()
    assert feasible[0] == pytest.approx(problem.portfolio_stats(min_var).risk, rel=1e-3)
    # Upper (efficient) branch: volatility does not decrease as the target rises.
    assert (np.diff(feasible) >= -1e-6).all()


def test_efficient_frontier_points_hit_their_targets_within_the_cap():
    problem = make_problem(
        [0.05, 0.12, 0.08, 0.20, 0.01], np.diag([1.0, 2.0, 1.5, 3.0, 0.5]), 2
    )
    low = problem.daily_mean_return(min_variance_weights(problem))
    high = problem.daily_mean_return(max_return_weights(problem))
    targets, weights = efficient_frontier(problem, low, high, 20)
    assert targets[0] == low and targets[-1] == high
    reached = ~np.isnan(weights).any(axis=1)
    assert reached[:-2].all()  # Only points at the corner at the very top may be missed.
    assert problem.max_constraint_violation(weights[reached]).max() <= 1e-6
    np.testing.assert_allclose(
        problem.daily_mean_return(weights[reached]), targets[reached], atol=1e-6
    )


# Risk-free rate


def yields_frame(dates: list[str], rates: list[float]) -> pd.DataFrame:
    """Shaped like TickerDownloadManager.get_treasury_yields(): a date index
    and the risk-free yield column, here alone."""
    index = pd.DatetimeIndex(pd.to_datetime(dates), name="date")
    return pd.DataFrame({RISK_FREE_SERIES: rates}, index=index)


def test_latest_risk_free_rate_uses_most_recent_value_and_daily_units():
    df = yields_frame(["2026-10-07", "2026-10-08"], [4.10, 4.05])
    data = latest_risk_free_rate(df)
    assert data["risk_free_rate"] == pytest.approx(4.05)
    assert data["daily_risk_free_rate"] == pytest.approx(4.05 / 252)
    assert data["risk_free_rate_date"] == "2026-10-08 00:00:00"
    assert data["source"] == "massive"
    assert data["series"] == "yield_3_month"


def test_latest_risk_free_rate_uses_only_the_3_month_yield():
    df = yields_frame(["2026-10-08"], [4.05])
    df["yield_1_month"] = [9.0]
    df["yield_10_year"] = [9.0]
    assert latest_risk_free_rate(df)["risk_free_rate"] == pytest.approx(4.05)


def test_latest_risk_free_rate_skips_holiday_nan():
    # 2026-10-12 (Columbus Day) has no yield; use the previous one.
    df = yields_frame(["2026-10-08", "2026-10-09", "2026-10-12"], [4.05, 4.07, np.nan])
    data = latest_risk_free_rate(df)
    assert data["risk_free_rate"] == pytest.approx(4.07)
    assert data["risk_free_rate_date"] == "2026-10-09 00:00:00"
    assert np.isfinite(data["daily_risk_free_rate"])


def test_latest_risk_free_rate_ignores_row_order():
    df = yields_frame(["2026-10-09", "2026-10-07", "2026-10-08"], [4.07, 4.10, 4.05])
    assert latest_risk_free_rate(df)["risk_free_rate"] == pytest.approx(4.07)


def test_latest_risk_free_rate_with_no_valid_value_raises():
    df = yields_frame(["2026-10-12"], [np.nan])
    with pytest.raises(ValueError):
        latest_risk_free_rate(df)


def test_risk_free_rate_before_excludes_the_cutoff_and_later():
    df = yields_frame(["2026-10-07", "2026-10-08", "2026-10-09"], [4.10, 4.05, 4.00])
    data = risk_free_rate_before(df, pd.Timestamp("2026-10-08 17:00:00"))
    assert data["risk_free_rate"] == pytest.approx(4.10)
    assert data["daily_risk_free_rate"] == pytest.approx(4.10 / 252)
    assert data["risk_free_rate_date"] == "2026-10-07 00:00:00"


def test_risk_free_rate_before_skips_holiday_nan():
    df = yields_frame(["2026-10-09", "2026-10-12"], [4.07, np.nan])
    data = risk_free_rate_before(df, pd.Timestamp("2026-10-13"))
    assert data["risk_free_rate"] == pytest.approx(4.07)


def test_risk_free_rate_before_with_nothing_earlier_raises():
    df = yields_frame(["2026-10-09"], [4.07])
    with pytest.raises(ValueError, match="yield_3_month"):
        risk_free_rate_before(df, pd.Timestamp("2026-10-09"))


def test_has_rate_before_excludes_the_date_itself_and_missing_values():
    df = yields_frame(["2026-10-09", "2026-10-12"], [np.nan, 4.07])
    assert not has_rate_before(df, pd.Timestamp("2026-10-12"))
    assert has_rate_before(df, pd.Timestamp("2026-10-13 16:00"))


def test_has_rate_before_is_false_without_the_column_or_rows():
    # An old FRED-shaped cache has a rate, but not in the risk-free column.
    old = pd.DataFrame({"DTB3": [4.0]}, index=pd.to_datetime(["2026-10-09"]))
    assert not has_rate_before(old, pd.Timestamp("2026-10-13"))
    empty = yields_frame([], [])
    assert not has_rate_before(empty, pd.Timestamp("2026-10-13"))


def test_risk_free_history_start_is_the_margin_before_the_first_date():
    assert portfolio.RISK_FREE_HISTORY_MARGIN_DAYS == 14
    assert risk_free_history_start(pd.Timestamp("2026-10-12 17:00")) == "2026-09-28"
