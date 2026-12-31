"""
What one backend run is doing and how long each stage took. The pipeline
updates a RunProgress as it goes, and the entry script prints it after the
run, or uses it to say which stage a failed run was in (see
failure_report.py).

In-memory only; reads the clock and does no other I/O.
"""

import time
from collections.abc import Callable

# Stages of pipeline.run_pipeline(), in order.
STAGE_SETUP = "setup"
STAGE_DATA = "data"
STAGE_FORECASTS = "forecasts"
STAGE_OPTIMIZATION = "optimization"
STAGE_BACKTEST = "backtest"
STAGE_UPLOAD = "upload"


class RunProgress:
    """
    The stages of one run and its portfolio solves.

    Attributes
    ----------
    stage : str
        The current stage, or the last one started. STAGE_SETUP at first.

    seconds : dict[str, float]
        Wall-clock time of each finished stage, in the order they started.

    solve_attempts : list[int]
        Solver attempts of each max Sharpe ratio and minimum variance
        portfolio solved, live and in the backtest. More than 1 means the
        first attempt could not be proven optimal (see
        optimization/portfolio.py).

    forecasts_trained : bool or None
        Whether the forecasts were trained (True) or read from the cache
        (False); None until the forecasts are ready.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._started = clock()
        self._running = True
        self.stage = STAGE_SETUP
        self.seconds: dict[str, float] = {}
        self.solve_attempts: list[int] = []
        self.forecasts_trained: bool | None = None

    def start(self, stage: str) -> None:
        """Finish the current stage and start the given one."""
        self.finish()
        self.stage = stage
        self._started = self._clock()
        self._running = True

    def finish(self) -> None:
        """Record the current stage's time. Does nothing if already done."""
        if self._running:
            elapsed = self._clock() - self._started
            self.seconds[self.stage] = self.seconds.get(self.stage, 0.0) + elapsed
            self._running = False


def format_run_progress(progress: RunProgress) -> str:
    """
    Lines with the time of each finished stage and the number of portfolio
    solves and retries, for printing after a run. Pure function.
    """
    lines = ["Run time by stage:"]
    lines += [f"  {stage}: {seconds:.2f} s" for stage, seconds in progress.seconds.items()]
    lines.append(f"  total: {sum(progress.seconds.values()):.2f} s")
    retried = [attempts for attempts in progress.solve_attempts if attempts > 1]
    extra = sum(attempts - 1 for attempts in retried)
    lines.append(
        f"Portfolio solves: {len(progress.solve_attempts)}, of which {len(retried)} "
        f"needed a retry ({extra} extra attempt(s))."
    )
    return "\n".join(lines)
