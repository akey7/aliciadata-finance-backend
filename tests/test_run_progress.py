"""
Tests for aliciadata_finance_backend.run_progress, with a fake clock.
"""

from aliciadata_finance_backend.run_progress import (
    STAGE_BACKTEST,
    STAGE_DATA,
    STAGE_SETUP,
    RunProgress,
    format_run_progress,
)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_each_stage_is_timed_until_the_next_one_starts():
    clock = FakeClock()
    progress = RunProgress(clock)
    assert progress.stage == STAGE_SETUP
    clock.now += 1
    progress.start(STAGE_DATA)
    clock.now += 2.5
    progress.start(STAGE_BACKTEST)
    clock.now += 4
    progress.finish()
    assert progress.seconds == {STAGE_SETUP: 1.0, STAGE_DATA: 2.5, STAGE_BACKTEST: 4.0}


def test_finishing_twice_counts_once_and_keeps_the_stage():
    clock = FakeClock()
    progress = RunProgress(clock)
    progress.start(STAGE_DATA)
    clock.now += 2
    progress.finish()
    clock.now += 50
    progress.finish()
    assert progress.seconds[STAGE_DATA] == 2.0
    assert progress.stage == STAGE_DATA


def test_summary_has_the_times_and_the_retries():
    clock = FakeClock()
    progress = RunProgress(clock)
    progress.start(STAGE_DATA)
    clock.now += 2.5
    progress.finish()
    progress.solve_attempts += [1, 1, 3, 2]
    text = format_run_progress(progress)
    assert "  data: 2.50 s" in text
    assert "  total: 2.50 s" in text
    assert "Portfolio solves: 4, of which 2 needed a retry (3 extra attempt(s))." in text
