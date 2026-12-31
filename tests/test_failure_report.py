"""
Tests for aliciadata_finance_backend.failure_report: what a report says, that
secrets never reach it, and its JSON file (under pytest's tmp_path). The
secrets here are made up.
"""

import json
import signal

import numpy as np
import pytest

from aliciadata_finance_backend.failure_report import (
    MAX_MESSAGE_LENGTH,
    REDACTED,
    FailureReport,
    build_failure_report,
    describe_exit,
    details_json,
    format_failure_summary,
    read_failure_report_json,
    redact,
    secret_values,
    write_failure_report_json,
)
from aliciadata_finance_backend.optimization.portfolio import OptimizationError
from aliciadata_finance_backend.optimization.workflow import InvariantError, _fail
from aliciadata_finance_backend.storage.layout import object_key

SECRET = "made/up+secret"


def caught(function, *args, **kwargs) -> Exception:
    try:
        function(*args, **kwargs)
    except Exception as error:
        return error
    raise AssertionError("expected an exception")


def raise_error(error: Exception) -> None:
    raise error


def test_report_of_a_failed_check():
    error = caught(_fail, "too high.", check="a check", observed=np.float64(1.5), limit=1)
    report = build_failure_report(error, "optimization", [])
    assert report.stage == "optimization"
    assert report.error_type == InvariantError.__name__
    assert report.message == "Optimization plot data check failed: too high."
    assert report.details == {"check": "a check", "observed": 1.5, "limit": 1}
    assert "Traceback" in report.traceback and "too high." in report.traceback
    # _fail() only raises, so the location is its caller, here in this file.
    assert report.location.startswith("test_failure_report.py:")
    assert report.location.endswith(" caught")


def test_location_is_the_innermost_frame_in_the_package():
    # object_key() rejects an empty folder itself.
    report = build_failure_report(caught(object_key, "", "2026-12-16", "x.csv"), "upload", [])
    file_and_line, function = report.location.split(" ")
    assert file_and_line.startswith("layout.py:")
    assert function == "object_key"


def test_an_error_without_details_has_none():
    report = build_failure_report(caught(raise_error, ValueError("boom")), "data", [])
    assert report.details == {}
    assert details_json(report) == ""
    assert "details" not in format_failure_summary(report)


def test_message_is_one_line_and_limited():
    error = ValueError("first\nsecond " + "x" * 2 * MAX_MESSAGE_LENGTH)
    report = build_failure_report(error, "data", [])
    assert report.message.startswith("first second x")
    assert len(report.message) == MAX_MESSAGE_LENGTH
    assert report.location == ""  # Never raised.


def test_chained_errors_are_in_the_traceback():
    def chained():
        try:
            raise KeyError("the cause")
        except KeyError as cause:
            raise ValueError("the effect") from cause

    report = build_failure_report(caught(chained), "data", [])
    assert "the cause" in report.traceback and "the effect" in report.traceback


def test_details_become_valid_json():
    error = OptimizationError(
        "x",
        {
            "integer": np.int64(3),
            "flag": np.bool_(True),
            "unbounded": float("inf"),
            "nested": {"missing": None, "list": (1, np.float64(0.5))},
        },
    )
    text = details_json(build_failure_report(error, "optimization", []))
    assert "\n" not in text
    assert json.loads(text) == {
        "integer": 3,
        "flag": True,
        "unbounded": "inf",
        "nested": {"missing": None, "list": [1, 0.5]},
    }


def test_secrets_never_reach_a_report():
    message = f"GET https://x.test/v1?apiKey=other123&day=1 with {SECRET} or made%2Fup%2Bsecret"
    error = caught(raise_error, OptimizationError(message, {"header": f"Bearer {SECRET}"}))
    report = build_failure_report(error, "data", [SECRET])
    everything = f"{report} {format_failure_summary(report)} {details_json(report)}"
    for leaked in (SECRET, "made%2Fup%2Bsecret", "other123"):
        assert leaked not in everything
    assert REDACTED in report.message and "day=1" in report.message


def test_redact_removes_a_bearer_token_it_was_not_told_about():
    assert redact("Authorization: Bearer abc.def", []) == f"Authorization: Bearer {REDACTED}"


def test_secret_values_skips_unset_variables():
    environ = {"MASSIVE_API_KEY": SECRET, "AWS_ACCESS_KEY_ID": "", "OTHER": "kept"}
    assert secret_values(environ) == [SECRET]


def test_json_round_trip(tmp_path):
    path = str(tmp_path / "failure.json")
    report = FailureReport("data", "ValueError", "boom", "a.py:1 f", {"a": 1}, "trace")
    write_failure_report_json(report, path)
    assert read_failure_report_json(path) == report


@pytest.mark.parametrize("content", [None, "", '{"stage": "da', '{"stage": "data"}'])
def test_a_missing_or_incomplete_file_gives_no_report(tmp_path, content):
    path = tmp_path / "failure.json"
    if content is not None:
        path.write_text(content)
    assert read_failure_report_json(str(path)) is None


def test_exit_without_a_report_names_the_signal():
    assert describe_exit(-signal.SIGTERM) == "killed by SIGTERM"
    assert describe_exit(-9) == "killed by SIGKILL (possibly out of memory)"
    assert describe_exit(2).startswith("exit status 2 without a failure report")
