"""
A structured report of why a backend run failed. The entry script builds one
from the exception, prints its summary as the last lines of the run's output,
and, in a backfill, writes it as JSON for the process that runs the backfill,
which puts it in the backfill log (see backfill.py).

Reports stay on this machine, but exception messages can quote a request's
URL or headers, so API keys and credentials are removed from every text in a
report: the values of the SECRET_ENVS variables, and anything that looks like
an API key parameter or a bearer token.

Everything here is pure except the two JSON functions.
"""

import dataclasses
import json
import math
import os
import re
import signal
import traceback
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import quote

# Environment variables whose values must never appear in a report.
SECRET_ENVS = ("MASSIVE_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
REDACTED = "[redacted]"
_SECRET_PATTERNS = (
    re.compile(r"(api_?key[\"']?\s*[=:]\s*[\"']?)[^\s&\"',)]+", re.IGNORECASE),
    re.compile(r"(bearer\s+)[^\s\"',)]+", re.IGNORECASE),
)

# Longest message kept; the traceback has the full text.
MAX_MESSAGE_LENGTH = 500

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
# Helpers that only raise: the caller is the informative location.
_RAISING_HELPERS = ("_fail",)


@dataclass(frozen=True)
class FailureReport:
    """
    Why a run failed.

    Attributes
    ----------
    stage : str
        The stage the run was in (run_progress.py).

    error_type : str
        Class name of the exception.

    message : str
        The exception's message on one line, at most MAX_MESSAGE_LENGTH
        characters.

    location : str
        "<file>:<line> <function>" of the innermost frame in this package,
        or of the innermost frame of all if none is.

    details : dict
        Values behind the failure, if the exception has a details dictionary
        (see portfolio.OptimizationError); otherwise empty. JSON-compatible.

    traceback : str
        The full traceback, including chained exceptions.
    """

    stage: str
    error_type: str
    message: str
    location: str
    details: dict = field(default_factory=dict)
    traceback: str = ""


def secret_values(environ: Mapping[str, str]) -> list[str]:
    """The non-empty values of SECRET_ENVS, to pass to build_failure_report()."""
    return [environ[name] for name in SECRET_ENVS if environ.get(name)]


def redact(text: str, secrets: Iterable[str]) -> str:
    """
    text without the given secrets (as they are, or URL-encoded), API key
    parameters, and bearer tokens.
    """
    for secret in secrets:
        for form in {secret, quote(secret, safe="")}:
            text = text.replace(form, REDACTED)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(lambda match: match.group(1) + REDACTED, text)
    return text


def _plain(value, secrets: list[str]):
    """
    value as JSON-compatible types, with secrets removed from its strings.
    NumPy scalars become Python numbers, NaN and infinity become strings
    (JSON has neither), and any other object becomes its text.
    """
    if isinstance(value, Mapping):
        return {redact(str(k), secrets): _plain(v, secrets) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, secrets) for v in value]
    if hasattr(value, "item") and getattr(value, "ndim", None) == 0:
        value = value.item()
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return redact(str(value), secrets)


def _location(error: BaseException) -> str:
    frames = traceback.extract_tb(error.__traceback__)
    if not frames:
        return ""
    informative = [f for f in frames if f.name not in _RAISING_HELPERS] or list(frames)
    in_package = [
        frame
        for frame in informative
        if os.path.abspath(frame.filename).startswith(_PACKAGE_DIR + os.sep)
    ]
    frame = (in_package or informative)[-1]
    return f"{os.path.basename(frame.filename)}:{frame.lineno} {frame.name}"


def build_failure_report(
    error: BaseException, stage: str, secrets: Iterable[str]
) -> FailureReport:
    """
    The report of a run that raised error during stage.

    Parameters
    ----------
    error : BaseException
        The exception, as caught.

    stage : str
        RunProgress.stage.

    secrets : iterable of str
        Values to remove from every text (secret_values(os.environ)).

    Returns
    -------
    FailureReport
        The report, without secrets.
    """
    secrets = list(secrets)
    message = " ".join(redact(str(error), secrets).split())
    if len(message) > MAX_MESSAGE_LENGTH:
        message = message[: MAX_MESSAGE_LENGTH - 3] + "..."
    details = getattr(error, "details", None)
    return FailureReport(
        stage=stage,
        error_type=type(error).__name__,
        message=message,
        location=_location(error),
        details=_plain(details, secrets) if isinstance(details, Mapping) else {},
        traceback=redact("".join(traceback.format_exception(error)), secrets),
    )


def details_json(report: FailureReport) -> str:
    """The report's details as one line of JSON, or empty if there are none."""
    return json.dumps(report.details, ensure_ascii=False) if report.details else ""


def format_failure_summary(report: FailureReport) -> str:
    """Lines summarizing the failure, for printing as the end of a run."""
    lines = [
        "Run failed.",
        f"  stage: {report.stage}",
        f"  error: {report.error_type}: {report.message}",
        f"  location: {report.location}",
    ]
    if report.details:
        lines.append(f"  details: {details_json(report)}")
    return "\n".join(lines)


def describe_exit(returncode: int) -> str:
    """
    A description of a run that ended without a failure report: the signal
    that killed it (a negative returncode, as subprocess gives it), or its
    exit status.
    """
    if returncode >= 0:
        return f"exit status {returncode} without a failure report; see that run's output"
    try:
        name = signal.Signals(-returncode).name
    except ValueError:
        name = f"signal {-returncode}"
    hint = " (possibly out of memory)" if name == "SIGKILL" else ""
    return f"killed by {name}{hint}"


def write_failure_report_json(report: FailureReport, path: str) -> None:
    """Write the report to a JSON file, overwriting it. Its folder must exist."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(report), f)


def read_failure_report_json(path: str) -> FailureReport | None:
    """
    Read a report written by write_failure_report_json(), or None if the file
    is missing or incomplete (the run was killed before or while writing it).
    """
    try:
        with open(path, encoding="utf-8") as f:
            return FailureReport(**json.load(f))
    except (OSError, ValueError, TypeError):
        return None
