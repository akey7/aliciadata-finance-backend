"""
Tests for aliciadata_finance_backend.data.ticker_names: the display names
written to ticker_names.yml.

In-memory only, except the write and read-back tests, which use pytest's
tmp_path. Never touches the network or the real input/ and output/ folders.
"""

import pytest
import yaml

from aliciadata_finance_backend.config import TREASURY_YIELD_SERIES
from aliciadata_finance_backend.data.ticker_names import (
    TYPE_DESCRIPTIONS,
    UNKNOWN_KIND,
    build_ticker_names,
    describe_kind,
    format_ticker_name,
    missing_names,
    ticker_names_yaml,
    treasury_yield_name,
    unknown_kinds,
    verify_ticker_names_file,
    write_ticker_names,
)

# format_ticker_name


def test_format_spells_out_etf():
    assert format_ticker_name("Vanguard S&P 500 ETF", "ETF") == (
        "Vanguard S&P 500 ETF (Exchange-Traded Fund)"
    )


def test_format_spells_out_common_stock():
    assert format_ticker_name("NVIDIA Corp", "CS") == "NVIDIA Corp (Common Stock)"


def test_format_strips_surrounding_whitespace():
    assert format_ticker_name("  SPDR Gold Trust \n", "ETV") == (
        "SPDR Gold Trust (Exchange-Traded Vehicle)"
    )


@pytest.mark.parametrize("name", ["", "   ", None])
def test_format_rejects_a_missing_name(name):
    with pytest.raises(ValueError, match="non-empty"):
        format_ticker_name(name, "ETF")


@pytest.mark.parametrize("type_code", ["XYZ", "etf"])
def test_format_names_an_unknown_type_unknown(type_code):
    # The market is not used instead: the type exists but is not recognized.
    assert format_ticker_name("Some Fund", type_code, "stocks") == (
        "Some Fund (unknown)"
    )
    assert UNKNOWN_KIND == "unknown"


def test_format_uses_the_market_as_given_when_there_is_no_type():
    # Indices have no type code; the market is used exactly as Massive.com
    # gives it.
    assert format_ticker_name("Standard & Poor's 500", "", "indices") == (
        "Standard & Poor's 500 (indices)"
    )
    assert format_ticker_name("Standard & Poor's 500", None, " indices ") == (
        "Standard & Poor's 500 (indices)"
    )


def test_format_prefers_the_type_over_the_market():
    assert format_ticker_name("NVIDIA Corp", "CS", "stocks") == (
        "NVIDIA Corp (Common Stock)"
    )


@pytest.mark.parametrize("type_code, market", [("", ""), (None, None), ("", "  ")])
def test_format_names_neither_type_nor_market_unknown(type_code, market):
    assert format_ticker_name("Some Index", type_code, market) == (
        "Some Index (unknown)"
    )


@pytest.mark.parametrize(
    "type_code, market, kind",
    [
        ("ETF", "stocks", "Exchange-Traded Fund"),
        ("", "indices", "indices"),
        ("XYZ", "stocks", None),
        ("", "", None),
        (None, None, None),
    ],
)
def test_describe_kind(type_code, market, kind):
    assert describe_kind(type_code, market) == kind


def test_every_description_is_a_non_empty_string():
    assert all(
        isinstance(code, str) and code and isinstance(text, str) and text.strip()
        for code, text in TYPE_DESCRIPTIONS.items()
    )


# build_ticker_names

DETAILS = {
    "VOO": ("Vanguard S&P 500 ETF", "ETF", "stocks"),
    "NVDA": ("NVIDIA Corp", "CS", "stocks"),
    "I:SPX": ("Standard & Poor's 500", "", "indices"),
}
TICKERS = ["VOO", "NVDA"]
EXOGENOUS = ("I:SPX",)


def test_build_names_every_ticker_and_exogenous_variable():
    assert build_ticker_names(DETAILS, TICKERS, EXOGENOUS) == {
        "VOO": "Vanguard S&P 500 ETF (Exchange-Traded Fund)",
        "NVDA": "NVIDIA Corp (Common Stock)",
        "I:SPX": "Standard & Poor's 500 (indices)",
    }


def test_build_without_exogenous_variables_names_the_tickers_only():
    details = {t: DETAILS[t] for t in TICKERS}
    assert set(build_ticker_names(details, TICKERS)) == set(TICKERS)


def test_build_rejects_a_missing_ticker():
    with pytest.raises(ValueError, match=r"missing \['GLD'\]"):
        build_ticker_names(DETAILS, TICKERS + ["GLD"], EXOGENOUS)


def test_build_rejects_a_missing_exogenous_variable():
    details = {t: DETAILS[t] for t in TICKERS}
    with pytest.raises(ValueError, match=r"missing \['I:SPX'\]"):
        build_ticker_names(details, TICKERS, EXOGENOUS)


def test_build_rejects_an_unexpected_symbol():
    with pytest.raises(ValueError, match=r"unexpected \['I:SPX'\]"):
        build_ticker_names(DETAILS, TICKERS)


def test_build_rejects_a_symbol_that_is_both_a_ticker_and_exogenous():
    with pytest.raises(ValueError, match=r"\['VOO'\] are listed more than once"):
        build_ticker_names(DETAILS, TICKERS, ("VOO",))


# Treasury yields: named from the series, with no ticker details


@pytest.mark.parametrize(
    "series, name",
    [
        ("yield_3_month", "3-Month U.S. Treasury Yield (constant maturity)"),
        ("yield_1_month", "1-Month U.S. Treasury Yield (constant maturity)"),
        ("yield_10_year", "10-Year U.S. Treasury Yield (constant maturity)"),
    ],
)
def test_treasury_yield_name(series, name):
    assert treasury_yield_name(series) == name


@pytest.mark.parametrize("series", ["yield_3_months", "DTB3", "I:SPX", "yield_x_month"])
def test_treasury_yield_name_rejects_other_symbols(series):
    with pytest.raises(ValueError, match="Not a Treasury yield series"):
        treasury_yield_name(series)


def test_every_treasury_yield_series_can_be_named():
    for series in TREASURY_YIELD_SERIES:
        assert treasury_yield_name(series).endswith("(constant maturity)")


def test_build_names_treasury_yields_without_details():
    names = build_ticker_names(DETAILS, TICKERS, EXOGENOUS, ("yield_3_month",))
    assert names["yield_3_month"] == "3-Month U.S. Treasury Yield (constant maturity)"
    assert names["I:SPX"] == "Standard & Poor's 500 (indices)"
    assert set(names) == {"VOO", "NVDA", "I:SPX", "yield_3_month"}


def test_build_rejects_a_treasury_yield_listed_twice():
    with pytest.raises(ValueError, match="listed more than once"):
        build_ticker_names(DETAILS, TICKERS, EXOGENOUS, ("I:SPX",))


@pytest.mark.parametrize("name", ["", "   ", None])
def test_build_uses_the_symbol_when_there_is_no_name(name):
    details = {
        **DETAILS,
        "NVDA": (name, "CS", "stocks"),
        "I:SPX": (name, "", "indices"),
    }
    names = build_ticker_names(details, TICKERS, EXOGENOUS)
    assert names["NVDA"] == "NVDA (Common Stock)"
    assert names["I:SPX"] == "I:SPX (indices)"


def test_build_uses_the_symbol_and_unknown_when_both_are_missing():
    details = {**DETAILS, "NVDA": (None, None, None)}
    assert build_ticker_names(details, TICKERS, EXOGENOUS)["NVDA"] == (
        "NVDA (unknown)"
    )


# missing_names


def test_missing_names_lists_only_the_symbols_without_a_name():
    details = {**DETAILS, "NVDA": ("", "CS", "stocks"), "QQQ": (None, "ETF", "stocks")}
    assert missing_names(details) == ["NVDA", "QQQ"]
    assert missing_names(DETAILS) == []


def test_build_names_unknown_types_unknown_without_failing():
    details = {
        **DETAILS,
        "NVDA": ("NVIDIA Corp", "XYZ", "stocks"),
        "I:SPX": ("Standard & Poor's 500", "", ""),
    }
    names = build_ticker_names(details, TICKERS, EXOGENOUS)
    assert names["NVDA"] == "NVIDIA Corp (unknown)"
    assert names["I:SPX"] == "Standard & Poor's 500 (unknown)"
    assert names["VOO"] == "Vanguard S&P 500 ETF (Exchange-Traded Fund)"


# unknown_kinds


def test_unknown_kinds_lists_only_the_symbols_named_unknown():
    details = {
        **DETAILS,
        "NVDA": ("NVIDIA Corp", "XYZ", "stocks"),
        "QQQ": ("Invesco QQQ Trust", None, None),
    }
    assert unknown_kinds(details) == {"NVDA": ("XYZ", "stocks"), "QQQ": (None, None)}
    assert unknown_kinds(DETAILS) == {}


# ticker_names_yaml, write_ticker_names, verify_ticker_names_file


def test_yaml_is_a_sorted_flat_map_one_line_per_ticker():
    names = {
        "VOO": "Vanguard S&P 500 ETF (Exchange-Traded Fund)",
        "NVDA": "NVIDIA Corp (Common Stock)",
        "XBI": "A" * 120 + " (Exchange-Traded Fund)",  # Longer than YAML's default line width.
        "I:SPX": "Standard & Poor's 500 (indices)",  # A colon in the key.
    }
    text = ticker_names_yaml(names)
    loaded = yaml.safe_load(text)
    assert loaded == names
    assert list(loaded) == ["I:SPX", "NVDA", "VOO", "XBI"]  # Sorted, in file order.
    assert len(text.splitlines()) == len(names)  # One line each.


@pytest.mark.parametrize(
    "name",
    [
        "Fund: Series A (ETF)",  # A colon followed by a space.
        "&Co Trust (ETF)",  # A leading anchor character.
        "Société Générale ETF (ETF)",  # Non-ASCII.
        "NA",
        "123",
        "yes",
    ],
)
def test_yaml_round_trips_awkward_names_as_strings(name):
    assert yaml.safe_load(ticker_names_yaml({"T": name})) == {"T": name}


@pytest.mark.parametrize("symbol", ["I:SPX", "I:NDX", "BRK.B"])
def test_yaml_round_trips_symbols_as_keys(symbol):
    names = {symbol: "Some Name (indices)"}
    assert yaml.safe_load(ticker_names_yaml(names)) == names


def test_write_then_verify(tmp_path):
    names = {"VOO": "Vanguard S&P 500 ETF (Exchange-Traded Fund)"}
    path = str(tmp_path / "ticker_names.yml")
    write_ticker_names(names, path)
    verify_ticker_names_file(path, names)
    with open(path, encoding="utf-8") as f:
        assert f.read() == "VOO: Vanguard S&P 500 ETF (Exchange-Traded Fund)\n"


def test_verify_rejects_a_file_that_differs(tmp_path):
    path = str(tmp_path / "ticker_names.yml")
    write_ticker_names({"VOO": "Vanguard S&P 500 ETF (Exchange-Traded Fund)"}, path)
    with pytest.raises(ValueError, match="does not read back"):
        verify_ticker_names_file(path, {"VOO": "Something else (Exchange-Traded Fund)"})
