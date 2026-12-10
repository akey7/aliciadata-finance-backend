"""
Tests for aliciadata_finance_backend.data.ticker_names: the display names
written to ticker_names.yml.

In-memory only, except the write and read-back tests, which use pytest's
tmp_path. Never touches the network or the real input/ and output/ folders.
"""

import pytest
import yaml

from aliciadata_finance_backend.data.ticker_names import (
    TYPE_DESCRIPTIONS,
    build_ticker_names,
    format_ticker_name,
    ticker_names_yaml,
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
def test_format_rejects_an_unknown_type(type_code):
    with pytest.raises(ValueError, match="Unknown Massive.com ticker type"):
        format_ticker_name("Some Fund", type_code, "stocks")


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
def test_format_rejects_neither_type_nor_market(type_code, market):
    with pytest.raises(ValueError, match="neither a ticker type nor a market"):
        format_ticker_name("Some Index", type_code, market)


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
    with pytest.raises(ValueError, match=r"\['VOO'\] are both"):
        build_ticker_names(DETAILS, TICKERS, ("VOO",))


def test_build_names_the_symbol_with_bad_details():
    details = {**DETAILS, "NVDA": ("NVIDIA Corp", "XYZ", "stocks")}
    with pytest.raises(ValueError, match="Ticker NVDA: Unknown"):
        build_ticker_names(details, TICKERS, EXOGENOUS)


def test_build_names_the_index_without_type_or_market():
    details = {**DETAILS, "I:SPX": ("Standard & Poor's 500", "", "")}
    with pytest.raises(ValueError, match="Ticker I:SPX: Massive.com gave neither"):
        build_ticker_names(details, TICKERS, EXOGENOUS)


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
