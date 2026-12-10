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


@pytest.mark.parametrize("type_code", ["", None, "XYZ", "etf"])
def test_format_rejects_an_unknown_type(type_code):
    with pytest.raises(ValueError, match="Unknown Massive.com ticker type"):
        format_ticker_name("Some Fund", type_code)


def test_every_description_is_a_non_empty_string():
    assert all(
        isinstance(code, str) and code and isinstance(text, str) and text.strip()
        for code, text in TYPE_DESCRIPTIONS.items()
    )


# build_ticker_names

DETAILS = {
    "VOO": ("Vanguard S&P 500 ETF", "ETF"),
    "NVDA": ("NVIDIA Corp", "CS"),
}


def test_build_names_every_ticker():
    assert build_ticker_names(DETAILS, ["VOO", "NVDA"]) == {
        "VOO": "Vanguard S&P 500 ETF (Exchange-Traded Fund)",
        "NVDA": "NVIDIA Corp (Common Stock)",
    }


def test_build_rejects_a_missing_ticker():
    with pytest.raises(ValueError, match=r"missing \['GLD'\]"):
        build_ticker_names(DETAILS, ["VOO", "NVDA", "GLD"])


def test_build_rejects_an_unexpected_ticker():
    with pytest.raises(ValueError, match=r"unexpected \['NVDA'\]"):
        build_ticker_names(DETAILS, ["VOO"])


def test_build_names_the_ticker_with_bad_details():
    details = {**DETAILS, "NVDA": ("NVIDIA Corp", "XYZ")}
    with pytest.raises(ValueError, match="Ticker NVDA: Unknown"):
        build_ticker_names(details, ["VOO", "NVDA"])


# ticker_names_yaml, write_ticker_names, verify_ticker_names_file


def test_yaml_is_a_sorted_flat_map_one_line_per_ticker():
    names = {
        "VOO": "Vanguard S&P 500 ETF (Exchange-Traded Fund)",
        "NVDA": "NVIDIA Corp (Common Stock)",
        "XBI": "A" * 120 + " (Exchange-Traded Fund)",  # Longer than YAML's default line width.
    }
    text = ticker_names_yaml(names)
    lines = text.splitlines()
    assert [line.split(":", 1)[0] for line in lines] == ["NVDA", "VOO", "XBI"]
    assert yaml.safe_load(text) == names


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
