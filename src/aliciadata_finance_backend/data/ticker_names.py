"""
Display names of the tickers and of the exogenous variables (such as the
S&P 500 index, I:SPX), written to ticker_names.yml in each portfolio
optimization date folder (see docs/INTERFACE_CONTRACT.md).

Each name is built from fields of Massive.com's ticker details
(/v3/reference/tickers/<symbol>, downloaded by
TickerDownloadManager.get_ticker_details()), written as
"<name> (<kind>)":

- When the details have a type code (stocks and funds do), <kind> is its
  readable description from TYPE_DESCRIPTIONS, for example
  "Vanguard S&P 500 ETF (Exchange-Traded Fund)" or
  "NVIDIA Corp (Common Stock)". A code not in TYPE_DESCRIPTIONS gives
  UNKNOWN_KIND, "unknown", so an unfamiliar code is never uploaded as is
  and does not stop the run.
- When they have none (indices do not), <kind> is the "market" field exactly
  as Massive.com gives it, for example "Standard & Poor's 500 (indices)".
- With neither, <kind> is UNKNOWN_KIND.

When the details have no name, <name> is the symbol itself, for example
"I:SPX (indices)", so a missing name does not stop the run either.

The file is a flat map, symbol to name, with keys sorted: one key per
ticker (uppercase, as everywhere outside all_forecasts_metadata.yml) and one
per exogenous variable (its symbol as configured, e.g. I:SPX). Unlike the
metadata files, it has no computed_at or contract_version keys, which would
mix with the symbols.

Everything here is pure except write_ticker_names() and
verify_ticker_names_file(), which write and read one file.
"""

import yaml

# Massive.com ticker type codes (the "type" field of ticker details, listed
# by /v3/reference/tickers/types) and the description shown in a name, each
# spelled out in full. Add a code here when a ticker of a new type joins the
# portfolio; until then, its name ends in "(unknown)" and the run warns.
TYPE_DESCRIPTIONS: dict[str, str] = {
    "CS": "Common Stock",
    "OS": "Ordinary Shares",
    "PFD": "Preferred Stock",
    "ADRC": "American Depositary Receipt",
    "ETF": "Exchange-Traded Fund",
    "ETN": "Exchange-Traded Note",
    "ETV": "Exchange-Traded Vehicle",
    "ETS": "Single-Security ETF",
    "FUND": "Fund",
    "UNIT": "Unit",
    "SP": "Structured Product",
    "WARRANT": "Warrant",
    "RIGHT": "Right",
}


# The <kind> of a name whose type code is not in TYPE_DESCRIPTIONS, or that
# has neither a type code nor a market.
UNKNOWN_KIND = "unknown"


def _non_empty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def describe_kind(type_code: str | None, market: str | None) -> str | None:
    """
    Return the <kind> of a name: the description of type_code from
    TYPE_DESCRIPTIONS when there is a type code, otherwise the market as
    given (surrounding whitespace removed). Return None when the type code is
    not in TYPE_DESCRIPTIONS, or there is neither a type code nor a market.
    Pure function.
    """
    if _non_empty(type_code):
        return TYPE_DESCRIPTIONS.get(type_code)
    if _non_empty(market):
        return market.strip()
    return None


def format_ticker_name(
    name: str | None, type_code: str | None, market: str | None = None
) -> str:
    """
    Return the display name "<name> (<kind>)", with <kind> from
    describe_kind(), or UNKNOWN_KIND when it gives None. Pure function.

    Parameters
    ----------
    name : str
        The asset's name from Massive.com, e.g. "Vanguard S&P 500 ETF".
        Surrounding whitespace is removed.

    type_code : str or None
        Its Massive.com type code, e.g. "ETF" or "CS". Empty or None when the
        details have none, as for indices.

    market : str or None, optional
        Its Massive.com market, e.g. "stocks" or "indices". Used, as given
        (surrounding whitespace removed), only when type_code is empty.

    Returns
    -------
    str
        For example "Vanguard S&P 500 ETF (Exchange-Traded Fund)",
        "Standard & Poor's 500 (indices)" for an index, or
        "Some Fund (unknown)" for a type code not in TYPE_DESCRIPTIONS.

    Raises
    ------
    ValueError
        If name is empty.
    """
    if not _non_empty(name):
        raise ValueError(f"The asset name must be a non-empty string, got {name!r}")
    kind = describe_kind(type_code, market) or UNKNOWN_KIND
    return f"{name.strip()} ({kind})"


def unknown_kinds(
    details: dict[str, tuple[str | None, str | None, str | None]],
) -> dict[str, tuple[str | None, str | None]]:
    """
    Return the symbols whose names get UNKNOWN_KIND, with their (type code,
    market), so the run can report them. Pure function.

    Parameters
    ----------
    details : dict[str, tuple[str or None, str or None, str or None]]
        Symbol to its (name, type code, market) from Massive.com.
    """
    return {
        symbol: (type_code, market)
        for symbol, (_, type_code, market) in details.items()
        if describe_kind(type_code, market) is None
    }


def missing_names(
    details: dict[str, tuple[str | None, str | None, str | None]],
) -> list[str]:
    """
    Return the symbols whose details have no name, which are named by their
    symbol instead, so the run can report them. Pure function.
    """
    return [symbol for symbol, (name, _, _) in details.items() if not _non_empty(name)]


def build_ticker_names(
    details: dict[str, tuple[str | None, str | None, str | None]],
    tickers: list[str],
    exogenous_symbols: tuple[str, ...] = (),
) -> dict[str, str]:
    """
    Return the display name of every ticker and exogenous variable, checking
    that there is exactly one for each. Pure function.

    Parameters
    ----------
    details : dict[str, tuple[str or None, str or None, str or None]]
        Symbol to its (name, type code, market) from Massive.com.

    tickers : list[str]
        The run's tickers.

    exogenous_symbols : tuple[str, ...], optional
        The exogenous variables' symbols (ModelingConfig.exogenous_symbols).

    Returns
    -------
    dict[str, str]
        Symbol to format_ticker_name(), one key per ticker and per exogenous
        variable. A symbol whose details have no name is named by the symbol
        itself (see missing_names()).

    Raises
    ------
    ValueError
        If a symbol is both a ticker and an exogenous variable; or if a
        symbol has no details, or details has a symbol that is neither. A
        missing name, or an unknown or missing type code, does not raise: the
        symbol stands in for the name, and "unknown" for the kind (see
        missing_names() and unknown_kinds()).
    """
    both = sorted(set(tickers) & set(exogenous_symbols))
    if both:
        raise ValueError(
            f"Symbols {both} are both tickers and exogenous variables; each "
            "needs one name."
        )
    symbols = list(tickers) + list(exogenous_symbols)
    missing = [s for s in symbols if s not in details]
    extra = sorted(set(details) - set(symbols))
    if missing or extra:
        raise ValueError(
            "Ticker details must cover exactly the run's tickers and exogenous "
            f"variables; missing {missing}, unexpected {extra}."
        )
    names = {}
    for symbol in symbols:
        name, type_code, market = details[symbol]
        if not _non_empty(name):
            name = symbol
        names[symbol] = format_ticker_name(name, type_code, market)
    return names


def ticker_names_yaml(names: dict[str, str]) -> str:
    """
    Render ticker_names.yml: a flat map in block style, keys sorted, one
    line per symbol (long names are not wrapped), UTF-8 characters kept as
    is. Keys (such as I:SPX) and values that YAML would otherwise misread are
    quoted. Pure function.
    """
    return yaml.safe_dump(
        names,
        sort_keys=True,
        default_flow_style=False,
        allow_unicode=True,
        width=float("inf"),
    )


def write_ticker_names(names: dict[str, str], path: str) -> None:
    """
    Write ticker_names.yml (ticker_names_yaml()). Overwrites the file. Its
    folder must exist.
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write(ticker_names_yaml(names))


def verify_ticker_names_file(path: str, names: dict[str, str]) -> None:
    """
    Read back a written ticker_names.yml and check that it parses with a safe
    YAML loader to exactly names, raising ValueError (before anything is
    uploaded) if it does not.
    """
    with open(path, encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if loaded != names:
        raise ValueError(f"{path} does not read back as the ticker names written.")
