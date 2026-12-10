"""
Display names of the tickers, written to ticker_names.yml in each portfolio
optimization date folder (see docs/INTERFACE_CONTRACT.md).

Each name is built from two fields of Massive.com's ticker details
(/v3/reference/tickers/<ticker>, downloaded by
TickerDownloadManager.get_ticker_details()): the asset's name and its type
code, written as "<name> (<type description>)", for example
"Vanguard S&P 500 ETF (Exchange-Traded Fund)" or "NVIDIA Corp (Common Stock)".
The type code
is replaced by a readable description from TYPE_DESCRIPTIONS; a code not in
it fails the run, so an unfamiliar code is never uploaded as is.

The file is a flat map, ticker symbol (uppercase, as everywhere outside
all_forecasts_metadata.yml) to name, with keys sorted. Unlike the metadata
files, it has no computed_at or contract_version keys, which would mix with
the ticker keys.

Everything here is pure except write_ticker_names() and
verify_ticker_names_file(), which write and read one file.
"""

import yaml

# Massive.com ticker type codes (the "type" field of ticker details, listed
# by /v3/reference/tickers/types) and the description shown in a name, each
# spelled out in full. Add a code here when a ticker of a new type joins the
# portfolio; until then, the run fails naming it.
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


def format_ticker_name(name: str, type_code: str) -> str:
    """
    Return the display name "<name> (<type description>)". Pure function.

    Parameters
    ----------
    name : str
        The asset's name from Massive.com, e.g. "Vanguard S&P 500 ETF".
        Surrounding whitespace is removed.

    type_code : str
        Its Massive.com type code, e.g. "ETF" or "CS".

    Returns
    -------
    str
        For example "Vanguard S&P 500 ETF (Exchange-Traded Fund)".

    Raises
    ------
    ValueError
        If name is empty, or type_code is not in TYPE_DESCRIPTIONS.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"The asset name must be a non-empty string, got {name!r}")
    if type_code not in TYPE_DESCRIPTIONS:
        raise ValueError(
            f"Unknown Massive.com ticker type {type_code!r}; add it to "
            "TYPE_DESCRIPTIONS in data/ticker_names.py."
        )
    return f"{name.strip()} ({TYPE_DESCRIPTIONS[type_code]})"


def build_ticker_names(
    details: dict[str, tuple[str | None, str | None]], tickers: list[str]
) -> dict[str, str]:
    """
    Return the display name of every ticker, checking that there is exactly
    one for each. Pure function.

    Parameters
    ----------
    details : dict[str, tuple[str or None, str or None]]
        Ticker symbol to its (name, type code) from Massive.com.

    tickers : list[str]
        The run's tickers.

    Returns
    -------
    dict[str, str]
        Ticker symbol to format_ticker_name(), one key per ticker.

    Raises
    ------
    ValueError
        If a ticker has no details, details has a ticker not in tickers, or
        a name or type code is missing or unknown (naming the ticker).
    """
    missing = [t for t in tickers if t not in details]
    extra = sorted(set(details) - set(tickers))
    if missing or extra:
        raise ValueError(
            f"Ticker details must cover exactly the run's tickers; missing "
            f"{missing}, unexpected {extra}."
        )
    names = {}
    for ticker in tickers:
        name, type_code = details[ticker]
        try:
            names[ticker] = format_ticker_name(name, type_code)
        except ValueError as e:
            raise ValueError(f"Ticker {ticker}: {e}") from e
    return names


def ticker_names_yaml(names: dict[str, str]) -> str:
    """
    Render ticker_names.yml: a flat map in block style, keys sorted, one
    line per ticker (long names are not wrapped), UTF-8 characters kept as
    is. Values that YAML would otherwise misread are quoted. Pure function.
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
