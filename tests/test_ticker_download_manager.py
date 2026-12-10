"""
Unit tests for the download cache in
aliciadata_finance_backend.data.ticker_download_manager.

In-memory only. The manager is built without its constructor (so no API
client is created), the Massive.com download is replaced by a fake, and files
are written only under pytest's tmp_path, so the real input/ folder and the
network are never touched.
"""

import os

import pandas as pd

from conftest import make_long_prices
from aliciadata_finance_backend.data.ticker_download_manager import (
    TickerDownloadManager,
)

TODAY = "2026-10-14"


class FakeDateManager:
    def get_today_date(self) -> str:
        return TODAY

    def past_business_day(self, date: pd.Timestamp, n: int) -> pd.Timestamp:
        return date - pd.Timedelta(days=n)


def make_manager(download_folder_name: str) -> tuple[TickerDownloadManager, dict]:
    """A manager with a fake date manager and download; calls counts downloads."""
    calls = {"count": 0}
    tdm = TickerDownloadManager.__new__(TickerDownloadManager)
    tdm.dm = FakeDateManager()
    tdm.download_folder_name = download_folder_name
    tdm.tickers = ["XBI", "QQQ"]

    def fake_download_tickers(tickers, date_from, date_to, delay=10):
        calls["count"] += 1
        return make_long_prices(tickers=tickers, n_sessions=5).set_index("datetime")

    tdm.download_tickers = fake_download_tickers
    return tdm, calls


def test_get_latest_tickers_creates_missing_download_folder(tmp_path):
    # A fresh checkout has neither input/ nor input/annual/.
    folder = str(tmp_path / "input" / "annual")
    tdm, calls = make_manager(folder)
    long_df, _, _ = tdm.get_latest_tickers(days_in_past=5)
    cache_path = os.path.join(folder, f"Tickers {TODAY}.csv")
    assert calls["count"] == 1
    assert os.path.isfile(cache_path)
    assert len(pd.read_csv(cache_path)) == len(long_df)


def test_get_latest_tickers_reads_cache_written_into_new_folder(tmp_path):
    folder = str(tmp_path / "input" / "annual")
    tdm, calls = make_manager(folder)
    tdm.get_latest_tickers(days_in_past=5)
    cached_df, _, _ = tdm.get_latest_tickers(days_in_past=5)
    assert calls["count"] == 1
    assert set(cached_df["ticker"]) == {"XBI", "QQQ"}


# Exogenous variables


def make_manager_recording_symbols(folder: str):
    tdm, calls = make_manager(folder)
    calls["symbols"] = []
    download = tdm.download_tickers

    def recording_download(tickers, date_from, date_to, delay=10):
        calls["symbols"].append(list(tickers))
        return download(tickers, date_from, date_to, delay)

    tdm.download_tickers = recording_download
    return tdm, calls


def test_exogenous_values_are_cached_apart_from_the_tickers(tmp_path):
    tickers_folder = str(tmp_path / "input" / "annual")
    exogenous_folder = str(tmp_path / "input" / "exogenous")
    tdm, calls = make_manager_recording_symbols(tickers_folder)
    tdm.get_latest_tickers(days_in_past=5)
    long_df, _, _ = tdm.get_latest_exogenous(
        ["I:SPX"], exogenous_folder, days_in_past=5
    )
    assert calls["symbols"] == [["XBI", "QQQ"], ["I:SPX"]]
    assert set(long_df["ticker"]) == {"I:SPX"}
    assert os.listdir(exogenous_folder) == [f"Exogenous {TODAY}.csv"]
    assert os.listdir(tickers_folder) == [f"Tickers {TODAY}.csv"]
    cached_tickers = pd.read_csv(os.path.join(tickers_folder, f"Tickers {TODAY}.csv"))
    assert "I:SPX" not in set(cached_tickers["ticker"])


def test_exogenous_cache_is_read_back_without_a_download(tmp_path):
    folder = str(tmp_path / "input" / "exogenous")
    tdm, calls = make_manager(str(tmp_path / "input" / "annual"))
    tdm.get_latest_exogenous(["I:SPX"], folder, days_in_past=5)
    cached, _, _ = tdm.get_latest_exogenous(["I:SPX"], folder, days_in_past=5)
    assert calls["count"] == 1
    assert set(cached["ticker"]) == {"I:SPX"}


def test_exogenous_download_without_the_cache_overwrites_it(tmp_path):
    folder = str(tmp_path / "input" / "exogenous")
    tdm, calls = make_manager(str(tmp_path / "input" / "annual"))
    tdm.get_latest_exogenous(["I:SPX"], folder, days_in_past=5)
    tdm.get_latest_exogenous(["I:SPX"], folder, days_in_past=5, use_cache=False)
    assert calls["count"] == 2


# Ticker details (names, types, and markets)


def make_manager_with_details(
    folder: str, details: dict[str, tuple[str, str, str]]
):
    """A manager whose ticker details download returns details; records calls."""
    tdm, calls = make_manager(folder)
    calls["details"] = []

    def fake_download_ticker_details(symbols):
        calls["details"].append(list(symbols))
        return pd.DataFrame(
            [
                {"ticker": s, "name": details[s][0], "type": details[s][1], "market": details[s][2]}
                for s in symbols
            ],
            columns=TickerDownloadManager.TICKER_DETAILS_COLUMNS,
        )

    tdm.download_ticker_details = fake_download_ticker_details
    return tdm, calls


DETAILS = {
    "XBI": ("SPDR S&P Biotech ETF", "ETF", "stocks"),
    "QQQ": ("NA", "ETF", "stocks"),
    "I:SPX": ("Standard & Poor's 500", "", "indices"),
}
SYMBOLS = ["XBI", "QQQ", "I:SPX"]


def test_get_ticker_details_downloads_and_caches_in_a_new_folder(tmp_path):
    folder = str(tmp_path / "input" / "ticker_information")
    tdm, calls = make_manager_with_details(folder, DETAILS)
    details = tdm.get_ticker_details(folder, SYMBOLS)
    assert details == DETAILS
    assert calls["details"] == [SYMBOLS]
    assert os.path.isfile(os.path.join(folder, f"Ticker details {TODAY}.csv"))


def test_get_ticker_details_defaults_to_the_tickers(tmp_path):
    folder = str(tmp_path / "input" / "ticker_information")
    tdm, calls = make_manager_with_details(folder, DETAILS)
    tdm.get_ticker_details(folder)
    assert calls["details"] == [["XBI", "QQQ"]]


def test_get_ticker_details_reads_todays_cache_as_text(tmp_path):
    # A name such as "NA", and an empty type, must come back as text.
    folder = str(tmp_path / "input" / "ticker_information")
    tdm, calls = make_manager_with_details(folder, DETAILS)
    tdm.get_ticker_details(folder, SYMBOLS)
    assert tdm.get_ticker_details(folder, SYMBOLS) == DETAILS
    assert len(calls["details"]) == 1


def test_get_ticker_details_without_cache_downloads_again(tmp_path):
    folder = str(tmp_path / "input" / "ticker_information")
    tdm, calls = make_manager_with_details(folder, DETAILS)
    tdm.get_ticker_details(folder, SYMBOLS)
    tdm.get_ticker_details(folder, SYMBOLS, use_cache=False)
    assert len(calls["details"]) == 2


def test_get_ticker_details_ignores_a_cache_without_the_market(tmp_path):
    # Today's cache written before the market was recorded.
    folder = tmp_path / "input" / "ticker_information"
    folder.mkdir(parents=True)
    pd.DataFrame(
        [{"ticker": "XBI", "name": "SPDR S&P Biotech ETF", "type": "ETF"}]
    ).to_csv(folder / f"Ticker details {TODAY}.csv", index=False)
    tdm, calls = make_manager_with_details(str(folder), DETAILS)
    assert tdm.get_ticker_details(str(folder), SYMBOLS) == DETAILS
    assert calls["details"] == [SYMBOLS]


class FakeDetails:
    def __init__(self, name, type_, market):
        self.name = name
        self.type = type_
        self.market = market


class FakeMassiveClient:
    def __init__(self, details: dict):
        self.details = details
        self.requested: list[str] = []

    def get_ticker_details(self, ticker):
        self.requested.append(ticker)
        return self.details[ticker]


def test_download_ticker_details_keeps_name_type_and_market_per_symbol():
    tdm = TickerDownloadManager.__new__(TickerDownloadManager)
    tdm.massive_client = FakeMassiveClient(
        {
            "VOO": FakeDetails("Vanguard S&P 500 ETF", "ETF", "stocks"),
            "I:SPX": FakeDetails("Standard & Poor's 500", None, "indices"),
            "NVDA": FakeDetails(None, None, None),
        }
    )
    df = tdm.download_ticker_details(["VOO", "I:SPX", "NVDA"])
    assert tdm.massive_client.requested == ["VOO", "I:SPX", "NVDA"]
    assert df.to_dict("records") == [
        {"ticker": "VOO", "name": "Vanguard S&P 500 ETF", "type": "ETF", "market": "stocks"},
        {"ticker": "I:SPX", "name": "Standard & Poor's 500", "type": "", "market": "indices"},
        {"ticker": "NVDA", "name": "", "type": "", "market": ""},
    ]
