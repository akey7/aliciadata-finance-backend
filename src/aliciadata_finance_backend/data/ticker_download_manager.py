import os
import time
import pandas as pd
from dotenv import load_dotenv
from massive import RESTClient
from aliciadata_finance_backend.data.date_manager import DateManager
from aliciadata_finance_backend.storage.layout import ensure_parent_dir


class TickerDownloadManager:
    """
    Instances of this class manage downloading ticker data from the Massive
    API over a given range of trading days, the tickers' names and types
    (get_ticker_details()), and the daily U.S. Treasury yields, from which
    the risk-free rate is taken (get_treasury_yields()).
    """

    def __init__(self, download_folder_name=".", tickers=None, dm=None):
        """
        Instantiates the tickers this instance will download and
        where the data will be saved.

        Parameters
        ----------
        download_folder_name : str, optional
            The path to the download folder. Defaults to working directory.

        tickers : list[str], optional
            The list of tickers to download. If left as none, will download
            the tickers given below.

        dm : DateManager, optional
            Supplies "today", which names the cache file and ends the
            download range. Defaults to a DateManager for the current date;
            a backfill passes one with a fixed date (see DateManager).
        """
        load_dotenv(override=True)
        massive_api_key = os.getenv("MASSIVE_API_KEY")
        self.massive_client = RESTClient(massive_api_key)
        self.dm = dm if dm is not None else DateManager()
        self.download_folder_name = download_folder_name
        if not tickers:
            self.tickers = [
                "XBI",
                "QQQ",
                "XLE",
                "VOO",
                "NVDA",
                "VXUS",
                "GLD",
                "IBIT",
                "FXE",
                "ETHA",
            ]
        else:
            self.tickers = tickers

    def download_tickers(self, tickers, date_from, date_to, delay=0):
        """
        Gets ticker data from Massive.com between the given dates, inclusive
        of the ending date.

        Parameters
        ----------
        tickers : List[str]
            List of valid ticker symbols (like AAPL)

        date_from : str
            String representation of the start date in YYYY-MM-DD format.

        date_to : str
            String representation of the end date in YYYY-MM-DD format.

        delay: int, optional
            Seconds to wait between successive API calls for the tickers.
            If not specifed defaults to no delay.

        Returns
        -------
        pd.DataFrame
            DataFrame of ticker data in long format.
        """
        rows = []
        for ticker in tickers:
            for a in self.massive_client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="day",
                from_=date_from,
                to=date_to,
                adjusted="true",
            ):
                rows.append(
                    {
                        "timestamp": a.timestamp,
                        "ticker": ticker,
                        "open": a.open,
                        "high": a.high,
                        "low": a.low,
                        "close": a.close,
                        "volume": a.volume,
                        "vwap": a.vwap,
                        "transactions": a.transactions,
                    }
                )
            if delay > 0:
                print(f"{ticker}. Acquired {len(rows)} so far. Sleeping {delay} seconds...")
                time.sleep(delay)
            else:
                print(f"{ticker}. Acquired {len(rows)} so far.")
        df = pd.DataFrame(rows)
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms").dt.tz_localize(None)
        df["datetime"] = df["datetime"].apply(
            lambda x: pd.Timestamp(x).replace(hour=23, minute=59, second=59)
        )
        return df.set_index("datetime").drop(columns="timestamp").sort_index()

    def get_latest_tickers(
        self, days_in_past: int = 40, use_cache: bool = True
    ) -> tuple[pd.DataFrame, str | pd.Timestamp, str | pd.Timestamp]:
        """
        Retrieve the latest tickers, ending on the business day before today.

        Downloads are cached in the download folder in a file named
        "Tickers YYYY-MM-DD.csv" using today's date. A cache file from an
        earlier day is never reused, because its data would end before the
        most recent trading day. The download folder (and any missing
        parent folders) is created when the cache file is written, if it does
        not exist yet.

        Parameters
        ----------
        days_in_past : int
            The number of days in past to retrieve. Defaults to 40
            (2 business months.)

        use_cache : bool
            If True and today's cache file already exists, does not call the
            API and reads that file instead. If today's cache file does not
            exist, downloads new data (and writes today's cache file). If
            False, always downloads new data and overwrites today's cache file.

        Returns
        -------
        Tuple[pd.DataFrame, str | pd.Timestamp, str | pd.Timestamp]
            Returns the latest dataframe, start date, and end date. The dates
            are strings when read from the cache and pd.Timestamps when
            downloaded.
        """
        long_df_filename = os.path.join(
            self.download_folder_name, f"Tickers {self.dm.get_today_date()}.csv"
        )
        return self._latest(self.tickers, long_df_filename, days_in_past, use_cache)

    def get_latest_exogenous(
        self,
        symbols: list[str],
        folder_name: str,
        days_in_past: int = 40,
        use_cache: bool = True,
    ) -> tuple[pd.DataFrame, str | pd.Timestamp, str | pd.Timestamp]:
        """
        Retrieve the latest daily values of the exogenous variables (such as
        the S&P 500 index, I:SPX), over the same range as get_latest_tickers()
        for the same days_in_past, ending on the business day before today.

        They are cached apart from the tickers being modeled, in folder_name
        (normally input/exogenous/), in a file named
        "Exogenous YYYY-MM-DD.csv" using today's date (see DateManager's
        today), in the same long format as the tickers' cache: one row per
        symbol and session, with the symbol in the "ticker" column and its
        value in "close". Each symbol is one call to Massive.com's daily
        aggregates, the same endpoint as the tickers, which returns the whole
        range at once; indices are requested by their symbol (e.g. I:SPX).
        The download is printed per symbol, like the tickers'.

        Parameters
        ----------
        symbols : list[str]
            The exogenous variables' symbols (ModelingConfig.exogenous_symbols).

        folder_name : str
            Folder of the cache file. Created when the file is written.

        days_in_past : int
            The number of business days in the past to retrieve.

        use_cache : bool
            As for get_latest_tickers(): read today's cache file if it exists,
            otherwise download and write it; if False, always download.

        Returns
        -------
        Tuple[pd.DataFrame, str | pd.Timestamp, str | pd.Timestamp]
            The values in long format, and the start and end dates, as
            returned by get_latest_tickers().
        """
        filename = os.path.join(
            folder_name, f"Exogenous {self.dm.get_today_date()}.csv"
        )
        return self._latest(list(symbols), filename, days_in_past, use_cache)

    # Columns of the ticker details cache (see get_ticker_details()).
    TICKER_DETAILS_COLUMNS = ["ticker", "name", "type", "market"]

    def download_ticker_details(self, symbols: list[str]) -> pd.DataFrame:
        """
        Gets each symbol's name, type code, and market from Massive.com's
        ticker details (/v3/reference/tickers/<symbol>), one call per symbol,
        as it is today (no point-in-time date is requested). Works for
        tickers and for indices (e.g. I:SPX), which have no type code.

        Parameters
        ----------
        symbols : list[str]
            Ticker or index symbols.

        Returns
        -------
        pd.DataFrame
            One row per symbol, in the given order, with columns "ticker"
            (the symbol), "name", "type" (Massive.com's type code, such as
            "ETF" or "CS"), and "market" (such as "stocks" or "indices"). A
            field Massive.com leaves out is an empty string.
        """
        rows = []
        for symbol in symbols:
            details = self.massive_client.get_ticker_details(symbol)
            rows.append(
                {
                    "ticker": symbol,
                    "name": details.name or "",
                    "type": details.type or "",
                    "market": details.market or "",
                }
            )
            print(
                f"{symbol} details: {details.name!r}, type {details.type!r}, "
                f"market {details.market!r}."
            )
        return pd.DataFrame(rows, columns=self.TICKER_DETAILS_COLUMNS)

    def get_ticker_details(
        self,
        folder_name: str,
        symbols: list[str] | None = None,
        use_cache: bool = True,
    ) -> dict[str, tuple[str, str, str]]:
        """
        Retrieve the name, type code, and market of each symbol (see
        download_ticker_details()), for ticker_names.yml.

        They are cached in folder_name (normally input/ticker_information/),
        in a file named "Ticker details YYYY-MM-DD.csv" using today's date
        (see DateManager's today), like the price downloads. The cache holds
        Massive.com's fields as returned, not the formatted names, so a
        change to the formatting needs no new download. A cache file without
        every column of TICKER_DETAILS_COLUMNS (one written before the market
        was recorded) is not used. The folder is created when the file is
        written.

        Parameters
        ----------
        folder_name : str
            Folder of the cache file.

        symbols : list[str], optional
            The symbols to download: the tickers and the exogenous variables.
            Defaults to self.tickers.

        use_cache : bool
            If True and today's cache file exists, read it instead of calling
            the API; otherwise download and write it.

        Returns
        -------
        dict[str, tuple[str, str, str]]
            Symbol to (name, type code, market), for every symbol in the file
            read or downloaded. The cache can lack a symbol added since it
            was written; the caller checks.
        """
        symbols = list(self.tickers) if symbols is None else list(symbols)
        filename = os.path.join(
            folder_name, f"Ticker details {self.dm.get_today_date()}.csv"
        )
        df = None
        if use_cache and os.path.exists(filename):
            # Read every field as text, so that a name such as "NA" or
            # "None" is not turned into a missing value.
            cached = pd.read_csv(filename, dtype=str, keep_default_na=False)
            if all(c in cached.columns for c in self.TICKER_DETAILS_COLUMNS):
                df = cached
        if df is None:
            df = self.download_ticker_details(symbols)
            df.to_csv(ensure_parent_dir(filename), index=False)
        return {
            symbol: (name, type_code, market)
            for symbol, name, type_code, market in zip(
                df["ticker"], df["name"], df["type"], df["market"]
            )
        }

    # Maturities of Massive.com's treasury yields (/fed/v1/treasury-yields),
    # the columns of the treasury yields cache (see get_treasury_yields()).
    TREASURY_YIELD_COLUMNS = [
        "yield_1_month",
        "yield_3_month",
        "yield_6_month",
        "yield_1_year",
        "yield_2_year",
        "yield_3_year",
        "yield_5_year",
        "yield_7_year",
        "yield_10_year",
        "yield_20_year",
        "yield_30_year",
    ]

    def download_treasury_yields(self, date_from: str, date_to: str) -> pd.DataFrame:
        """
        Gets the daily U.S. Treasury yields from Massive.com
        (/fed/v1/treasury-yields, RESTClient.list_treasury_yields()) dated
        from date_from to date_to, inclusive. The client follows the pages
        itself.

        A day with no published yields has no row: weekends, bond-market
        holidays, and recent days not yet published (Massive.com answers a
        request for those with no results, not an error).

        Parameters
        ----------
        date_from, date_to : str
            The first and last observation dates, YYYY-MM-DD.

        Returns
        -------
        pd.DataFrame
            A DatetimeIndex named "date" (the observation date), sorted
            ascending, and one float column per name in
            TREASURY_YIELD_COLUMNS, holding the annualized yield in percent
            (4.38 means 4.38 % per year); NaN where Massive.com gives none.
            Empty if Massive.com returned no rows.
        """
        rows = [
            {"date": y.date, **{c: getattr(y, c) for c in self.TREASURY_YIELD_COLUMNS}}
            for y in self.massive_client.list_treasury_yields(
                date_gte=date_from, date_lte=date_to, limit=50000
            )
        ]
        df = pd.DataFrame(rows, columns=["date"] + self.TREASURY_YIELD_COLUMNS)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index().astype(float)
        print(
            f"Treasury yields: {len(df)} day(s) from {date_from} to {date_to} "
            "downloaded."
        )
        return df

    def get_treasury_yields(
        self, folder_name: str, date_from: str, use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Retrieve the daily U.S. Treasury yields from date_from until today
        (see DateManager's today), as download_treasury_yields() returns
        them; the risk-free rate is taken from them.

        They are cached in folder_name (normally input/), in a file named
        "Treasury Yields YYYY-MM-DD.csv" using today's date, like the price
        downloads. A cache file without every column of
        TREASURY_YIELD_COLUMNS is not used. An empty download is not
        cached. The cache may start later than date_from (written by a run
        that needed less history); the caller checks. The folder is created
        when the file is written.

        Parameters
        ----------
        folder_name : str
            Folder of the cache file.

        date_from : str
            The first observation date to download, YYYY-MM-DD.

        use_cache : bool
            If True and today's cache file exists, read it instead of calling
            the API; otherwise download and write it.

        Returns
        -------
        pd.DataFrame
            As returned by download_treasury_yields().
        """
        today = self.dm.get_today_date()
        filename = os.path.join(folder_name, f"Treasury Yields {today}.csv")
        if use_cache and os.path.exists(filename):
            cached = pd.read_csv(filename, index_col="date", parse_dates=True)
            if all(c in cached.columns for c in self.TREASURY_YIELD_COLUMNS):
                return cached
        df = self.download_treasury_yields(date_from, today)
        if not df.empty:
            df.to_csv(ensure_parent_dir(filename))
        return df

    def _latest(
        self, symbols: list[str], filename: str, days_in_past: int, use_cache: bool
    ) -> tuple[pd.DataFrame, str | pd.Timestamp, str | pd.Timestamp]:
        """
        Read today's cache file of these symbols, or download them over the
        days_in_past business days ending before today and write it (see
        get_latest_tickers() for the rules).
        """
        if use_cache and os.path.exists(filename):
            df = pd.read_csv(filename)
            start_date = df["datetime"].min()
            end_date = df["datetime"].max()
            return df, start_date, end_date
        date_from = self.dm.past_business_day(
            pd.Timestamp(self.dm.get_today_date()), days_in_past
        )
        date_to = self.dm.past_business_day(
            pd.Timestamp(self.dm.get_today_date()), 1
        ).replace(hour=23, minute=59, second=59)
        long_df = self.download_tickers(symbols, date_from=date_from, date_to=date_to)
        long_df.to_csv(ensure_parent_dir(filename), index=True)
        return long_df, date_from, date_to
