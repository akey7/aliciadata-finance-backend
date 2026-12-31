# System Design

This document describes the system design of the backend.

Also of interest to an engineering audience is the [INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md) file, which describes the contract of data transmission from the backend to the frontend.

## Deployment

```text
 [backend VPS, Hetzner]                       [frontend VPS, Hetzner]
   cron, after each trading day's close         Caddy (reverse proxy)
     └─ backend container    ── S3 uploads ──►  Garage (S3-compatible storage)
        (this repository's                        ▲ reads
         Dockerfile)                            frontend Gradio app

 Every container on both VPSs is built and installed with Ansible.
```

- The results are stored in a self-hosted, S3-compatible object store, [Garage](https://garagehq.deuxfleurs.fr/), on a virtual private server (VPS) hosted by Hetzner. Three services run on that VPS, each in its own Docker container: Garage, the frontend Gradio app, and a Caddy reverse proxy. The frontend's deployment is documented in the frontend repository.
- **This backend runs on a separate Hetzner VPS**, in a Docker container built from the `Dockerfile` at the root of this repository (see "Running in Docker" in [INSTALLATION_AND_EXECUTION.md](INSTALLATION_AND_EXECUTION.md#running-in-docker)). Like the frontend's containers, it is built and installed onto its VPS with Ansible.
- **cron runs it unattended**, once per trading day after the market closes, for the most recent trading day: the container's default command, the normal run, which uploads that day's results. Past dates are filled in only by running `--past-days` by hand (see "Backfilling past dates" in [INSTALLATION_AND_EXECUTION.md](INSTALLATION_AND_EXECUTION.md#backfilling-past-dates)).
- The backend reaches Garage over the network, through Garage's S3 API, as for any S3 service, and needs network access to Massive.com for its data (prices, ticker details, and treasury yields). For development, it can also be run directly on a local machine with `uv`.
- Keeping the backend on its own VPS separates the daily computation, which can use several processes and a few hundred MiB per process (see "Peak memory" in [INSTALLATION_AND_EXECUTION.md](INSTALLATION_AND_EXECUTION.md#peak-memory)), from the services the dashboard's users reach. For a proof-of-concept project, two small VPSs keep deployment simple and hosting costs low and predictable.
- **Because the run is unattended, a change reaches the production bucket on the first scheduled run after the image with that change is installed**, without anyone watching it. Check changes against the dev folders first.

**The image.** The `Dockerfile` builds on the official Python image, pinned to the patch version in `.python-version`, and adds `uv` at a pinned version. It installs the production dependencies exactly as locked in `uv.lock` (`uv sync --locked --no-dev`), first on their own so that layer is reused until they change, then the project itself. The container runs as an unprivileged user, and its default command is the normal daily run, `uv run --locked --no-dev python ./scripts/run_optimization_and_time_series.py`. Before running, `uv run` checks the environment against `uv.lock` with the same options, so the container always uses the configured production dependencies, installing anything missing from the network rather than running without it. `.dockerignore` keeps `.env`, `input/`, `output/`, and development files out of the image, so settings and secrets are passed to the container at run time.

## How the backend works

One run of `scripts/run_optimization_and_time_series.py` downloads prices, then follows two paths, the time series forecasts and the portfolio optimization with its backtest, and finally uploads their results. The first diagram shows which module owns each part of a run; the second shows which files each step reads and writes, and the functions that write them.

## From data sources to upload

```text
 legend: [external]   module.py   ─► data flow
         module paths are relative to src/aliciadata_finance_backend/

 scripts/run_optimization_and_time_series.py      entry point
   ├─ config.py ◄── config/modeling_and_optimization.yml
   ├─ backfill.py                                 --past-days: one run per date, oldest first
   ├─ run_progress.py                             stage times and solver retries, printed after the run
   ├─ failure_report.py                           why a run failed, printed last and put in the backfill log
   ├─ memory_usage.py                             peak memory, printed after the run
   └─ pipeline.py                                 runs the steps below
        │
 [Massive.com API] ──► 1. PRICES, EXOGENOUS VARIABLES, AND TICKER NAMES
                         data/ticker_download_manager.py   download; tickers cached in input/annual/,
                                                           exogenous variables in input/exogenous/,
                                                           ticker details in input/ticker_information/,
                                                           treasury yields in input/ (used in steps 2 and 3)
                         data/date_manager.py              NYSE trading calendar
                         data/prices.py                    wide price table, cut off at the as-of date, recent sessions,
                                                           exogenous gaps, treasury yields as regressors
                         pipeline.py, load_risk_free_history()
                                                           treasury yields, loaded once from treasury_yields_first_date()
                         pipeline.py, load_exogenous()     exogenous values (index aggregates and treasury yields)
                                                           checked against the forecasts' sessions
                         pipeline.py, load_ticker_names()  names built and checked (data/ticker_names.py), .yml writer
        │
        ├────────────────────────────────┐   (run in order: 2, then 3)
        ▼                                ▼
 2. TIME SERIES                     3. OPTIMIZATION
 forecasting/ticker_predict.py      optimization/problem.py
   walk-forward windows,              PortfolioProblem: estimates, constraints,
   worker pool                        portfolio_stats(), feasible sampler
 forecasting/arima_models.py        optimization/portfolio.py
   ARIMA fits, order by BIC           optimizers, risk-free rate (yield_3_month) before a date,
                                      from step 1's treasury yields
 forecasting/arimax_models.py       optimization/workflow.py
   one ARIMAX model per exogenous     full optimization run, invariant checks,
   variable: transformed, lagged      .h5 and .yml writers, file cross-check
   regressor, fits, order by BIC
 forecasting/metrics.py             optimization/backtest.py
   accuracy vs. naive (each ARIMAX    walk-forward max Sharpe vs. equal weight,
   model also vs. ARIMA), .yml        invariant checks, .csv and .yml writers,
   writer; forecast_skill_table(),    cross-checks of its files with the
   .csv writer, read-back check       optimization's files
        │                                │
        └────────────────┬───────────────┘
                         ▼
 4. UPLOAD   only if 2 and 3 both succeeded; skipped with --no-upload
    storage/layout.py        dated local paths and bucket keys
    storage/s3_uploader.py   uploads to the S3 bucket
                         │
                         ▼
             [Garage S3 bucket on the VPS]   (files in the next diagram)
```

- The two paths run one after the other in a single process. Within the time series path, the ARIMA and ARIMAX fits for every ticker and day run at the same time in one pool of worker processes (`--workers`). Each ARIMAX model (one per exogenous variable) fits four candidate orders per window to ARIMA's three, so the time series path takes roughly 1 + 4/3 times as long per ARIMAX model as with ARIMA alone (about five times as long with three ARIMAX models).
- The ARIMA window and the number of scored forecast days, and the optimization's weight cap, plot array lengths, and random seed come from the configuration file (see "Model settings" in [INSTALLATION_AND_EXECUTION.md](INSTALLATION_AND_EXECUTION.md#model-settings)). The optimization uses the backtest's training window length.
- The optimization has one definition, `PortfolioProblem` in `optimization/problem.py`. Its constraint set is used by every optimizer and by the random portfolios, and its `portfolio_stats()` computes every return, volatility, and Sharpe ratio that is uploaded, so the plot cannot drift from the optimization. `workflow.py` checks the invariants (see its `check_optimization_invariants()`) before the files are written, then reads both written files back and checks that they agree.
- The backtest (`optimization/backtest.py`) replays past rebalance dates. It passes each `PortfolioProblem` only the closes up to that date, and uses the same optimizer and constraints as the live run, so it evaluates the method the dashboard shows. Its training window, rebalance interval, and scored days come from the configuration file; its scored days are set independently of the forecasts', so the two evaluations can cover different periods ending on the same as-of date. It needs complete prices: a missing close or NYSE session stops the run. Its metadata also records the live optimization as `final_optimization`, without solving it again, and `verify_final_optimization()` checks that record against both optimization files. The last rebalance is one holding period older than the live portfolio, so it differs from it.
- The full names of the tickers and the exogenous variables (`ticker_names.yml`) come from Massive.com's ticker details, fetched in step 1 so that a failure stops the run before the long steps. Each name is the asset's name and a description of its type code, or, for an index, which has no type code, its market as Massive.com gives it (`data/ticker_names.py`). A missing name is replaced by the symbol, and an unknown type code, or neither a type nor a market, gives `(unknown)`; each prints a warning in the run's output instead of failing the run.
- The risk-free rate is Massive.com's 3-month constant-maturity Treasury yield (`yield_3_month`, `/fed/v1/treasury-yields`), annualized in percent; every optimization, live and at each rebalance, uses the last value dated before its date (`portfolio.risk_free_rate_before()`). The yields are downloaded once per run date, from a margin before the earlier of the backtest's first rebalance and the forecasts' first session (`pipeline.treasury_yields_first_date()`), by `TickerDownloadManager.get_treasury_yields()` (through `pipeline.load_risk_free_history()`), and all maturities are cached. A run loads them once, in step 1, and uses them both for the risk-free rate and for any exogenous variable that is a Treasury yield (such as `yield_3_month`, whose daily change is the regressor of one ARIMAX model). Yields are published with a lag, so a run on a session's evening may use an older yield than a later re-run of that date.
- Nothing is uploaded unless every step succeeds, including those checks.

## Files read and written

```text
 legend: ◄── written by    [n] upload order    <as-of> = last trading day in the data

 READS
   config/modeling_and_optimization.yml     load_config()
   input/annual/Tickers YYYY-MM-DD.csv      price cache, reused for the run date
   input/exogenous/Exogenous YYYY-MM-DD.csv   exogenous variables' cache (e.g. I:SPX), reused for the run date
   input/ticker_information/Ticker details YYYY-MM-DD.csv   names, type codes, markets, reused for the run date
   input/Treasury Yields YYYY-MM-DD.csv     treasury yields cache (risk-free rate), reused for the run date
        │
        ▼
 WRITES (local)                                                         UPLOAD
   output/time_series/<as-of>/
     ├── all_forecasts.csv                    ◄── load_or_train_forecasts()      [1]
     │     (ARIMA and every ARIMAX model; reused if it matches the data,
     │      has every model's columns, and its saved settings match,
     │      unless --retrain-arima)
     ├── all_forecasts_settings.yml           ◄── load_or_train_forecasts()      (local only)
     │     (forecast_cache_settings(): training window, candidate orders,
     │      exogenous variables and model keys; deleted before training,
     │      written after)
     ├── all_forecasts_metadata.yml           ◄── write_forecast_metadata()      [2]
     └── forecast_skill.csv                   ◄── write_forecast_skill()         [3]
   output/portfolio_optimization/<as-of>/
     ├── portfolio_optimization_plot_data.h5  ◄── write_plot_data_h5()           [4]
     ├── portfolio_backtest_daily.csv         ◄── write_backtest_daily()         [5]
     ├── portfolio_backtest_metadata.yml      ◄── write_backtest_metadata()      [6]
     ├── ticker_names.yml                     ◄── write_ticker_names()           [7]
     └── optimization_metadata.yml            ◄── write_optimization_metadata()  [8]
                                                  (uploaded last: marks the date complete)
        │
        ▼
 UPLOAD   S3Uploader.upload_file(), to the bucket named by S3_BUCKET_NAME
   output/time_series/<as-of>/*  (except all_forecasts_settings.yml)
       ─►  <S3_TIME_SERIES_FOLDER>/<as-of>/*
   output/portfolio_optimization/<as-of>/*
       ─►  <S3_PORTFOLIO_OPTIMIZATION_FOLDER>/<as-of>/*
```

The local folders mirror the bucket keys (`storage/layout.py` builds both), so each local date folder maps to the same date folder in the bucket. `INTERFACE_CONTRACT.md` describes what each uploaded file contains.

## Project structure

The repository separates code that you **run** from code that you **import**:

```
aliciadata-finance-backend/
├── Dockerfile                    # Image that runs the backend on the VPS
├── .dockerignore                 # Keeps .env, input/, output/, and dev files out of the image
├── pyproject.toml                # Dependencies, Python version, build config
├── uv.lock                       # Exact resolved dependency versions
├── config/
│   └── modeling_and_optimization.yml  # Model settings (checked in)
├── docs/                         # Documentation, including the interface contract
├── scripts/                      # RUN these: entry points that wire the library together
│   ├── run_optimization_and_time_series.py
│   └── ticker_download_to_csv.py
├── src/aliciadata_finance_backend/ # IMPORT these: reusable library code, no entry points
│   ├── backfill.py               # --past-days: one download, the checks, the per-date loop and log
│   ├── config.py                 # Loads and validates the model settings file
│   ├── failure_report.py         # Why a run failed: stage, location, values, traceback, without secrets
│   ├── memory_usage.py           # Peak memory of a run, printed by the entry script
│   ├── run_progress.py           # The current stage of a run, stage times, and solver retries
│   ├── pipeline.py               # One full run: prices → ARIMA and ARIMAX → metrics → optimization → backtest → uploads
│   ├── data/                     # Market data download, caching, price reshaping, and date logic
│   ├── optimization/             # Portfolio optimization math and its backtest
│   ├── forecasting/              # ARIMA and ARIMAX models and the walk-forward training workflow
│   └── storage/                  # Output/bucket key layout and S3 uploads
├── tests/                        # Tests (use mocks and temporary directories only)
├── input/                        # Cached market data (not committed)
└── output/                       # Results of runs (not committed)
```

Scripts contain argument handling and orchestration: they decide *what* to run. The package contains the computation and I/O helpers: it knows *how*. Scripts import from the package (for example, `from aliciadata_finance_backend.pipeline import run_pipeline`), and the package never imports from `scripts/`. This keeps the quantitative code importable and testable without triggering a download or an upload.

### Data folders

The backend uses the following folders. You don't need to create them: the scripts create each one (and any missing parent folders) the first time they write to it. Their content is not committed to GitHub.

1. `input/`: Holds the daily U.S. Treasury yields from Massive.com (one file per run date, `Treasury Yields YYYY-MM-DD.csv`, every maturity), from whose `yield_3_month` column every optimization takes its risk-free rate. They reach back to shortly before the backtest's first rebalance, the earliest optimization date; a cached file that does not reach that far (for example, one written before the backtest grew) is downloaded again automatically. Older `Risk Free Rate History YYYY-MM-DD.csv` files (FRED's `DTB3`, before contract v57) and `Risk Free Rate YYYY-MM-DD.json` files are no longer used and can be deleted.

2. `input/annual/`: Holds the cached price downloads (one file per run date), long enough for the optimization, the ARIMA forecasts, and the backtest. ARIMA uses the last training window plus its scored forecast days, the portfolio backtest its own training window plus its own scored days, and the optimization the last of the backtest's training windows (see "Model settings" in [INSTALLATION_AND_EXECUTION.md](INSTALLATION_AND_EXECUTION.md#model-settings) for where those lengths are set). A cached file that is too short, for example one written before the ARIMA window grew, is downloaded again automatically.

3. `input/exogenous/`: Holds the cached downloads of the exogenous variables (one file per run date, `Exogenous YYYY-MM-DD.csv`): the regressors of the ARIMAX forecasts from Massive.com's daily aggregates, such as the S&P 500 index (`I:SPX`) and the VIX (`I:VIX`), listed under `exogenous_variables` in `config/modeling_and_optimization.yml`. A Treasury yield regressor (such as `yield_3_month`) is not stored here: it comes from the Treasury yields file in `input/`. They are downloaded with the tickers, over the same range, but kept apart from the tickers being modeled, in the same long format (the symbol in the `ticker` column, its value in `close`). Like the prices, they are cut off at a run's as-of date. A cached file that lacks a configured variable, or starts after the sessions the forecasts use, is downloaded again automatically; a session missing inside the range is reported, and a variable with no value at all fails the run.

4. `input/ticker_information/`: Holds the cached ticker details (one file per run date, `Ticker details YYYY-MM-DD.csv`): the name, type code, and market of each ticker and exogenous variable as Massive.com returns them, from which `ticker_names.yml` is built. A cached file that lacks one of them, or has no market column, is downloaded again automatically.

5. `output/`: Holds the results of runs, in one folder per data as-of date (the last NYSE trading day in the run's data). Subfolders are created automatically. The layout mirrors the frontend buckets, where each file's key is its path below `output/<kind>/`:

   ```
   output/portfolio_optimization/YYYY-MM-DD/optimization_metadata.yml
   output/portfolio_optimization/YYYY-MM-DD/portfolio_optimization_plot_data.h5
   output/portfolio_optimization/YYYY-MM-DD/portfolio_backtest_daily.csv
   output/portfolio_optimization/YYYY-MM-DD/portfolio_backtest_metadata.yml
   output/portfolio_optimization/YYYY-MM-DD/ticker_names.yml
   output/time_series/YYYY-MM-DD/all_forecasts.csv
   output/time_series/YYYY-MM-DD/all_forecasts_metadata.yml
   output/time_series/YYYY-MM-DD/forecast_skill.csv
   output/time_series/YYYY-MM-DD/all_forecasts_settings.yml   (local only, not uploaded)
   ```

   `all_forecasts_settings.yml` records the settings that date's `all_forecasts.csv` was trained with: the training window length, the candidate ARIMA and ARIMAX orders, and the exogenous variables with their model keys. It is the one file here that is not mirrored in the bucket. Re-running for the same date overwrites that date's files, except that ARIMA training is skipped when that date's `all_forecasts.csv` already exists, matches the data, and has a settings file equal to the current settings (unless `--retrain-arima` is given). A cached CSV without a settings file, such as one written before the file was added, is retrained once. A run for a past date (`--as-of`, or each date of a `--past-days` backfill) writes that date's folder the same way. See `INTERFACE_CONTRACT.md` for the bucket layout the frontend reads.

   A backfill also writes one table of its dates, and the traceback of each failed date, which are not uploaded:

   ```
   output/backfill/backfill_YYYYMMDDTHHMMSSZ.csv   (UTC start time; one row per date)
   output/backfill/backfill_YYYYMMDDTHHMMSSZ_failures/YYYY-MM-DD.txt
   ```

An older `input/monthly/` folder, if present, is no longer used and can be deleted.

### Scripts

Run these directly with `uv run python scripts/<filename>` from the repository root.

| Filename                                | Purpose                                                                                                                                                                                                                   | Uploads to front end? |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- |
| `scripts/run_optimization_and_time_series.py` | The whole backend in one run: obtain adjusted close prices, fit walk-forward ARIMA and ARIMAX forecasts, compute max Sharpe ratio and min variance portfolios, the efficient frontier, and a Monte Carlo simulation, backtest the max Sharpe ratio portfolio against equal weights, then upload. See "Running the backend" in [INSTALLATION_AND_EXECUTION.md](INSTALLATION_AND_EXECUTION.md#running-the-backend) for flags. | Yes |
| `scripts/ticker_download_to_csv.py`     | Download a supported symbol from Massive.com and put the results into a `.csv` file. Usage: `uv run python scripts/ticker_download_to_csv.py <ticker> <date_from> <date_to> <filename>`.                                    | No                    |

### Library modules

These modules are imported by the scripts and are not meant to be executed directly.

| Module (under `src/aliciadata_finance_backend/`) | Purpose                                                                                                                                                 | Uploads to front end?                |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| `backfill.py`                               | One-time backfill (`--past-days N`): one price download long enough for the oldest date, an early check that every session and close the runs need is present, the Treasury yields (risk-free rate and any yield regressor) cache filled once, the exogenous variables downloaded once over the same range, the ticker details downloaded once, then one run per date, oldest first, each in its own process (the entry script with `--as-of` and the pinned cache date). Dates already complete (in the bucket's folders when uploading) are skipped unless `--force`; a failed date does not stop the others; each date's status, time, peak memory, and, if it failed, its failure report go to `output/backfill/`. | No (each run uploads its own date) |
| `config.py`                                 | Reads and strictly validates `config/modeling_and_optimization.yml` into `TimeSeriesConfig`, `PortfolioOptimizationConfig`, `PortfolioBacktestConfig`, and the list of `ExogenousVariable`s (symbol, source, transform, lag, model_key; one ARIMAX model each). A Treasury yield source needs a series in `TREASURY_YIELD_SERIES`, and model keys must be unique. | No |
| `data/ticker_download_manager.py`           | Downloads new data from Massive.com or retrieves old data from the cache: the tickers (`input/annual/`) and, apart from them, the exogenous variables (`input/exogenous/`) and the name, type code, and market of the tickers and exogenous variables (`get_ticker_details()`, `input/ticker_information/`); and the daily Treasury yields of every maturity, for the risk-free rate (`get_treasury_yields()`, `input/`). | No |
| `data/ticker_names.py`                      | Pure helpers for `ticker_names.yml`: the display name of each ticker and exogenous variable, `<name> (<kind>)`, where `<kind>` is the type code's description from `TYPE_DESCRIPTIONS`, or the market as Massive.com gives it when there is no type (indices), or `unknown` when neither applies (`unknown_kinds()` lists those for the run's warning); a Treasury yield gets a fixed name from its series instead (`treasury_yield_name()`). Also the `.yml` writer and a read-back check. | No |
| `data/date_manager.py`                      | Date and business day calculations on the NYSE trading calendar (via `exchange_calendars`).                                                             | No                                   |
| `data/prices.py`                            | Pivots downloaded prices to a wide table, cuts it off at an as-of date (so a run for a past date sees no later price), and selects the most recent trading sessions; lists the sessions an exogenous variable has no value on (`exogenous_gaps()`); turns the Treasury yields into exogenous values on the price table's labels (`treasury_yields_wide()`).                                                              | No                                   |
| `optimization/problem.py`                   | `PortfolioProblem`, the one definition of the optimization: mean and covariance estimates, risk-free rate, the constraint set (`bounds()`, `constraints()`: long-only, sum to 1, configurable cap), `portfolio_stats()` (every uploaded return, volatility, and Sharpe ratio), a seeded sampler of feasible random portfolios, and the annualization helpers. | No |
| `optimization/portfolio.py`                 | Max Sharpe ratio and minimum variance optimizations under the shared constraints (`solve_max_sharpe()`, `solve_min_variance()`), each accepted only when a computed bound proves that no feasible portfolio is meaningfully better, and otherwise retried from other starting points (raising `OptimizationError` if none can be proven optimal), the maximum return portfolio (exact, in closed form), the efficient frontier (unreachable targets become `NaN`), and the risk-free rate available before a given date, taken from the Treasury yields' `yield_3_month` (`RISK_FREE_SERIES`). | No |
| `optimization/workflow.py`                  | One full optimization run from prices to annualized results, all from one `PortfolioProblem`: the capital allocation line, the invariant checks (`InvariantError`), the random-portfolio summary, the `.h5` and `.yml` writers, and a read-back check that the two files agree. The `.yml` holds the weights of both the max Sharpe ratio and the minimum variance portfolios, with a comment marking `optimum_portfolio` as the max Sharpe ratio portfolio. | No |
| `optimization/backtest.py`                  | Walk-forward backtest of the max Sharpe ratio portfolio against equal weights: the rebalance schedule, drifting holdings, wealth and metrics (cumulative return, CAGR, maximum drawdown, annualized volatility), a documented fallback for failed optimizations, the invariant checks (`InvariantError`), the `.csv` and `.yml` writers, and read-back checks that the two files agree and that `final_optimization` matches the optimization's files. | No |
| `forecasting/arima_models.py`               | Trains ARIMA models on price data.                                                                                                                      | No                                   |
| `forecasting/arimax_models.py`              | ARIMAX: lines the exogenous variables up with a training window, transformed (`log_return`, `log_level`, `difference`) and lagged one or two sessions (`build_arimax_window()`), and fits a regression with ARMA errors for every candidate order, including (0, 0), choosing the lowest BIC (`ArimaxModels`). | No |
| `forecasting/ticker_predict.py`             | `ArimaWalkForward`: walk-forward ARIMA and ARIMAX training over rolling windows, one ARIMAX model per exogenous variable (`T_<model_key>` columns), all in one worker pool; `load_or_train_forecasts` caches the result, and retrains a cached file whose rows do not match the data, that lacks a model's columns (`cached_forecasts_match`), or whose saved settings differ or are missing (`forecast_cache_settings`, `changed_forecast_settings`).                                      | No                                   |
| `forecasting/metrics.py`                    | Accuracy of the ARIMA, ARIMAX, and naive forecasts over the configured number of most recent trading days (RMSE, MAE, MAPE, relative MAE, skill, directional accuracy; each ARIMAX model compared with both naive and ARIMA on the same days) for `all_forecasts_metadata.yml`; and `forecast_skill.csv` (`forecast_skill_table()`: one row per ticker and model with the most frequent order and relative MAE, every model of a ticker scored on the same days), with its writer, reader (keeping `n/a` as text), and read-back check. | No |
| `failure_report.py`                         | `FailureReport`: the stage, exception, location, values behind the failure, and traceback of a failed run, with API keys and credentials removed. The entry script prints its summary last; a backfill puts it in its log. | No |
| `memory_usage.py`                           | Peak resident set size of the main process and of the largest ARIMA worker, from the operating system's counters, and an upper bound for all processes together; printed by the entry script after a run. macOS and Linux only: on Windows nothing is measured. | No |
| `run_progress.py`                           | `RunProgress`: the stage a run is in, the time of each stage, and the solver attempts of each portfolio, updated by the pipeline and printed by the entry script. | No |
| `pipeline.py`                               | Orchestrates one backend run, including downloading the exogenous variables with the tickers and checking them (`load_exogenous()`), fetching the names of the tickers and exogenous variables (`load_ticker_names()`), getting the Treasury yields once, for the risk-free rate and any Treasury yield regressor (`load_risk_free_history()`, from `treasury_yields_first_date()`), and its uploads (`all_forecasts.csv`, `all_forecasts_metadata.yml`, `forecast_skill.csv`, `.h5`, the two backtest files, `ticker_names.yml`, then `optimization_metadata.yml` last). | Yes                                  |
| `storage/layout.py`                         | Builds the dated `output/` paths and matching bucket keys (`<folder>/YYYY-MM-DD/<file>`).                                                               | No                                   |
| `storage/s3_uploader.py`                    | Uploads files to the one S3 bucket (`S3_BUCKET_NAME`) by full object key; requires every bucket variable, and rejects an endpoint that names the bucket or has a path. Also checks whether an object exists (`object_exists()`), which a backfill uses to skip dates already complete.                       | Yes (other modules use it to upload) |

## More Engineering Reading

[INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md) describes the contract between the backend and frontend.
