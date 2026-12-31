# Installation

## Package Management

This project uses [uv](https://docs.astral.sh/uv/) for Python versions, virtual environments, and dependencies. Install `uv` first (for example, `brew install uv` on macOS). Dependencies are declared in `pyproject.toml`, and `uv.lock` pins the exact versions that were resolved. The project requires Python 3.13 and pins 3.13.5 in `.python-version`, which `uv` downloads automatically if it is not already installed.

### Development Dependencies

Create the `.venv` virtual environment and install production plus development dependencies (the `dev` group is included by default). This also installs the `aliciadata_finance_backend` package from `src/` in editable mode, so edits to the library code take effect immediately:

```
uv sync
```

### Production Dependencies

To install only the production dependencies:

```
uv sync --no-dev
```

### Running the backend

One command runs everything: it downloads prices (or reuses today's cached download), fits the walk-forward ARIMA and ARIMAX forecasts (or reuses the cached forecasts for the data's as-of date), optimizes the portfolio, backtests it against equal weights, and uploads all results for the frontend. Run it through `uv` so it uses the project environment; there is no need to activate the virtual environment manually:

```
uv run python scripts/run_optimization_and_time_series.py
```

Options:

| Flag | Effect |
| --- | --- |
| `--no-upload` | Write the `output/` files but upload nothing. Use this to check a run without touching any bucket. |
| `--retrain-arima` | Retrain the ARIMA and ARIMAX models even if forecasts for the as-of date are cached. Without it, cached forecasts are retrained anyway when their rows do not match the data (for example after `time_series_models.evaluation_window_length` changes), or when the settings saved next to them in `all_forecasts_settings.yml` differ from the current ones (`training_window_length`, `exogenous_variables`) or are missing, as for forecasts cached before that file was added. Forecasts cached before ARIMAX was added are retrained automatically too. The flag is still needed after a change to the models' code that leaves the settings unchanged. |
| `--refresh-data` | Download prices (and the exogenous variables, ticker details, and Treasury yields) again even if today's download is cached. |
| `--workers N` | Number of worker processes for ARIMA and ARIMAX training (one pool for both). Defaults to half the logical CPUs (for example 8 on a 16-thread Intel CPU, 5 on a 10-core M4). `--workers 1` trains everything in one process. The forecasts do not depend on this setting. |
| `--config PATH` | Model settings file to use instead of `config/modeling_and_optimization.yml` (see below). |
| `--as-of YYYY-MM-DD` | Run for a past NYSE session, as if the price data ended that day: later prices are cut off before any step uses them, and the results are written to, and uploaded under, that date's folder, replacing any files already there. The date must be a session in the price data; the download is lengthened to cover the sessions after it. Defaults to the latest session, and giving the latest session is the same as leaving it out. |
| `--past-days N` | One-time backfill: run the whole pipeline for each of the N most recent sessions, oldest first, uploading each date as it finishes (see "Backfilling past dates" below). `--past-days 1` is the latest session only. Cannot be combined with `--as-of`. |
| `--force` | With `--past-days`: recompute and overwrite dates that are already complete, instead of skipping them. |

Nothing is uploaded unless every step succeeds. If a later step fails, the ARIMA forecasts already written to `output/` are reused on the next run.

#### Backfilling past dates

`--past-days N` fills in the N most recent dates at once, for example to give the dashboard's date selector a history to start from. It is meant to be run once, by hand; the daily run, which cron starts on the backend's VPS (see "Running in Docker" below), is the normal command without it.

```
uv run python scripts/run_optimization_and_time_series.py --past-days 60
```

What it does:

1. **One download.** Prices are downloaded once, long enough for the oldest date (that date's history plus one session per later date), or read from today's cached download if it is long enough. Before any date runs, the backfill checks that every ticker has a close on every NYSE session the runs need, and stops with the first ticker and date that is missing if not. The risk-free rate history is then fetched once, back to before the oldest date's first rebalance. Both caches in `input/` are named by the day the backfill started, and every date reads them, even if the backfill runs past midnight, so nothing is downloaded again.
2. **One run per date, oldest first.** Each date is a full run of this script with `--as-of` that date, in its own process: it uses only prices up to that date, writes that date's folders in `output/`, and uploads them before the next date starts. `--no-upload`, `--retrain-arima`, `--workers`, and `--config` apply to every date; `--refresh-data` applies to the one download.
3. **Skipping complete dates.** A date that is already complete is skipped, unless `--force` is given. When uploading, "complete" means available in the bucket's configured folders (its `optimization_metadata.yml` and `all_forecasts.csv` exist), so a backfill to dev does not make production skip any date. With `--no-upload`, it means the same two files exist in `output/`. A recomputed date reuses its cached ARIMA forecasts if they still match the data and settings, unless `--retrain-arima` is given. An interrupted backfill can therefore be resumed by running the same command again.
4. **Failures.** A date that fails does not stop the others. At the end the backfill lists the failed dates with the stage each failed in, its error, and its traceback file, and the script exits with status 1 if any failed.
5. **Per-date log.** Each date's status, run time, and peak memory (in MiB, as in "Peak memory" below) are appended to `output/backfill/backfill_<UTC start time>.csv` as it finishes, so even an interrupted backfill leaves its table. Each date runs in its own process because the peak memory counters cannot be reset within one process. For a failed date, the row also says what went wrong:

   | Column | Meaning |
   | --- | --- |
   | `error` | The error message, on one line. If the run was killed before it could report, the signal that killed it, such as `killed by SIGKILL (possibly out of memory)`, or its exit status. |
   | `stage` | Where the run was: `setup`, `data`, `forecasts`, `optimization`, `backtest`, or `upload`. |
   | `error_type` | The Python exception, such as `InvariantError`. |
   | `error_location` | The file, line, and function in this package that raised it. |
   | `details` | For optimization failures, JSON with the values behind it: which check failed, the observed value and its limit, the solver's status, iterations, and attempts, how far from optimal the result can be (`improvement_bound`), and the weights. Empty for other errors. |

   The full traceback of each failed date is in `output/backfill/backfill_<UTC start time>_failures/YYYY-MM-DD.txt`. API keys and credentials are removed from the log and the tracebacks.

Backfilled dates are computed with today's method, settings, and adjusted prices, which can differ from what was available on the date itself (for example after a later split). Their metadata files record when they were computed (`computed_at`) and the contract version (`contract_version`); see `INTERFACE_CONTRACT.md`, "Re-runs and past dates".

Expect roughly one normal run's time per date. About 20 to 40 minutes for 60 dates on the M4 Pro machines was measured before the forecasts' scored days grew about fourfold (contract v52); the ARIMA work grows in proportion, so expect that part of each run to take about four times as long, and about twice that again since ARIMAX was added (contract v54), which fits four candidate orders per window next to ARIMA's three, and about twice that again since there are three ARIMAX models (contract v58). Try a backfill against the dev folders first.

#### Run times and failures

After a successful run, the script prints the time of each stage (setup, data, forecasts, optimization, backtest, upload) and the number of portfolio solves, with how many needed a retry. A solve is one max Sharpe ratio or minimum variance portfolio: two for the live optimization, plus one per backtest rebalance. Retries are harmless, but many of them mean the optimizer is struggling with the data.

A failed run prints its traceback and then, as its last lines, a short summary: the stage, the error, its location, and any values behind it. In production these are the last lines of that day's cron output. API keys and credentials are removed from both.

#### Peak memory

At the end of a run, after the uploads or a failure, the script prints the run's peak memory, for sizing the machine it runs on (for example a VPS). The figures are resident set sizes (physical RAM) in MiB (1 MiB = 1,048,576 bytes), read from the operating system's counters:

- **Main process:** the peak of the process running the pipeline.
- **Largest ARIMA worker:** the peak of the largest worker process (ARIMA and ARIMAX share the pool), shown only when the models were trained with more than one worker. With cached forecasts (no `--retrain-arima` on a date already trained) or `--workers 1`, no workers run, and the main process's peak is the whole run's.
- **Upper bound for all processes together:** main + workers × largest worker. The operating system reports each process's peak separately, not their combined peak, and the workers run at the same time as the main process, so the true combined peak is at most this.

Peak memory is measured on macOS and Linux only, because the counters come from Python's Unix-only `resource` module. On Windows the run prints a note instead, and a backfill leaves the memory columns of its log empty; everything else runs as usual.

The number of workers drives the total. To estimate a smaller machine, measure the worst case with the worker count it would use, for example `--retrain-arima --workers 2` (add `--no-upload` to leave the bucket alone). On Linux, the exact combined peak of the whole process tree is available from cgroups: run the command under `systemd-run --user --scope -p MemoryAccounting=yes …` and read that scope's `memory.peak`.

Always run scripts from the repository root, because the scripts read and write `input/` and `output/` (and read `config/`) relative to the current working directory.

### Running in Docker

In production the backend runs on its own Hetzner VPS, separate from the one that hosts Garage and the frontend, in a Docker container built from the `Dockerfile` at the repository root and installed there with Ansible. cron starts the container once per trading day, after the market closes, with its default command, so each run computes and uploads the most recent trading day (see "Deployment" in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md#deployment)). The image installs the production dependencies exactly as locked in `uv.lock` (`uv sync --locked --no-dev`, without the dev group), and its default command is the normal run:

```
uv run --locked --no-dev python ./scripts/run_optimization_and_time_series.py
```

`uv run` checks the environment against `uv.lock` with those same options before starting, so the container runs only with the configured production dependencies. If one were missing, it would be installed from the network before the run. The container needs network access anyway, for Massive.com, FRED, and Garage.

Build the image from the repository root:

```
docker build -t aliciadata-finance-backend .
```

The image contains no secrets: `.dockerignore` keeps `.env`, `input/`, and `output/` out of it. Pass the variables listed under "`.env` file" below at run time, for example from an environment file kept on the VPS, and mount `input/` and `output/` so the caches and results outlast the container:

```
docker run --rm --env-file <path to the env file> \
  -v <host folder>/input:/app/input \
  -v <host folder>/output:/app/output \
  aliciadata-finance-backend
```

Inside the container there is no `.env` file, so the scripts use the variables passed in. The mounted folders must be writable by the container's user (`appuser`). Without the mounts, each run starts with empty caches and downloads everything again, and its `output/` files are lost when the container stops; the uploads to Garage are unaffected.

To pass flags such as `--no-upload` or `--past-days N`, give the whole command after the image name, because arguments there replace the default command rather than adding to it:

```
docker run --rm --env-file <path to the env file> \
  -v <host folder>/input:/app/input -v <host folder>/output:/app/output \
  aliciadata-finance-backend \
  uv run --locked --no-dev python ./scripts/run_optimization_and_time_series.py --no-upload
```

The image's Python version must stay equal to `.python-version`. When either changes, update the `FROM` line of the `Dockerfile` in the same change.

### Model settings

Time series, portfolio optimization, and portfolio backtest settings live in `config/modeling_and_optimization.yml`, which is checked into the repository. **For the current values, and what each setting means, consult that file's comments;** the validation rules (types and minimums) are documented in `src/aliciadata_finance_backend/config.py`. This document deliberately does not repeat the values, so it cannot go out of date when they change.

```yaml
time_series_models:
  training_window_length: ...     # closes (trading sessions) per ARIMA training window
  evaluation_window_length: ...   # most recent trading days whose forecasts are scored
portfolio_optimization:
  weight_cap_multiple: ...        # each weight ≤ this / number of tickers
  efficient_frontier_points: ...  # target returns on the efficient frontier
  simulated_portfolios: ...       # random feasible portfolios in the plot data
  random_seed: ...                # seed for those random portfolios
  near_frontier_tolerance: ...    # pp of return counted as near the frontier (metadata only)
portfolio_backtest:
  training_window_returns: ...     # daily returns per optimization, live and backtest
  evaluation_window_length: ...    # most recent trading days scored by the backtest
  rebalance_interval_sessions: ... # trading sessions between rebalances
exogenous_variables:               # a list of one or more of:
  - symbol: ...                    # e.g. I:SPX (S&P 500), I:VIX, yield_3_month
    source: ...                    # massive or massive_treasury_yields
    transform: ...                 # log_return, log_level, or difference
    lag: ...                       # 1 or 2 (trading sessions)
    model_key: ...                 # names the model's columns, e.g. arimax_vix
```

- `training_window_length` counts **closing prices**; each window has one fewer daily log return than closes.
- `exogenous_variables` lists the regressors of the ARIMAX forecasts, **one ARIMAX model per entry**, each with that one variable as its only regressor. `model_key` names the model: its forecasts are the `T_<model_key>` columns of `all_forecasts.csv` and its blocks in `all_forecasts_metadata.yml`, so keep `arimax` for the S&P 500 model, whose columns the frontend already reads. A key is `arimax` followed by optional `_word` parts of at least two lowercase letters or digits, starting with a letter (for example `arimax_vix`, `arimax_yield3m`), and each must be unique. `source` says where the values come from: `massive` downloads them from Massive.com's daily aggregates with the tickers, over the same range, cached apart from them in `input/exogenous/`; `massive_treasury_yields` takes a Treasury yield series (the symbol is its column, such as `yield_3_month`) from the same yields download as the risk-free rate, so nothing more is downloaded. Its daily values become a regressor through `transform` (`log_return`: the daily log return; `log_level`: the log of the level, for a positive level such as the VIX; `difference`: the daily change, for a yield in percent), lagged by `lag` sessions (1 or 2): the forecast for a session uses the value at the close `lag` sessions before it. A yield is published after its day, so give yields a lag of 2, which also leaves the forecast unaffected by a yield not yet published at the run's close. Only these choices are supported for now. A missing session inside the range is reported at the start of the run (for a yield, the bond market's holidays that are NYSE sessions); a variable with no values at all stops the run before any upload. Each ARIMAX model regresses each ticker's daily log return on its regressor with ARMA(p, q) errors, on the same training windows as ARIMA (as many log returns fewer as its lag), and picks p and q from 0 to 1, including (0, 0), by lowest BIC. If the regressor a forecast itself needs is missing, that day has no forecast from that model only. Each ARIMAX model adds about as much training time as ARIMA, so three models roughly double a run's forecasting time compared with one. A model's skill against the naive forecast, next to ARIMA's, is in `forecast_skill.csv`.
- `time_series_models.evaluation_window_length` is the number of scored forecast days in `all_forecasts.csv` (plus the live forecast) and in the metrics of `all_forecasts_metadata.yml`. Each scored day needs one ARIMA fit per ticker and candidate order, so the ARIMA run time grows in proportion to it plus one. After changing it, or `training_window_length`, or `exogenous_variables`, cached forecasts are retrained automatically: their rows no longer match, or their saved settings no longer do.
- `portfolio_backtest.evaluation_window_length` is the number of days the portfolio backtest scores. The two `evaluation_window_length` settings are independent: both evaluations end on the as-of date, but they can start on different dates.
- Every key is required, and unknown keys are rejected, so a typo stops the run before any download instead of silently using a default.
- The run downloads enough history for the ARIMA windows plus their scored days and for the backtest's training window plus its scored days, whichever is longer, with a small margin. Lengthening either evaluation lengthens the download, so the price data source must provide that much history for every ticker, including the most recently listed one.
- Each run records the time series values it used in `all_forecasts_metadata.yml` (`forecast_window.training_window_returns`, `evaluation_window.target_trading_days`), which is where the frontend reads them.
- The portfolio settings apply to one shared problem definition: the weight cap constrains the max Sharpe ratio and minimum variance portfolios, the efficient frontier, and the random portfolios alike. `efficient_frontier_points` and `simulated_portfolios` set the lengths of those arrays in `portfolio_optimization_plot_data.h5`, which the frontend reads from the file. The same seed and data draw the same random portfolios.
- The portfolio backtest uses the same `weight_cap_multiple` as the optimization. `training_window_returns` counts **daily returns**, so each window holds one more close than this, and it also sets the live optimization's window, so changing it changes the optimization files too. `rebalance_interval_sessions` must divide `portfolio_backtest.evaluation_window_length` exactly, or the run stops before any download. Each run records these values in `portfolio_backtest_metadata.yml`.

Changing a value changes what is uploaded. After changing a time series setting, the cached forecasts for a date are retrained automatically (see `--retrain-arima`); the optimization and the backtest are recomputed on every run. `INTERFACE_CONTRACT.md` does not depend on the values, so changing them needs no contract update as long as their meaning stays the same.

### Running the tests

The tests in `tests/` run in memory: they use mocks and temporary directories, and never touch the network, the bucket, `input/`, or `output/`. Run them from the repository root:

```
uv run pytest
```

Run other development tools the same way, for example `uv run black .`.

GitHub Actions also runs the tests on Linux for every pull request into `develop` or `main`, and on every push to them (`.github/workflows/tests.yml`). Its `tests` check must pass before a pull request into either branch can merge.

### Managing dependencies

```
uv add "<package>~=X.Y.Z"        # add a production dependency, pinned (see below)
uv add --dev "<package>~=X.Y.Z"  # add a development dependency, pinned
uv remove <package>              # remove a dependency
uv lock --upgrade                # upgrade all packages within the declared constraints
uv sync                          # bring .venv in line with uv.lock
```

Every dependency in `pyproject.toml` is pinned to a major and minor version, with patch updates allowed: `~=X.Y.Z` means at least `X.Y.Z` and below `X.(Y+1)`. Always write three parts, because `~=X.Y` allows every minor version below `X+1`. A plain `uv add <package>` writes a `>=` constraint instead, so give the pin explicitly. `uv.lock` pins the exact version of every package, including indirect ones, so `uv lock --upgrade` applies only patch updates of the pinned packages.

Commit both `pyproject.toml` and `uv.lock` whenever dependencies change.

Dependabot (`.github/dependabot.yml`) checks for updates weekly and opens pull requests into `develop`. Minor and patch updates arrive together in one pull request; a minor update also raises its pin in `pyproject.toml`. Each major update arrives in a pull request of its own. Updates to the GitHub Actions in `.github/workflows/` arrive the same way. Security updates, switched on in the repository settings, open a pull request as soon as a vulnerability is reported. Every pull request runs the tests, and each is merged by hand. Before merging a major update, read its changelog: the tests cannot show that results such as forecasts or optimal weights are numerically unchanged.

### `.env` file

**Never commit the `.env` file to GitHub!** It should never be made publicly accessible because it contains API keys.

Here are the keys the scripts need to function:

1. `MASSIVE_API_KEY`: Key to Massive.com API for stock and index data, ticker details, and the daily Treasury yields (the risk-free rate; your Massive.com plan must include its `/fed/v1/treasury-yields` endpoint). Obtain from API provider.

2. `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `AWS_ENDPOINT_URL_S3`: key id, secret key, region, and endpoint of the Garage S3 server on the frontend's Hetzner VPS (see "Deployment" in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md#deployment)). These are boto3's standard names. The key needs read/write/delete permission on the bucket. `AWS_DEFAULT_REGION` must equal the region Garage is configured with (its `s3_region` setting), or Garage rejects the request signatures. `AWS_ENDPOINT_URL_S3` is the base URL of Garage's S3 API (for example `https://<s3-host>`), with no bucket name in its host and no path; the uploader refuses to run otherwise. Obtain the key from Garage (a key with access to the bucket) and the endpoint and region from the VPS's configuration.

3. `S3_BUCKET_NAME`: Name of the one S3 bucket that holds all frontend data.

4. `S3_PORTFOLIO_OPTIMIZATION_FOLDER` and `S3_TIME_SERIES_FOLDER`: names of the two top-level folders inside that bucket, holding the portfolio optimization and ARIMA time series data. Dev and production share the bucket and use different folder names. Files are uploaded to `<folder>/YYYY-MM-DD/<file>`; see `INTERFACE_CONTRACT.md` for the full key layout.

Items 2 through 4 connect the backend to the front end. An upload run fails before any work starts if any of them is missing or empty. The scripts load `.env` with its values taking precedence over variables of the same name already set in the shell, so AWS credentials exported for other work are never sent to the storage server. These names replaced the `FSF_FRONT_END_*` names (contract v45); the old names are no longer read.

## Execution

Once setup is complete, run the whole pipeline from the repository root as described in [Running the backend](#running-the-backend).
