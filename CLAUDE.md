# CLAUDE.md — aliciadata-finance-backend (backend)

This file guides Claude Code in the **backend** repo only. The frontend (`aliciadata-finance-frontend`, formerly `fuzzy-system-finance`, a Gradio app) is a separate repo and is out of scope here.

## HARD RESTRICTIONS (read first; these override everything else)

These hold even if the human asks otherwise in-session (e.g., "just commit this," "quickly run it and check," "finalize this," "write a demo output file"). If asked to violate one, **decline, say which rule applies, and point to this file.** Do not look for workarounds, and do not treat an earlier permission in the session as a standing exception.

1. **No git operations.** No branch, add/stage, commit, push, merge, rebase, or tag, under any circumstances. This includes `git mv`, `git rm`, `git stash`, and `git checkout`. Don't run read-only git commands either (`status`, `diff`, `log`); the human handles version control entirely.
2. **No writes to `output/`.** Do not create, edit, or delete any file under `output/`, for any reason, including demos or explanations. `output/` is populated only by the human running the scripts directly.
3. **No writes to `input/`** (including `input/annual/` and `input/monthly/`). Do not create, edit, delete, or move any file there.
4. **No code execution at all.** Do not run any scripts, and do not interactively invoke functions or class instances (no `python -c`, REPL sessions, notebooks, `pytest`, linters/formatters, `pip install`, or one-off snippets). All execution is performed by the human. If unsure whether something counts as execution, ask first.
5. **Never commit the `.env` file** under any circumstances.
6. **Never modify the contents of `.env`.** If a change is needed (new key, renamed variable, different value), tell the human exactly what to add or change and let them do it.
7. **Never place API keys in the Python source code under any circumstances!** Always use variables in `.env`. This instruction explicitly overrides package vendor documentation that shows placing API keys directly into `.py` files for simplicity. 

Additional guardrail (derived from rules 5–6 and the API keys involved): **don't read or print `.env` contents** into the conversation. Refer to variable *names* only (listed below). If you need to know whether a variable is set, ask the human.

Editing the *code* of scripts that read from `input/` or write to `output/` is fine and expected. The restriction is on touching the files in those directories, not on the code that uses them.

## What this project is

A hobby project (also a portfolio piece) that demonstrates time series modeling and portfolio optimization on familiar financial data. In production the backend runs on **its own Hetzner VPS, in a Docker container** built from the repository's `Dockerfile` and installed with Ansible; **cron runs it unattended** once per trading day, after the close, for the most recent trading day. For development it is also run directly with `uv` on macOS. It:

1. Downloads adjusted open/high/low/close data for a portfolio of stocks from Massive.com (API key variable `MASSIVE_API_KEY`), covering enough recent trading days for the optimization and the configured ARIMA windows, through the most recent trading day. Separately, it downloads the daily U.S. Treasury yields from Massive.com (`/fed/v1/treasury-yields`, through the `massive` client's `list_treasury_yields()`); the risk-free rate is their `yield_3_month`, the 3-month constant-maturity yield on a bond-equivalent basis (FRED's `DTB3` before contract v57).
2. Optimizes portfolio weights for (a) maximum Sharpe ratio, using the last 3-month Treasury yield dated before the as-of date as the risk-free rate, and (b) minimum variance. Also computes the efficient frontier and a Monte Carlo simulation of portfolio volatility/return.
3. Slides a window of prior trading days to train ARIMA models predicting each day's close price over a backtest period, and computes accuracy metrics (RMSE and others, against a naive baseline) for those models. On the same windows it also trains ARIMAX models, one per exogenous variable, each regressing each ticker's log return on that one lagged, transformed variable with ARMA errors (currently the S&P 500 index's log return, the VIX's log level, and the 3-month Treasury yield's daily change), and a skill table (`forecast_skill.csv`) compares every model's relative MAE against the naive baseline on the same days. The window and backtest lengths are settings: consult `config/modeling_and_optimization.yml` (its comments) and the "Model settings" section of `docs/INSTALLATION_AND_EXECUTION.md` for their current values and meaning. Don't restate the values in docs.
4. Runs a walk-forward backtest of the maximum Sharpe ratio portfolio against an equal-weight baseline, over its own number of scored days (set independently of the forecasts', ending on the same as-of date), rebalancing on a fixed schedule with no look-ahead.
5. Uploads all ARIMA and ARIMAX, forecast skill, optimization, and backtest results, and the full names of the tickers and exogenous variables (from Massive.com's ticker details), to an S3-compatible bucket, which the frontend reads. The bucket is served by Garage (self-hosted S3) on a Hetzner VPS, which also hosts the frontend Gradio app and a Caddy reverse proxy, each in a Docker container built and installed with Ansible. This backend runs on a **separate** Hetzner VPS, in its own Docker container (`Dockerfile`, also built and installed with Ansible), and uploads to Garage over the network through its S3 API. See "Deployment" in `docs/SYSTEM_DESIGN.md`. Don't document the frontend's deployment here beyond that; the frontend repo does.

The bucket is the **interface contract** with the frontend. Treat the schema, file names, and formats of uploaded artifacts as a public API (see "Changing the frontend contract").

## Audience and quality bar

- Target audience for the eventual write-up/dashboard is a broad data science audience. Quant finance readers should not feel it is dumbed down, so methodological correctness matters more than polish.
- Planned work spans technical refactors, UI-facing output changes, quant finance improvements (including more sophisticated time series models than ARIMA), and better presentation. Expect the model and optimizer code to grow and change.
- Prefer a smaller, curated asset universe over generality. Don't add "any ticker" flexibility unless asked.

## Repo layout

`src/` layout: code that is **run** lives in `scripts/`, code that is **imported** lives in the `aliciadata_finance_backend` package under `src/`. Scripts import from the package; the package never imports from `scripts/`. Verify against the actual tree before relying on this.

Run from the repo root (paths to `input/` and `output/` are relative to the working directory): `uv run python scripts/<name>.py`.

| File | Role | Run directly? | Uploads? |
| --- | --- | --- | --- |
| `scripts/run_optimization_and_time_series.py` | The single backend entry point: parses `--no-upload`, `--retrain-arima`, `--refresh-data`, `--workers`, `--config`, `--as-of`, `--past-days`, `--force` (and the hidden `--cache-date`, `--memory-report`, `--failure-report` that a backfill passes to each of its runs), loads the config file and `.env`, calls `pipeline.run_pipeline(ts_config=..., po_config=..., bt_config=...)`, then prints the time of each stage and the solver retries (`run_progress.py`) and the run's peak memory (`memory_usage.py`); a failed run prints its traceback and a summary last (`failure_report.py`) and exits with status 1. With `--past-days N` it is a one-time backfill instead (`backfill.py`), running itself with `--as-of` once per date, each in its own process | Yes | Yes |
| `config/modeling_and_optimization.yml` | Model settings: `time_series_models` (`training_window_length` in closes, `evaluation_window_length` in days) and `portfolio_optimization` (`weight_cap_multiple`, `efficient_frontier_points`, `simulated_portfolios`, `random_seed`, `near_frontier_tolerance`), and `portfolio_backtest` (`training_window_returns`, `evaluation_window_length` in days, `rebalance_interval_sessions`), and `exogenous_variables` (a list of the ARIMAX regressors, one ARIMAX model each, each with `symbol`, `source`, `transform`, `lag`, `model_key`; currently `I:SPX` as `arimax`, `I:VIX` as `arimax_vix`, and `yield_3_month` as `arimax_yield3m`); checked in; changing a value changes uploads | No | No |
| `src/aliciadata_finance_backend/config.py` | Strict loader (`load_config`, pure `parse_config`) → frozen `TimeSeriesConfig`, `PortfolioOptimizationConfig`, `PortfolioBacktestConfig`, and a tuple of `ExogenousVariable` (supported sources, transforms, and lags in `EXOGENOUS_SOURCES`, `EXOGENOUS_TRANSFORMS`, `EXOGENOUS_LAGS`; the Treasury yield series a `massive_treasury_yields` source can name in `TREASURY_YIELD_SERIES`; `model_key` matching `MODEL_KEY_PATTERN`, unique); read once by the script and passed down, never at import time | No | No |
| `scripts/ticker_download_to_csv.py` | Download one symbol from Massive.com to CSV | Yes | No |
| `Dockerfile` | The production image, built and installed with Ansible on the backend's own Hetzner VPS, where cron runs it after each trading day's close: Python pinned to `.python-version`, `uv` pinned, production dependencies from `uv.lock` (`uv sync --locked --no-dev`, the dependencies first for layer caching, then the project), an unprivileged user, and the default command `uv run --locked --no-dev python ./scripts/run_optimization_and_time_series.py` (same options as the build, so it runs only with the configured dependencies; it may install a missing one from the network). Settings and secrets are passed at run time, never built in. See "Running in Docker" in `docs/INSTALLATION_AND_EXECUTION.md` | Built, then run | Yes (its default command) |
| `.dockerignore` | Keeps `.env`, `input/`, `output/`, `.venv/`, git and editor files, caches, and `docs/` out of the image build | No | No |
| `src/aliciadata_finance_backend/data/ticker_download_manager.py` | Download new data or retrieve cached data: the tickers (`get_latest_tickers()`, `input/annual/`) and, apart from them, the exogenous variables (`get_latest_exogenous()`, `input/exogenous/`), both through Massive.com's daily aggregates; and the name, type code, and market of the tickers and exogenous variables (`get_ticker_details()`, `input/ticker_information/`) through its ticker details; and the daily Treasury yields of every maturity (`get_treasury_yields()`, `input/`), from which the risk-free rate is taken | No | No |
| `src/aliciadata_finance_backend/data/ticker_names.py` | Pure helpers for the uploaded `ticker_names.yml` (flat map, ticker or exogenous symbol → `"<name> (<kind>)"`, where `<kind>` is the type code's description from `TYPE_DESCRIPTIONS`, or Massive.com's `market` as given when there is no type, as for indices, or `unknown` for an undescribed type or neither; the symbol stands in for a missing name; each case prints a warning instead of failing the run): `describe_kind()`, `format_ticker_name()`, `build_ticker_names()`, `missing_names()`, `unknown_kinds()`, the writer, `verify_ticker_names_file()`, and `treasury_yield_name()` (a Treasury yield regressor has no ticker details: its fixed name, such as `3-Month U.S. Treasury Yield (constant maturity)`) | No | No |
| `src/aliciadata_finance_backend/data/date_manager.py` | Date and business-day calculations (NYSE calendar via `exchange_calendars`, `nyse_sessions_ending()`); `DateManager(today=...)` pins "today", which names the daily caches in `input/` (a backfill pins the day it downloaded) | No | No |
| `src/aliciadata_finance_backend/data/prices.py` | Pure helpers: pivot long prices to wide; sessions through an as-of date (`sessions_through()`, no look-ahead for past dates); last N trading sessions; the sessions an exogenous variable has no value on (`exogenous_gaps()`); Treasury yields as exogenous values on the price labels (`treasury_yields_wide()`) | No | No |
| `src/aliciadata_finance_backend/optimization/problem.py` | `PortfolioProblem`: the **single definition** of the optimization (estimates, risk-free rate, `bounds()`/`constraints()`, `portfolio_stats()` for every uploaded return/volatility/Sharpe, seeded feasible sampler) and the annualization helpers. Pure. Don't compute portfolio return or volatility anywhere else | No | No |
| `src/aliciadata_finance_backend/optimization/portfolio.py` | Max Sharpe, min-variance, max-return optimizers and efficient frontier, all taking a `PortfolioProblem` and returning weights. `solve_max_sharpe()` and `solve_min_variance()` return a `Solution` and never trust SLSQP's own success: a result is accepted only when `sharpe_improvement_bound()` or `variance_improvement_bound()` proves it optimal to a tolerance, and otherwise solved again from other starts, then `OptimizationError` (with `details`); the risk-free rate available before a date, from the Treasury yields' `yield_3_month` (`RISK_FREE_SERIES`, `RISK_FREE_SOURCE`, written with the rate as `source` and `series`), and the download margin (`risk_free_history_start()`) | No | No |
| `src/aliciadata_finance_backend/optimization/workflow.py` | `run_portfolio_optimization()` → `OptimizationResult` (annualized, all via `portfolio_stats()`); capital allocation line; `check_optimization_invariants()` and `verify_optimization_files()` (raise `InvariantError` before upload); `.h5`/`.yml` writers | No | No |
| `src/aliciadata_finance_backend/optimization/backtest.py` | `run_portfolio_backtest()` → `BacktestResult`: walk-forward max Sharpe vs. equal weight (each `PortfolioProblem` gets only closes up to its rebalance date; holdings drift between rebalances; failed optimizations use a documented fallback); `check_backtest_prices()`, `check_backtest_invariants()`, `verify_backtest_files()`, `verify_final_optimization()` (the live optimization, recorded as `final_optimization`, must match its files); `.csv`/`.yml` writers | No | No |
| `src/aliciadata_finance_backend/forecasting/arima_models.py` | ARIMA training on price data | No | No |
| `src/aliciadata_finance_backend/forecasting/arimax_models.py` | ARIMAX: pure `build_arimax_window()` (exogenous levels on the window's sessions, transformed (`log_return`, `log_level`, `difference`) and lagged (1 or 2 sessions); as many log returns fewer than ARIMA as the lag; `None` when the forecast's regressor is missing) and `ArimaxModels.fit_arimax()` (regression with ARMA(p, q) errors via statsmodels ARIMA with `exog`, candidates including (0, 0), lowest BIC with ARIMA's tie-break) | No | No |
| `src/aliciadata_finance_backend/forecasting/ticker_predict.py` | `ArimaWalkForward` (walk-forward ARIMA, and one ARIMAX model per variable when given `exogenous_variables`, in `T_<model_key>` columns; all windows of every model fit in one `ProcessPoolExecutor` sized by `default_worker_count()`, half the logical CPUs) and `load_or_train_forecasts()` (per-date cache; a cached CSV is retrained if its rows do not match the data or it lacks a required model's columns, checked by pure `cached_forecasts_match()`, or if the settings saved next to it in the local-only `all_forecasts_settings.yml` (training window, candidate orders, exogenous variables with model keys; pure `forecast_cache_settings()`, `changed_forecast_settings()`) differ or are missing; that file is deleted before training and written after the CSV; only a change to the models' code still needs `--retrain-arima`) | No | No |
| `src/aliciadata_finance_backend/forecasting/metrics.py` | Pure forecast-accuracy metrics (RMSE, MAE, MAPE, relative MAE, skill, directional accuracy) over the last `evaluation_window_length` scored days, for ARIMA and naive and, in one block per ARIMAX model (`arimax`, `arimax_vix`, ...), for that model against both naive and ARIMA on the same days (`arimax_metrics()`); builds and writes `all_forecasts_metadata.yml`; `forecast_skill_table()` (one row per ticker and model: most frequent order via `most_frequent_order()`, relative MAE, every model of a ticker on the same days) with `write_forecast_skill()`, `read_forecast_skill()` (keeps `n/a` as text), and `verify_forecast_skill_file()` | No | No |
| `src/aliciadata_finance_backend/backfill.py` | One-time backfill (`--past-days N`): `prepare_backfill()` (one price download for the oldest date, `check_backfill_prices()` before any run, the Treasury yields (risk-free rate and yield regressors) cache filled once, the exogenous variables downloaded once, the ticker details fetched once), `run_backfill()` (dates oldest first; skips dates already complete, in the bucket when uploading, unless `--force`; continues past failures; appends each date to the CSV log in `output/backfill/`, with a failed date's `FailureReport`, and writes its traceback next to the log); pure helpers otherwise | No | Each run uploads its own date |
| `src/aliciadata_finance_backend/failure_report.py` | `FailureReport` of a failed run (stage, exception type, one-line message, location, `details` from `OptimizationError`, traceback), with API keys and credentials removed (`SECRET_ENVS`: add any new secret variable there); JSON passed from a backfill's runs to its log; `describe_exit()` for runs killed without a report | No | No |
| `src/aliciadata_finance_backend/memory_usage.py` | Peak memory of a run (`measure_peak_memory()`, pure `maxrss_bytes()` and `format_peak_memory()`): main process, largest ARIMA worker, and an upper bound for all processes; the entry script prints it after the run. macOS and Linux only (`resource` module); on Windows `measure_peak_memory()` returns `None` and nothing is measured | No | No |
| `src/aliciadata_finance_backend/run_progress.py` | `RunProgress`, updated by `run_pipeline(progress=...)`: the current stage, stage times, solver attempts of every portfolio solve; `format_run_progress()` | No | No |
| `src/aliciadata_finance_backend/pipeline.py` | `run_pipeline()` (optionally for a past session, `as_of_date`, with later prices cut off before any step): one download (long enough for the configured ARIMA windows and the optimization; a too-short cache is downloaded again once) → Treasury yields loaded once, from `treasury_yields_first_date()` (`load_risk_free_history()`), for both the risk-free rate and yield regressors → exogenous variables (index aggregates downloaded with the tickers; Treasury yields from those yields) checked against the forecasts' sessions (`load_exogenous()`) → names of the tickers and exogenous variables fetched and written (`load_ticker_names()`; a missing name becomes the symbol and an undescribed type `(unknown)`, each with a warning) → ARIMA and ARIMAX on the last training window + scored sessions (order by lowest BIC; the exogenous values passed to the trainer) → forecast metrics and `forecast_skill.csv` (read back) → optimization on the backtest's training window length, with the last 3-month Treasury yield dated before the as-of date (checked, files cross-checked) → backtest (checked, files cross-checked, `final_optimization` checked against the optimization files) → uploads (csv, forecast metrics yml, `forecast_skill.csv`, h5, backtest csv and yml, `ticker_names.yml`, optimization yml last) only if all succeed; every metadata file gets `computed_at` and `contract_version` (`with_provenance()`); dependencies injectable for tests | No | Yes |
| `src/aliciadata_finance_backend/storage/layout.py` | Pure helpers for dated `output/` paths and bucket keys; the single source of truth for both layouts; also `CONTRACT_VERSION` (written to every metadata file) and the backfill log and traceback paths | No | No |
| `src/aliciadata_finance_backend/storage/s3_uploader.py` | S3 upload helper (Garage via boto3); `object_exists()` for the backfill's skip check | No | Used by others |

`tests/` holds pytest tests (in-memory only; no network, S3, `input/`, or `output/`). The human runs them with `uv run pytest` from the repo root. GitHub Actions (`.github/workflows/tests.yml`) also runs them on Linux for pull requests into, and pushes to, `develop` and `main`; its job `tests` is the required status check in those branches' rulesets, so keep that job name, add no path filters, and keep the tests free of secrets and network access.

Data directories (contents are **not** committed to git; the human creates them and populates them by running the scripts):

- `input/` — cached Treasury yields of every maturity (`Treasury Yields YYYY-MM-DD.csv`), the risk-free rate's source; `input/annual/` — cached price downloads used by both ARIMA and optimization; `input/exogenous/` — cached downloads of the exogenous variables from Massive.com's aggregates (ARIMAX regressors such as `I:SPX` and `I:VIX`; a Treasury yield regressor comes from the Treasury yields file instead), kept apart from the tickers; `input/ticker_information/` — cached details (name, type code, and market) of the tickers and exogenous variables, from which `ticker_names.yml` is built; `input/monthly/` — legacy, no longer read
- `output/` — results of runs, mirroring the buckets: `output/portfolio_optimization/YYYY-MM-DD/` and `output/time_series/YYYY-MM-DD/` (data as-of date), plus the local-only `all_forecasts_settings.yml` in each time series date folder, which is never uploaded. Build these paths and bucket keys only through `storage/layout.py`.

Because the human can't have Claude run anything, **any future reorganization is a pure code/path refactor.** When doing it:

1. Propose the target structure and the full old→new file mapping first, and wait for approval before moving anything.
2. Update every import, relative path, and path constant affected. Pay special attention to anything that builds paths to `input/` and `output/` and to how scripts locate the `.env` file.
3. Because nothing can be executed, check consistency statically: grep for every old module name, confirm each import resolves to a real file, and list entry points whose invocation commands changed so the human can re-run them.
4. Ask before using shell commands to move files; never use `git mv`. The human will handle staging and commits.
5. Update this file's layout section and the "Project structure" section of `docs/SYSTEM_DESIGN.md` when the structure is settled.

## Documentation layout

Human-facing documentation lives in `README.md` and `docs/`. The priority audience is **data science / quantitative finance first, engineering second**.

| File | Purpose | Audience |
| --- | --- | --- |
| `README.md` | Abstract of the project, and a "Documentation" section pointing to the other documents | Data science / quant and engineering |
| [Methods and Results](https://akey7.github.io/posts/aliciadata-finance/) (external blog post, not in this repo) | A short paper on the quantitative methods and results. The human writes and maintains it on their blog; don't recreate it in `docs/`. | Data science / quant finance |
| `docs/SYSTEM_DESIGN.md` | Data flow from inputs to outputs: the "How the backend works" diagrams, project structure, data folders, scripts, library modules | Engineering |
| `docs/INTERFACE_CONTRACT.md` | The backend ↔ frontend contract (see "Changing the frontend contract") | Engineering and Claude Code |
| `docs/INSTALLATION_AND_EXECUTION.md` | Installing, configuring, running, and testing the backend: dependencies, `.env`, command-line flags, "Model settings", "Running the tests" | Engineering |

Intended read orders, which links between documents should support:

- Data science / quant: `README → Methods and Results blog post → dashboard (https://aliciadata.com) → source code if curious`
- Engineering: `README → SYSTEM_DESIGN → INTERFACE_CONTRACT → tests/source → INSTALLATION_AND_EXECUTION if curious`

Rules for `README.md`:

- Everything above the "Documentation" heading must stay at or under **300 words**.
- Do not edit `README.md` on your own initiative. When a major change to the quantitative methods would be worth reflecting in it, **propose the wording to the human and edit only after approval.** Detail belongs in `docs/`, not in the README.

Put new engineering detail in the matching file under `docs/`, not in the README. Paths between files in `docs/` are relative to `docs/` (e.g. `[INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md)`); paths from the repo root include `docs/`.

## Environment and configuration

- Python 3.13 (`requires-python = ">=3.13"`), pinned to 3.13.5 in `.python-version`, managed with `uv` (project-local `.venv`). The `Dockerfile`'s `FROM` line pins the same patch version; change both together.
- The `Dockerfile` must never copy `.env` or bake in any secret or bucket setting (`.dockerignore` excludes `.env`); the container gets them at run time. Building or running the image counts as execution, so the human does it.
- Dependencies: `pyproject.toml` (`dependencies` for production, `[dependency-groups] dev` for development), locked in `uv.lock`. Claude may edit `pyproject.toml`, but must not run `uv` or install anything, and must not hand-edit `uv.lock`. Tell the human which commands to run (`uv lock`, `uv sync`). Pin every dependency as `~=X.Y.Z` (three parts: major and minor fixed, patch updates allowed). Dependabot (`.github/dependabot.yml`) opens weekly update pull requests into `develop`, plus security updates (enabled in the repository settings); the human merges each one.
- Never hard-code secrets, bucket names, or endpoints. Everything comes from `.env` via environment variables.

`.env` variable names (names only; never values):

- `MASSIVE_API_KEY` — Massive.com market data API key
- `S3_BUCKET_NAME` — name of the one S3 bucket (on Garage); `S3Uploader` passes it as `Bucket` and puts the folder in the key
- `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` (read/write/delete key), `AWS_DEFAULT_REGION` (must match Garage's configured `s3_region`), `AWS_ENDPOINT_URL_S3` (base URL of Garage's S3 API, with no bucket name in the host and no path) — boto3's standard names for the Garage key id, secret, region, and endpoint. `S3Uploader` requires all four and passes them to boto3 explicitly, so boto3 never falls back to other credentials on the machine
- `S3_PORTFOLIO_OPTIMIZATION_FOLDER`, `S3_TIME_SERIES_FOLDER` — names of the two **top-level folders (key prefixes) inside the one bucket** (see `docs/INTERFACE_CONTRACT.md`, "Where the data lives"). Dev and production share the bucket and differ only in these folder names
- Every `load_dotenv()` call passes `override=True`, so `.env` wins over the shell. Keep it that way: the `AWS_*` names are shared with every AWS tool.
- These replaced the `FSF_FRONT_END_*` names in contract v45 (and, before v13, `PORTFOLIO_OPTIMIZATION_SPACE_NAME` and `TIME_SERIES_SPACE_NAME`); old names are no longer read.

The bucket variables point the backend at either dev or production. **Be careful with anything that could upload.** A change to upload logic can overwrite what the live frontend displays. Flag any change that alters what gets uploaded, where, or under what key. In production, cron runs the container unattended every trading day, so a change reaches the production bucket on the first scheduled run after its image is installed, with no one watching; say so whenever a change affects what a normal run computes or uploads, and recommend checking it against the dev folders first.

## How to work in this repo

### Since nothing can be run

- Reason about code by reading it. Say clearly when something is untested, and never claim a change "works" or "passes." Say what you expect and why.
- After non-trivial changes, give the human a short **verification checklist**: the exact commands to run (e.g., which script, with what arguments), what output to look at, and what a correct result looks like. Prefer checks that don't hit the live bucket; if a check would upload, say so explicitly.
- You may write tests, but not run them. Test code must not read or write `input/` or `output/`. Use in-memory data or `tmp_path`-style temporary directories, and mock network and S3 calls. Tell the human how to run them.
- Keep changes small and reviewable, since the human is the only one who can run and commit. Group edits so each step is easy to verify independently, and suggest sensible commit boundaries in prose without performing git operations.
- Don't write demo or scratch scripts into the repo to "show" results. Explain in prose or in a code block in chat instead.

### Code conventions

- Match the existing style and docstring conventions in each module. Docstrings are the main source of truth about current behavior, so keep them accurate when changing a function's behavior, and update them in the same edit.
- Use type hints on new and modified functions. Keep functions pure where possible (separate computation from I/O) so they can be reasoned about and tested without running the pipeline.
- Keep network calls (Massive.com), caching (`ticker_download_manager`), and uploads (`s3_uploader`) in their existing support-module roles. Don't scatter new API or S3 calls into modeling code.
- Don't add dependencies without saying why and naming the alternative of not adding one.
- Fix obvious typos you come across in docstrings or files under `docs/` only when you're already editing that text, and don't make unrelated drive-by changes. For `README.md`, point typos out to the human instead (see "Documentation layout").

### Quant finance and statistics standards

This is the area where wrong answers look plausible, so be explicit and conservative:

- State assumptions plainly: return type (simple vs. log), annualization factor, how the risk-free rate is converted (the 3-month Treasury yield is quoted annualized and as a percent; check units), and whether prices are adjusted closes.
- Sharpe ratio and optimization constraints (long-only? weights sum to 1? bounds?) must be explicit in code and docs. Note when an input is estimated from one year of data and is therefore noisy.
- For time series work, respect temporal ordering: no look-ahead leakage in rolling or sliding-window training and evaluation. Be explicit about the forecast horizon (one-step-ahead vs. multi-step) and what RMSE is computed over.
- When proposing improvements beyond ARIMA (e.g., volatility models, other forecasting approaches, shrinkage covariance estimators, robust optimization), explain the tradeoffs and how the result will be evaluated. Prefer a baseline comparison (e.g., naive last-value forecast) so results are interpretable to a general data science audience.
- Do not present backtested or modeled results as investment advice. Keep that framing in any user-facing text you draft.

### Changing the frontend contract

@docs/INTERFACE_CONTRACT.md

The file above (`docs/INTERFACE_CONTRACT.md`) is the authoritative spec of what this backend uploads and the frontend reads. It is also human-facing documentation, so keep it readable for an engineer as well as precise for Claude Code. This repo holds the **source of truth**; the frontend repo has an identical mirror. Never change the contract, or any code that alters what it describes, without also updating `docs/INTERFACE_CONTRACT.md` (bump its version, add a changelog entry) and telling the human to copy it unchanged into the frontend repo. Never edit it in only one repo. Every version bump must also update `CONTRACT_VERSION` in `src/aliciadata_finance_backend/storage/layout.py`, which is written to every metadata file; a test (`tests/test_layout.py`) fails if the two differ.

The frontend reads what this backend uploads. Before changing any of the following, pause and describe the change and its frontend impact to the human:

- Object keys / file names in the buckets
- File formats, column names, field names, dtypes, or date formats in uploaded files
- Units or scaling of any uploaded quantity
- The set of tickers or the date range in uploaded results

Prefer additive changes (new fields/files) over breaking ones, and note a migration path if a breaking change is unavoidable. The frontend is a separate repo, so list what would need to change there but don't try to edit it.

## Working style

- Ask a clarifying question when a decision materially affects results (e.g., modeling choices, universe of assets, data windows), rather than silently choosing.
- For larger tasks (the reorganization, introducing a new model family), propose a plan first and get agreement before editing.
- Be candid about limitations and uncertainty, particularly regarding anything that can't be verified without running code.
- This is a hobby project that doubles as a portfolio piece: favor clarity, reproducibility, and explainability over cleverness.

## Keeping this file current

After the reorganization, update the "Repo layout" section. If the project gains tests, linting configuration, or new scripts, add the commands the human uses to run them (for the human to run, not Claude).

If documentation files move again, update "Documentation layout" above, the `@docs/INTERFACE_CONTRACT.md` import under "Changing the frontend contract", and every path in this file that points into `docs/`.

The "How the backend works" section of `docs/SYSTEM_DESIGN.md` has two diagrams that name source files, classes, functions, and the files each step reads, writes, and uploads. In the same change, update them whenever a pipeline step, source file, class, function, local file, or uploaded file shown there is added, renamed, moved, or removed, and keep them free of setting values such as window lengths.
