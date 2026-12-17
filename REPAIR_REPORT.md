# RunGuard AI repair report

Date: 2026-10-09

## What changed

### Authentication and persistence
- Removed the hardcoded session-signing fallback. Local development now creates a random secret persisted under the configured data directory; Railway requires `SECRET_KEY` to be set to at least 32 characters.
- Standardized SQLite storage on `DATA_DIR/app.db` (or explicit `DATABASE_PATH`) instead of hardcoding `/app/data/app.db` for every environment.
- Added safe schema migrations for existing user and prediction databases, connection cleanup, foreign-key enforcement, busy timeout, and indexes.
- Kept bcrypt verification for existing bcrypt password hashes while adding a standard-library scrypt fallback for offline local setup.
- Added username and password validation, safer session cookie settings, and reliable cleanup of database connections.

### Prediction model and evaluation
- Replaced the one-hidden-layer gradient-descent implementation with a NumPy-only MLP: 30 candles × 12 features (360 inputs), hidden layers of 64 and 32 ReLU neurons, He initialization, mini-batch Adam, L2 regularization, gradient clipping, and early stopping.
- Added horizon-purged chronological training/validation/test splits. Scalers are fitted on training samples only.
- Added a recent-return baseline and validation-only strategy selection. The app can choose the baseline when it outperforms the MLP instead of forcing the neural network to make every forecast.
- Added safe persistent model caching using NumPy `.npz` artifacts and data fingerprints. Repeat forecasts reuse trained weights until the underlying candle data changes.
- Fixed the 30-day hourly training threshold and split sizing so long horizons can still form usable validation/test windows when sufficient history exists.
- Kept forecasts anchored to the current live market price rather than the last historical candle.

### Prediction outcomes and data integrity
- Predictions now store the live-price observation timestamp and return a prediction ID to the UI.
- Outcome resolution prefers post-target live observations or real historical candles at/after the target time. It no longer treats a price from before the target as the actual outcome.
- Stored outcome timestamps are retained for auditability; the history table exposes the timestamp as a hover detail.
- Synthetic fallback is disabled by default and is not used for forecasts, charts, or real-data evaluation. If the provider is unavailable, real cached candles may be used; otherwise the app reports an error.
- Updated chart/model routes, target-time countdown handling, history direction rendering, and selected-model reporting.

### Packaging and developer experience
- Expanded the configured catalogue to 50 unique CoinGecko IDs.
- Added `.env` loading, `.env.example`, development requirements, a valid `Dockerfile`, Docker ignore rules, and Windows run/test scripts.
- Moved the API availability checker out of the pytest discovery path so running tests does not accidentally trigger dozens of external CoinGecko requests.
- Updated documentation to accurately describe chronological holdout evaluation rather than claiming a full rolling-refit simulation.
- Excluded Git history, virtual environments, generated caches, old model artifacts, local databases, session secrets, and the standalone API-key file from the repaired ZIP.

## Verification performed

- `python -m compileall -q app config.py scripts tests`: passed.
- `python -m pytest -q`: **37 tests passed**.
- Local Uvicorn smoke test: public pages `/`, `/model`, `/market`, `/charts`, `/about`, `/signup`, and `/login` loaded; model architecture rendered; `/api/coins` returned 50 assets.
- CLI smoke checks for the ingestion, backtest, and cache-check scripts: passed.
- Model-path checks exercised all configured hourly and daily horizons using generated test fixtures. These are software-path checks only, not real-market accuracy results.

## Not verified in this environment

- Live CoinGecko API requests could not be independently validated here because this environment did not have working outbound network access. API key validity, CoinGecko quota behavior, and the availability of every listed asset must be confirmed in the user's environment.
- A deployment to Railway or another host was not performed. Persistence will only survive redeploys if the host has a persistent volume mounted and `DATA_DIR` points to it; hosted deployments must set `SECRET_KEY`.
- Passing tests does not establish that the model is profitable or reliably predicts future crypto prices. The application is research/educational software, not financial advice.

## Start locally

1. Extract the ZIP.
2. Optionally copy `.env.example` to `.env` and set `COINGECKO_API_KEY`.
3. Run `run_website.bat` on Windows.
4. Open `http://127.0.0.1:8765` and create an account.
5. Run `run_tests.bat` to execute the automated suite.
