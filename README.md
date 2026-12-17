# RunGuard AI

**Multi-Horizon Cryptocurrency Forecasting with a NumPy Neural Network**

RunGuard AI is a website-first cryptocurrency forecasting project built with FastAPI and a neural network implemented directly in NumPy. It uses CoinGecko market data, shows current prices, supports hourly and daily forecast horizons, and stores prediction outcomes for later evaluation.

> **Research/educational software, not financial advice.** Crypto prices are noisy and can move sharply. A low historical error does not guarantee future performance. Never treat a forecast as a promise or invest money you cannot afford to lose.

## Features

- 50 CoinGecko assets, selected by CoinGecko API ID.
- Hourly horizons from 1 hour up to 30 days, plus daily horizons from 1 to 30 days.
- Live market-price anchoring: forecasted returns are applied to the current price fetched for that request.
- NumPy-only MLP with two ReLU hidden layers, He initialization, mini-batch Adam, gradient clipping, L2 regularization, and early stopping.
- A recent-return baseline is evaluated alongside the MLP. Strategy selection uses validation data, not the final test window.
- Chronological train/validation/test windows with horizon-sized purge gaps to reduce label leakage.
- Account registration/login, signed sessions, SQLite prediction history, and target-time outcome resolution.
- Four visual themes, responsive templates, charts, market pages, and history view.
- CoinGecko request throttling and a persistent retry queue for rate-limited ingestion.
- No synthetic-price fallback is used for forecasts, chart endpoints, ingestion audits, or reported evaluation. If CoinGecko is unavailable, the app uses cached **real** candles when available or shows an error.

## Requirements

- Python 3.11 recommended.
- A CoinGecko API key is optional. Without one, the public API's lower rate limits apply.
- Network access is needed to fetch current prices and refresh market data. Cached real candles can be used when refresh requests fail.

## Run locally on Windows

1. Extract this ZIP to a normal folder, for example `C:\Users\YourUser\Documents\runguard_work`.
2. Copy `.env.example` to `.env`. Leave `COINGECKO_API_KEY` blank if you do not have a key. The app creates a persistent random local session secret automatically when `SECRET_KEY` is blank.
3. Double-click `run_website.bat`, or run these commands in PowerShell from the project folder:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765
   ```

4. Open `http://127.0.0.1:8765`.
5. Create an account before using the prediction page. Passwords must contain at least 8 characters.

To run tests locally:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite uses an isolated temporary database and does not call the real CoinGecko API as part of normal test collection.

## Configuration

| Variable | Purpose |
|---|---|
| `COINGECKO_API_KEY` | Optional CoinGecko Demo/Pro API key. Keep it in environment variables or `.env`, never commit it. |
| `COINGECKO_BASE_URL` | API base URL, default `https://api.coingecko.com/api/v3`. |
| `COINGECKO_VS_CURRENCY` | Quote currency, default `usd`. |
| `CACHE_EXPIRY_HOURS` | Cache freshness window, default 24 hours. |
| `REQUEST_TIMEOUT_SECONDS` | HTTP request timeout. |
| `COINGECKO_REQUESTS_PER_MINUTE` | Local request limit, default 30; use a lower value to be conservative. |
| `DATA_DIR` | Directory for SQLite database, market caches, retry state, live-price snapshots, and model/backtest artifacts. |
| `SECRET_KEY` | Stable signing secret for sessions. Set a strong random value in hosting. |
| `DATABASE_PATH` | Optional explicit SQLite file path; otherwise `DATA_DIR/app.db`. |

Generate a production session secret with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

## Deployment notes

- The included `Dockerfile` works with a platform that supports Docker deployments. Railway configuration is also included.
- Configure `SECRET_KEY` in the hosting service's environment. The app intentionally refuses to start on Railway if this is missing.
- Attach a **persistent volume** and set `DATA_DIR` to its mount path. Without persistent storage, SQLite accounts, prediction history, cached data, and snapshots may disappear during redeploys.
- Never commit `.env`, `.session_secret`, API keys, a local database, `.git`, or a virtual environment. Rotate any API key that was previously included in a shared archive.
- On hosted environments, use HTTPS. Session cookies are HTTP-only and `SameSite=Lax`; they are marked `Secure` when HTTPS/Railway is detected.

## Model and evaluation

The MLP receives a flattened 30-candle window containing 12 engineered features per candle (360 inputs total): OHLCV, short returns, moving averages, rolling volatility, and candle range. Input and target scalers are fitted on the training window only. Trained weights and scalers are cached as safe NumPy `.npz` files keyed to the data fingerprint and forecast horizon, so repeat predictions reuse the model until the source data changes. The model predicts a future percentage return; that return is converted to a price using the latest live price, not an old candle close.

The validation window chooses between the MLP and a recent-return baseline. A separate chronological test window reports out-of-sample results. Horizon-sized gaps between splits prevent training targets near a boundary from reaching into the next window. The `/api/backtest` endpoint reports the MLP and baseline metrics side by side.

This is a chronological holdout evaluation, **not** a full rolling-refit trading simulation. Do not describe it as a profitable trading strategy or a guaranteed predictor.

## Main folders

- `app/main.py` – FastAPI routes and page handlers.
- `app/auth.py` – password hashing and signed sessions.
- `app/db.py` – SQLite database path and schema migrations.
- `app/model/network.py` – NumPy neural network implementation.
- `app/services/predictor.py` – feature preparation, leakage-aware split, model selection, live-price anchoring.
- `app/services/data.py` – CoinGecko API client, real-data cache, throttling, retry queue.
- `app/services/live_prices.py` – timestamped live-price snapshots.
- `app/services/predictions.py` – prediction history and target-time resolution.
- `app/services/backtest.py` – held-out model/baseline evaluation.
- `app/templates/`, `app/static/` – web interface.
- `tests/` – automated checks.
- `scripts/` – ingestion, backtesting, and optional coin-cache checks.

## Data ingestion and evaluation scripts

To ingest historical candles for all configured coins and intervals, run `run_data_ingest.bat` on Windows. This may consume many CoinGecko requests. Rate-limited jobs are persisted for later retry.

To run the full historical evaluation, use `run_full_backtest.bat` or:

```bash
python scripts/run_full_backtest.py --coins bitcoin ethereum --intervals hourly daily
```

A full 50-coin run can take a long time and may be limited by CoinGecko quotas. Start with a small subset first.
