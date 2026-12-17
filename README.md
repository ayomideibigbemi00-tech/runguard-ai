# RunGuard

**Local-First Time-Series Forecasting, Leakage-Free Backtesting & Edge AIOps Engine**

RunGuard is a local-first time-series forecasting and anomaly detection platform built on **FastAPI**, **SQLite**, and a **hand-coded pure-NumPy neural network** (`DenseNetwork`). A single pluggable `DataSource` architecture powers three real-world forecasting workflows with zero duplicated modeling code:

1. **RunGuard Ops (Edge AIOps & GPU Telemetry)** — Zero-API-key local telemetry (`psutil` + `nvidia-smi`) persisted to SQLite, with 1h–24h resource forecasting, upcoming RAM/VRAM exhaustion alerts, residual anomaly detection, and a local JSON API ready for agent tools like **Tinsel Connect**.
2. **Custom CSV Forecasting & Backtesting Workbench** — Upload any timestamped business dataset (sales, energy load, web traffic, KPIs) to run automated leakage-free chronological backtesting comparing **Naive Persistence**, **Seasonal Naive**, **NumPy `DenseNetwork`**, and **LightGBM** (with an automatic pure-NumPy **Ridge Regression** fallback), inspect interactive Chart.js plots, and export multi-step forecasts as CSV.
3. **Market Forecasting (CoinGecko Adapter)** — Multi-horizon hourly/daily forecasting over 50 crypto assets with live-price anchoring, rate-limit retry queues, and target-time outcome resolution. *(Educational/research use only, not financial advice.)*

---

## Core Architecture

```text
                ┌─────────────────────────┐
                │   Pluggable DataSource  │
                │  (TimeSeriesFrame +     │
                │   Explicit Gap Policy)  │
                └───────────┬─────────────┘
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
 TelemetryDataSource   CsvDataSource     CoinGeckoDataSource
 (psutil + nvidia-smi) (Business CSVs)   (50 Crypto Assets)
        └───────────────────┼───────────────────┘
                            ▼
         app/services/features.py + app/services/engine.py
         • Zero-safe target modes (delta / level / pct_return)
         • Horizon-purged chronological train / val / test splits
         • Train-only scaling & validation-only strategy selection
         • Leakage-free validation residual stats (mean / std / p95)
         • Safe NumPy .npz weight caching (allow_pickle=False)
                            ▼
                app/model/network.py (DenseNetwork)
         • Pure-NumPy 2-layer ReLU MLP, He init, Adam, L2,
           global gradient clipping & early stopping
```

### Why Leakage-Free Backtesting Matters
- **Horizon-sized purge gaps**: training samples whose `t + horizon` label reaches into the validation or test window are purged before fitting.
- **Train-only scaling**: feature and target scalers are fitted strictly on the training split.
- **Validation-only model selection & residual stats**: winning model choice and anomaly residual distributions (`val_residual_mean`, `val_residual_std`, `val_residual_p95`) are computed strictly on the validation window—never on held-out test data.
- **Explicit timestamp gap handling**: `TimeSeriesFrame` supports `ignore`, `flag` (exposes `gap_steps` for skipped weekends/business days), `ffill`, and `interpolate` (regularizes hourly cadence across laptop sleep pauses).

---

## Quick Start (Local)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` (or jump straight to `/workbench` for the Custom CSV Workbench).

### Run Tests & Linting

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
ruff check .
```

All tests run against an isolated temporary SQLite database with zero external network calls.

---

## RunGuard Ops (Edge AIOps & Tinsel Connect API)

When the FastAPI app starts (with `TELEMETRY_ENABLED=true`), a background loop samples local CPU %, RAM %, Disk Read/Write MB/s (`psutil`), and NVIDIA GPU VRAM %, temperature, and core utilization (`nvidia-smi`) into SQLite every `TELEMETRY_INTERVAL_SECONDS` (default `60s`). You can also run the standalone collector:

```bash
python scripts/collect_telemetry.py --interval 60
```

### Local JSON Tool Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/ops/summary?horizons=1,6,24` | Unified Tinsel Connect local-tool payload: overall health (`ok \| warning \| critical`), live snapshot, prioritized threshold/residual alerts, and per-metric forecasts. |
| `GET /api/ops/forecast?metric=ram_pct&horizons=1,6,12,24` | Multi-horizon forecast (`1h`–`24h`) with 95% validation-residual confidence bounds and exhaustion ETA alerts. |
| `GET /api/ops/current?record=false` | Live host + GPU snapshot (pass `record=true` to persist immediately). |
| `GET /api/ops/history?metric=ram_pct&limit=200` | Historical SQLite telemetry rows. |
| `GET /api/ops/metrics` | Supported metrics, thresholds, and stored sample count. |

---

## Custom CSV Forecasting & Backtesting Workbench

Visit **`/workbench`** in the browser (or use the API directly):

- **Auto-schema inspection** (`POST /api/workbench/inspect`): detects timestamp column, numeric target, covariates, and cadence.
- **4-Model Benchmark** (`POST /api/workbench/run`): runs Naive Persistence, Seasonal Naive, NumPy `DenseNetwork`, and LightGBM (falling back cleanly to pure-NumPy Ridge Regression if `lightgbm` is unavailable) on identical horizon-purged chronological splits.
- **Interactive Charts & CSV Export** (`GET /api/workbench/runs/{run_id}/forecast.csv`): plots held-out test predictions vs. actuals, plots multi-step future forecasts with widening 95% confidence bands, and provides one-click forecast CSV downloads.
- Includes a built-in **Load Sample Sales CSV** button (`GET /api/workbench/sample-csv`) for instant demos.

---

## Configuration

| Variable | Purpose |
|---|---|
| `DATA_DIR` | Directory for SQLite database, caches, `.npz` models, and workbench CSV exports. |
| `DATABASE_PATH` | Optional explicit SQLite path (default `DATA_DIR/app.db`). |
| `SECRET_KEY` | Session signing secret (auto-generated locally if blank; required in Railway hosting). |
| `TELEMETRY_ENABLED` | Enable/disable background local telemetry collection (default `true`). |
| `TELEMETRY_INTERVAL_SECONDS` | Local telemetry sampling interval in seconds (default `60`). |
| `COINGECKO_API_KEY` | Optional CoinGecko Demo/Pro API key for crypto endpoints. |
| `COINGECKO_REQUESTS_PER_MINUTE` | Local CoinGecko throttle limit (default `30`). |

---

## Project Layout

- `app/model/network.py` — Pure-NumPy `DenseNetwork` (MLP with He init, Adam, L2, gradient clipping, early stopping).
- `app/services/sources/` — Pluggable `DataSource` protocol & adapters (`base.py`, `telemetry.py`, `csv_source.py`, `coingecko.py`).
- `app/services/features.py` — Unified lag, rolling, and cyclical feature engineering & sliding-window builder.
- `app/services/engine.py` — Domain-agnostic training, horizon purging, validation-only selection, residual stats, and safe `.npz` caching.
- `app/services/telemetry.py` & `app/services/ops.py` — Local `psutil`/`nvidia-smi` SQLite collector, 1h–24h Ops forecasting, and exhaustion/residual alerting.
- `app/services/workbench.py` — Custom CSV 4-model benchmark (Naive, Seasonal Naive, NumPy MLP, LightGBM/Ridge) and CSV export.
- `app/services/predictor.py` & `app/services/backtest.py` — Backward-compatible crypto facades.
- `app/main.py` & `app/templates/` — FastAPI routes, Ops JSON API, and interactive UI (`/workbench`, `/charts`, `/predict`, `/history`).
- `scripts/collect_telemetry.py` — Standalone headless local telemetry collector.
- `tests/` — Automated test suite covering the NumPy MLP, generic engine, gap policies, Ops telemetry/alerts, CSV workbench, and legacy crypto contracts.
