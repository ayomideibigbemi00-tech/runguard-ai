import asyncio
import os
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.auth import (
    create_session_token,
    get_current_user,
    hash_password,
    validate_secret_configuration,
    verify_password,
)
from app.db import get_db, init_db
from app.services.background import prediction_resolver_loop, telemetry_collector_loop
from app.services.backtest import walk_forward_backtest
from app.services.data import (
    fetch_current_prices,
    load_candles,
    normalize_coin_id,
    retry_queue_status,
)
from app.services.ops import forecast_ops_metric, get_ops_summary
from app.services.predictions import (
    list_predictions,
    prediction_summary,
    resolve_due_predictions,
)
from app.services.predictor import predict
from app.services.sources.csv_source import (
    CsvDataSource,
    inspect_csv_dataframe,
    parse_csv_bytes,
)
from app.services.sources.telemetry import (
    TELEMETRY_METRIC_SPECS,
    validate_telemetry_metric,
)
from app.services.telemetry import (
    collect_snapshot,
    query_telemetry_samples,
    record_telemetry_sample,
    telemetry_sample_count,
)
from app.services.workbench import (
    generate_sample_sales_csv,
    load_workbench_csv,
    run_csv_workbench,
)
from config import (
    COIN_MAP,
    COINS,
    FEATURES,
    HORIZONS,
    TELEMETRY_ENABLED,
    TELEMETRY_INTERVAL_SECONDS,
    WINDOW_SIZE,
)

ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(_app):
    validate_secret_configuration()
    init_db()
    tasks = [asyncio.create_task(prediction_resolver_loop())]
    if TELEMETRY_ENABLED:
        tasks.append(asyncio.create_task(telemetry_collector_loop(TELEMETRY_INTERVAL_SECONDS)))
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass


app = FastAPI(title='Runguard AI', version='3.2.0', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')
templates = Jinja2Templates(directory=ROOT / 'templates')

class PredictRequest(BaseModel):
    coin_id: str
    interval: str
    horizon: int

def base_context(request: Request, user=None):
    return {
        'request': request,
        'themes': ['light', 'dark', 'rose', 'amber'],
        'coins': COINS,
        'features': FEATURES,
        'window_size': WINDOW_SIZE,
        'user': user,
    }

@app.get('/signup', response_class=HTMLResponse)
def signup_page(request: Request):
    return templates.TemplateResponse(request=request, name='signup.html', context=base_context(request))

@app.post('/signup')
def signup(request: Request, username: str = Form(...), password: str = Form(...)):
    username = username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,40}", username):
        return templates.TemplateResponse(
            request=request, name='signup.html',
            context={**base_context(request), 'error': 'Username must be 3–40 characters and use only letters, numbers, dots, underscores, or hyphens.'},
            status_code=400,
        )
    if len(password) < 8:
        return templates.TemplateResponse(
            request=request, name='signup.html',
            context={**base_context(request), 'error': 'Password must contain at least 8 characters.'},
            status_code=400,
        )
    try:
        password_hash = hash_password(password)
    except ValueError as exc:
        return templates.TemplateResponse(request=request, name='signup.html', context={**base_context(request), 'error': str(exc)}, status_code=400)
    conn = get_db()
    try:
        cur = conn.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", (username, password_hash))
        conn.commit()
        user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        return templates.TemplateResponse(request=request, name='signup.html', context={**base_context(request), 'error': 'That username is already taken.'}, status_code=409)
    finally:
        conn.close()
    token = create_session_token(user_id)
    response = RedirectResponse(url='/', status_code=303)
    response.set_cookie("session", token, httponly=True,
                        secure=bool(request.url.scheme == 'https' or os.getenv('RAILWAY_ENVIRONMENT') or os.getenv('RENDER')),
                        samesite='lax', max_age=86400, path='/')
    return response

@app.get('/login', response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse(request=request, name='login.html', context=base_context(request))

@app.post('/login')
def login(request: Request, username: str = Form(...), password: str = Form(...)):
    conn = get_db()
    try:
        user = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    finally:
        conn.close()
    if not user or not verify_password(password, user['password_hash']):
        return templates.TemplateResponse(request=request, name='login.html', context={**base_context(request), 'error': 'Invalid username or password'})
    token = create_session_token(user['id'])
    response = RedirectResponse(url='/', status_code=303)
    response.set_cookie("session", token, httponly=True, secure=bool(request.url.scheme == 'https' or os.getenv('RAILWAY_ENVIRONMENT') or os.getenv('RENDER')),
                        samesite='lax', max_age=86400, path='/')
    return response

@app.get('/logout')
def logout():
    response = RedirectResponse(url='/', status_code=302)
    response.delete_cookie("session", path='/', httponly=True, samesite='lax')
    return response

@app.get('/', response_class=HTMLResponse)
def home(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(request=request, name='index.html', context={**base_context(request, user), 'page': 'home'})

@app.get('/model', response_class=HTMLResponse)
def model_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(request=request, name='model.html', context={**base_context(request, user), 'page': 'model'})

@app.get('/market', response_class=HTMLResponse)
def market_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(request=request, name='market.html', context={**base_context(request, user), 'page': 'market'})

@app.get('/history', response_class=HTMLResponse)
def history_page(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url='/login', status_code=302)
    resolve_due_predictions(user_id=user['id'])
    return templates.TemplateResponse(request=request, name='history.html', context={**base_context(request, user), 'page': 'history'})

@app.get('/charts', response_class=HTMLResponse)
def charts_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(request=request, name='charts.html', context={**base_context(request, user), 'page': 'charts'})

@app.get('/predict', response_class=HTMLResponse)
def predict_page(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url='/login', status_code=302)
    return templates.TemplateResponse(request=request, name='prediction.html', context={**base_context(request, user), 'page': 'predict', 'horizons': HORIZONS, 'selected_coin': 'bitcoin', 'selected_interval': 'hourly', 'selected_horizon': 1})

@app.post('/predict', response_class=HTMLResponse)
def predict_form(request: Request, coin_id: str = Form(...), interval: str = Form(...), horizon: int = Form(...)):
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url='/login', status_code=302)
    context = {**base_context(request, user), 'page': 'predict', 'horizons': HORIZONS, 'selected_coin': coin_id, 'selected_interval': interval, 'selected_horizon': horizon}
    try:
        coin_id = normalize_coin_id(coin_id)
        if interval not in HORIZONS or horizon not in HORIZONS[interval]:
            raise ValueError('Invalid candle interval or prediction horizon.')
        result = predict(coin_id, interval, horizon, user_id=user['id'])
        context['prediction'] = {**result.__dict__, 'coin_id': coin_id, 'coin_name': COIN_MAP[coin_id]['name'], 'symbol': COIN_MAP[coin_id]['symbol']}
    except Exception as exc:  # noqa: BLE001
        context['prediction_error'] = str(exc)
    return templates.TemplateResponse(request=request, name='prediction.html', context=context)

@app.get('/about', response_class=HTMLResponse)
def about_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(request=request, name='about.html', context={**base_context(request, user), 'page': 'about'})


@app.get('/workbench', response_class=HTMLResponse)
def workbench_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(
        request=request,
        name='workbench.html',
        context={**base_context(request, user), 'page': 'workbench'},
    )


@app.get('/ops', response_class=HTMLResponse)
def ops_page(request: Request):
    user = get_current_user(request)
    return templates.TemplateResponse(
        request=request,
        name='ops.html',
        context={**base_context(request, user), 'page': 'ops'},
    )

@app.get('/api/coins')
def api_coins():
    return {'coins': COINS, 'count': len(COINS)}

@app.post('/api/predict')
def api_predict(payload: PredictRequest, request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail='Authentication required')
    try:
        coin_id = normalize_coin_id(payload.coin_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail='Unsupported coin.') from exc
    if payload.interval not in HORIZONS or payload.horizon not in HORIZONS[payload.interval]:
        raise HTTPException(status_code=400, detail='Invalid interval or horizon.')
    try:
        result = predict(coin_id, payload.interval, payload.horizon, user_id=user['id'])
        data = result.__dict__
        data['coin_id'] = coin_id
        data['coin_name'] = COIN_MAP[coin_id]['name']
        data['symbol'] = COIN_MAP[coin_id]['symbol']
        return data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@app.post('/api/backtest')
def api_backtest(payload: PredictRequest, request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail='Authentication required')
    try:
        coin_id = normalize_coin_id(payload.coin_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail='Unsupported coin.') from exc
    if payload.interval not in HORIZONS or payload.horizon not in HORIZONS[payload.interval]:
        raise HTTPException(status_code=400, detail='Invalid interval or horizon.')
    try:
        return walk_forward_backtest(coin_id, payload.interval, payload.horizon)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@app.get('/api/predictions')
def api_predictions(request: Request, limit: int = 100, status: str | None = None, coin_id: str | None = None):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail='Authentication required')
    try:
        resolved = resolve_due_predictions(user_id=user['id'])
        records = list_predictions(user_id=user['id'], limit=limit, status=status, coin_id=coin_id)
        return {'predictions': records, 'resolved_now': len(resolved), 'summary': prediction_summary(user_id=user['id'])}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get('/api/predictions/summary')
def api_predictions_summary(request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail='Authentication required')
    return prediction_summary(user_id=user['id'])

@app.get('/api/predictions/{prediction_id}')
def api_prediction(prediction_id: str, request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail='Authentication required')
    resolve_due_predictions(user_id=user['id'])
    records = list_predictions(user_id=user['id'], limit=500)
    for record in records:
        if str(record.get('prediction_id')) == prediction_id:
            return record
    raise HTTPException(status_code=404, detail='Prediction not found.')

@app.get('/api/data-queue')
def api_data_queue():
    return retry_queue_status()

@app.get('/api/prices')
def api_prices(coin: str | None = None):
    try:
        prices = fetch_current_prices()
        if coin:
            coin = normalize_coin_id(coin)
            if coin in prices:
                return {'prices': {coin: prices[coin]}, 'count': 1}
            else:
                return {'prices': {}, 'count': 0}
        return {'prices': prices, 'count': len(prices)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.get('/api/chart/{coin_id}')
def api_chart(coin_id: str):
    try:
        coin_id = normalize_coin_id(coin_id)
        df, fallback = load_candles(coin_id, 'hourly', force_refresh=False, allow_fallback=False)
        df = df.tail(100)
        labels = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M').tolist()
        prices = df['close'].tolist()
        return {'labels': labels, 'prices': prices, 'coin_id': coin_id, 'source': 'synthetic' if fallback else 'coingecko'}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@app.get('/api/movers')
def api_movers():
    try:
        prices = fetch_current_prices()
        if not prices:
            return {'gainers': [], 'losers': []}
        coin_list = list(prices.values())
        sorted_by_change = sorted(coin_list, key=lambda x: x.get('price_change_percentage_24h', 0), reverse=True)
        gainers = sorted_by_change[:5]
        losers = sorted_by_change[-5:]
        id_map = {v['symbol']: k for k, v in prices.items()}
        gainers = [{**coin, 'id': id_map.get(coin['symbol'], '')} for coin in gainers]
        losers = [{**coin, 'id': id_map.get(coin['symbol'], '')} for coin in losers]
        return {'gainers': gainers, 'losers': losers}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.get('/api/status')
def api_status():
    status = {}
    for interval in ('hourly', 'daily'):
        try:
            df, fallback = load_candles('bitcoin', interval, allow_fallback=False)
            status[interval] = {'rows': len(df), 'source': 'synthetic' if fallback else 'coingecko'}
        except Exception as exc:  # noqa: BLE001
            status[interval] = {'error': str(exc)}
    return status


# --- RunGuard Ops: Local Edge Telemetry & Tinsel Connect JSON API ---


@app.get('/api/ops/metrics')
def api_ops_metrics():
    return {
        'metrics': [
            {'metric': key, **spec}
            for key, spec in TELEMETRY_METRIC_SPECS.items()
        ],
        'sample_count': telemetry_sample_count(),
        'telemetry_enabled': TELEMETRY_ENABLED,
        'interval_seconds': TELEMETRY_INTERVAL_SECONDS,
    }


@app.get('/api/ops/current')
def api_ops_current(record: bool = False):
    try:
        snapshot = record_telemetry_sample() if record else collect_snapshot()
        return {'snapshot': snapshot, 'recorded': bool(record)}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get('/api/ops/history')
def api_ops_history(metric: str | None = None, limit: int = 200, since_utc: str | None = None):
    if metric is not None:
        try:
            metric = validate_telemetry_metric(metric)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    df = query_telemetry_samples(limit=limit, since_utc=since_utc)
    if df.empty:
        return {'metric': metric, 'count': 0, 'samples': []}
    work = df.copy()
    work['timestamp_utc'] = work['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    cols = ['timestamp_utc', metric] if metric else ['timestamp_utc', *TELEMETRY_METRIC_SPECS]
    cols = [c for c in cols if c in work.columns]
    records = work[cols].where(work[cols].notna(), None).to_dict(orient='records')
    return {'metric': metric, 'count': len(records), 'samples': records}


@app.get('/api/ops/forecast')
def api_ops_forecast(metric: str = 'ram_pct', horizons: str = '1,6,12,24', frequency: str = '1h'):
    try:
        return forecast_ops_metric(metric, horizons=horizons, frequency=frequency)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get('/api/ops/summary')
def api_ops_summary(horizons: str = '1,6,24', metrics: str | None = None, frequency: str = '1h'):
    """Unified local-tool JSON endpoint for Tinsel Connect and Ops monitoring."""
    try:
        metric_list = [m.strip() for m in metrics.split(',') if m.strip()] if metrics else None
        return get_ops_summary(metrics=metric_list, horizons=horizons, frequency=frequency)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# --- RunGuard Workbench: Custom CSV Forecasting & Backtesting API ---


@app.get('/api/workbench/sample-csv')
def api_workbench_sample_csv():
    return PlainTextResponse(
        content=generate_sample_sales_csv(days=240),
        media_type='text/csv',
        headers={'Content-Disposition': 'attachment; filename="sample_retail_sales.csv"'},
    )


@app.post('/api/workbench/inspect')
async def api_workbench_inspect(file: Annotated[UploadFile, File(...)]):
    try:
        raw = await file.read()
        df = parse_csv_bytes(raw)
        schema = inspect_csv_dataframe(df)
        return {'filename': file.filename or 'uploaded.csv', **schema}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post('/api/workbench/run')
async def api_workbench_run(
    file: Annotated[UploadFile, File(...)],
    timestamp_col: str | None = Form(default=None),
    target_col: str | None = Form(default=None),
    covariate_cols: str | None = Form(default=None),
    horizon: int = Form(default=1),
    forecast_steps: int = Form(default=14),
    target_mode: str = Form(default='delta'),
    gap_policy: str = Form(default='flag'),
    seasonal_period: int | None = Form(default=None),
    test_fraction: float = Form(default=0.15),
):
    try:
        raw = await file.read()
        cov_list = (
            [c.strip() for c in covariate_cols.split(',') if c.strip()]
            if covariate_cols is not None and covariate_cols.strip()
            else None
        )
        source = CsvDataSource.from_bytes(
            raw,
            dataset_name=file.filename or 'uploaded.csv',
            timestamp_col=timestamp_col or None,
            target_col=target_col or None,
            covariate_cols=cov_list,
            target_mode=target_mode,  # type: ignore[arg-type]
            gap_policy=gap_policy,  # type: ignore[arg-type]
        )
        frame = source.load_series()
        return run_csv_workbench(
            frame,
            horizon=horizon,
            forecast_steps=forecast_steps,
            seasonal_period=seasonal_period,
            test_fraction=test_fraction,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get('/api/workbench/runs/{run_id}/forecast.csv')
def api_workbench_download_csv(run_id: str):
    csv_text = load_workbench_csv(run_id)
    if csv_text is None:
        raise HTTPException(status_code=404, detail='Forecast CSV not found for this run.')
    return PlainTextResponse(
        content=csv_text,
        media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="runguard_forecast_{run_id}.csv"'},
    )