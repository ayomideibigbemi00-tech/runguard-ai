from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
import tempfile

import numpy as np
import pandas as pd

from config import FEATURES, HORIZONS, WINDOW_SIZE, MODELS_DIR
from app.model.network import NeuralNetwork
from app.services.data import fetch_current_prices, load_candles, normalize_coin_id
from app.services.predictions import save_prediction


class PredictionResult:
    def __init__(self, predicted_price, current_price, change_pct, direction, interval, horizon, horizon_label,
                 strategy, validation_mae_pct, baseline_validation_mae_pct, current_price_observed_at_utc, target_time_utc):
        self.predicted_price = float(predicted_price)
        self.current_price = float(current_price)
        self.change_pct = float(change_pct)
        self.direction = direction
        self.interval = interval
        self.horizon = int(horizon)
        self.horizon_label = horizon_label
        self.strategy = strategy
        self.validation_mae_pct = float(validation_mae_pct)
        self.baseline_validation_mae_pct = float(baseline_validation_mae_pct)
        self.current_price_observed_at_utc = current_price_observed_at_utc
        self.target_time_utc = target_time_utc
        self.source = 'CoinGecko live price + historical candles'
        self.prediction_status = 'pending'
        self.prediction_id = None


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['return_1'] = df['close'].pct_change(1)
    df['return_3'] = df['close'].pct_change(3)
    df['return_6'] = df['close'].pct_change(6)
    df['sma_7'] = df['close'].rolling(window=7).mean()
    df['sma_20'] = df['close'].rolling(window=20).mean()
    df['volatility_7'] = df['close'].pct_change().rolling(window=7).std()
    df['range_pct'] = (df['high'] - df['low']) / df['close'].replace(0, np.nan)
    return df[FEATURES]


def _supervised_windows(df: pd.DataFrame, horizon: int):
    features_df = _engineer_features(df)
    future_close = df['close'].shift(-horizon)
    target = ((future_close / df['close'].replace(0, np.nan)) - 1.0).rename('target')
    combined = pd.concat([features_df, target], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(combined) < max(80, horizon + WINDOW_SIZE + 40):
        raise ValueError(f"Not enough clean historical candles for a {horizon}-step forecast (got {len(combined)} samples).")
    feature_values = combined[FEATURES].to_numpy(dtype=np.float64)
    targets = combined['target'].to_numpy(dtype=np.float64)
    anchors = combined['close'].to_numpy(dtype=np.float64)
    windows, window_targets, window_anchors = [], [], []
    for end in range(WINDOW_SIZE - 1, len(combined)):
        windows.append(feature_values[end - WINDOW_SIZE + 1:end + 1].reshape(-1))
        window_targets.append(targets[end])
        window_anchors.append(anchors[end])
    return np.asarray(windows), np.asarray(window_targets), np.asarray(window_anchors)


def _price_mae_pct(anchor: np.ndarray, returns: np.ndarray, actual_returns: np.ndarray) -> float:
    actual_price = anchor * (1.0 + actual_returns)
    predicted_price = anchor * (1.0 + returns)
    denom = np.maximum(np.abs(actual_price), 1e-12)
    return float(np.mean(np.abs(predicted_price - actual_price) / denom) * 100.0)


def _train_model(df: pd.DataFrame, horizon: int, test_fraction: float = 0.15):
    """Train on flattened 30-candle windows with chronological, horizon-purged splits.

    Strategy selection uses the validation region only. The final test region is
    never used to choose between the MLP and the recent-return baseline.
    """
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if not 0.10 <= float(test_fraction) <= 0.30:
        raise ValueError("test_fraction must be between 0.10 and 0.30")
    required = {'open', 'high', 'low', 'close', 'volume'}
    if not required.issubset(df.columns):
        raise ValueError(f"Historical candles are missing columns: {sorted(required - set(df.columns))}")

    X, y, anchors = _supervised_windows(df, horizon)
    n = len(X)
    # Keep the nominal 70% training region where possible, but shrink it for
    # very long horizons so both purged validation and test windows still exist.
    train_boundary = min(int(n * 0.70), n - horizon - 20)
    # Long forecast horizons consume a purge gap at each split. Ensure the
    # validation region still has at least 10 samples after that gap.
    validation_boundary = max(int(n * (1.0 - float(test_fraction))), train_boundary + horizon + 10)
    validation_boundary = min(validation_boundary, n - 10)
    train_stop = train_boundary - horizon
    validation_stop = validation_boundary - horizon
    validation_start = train_boundary
    test_start = validation_boundary
    if train_stop < 30 or validation_stop - validation_start < 10 or n - test_start < 10:
        raise ValueError("Not enough samples after purging overlapping forecast horizons.")

    X_train_raw, y_train = X[:train_stop], y[:train_stop]
    X_val_raw, y_val, anchor_val = X[validation_start:validation_stop], y[validation_start:validation_stop], anchors[validation_start:validation_stop]
    X_test_raw, y_test, anchor_test = X[test_start:], y[test_start:], anchors[test_start:]

    x_mean = X_train_raw.mean(axis=0)
    raw_std = X_train_raw.std(axis=0)
    x_std = np.where(raw_std < 1e-8, 1.0, raw_std)
    scale_x = lambda values: np.clip((values - x_mean) / x_std, -5.0, 5.0)
    X_train, X_val, X_test = scale_x(X_train_raw), scale_x(X_val_raw), scale_x(X_test_raw)

    y_mean = float(y_train.mean())
    y_std = float(y_train.std())
    if y_std < 1e-8:
        y_std = 1.0
    y_train_scaled = (y_train - y_mean) / y_std
    y_val_scaled = (y_val - y_mean) / y_std

    model = NeuralNetwork(input_size=X_train.shape[1], hidden_size=64, learning_rate=0.001, seed=7)
    model.train(X_train, y_train_scaled, epochs=180, X_val=X_val, y_val=y_val_scaled, patience=24, batch_size=64)

    val_pred_scaled = np.nan_to_num(model.predict(X_val), nan=0.0, posinf=5.0, neginf=-5.0)
    val_pred_return = np.clip(val_pred_scaled * y_std + y_mean, -0.9, 5.0)
    lookback = min(max(2, horizon), len(y_train))
    baseline_return = float(np.mean(y_train[-lookback:]))
    baseline_val_returns = np.full_like(y_val, baseline_return)

    model_mae = _price_mae_pct(anchor_val, val_pred_return, y_val)
    baseline_mae = _price_mae_pct(anchor_val, baseline_val_returns, y_val)
    strategy = 'NeuralNetwork' if model_mae <= baseline_mae else 'RecentReturnBaseline'

    # Final test metrics are diagnostic only; they do not influence strategy choice.
    test_pred_scaled = np.nan_to_num(model.predict(X_test), nan=0.0, posinf=5.0, neginf=-5.0)
    test_pred_return = np.clip(test_pred_scaled * y_std + y_mean, -0.9, 5.0)
    selected_test_return = test_pred_return if strategy == 'NeuralNetwork' else np.full_like(y_test, baseline_return)
    test_mae = _price_mae_pct(anchor_test, selected_test_return, y_test)
    baseline_test_mae = _price_mae_pct(anchor_test, np.full_like(y_test, baseline_return), y_test)

    return {
        'model': model, 'x_mean': x_mean, 'x_std': x_std, 'y_mean': y_mean, 'y_std': y_std,
        'validation_mae_pct': float(model_mae),
        'baseline_validation_mae_pct': float(baseline_mae), 'strategy': strategy,
        'baseline_return': baseline_return, 'test_mae_pct': float(test_mae),
        'baseline_test_mae_pct': float(baseline_test_mae),
        'test_actual_returns': y_test.copy(), 'test_model_returns': test_pred_return.copy(),
        'test_selected_returns': selected_test_return.copy(), 'test_baseline_returns': np.full_like(y_test, baseline_return),
    }


def _data_fingerprint(coin_id: str, interval: str, horizon: int, df: pd.DataFrame) -> str:
    columns = [name for name in ('timestamp', 'open', 'high', 'low', 'close', 'volume') if name in df.columns]
    digest = hashlib.sha256(pd.util.hash_pandas_object(df[columns], index=False).values.tobytes()).hexdigest()
    versioned = hashlib.sha256(f"mlp-window-v2|{coin_id}|{interval}|{horizon}|{digest}".encode()).hexdigest()[:16]
    return f"{coin_id}_{interval}_{horizon}_{versioned}"


def _save_model_cache(cache_key: str, trained: dict) -> None:
    """Persist trained NumPy weights and scalers without pickle/object deserialization."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = trained['model']
    payload = {
        'x_mean': trained['x_mean'], 'x_std': trained['x_std'],
        'y_mean': np.asarray(trained['y_mean']), 'y_std': np.asarray(trained['y_std']),
        'validation_mae_pct': np.asarray(trained['validation_mae_pct']),
        'baseline_validation_mae_pct': np.asarray(trained['baseline_validation_mae_pct']),
        'baseline_return': np.asarray(trained['baseline_return']),
        'test_mae_pct': np.asarray(trained['test_mae_pct']),
        'baseline_test_mae_pct': np.asarray(trained['baseline_test_mae_pct']),
        'strategy': np.asarray(trained['strategy']),
        'layer_count': np.asarray(len(model.weights)),
    }
    for index, (weight, bias) in enumerate(zip(model.weights, model.biases)):
        payload[f'weight_{index}'] = weight
        payload[f'bias_{index}'] = bias
    path = MODELS_DIR / f'{cache_key}.npz'
    fd, temp_name = tempfile.mkstemp(prefix=f'.{cache_key}-', suffix='.npz', dir=MODELS_DIR)
    try:
        with os.fdopen(fd, 'wb') as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temp_name, path)
        prefix = cache_key.rsplit('_', 1)[0] + '_'
        for stale_path in MODELS_DIR.glob(prefix + '*.npz'):
            if stale_path != path:
                try:
                    stale_path.unlink()
                except OSError:
                    pass
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _load_model_cache(cache_key: str):
    path = MODELS_DIR / f'{cache_key}.npz'
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            layer_count = int(stored['layer_count'])
            first_weight = stored['weight_0']
            model = NeuralNetwork(input_size=first_weight.shape[0], hidden_size=64, learning_rate=0.001, seed=7)
            model.weights = [stored[f'weight_{i}'].copy() for i in range(layer_count)]
            model.biases = [stored[f'bias_{i}'].copy() for i in range(layer_count)]
            return {
                'model': model,
                'x_mean': stored['x_mean'].copy(), 'x_std': stored['x_std'].copy(),
                'y_mean': float(stored['y_mean']), 'y_std': float(stored['y_std']),
                'validation_mae_pct': float(stored['validation_mae_pct']),
                'baseline_validation_mae_pct': float(stored['baseline_validation_mae_pct']),
                'baseline_return': float(stored['baseline_return']),
                'test_mae_pct': float(stored['test_mae_pct']),
                'baseline_test_mae_pct': float(stored['baseline_test_mae_pct']),
                'strategy': str(stored['strategy'].item()),
            }
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def predict(coin_id: str, interval: str, horizon: int, user_id: int) -> PredictionResult:
    coin_id = normalize_coin_id(coin_id)
    if interval not in HORIZONS or horizon not in HORIZONS[interval]:
        raise ValueError("Invalid interval or horizon")

    live_prices = fetch_current_prices()
    if coin_id not in live_prices:
        raise ValueError("Live price unavailable for this coin. CoinGecko may be rate-limiting requests; try again shortly.")
    current_price = float(live_prices[coin_id]['price'])
    observed_at = live_prices[coin_id]['observed_at_utc']
    if not np.isfinite(current_price) or current_price <= 0:
        raise ValueError("CoinGecko returned an invalid live price.")

    df, _ = load_candles(coin_id, interval, allow_fallback=False)
    if df is None or df.empty:
        raise ValueError("No real historical data is available for this coin and interval.")

    cache_key = _data_fingerprint(coin_id, interval, horizon, df)
    trained = _load_model_cache(cache_key)
    if trained is None:
        trained = _train_model(df, horizon)
        try:
            _save_model_cache(cache_key, trained)
        except OSError:
            # A read-only or full cache disk must not prevent a valid prediction.
            pass

    latest_features = _engineer_features(df).tail(WINDOW_SIZE).to_numpy(dtype=np.float64)
    if len(latest_features) != WINDOW_SIZE:
        raise ValueError(f"At least {WINDOW_SIZE} clean feature rows are required.")
    latest = latest_features.reshape(1, -1)
    latest = np.nan_to_num(latest, nan=0.0, posinf=0.0, neginf=0.0)
    latest = np.clip((latest - trained['x_mean']) / trained['x_std'], -5.0, 5.0)

    if trained['strategy'] == 'NeuralNetwork':
        scaled = float(np.nan_to_num(trained['model'].predict(latest)[0], nan=0.0, posinf=5.0, neginf=-5.0))
        predicted_return = scaled * trained['y_std'] + trained['y_mean']
        if not np.isfinite(predicted_return):
            predicted_return = trained['baseline_return']
    else:
        predicted_return = trained['baseline_return']
    predicted_return = float(np.clip(predicted_return, -0.9, 5.0))
    predicted_price = current_price * (1.0 + predicted_return)
    change_pct = (predicted_price - current_price) / current_price * 100.0
    direction = 'UP' if predicted_price > current_price else ('DOWN' if predicted_price < current_price else 'FLAT')

    try:
        target_time = datetime.fromisoformat(str(observed_at).replace('Z', '+00:00'))
        if target_time.tzinfo is None:
            target_time = target_time.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        target_time = datetime.now(timezone.utc)
    target_time = target_time + (pd.Timedelta(hours=horizon) if interval == 'hourly' else pd.Timedelta(days=horizon))
    result = PredictionResult(
        predicted_price=predicted_price,
        current_price=current_price,
        change_pct=change_pct,
        direction=direction,
        interval=interval,
        horizon=horizon,
        horizon_label=HORIZONS[interval][horizon],
        strategy=trained['strategy'],
        validation_mae_pct=trained['validation_mae_pct'],
        baseline_validation_mae_pct=trained['baseline_validation_mae_pct'],
        current_price_observed_at_utc=observed_at,
        target_time_utc=target_time.isoformat(),
    )
    saved = save_prediction(
        user_id=user_id,
        coin_id=coin_id,
        interval=interval,
        horizon=horizon,
        predicted_price=result.predicted_price,
        current_price=result.current_price,
        horizon_label=result.horizon_label,
        strategy=result.strategy,
        validation_mae_pct=result.validation_mae_pct,
        baseline_validation_mae_pct=result.baseline_validation_mae_pct,
        target_time_utc=result.target_time_utc,
        current_price_observed_at_utc=result.current_price_observed_at_utc,
    )
    result.prediction_id = saved['prediction_id']
    return result
