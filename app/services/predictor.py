"""Crypto prediction facade delegating to the domain-agnostic RunGuard engine."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.services.data import fetch_current_prices, load_candles, normalize_coin_id
from app.services.engine import (
    TrainedForecaster,
    fingerprint_series,
    load_artifact,
    save_artifact,
    train_forecaster,
)
from app.services.features import (
    build_features,
    build_latest_window,
    build_supervised_windows,
)
from app.services.predictions import save_prediction
from app.services.sources.coingecko import CoinGeckoDataSource, candles_to_frame
from config import FEATURES, HORIZONS, MODELS_DIR, WINDOW_SIZE


class PredictionResult:
    def __init__(
        self,
        predicted_price,
        current_price,
        change_pct,
        direction,
        interval,
        horizon,
        horizon_label,
        strategy,
        validation_mae_pct,
        baseline_validation_mae_pct,
        current_price_observed_at_utc,
        target_time_utc,
        *,
        val_residual_mean: float = 0.0,
        val_residual_std: float = 0.0,
        val_residual_p95: float = 0.0,
    ):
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
        self.val_residual_mean = float(val_residual_mean)
        self.val_residual_std = float(val_residual_std)
        self.val_residual_p95 = float(val_residual_p95)
        self.source = 'CoinGecko live price + historical candles'
        self.prediction_status = 'pending'
        self.prediction_id = None


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    featured, feature_cols = build_features(
        df,
        target_col='close',
        covariate_cols=('open', 'high', 'low', 'volume'),
        target_mode='pct_return',
        include_time_features=False,
    )
    return featured[feature_cols]


def _supervised_windows(df: pd.DataFrame, horizon: int):
    frame = candles_to_frame(df)
    X, y, anchors, _, _ = build_supervised_windows(
        frame,
        horizon,
        window_size=WINDOW_SIZE,
        include_time_features=False,
    )
    return X, y, anchors


def _train_model(df: pd.DataFrame, horizon: int, test_fraction: float = 0.15) -> dict[str, Any]:
    """Train on flattened 30-candle windows via the generic forecasting engine."""
    frame = candles_to_frame(df)
    trained = train_forecaster(
        frame,
        horizon,
        window_size=WINDOW_SIZE,
        test_fraction=test_fraction,
        include_time_features=False,
    )
    return trained.to_legacy_dict()


def _data_fingerprint(coin_id: str, interval: str, horizon: int, df: pd.DataFrame) -> str:
    frame = candles_to_frame(df, coin_id=coin_id, interval=interval)
    return fingerprint_series(frame, horizon, window_size=WINDOW_SIZE)


def _save_model_cache(cache_key: str, trained: dict[str, Any] | TrainedForecaster) -> None:
    """Persist trained NumPy weights and scalers without pickle/object deserialization."""
    if isinstance(trained, TrainedForecaster):
        artifact = trained
    else:
        val_mae_pct = float(trained['validation_mae_pct'])
        base_val_mae_pct = float(trained['baseline_validation_mae_pct'])
        test_mae_pct = float(trained['test_mae_pct'])
        base_test_mae_pct = float(trained['baseline_test_mae_pct'])
        artifact = TrainedForecaster(
            model=trained['model'],
            x_mean=trained['x_mean'],
            x_std=trained['x_std'],
            y_mean=float(trained['y_mean']),
            y_std=float(trained['y_std']),
            strategy=str(trained['strategy']),
            target_mode=trained.get('target_mode', 'pct_return'),
            window_size=int(trained.get('window_size', WINDOW_SIZE)),
            feature_cols=tuple(trained.get('feature_cols', FEATURES)),
            baseline_value=float(trained['baseline_return']),
            validation_mae=float(trained.get('validation_mae', val_mae_pct)),
            baseline_validation_mae=float(trained.get('baseline_validation_mae', base_val_mae_pct)),
            test_mae=float(trained.get('test_mae', test_mae_pct)),
            baseline_test_mae=float(trained.get('baseline_test_mae', base_test_mae_pct)),
            val_residual_mean=float(trained.get('val_residual_mean', 0.0)),
            val_residual_std=float(trained.get('val_residual_std', 0.0)),
            val_residual_p95=float(trained.get('val_residual_p95', 0.0)),
            validation_mae_pct=val_mae_pct,
            baseline_validation_mae_pct=base_val_mae_pct,
            test_mae_pct=test_mae_pct,
            baseline_test_mae_pct=base_test_mae_pct,
        )
    save_artifact(cache_key, artifact, models_dir=MODELS_DIR)


def _load_model_cache(cache_key: str) -> dict[str, Any] | None:
    loaded = load_artifact(cache_key, models_dir=MODELS_DIR)
    return loaded.to_legacy_dict() if loaded is not None else None


def predict(coin_id: str, interval: str, horizon: int, user_id: int) -> PredictionResult:
    coin_id = normalize_coin_id(coin_id)
    if interval not in HORIZONS or horizon not in HORIZONS[interval]:
        raise ValueError('Invalid interval or horizon')

    source = CoinGeckoDataSource(
        candle_loader=load_candles,
        live_price_fetcher=fetch_current_prices,
    )
    anchor = source.get_live_anchor(coin_id)
    assert anchor is not None
    current_price = anchor.value
    observed_at = anchor.observed_at_utc

    frame = source.load_series(coin_id, interval=interval, allow_fallback=False)
    cache_key = fingerprint_series(frame, horizon, window_size=WINDOW_SIZE)
    trained = _load_model_cache(cache_key)
    if trained is None:
        trained = _train_model(frame.df, horizon)
        try:
            _save_model_cache(cache_key, trained)
        except OSError:
            pass

    latest_raw, _ = build_latest_window(
        frame,
        window_size=WINDOW_SIZE,
        expected_feature_cols=FEATURES,
        include_time_features=False,
    )
    latest = np.clip((latest_raw - trained['x_mean']) / trained['x_std'], -5.0, 5.0)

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
        target_time = datetime.fromisoformat(str(observed_at))
        if target_time.tzinfo is None:
            target_time = target_time.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        target_time = datetime.now(UTC)
    delta = timedelta(hours=int(horizon)) if interval == 'hourly' else timedelta(days=int(horizon))
    target_time = target_time + delta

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
        val_residual_mean=float(trained.get('val_residual_mean', 0.0)),
        val_residual_std=float(trained.get('val_residual_std', 0.0)),
        val_residual_p95=float(trained.get('val_residual_p95', 0.0)),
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
