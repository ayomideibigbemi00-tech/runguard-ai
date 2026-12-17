"""Crypto backtest facade delegating to the domain-agnostic RunGuard engine."""
from __future__ import annotations

import numpy as np

from app.services.data import load_candles
from app.services.engine import backtest_frame, backtest_series
from app.services.predictor import _train_model
from app.services.sources.coingecko import CoinGeckoDataSource

__all__ = ['_baseline_predictions', '_metrics', 'backtest_frame', 'backtest_series', 'walk_forward_backtest']


def _metrics(actual, predicted):
    """Return MAE, RMSE, MAPE and directional accuracy, with errors in percent."""
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError('actual and predicted must be non-empty arrays with equal shape')
    error = predicted - actual
    mae = float(np.mean(np.abs(error)) * 100.0)
    rmse = float(np.sqrt(np.mean(error ** 2)) * 100.0)
    denom = np.maximum(np.abs(actual), 1e-8)
    mape = float(np.mean(np.abs(error) / denom) * 100.0)
    direction = float(np.mean(np.sign(predicted) == np.sign(actual)) * 100.0)
    return mae, rmse, mape, direction


def _baseline_predictions(y_train, n_test: int, lookback: int = 2):
    values = np.asarray(y_train, dtype=float).reshape(-1)
    if values.size == 0 or n_test < 0 or lookback < 1:
        raise ValueError('Training values must be non-empty and test length/lookback valid')
    return np.full(int(n_test), float(np.mean(values[-int(lookback):])), dtype=float)


def walk_forward_backtest(
    coin_id: str,
    interval: str,
    horizon: int,
    test_fraction: float = 0.15,
    require_real_data: bool = True,
) -> dict:
    """Evaluate the MLP and recent-return baseline on a chronological holdout."""
    source = CoinGeckoDataSource(candle_loader=load_candles)
    frame = source.load_series(coin_id, interval=interval, allow_fallback=not require_real_data)
    if require_real_data and frame.is_synthetic:
        raise RuntimeError('Refusing synthetic backtest: only real CoinGecko candles are acceptable for evaluation.')

    result = _train_model(frame.df, horizon, test_fraction=test_fraction)
    actual = result['test_actual_returns']
    model_pred = result['test_model_returns']
    baseline_pred = result['test_baseline_returns']
    selected_pred = result['test_selected_returns']
    model_mae, model_rmse, model_mape, model_direction = _metrics(actual, model_pred)
    baseline_mae, baseline_rmse, baseline_mape, baseline_direction = _metrics(actual, baseline_pred)
    selected_mae, selected_rmse, selected_mape, selected_direction = _metrics(actual, selected_pred)

    return {
        'coin_id': coin_id,
        'interval': interval,
        'horizon': horizon,
        'strategy': result['strategy'],
        'metrics': {
            'mae_pct': selected_mae,
            'rmse_pct': selected_rmse,
            'mape_pct': selected_mape,
            'directional_accuracy_pct': selected_direction,
            'baseline_mae_pct': baseline_mae,
            'baseline_rmse_pct': baseline_rmse,
            'baseline_mape_pct': baseline_mape,
            'baseline_directional_accuracy_pct': baseline_direction,
            'mlp_mae_pct': model_mae,
            'mlp_rmse_pct': model_rmse,
            'mlp_mape_pct': model_mape,
            'mlp_directional_accuracy_pct': model_direction,
            'model_beats_baseline_mae': bool(model_mae < baseline_mae),
            'model_beats_baseline_rmse': bool(model_rmse < baseline_rmse),
            'model_beats_baseline_directional_accuracy': bool(model_direction > baseline_direction),
            'test_price_mae_pct': result['test_mae_pct'],
            'baseline_test_price_mae_pct': result['baseline_test_mae_pct'],
        },
        'validation_residuals': {
            'mean': result['val_residual_mean'],
            'std': result['val_residual_std'],
            'p95': result['val_residual_p95'],
        },
        'interpretation': (
            'The neural network outperformed the baseline on the validation window.'
            if result['strategy'] == 'NeuralNetwork'
            else 'The recent-return baseline performed better on validation, so the app selected it instead of forcing a weaker neural-network forecast.'
        ),
        'data_source': frame.source_name,
        'synthetic_data_used': bool(frame.is_synthetic),
        'evaluation_method': 'chronological holdout with horizon purging; validation-only strategy selection',
    }
