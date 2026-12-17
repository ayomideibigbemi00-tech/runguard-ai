import numpy as np
import pandas as pd

from app.services.predictor import _train_model


def test_training_returns_finite_validation_and_test_metrics():
    rng = np.random.default_rng(14)
    n = 420
    close = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.008, n)))
    open_price = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0.002, 0.001, n)) * close
    frame = pd.DataFrame({
        'timestamp': pd.date_range('2025-01-01', periods=n, freq='h', tz='UTC'),
        'open': open_price,
        'high': np.maximum(open_price, close) + spread,
        'low': np.maximum(0.001, np.minimum(open_price, close) - spread),
        'close': close,
        'volume': rng.lognormal(10, 0.5, n),
    })
    result = _train_model(frame, horizon=3)
    assert result['strategy'] in {'NeuralNetwork', 'RecentReturnBaseline'}
    for key in ('validation_mae_pct', 'baseline_validation_mae_pct', 'test_mae_pct', 'baseline_test_mae_pct'):
        assert np.isfinite(result[key])
        assert result[key] >= 0
    assert len(result['test_actual_returns']) == len(result['test_selected_returns'])
    # The longest daily horizon still leaves a usable validation region after purging.
    long_horizon = _train_model(frame, horizon=30, test_fraction=0.20)
    assert long_horizon['strategy'] in {'NeuralNetwork', 'RecentReturnBaseline'}


def test_longest_hourly_horizon_can_train_with_100_days_of_history():
    from app.services.data import _synthetic
    frame = _synthetic('bitcoin', 'hourly', rows=2400)
    result = _train_model(frame, horizon=720)
    assert result['strategy'] in {'NeuralNetwork', 'RecentReturnBaseline'}
    assert np.isfinite(result['validation_mae_pct'])
