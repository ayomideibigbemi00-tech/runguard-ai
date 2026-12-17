import numpy as np
import pandas as pd


def test_prediction_anchors_to_live_price_and_persists_user_prediction(monkeypatch, client):
    import app.services.predictor as predictor
    from app.db import get_db

    client.post('/signup', data={'username': 'anchor_test', 'password': 'valid-password-123'}, follow_redirects=False)
    conn = get_db()
    try:
        user = conn.execute('SELECT id FROM users WHERE username = ?', ('anchor_test',)).fetchone()
        user_id = user['id']
    finally:
        conn.close()

    candles = pd.DataFrame({
        'timestamp': pd.date_range('2026-10-09T08:00:00Z', periods=100, freq='h'),
        'open': np.linspace(45, 50, 100),
        'high': np.linspace(45.5, 50.5, 100),
        'low': np.linspace(44.5, 49.5, 100),
        'close': np.linspace(45, 50, 100),
        'volume': np.ones(100),
    })
    class FakeNet:
        def predict(self, values):
            return np.array([0.10])

    trained = {
        'model': FakeNet(), 'x_mean': np.zeros(360), 'x_std': np.ones(360), 'y_mean': 0.0, 'y_std': 1.0,
        'validation_mae_pct': 1.0, 'baseline_validation_mae_pct': 1.5,
        'strategy': 'NeuralNetwork', 'baseline_return': 0.0,
        'test_mae_pct': 1.0, 'baseline_test_mae_pct': 1.5,
        'test_actual_returns': np.array([0.01]), 'test_model_returns': np.array([0.1]),
        'test_selected_returns': np.array([0.1]), 'test_baseline_returns': np.array([0.0]),
    }
    monkeypatch.setattr(predictor, 'load_candles', lambda *args, **kwargs: (candles, False))
    monkeypatch.setattr(predictor, '_load_model_cache', lambda *args, **kwargs: trained)
    monkeypatch.setattr(predictor, '_train_model', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('Cached model should be reused.')))
    monkeypatch.setattr(predictor, 'fetch_current_prices', lambda: {
        'bitcoin': {'price': 100.0, 'observed_at_utc': '2026-10-09T10:00:00Z'}
    })

    result = predictor.predict('bitcoin', 'hourly', 1, user_id=user_id)
    assert result.current_price == 100.0
    assert abs(result.predicted_price - 110.0) < 1e-9
    assert result.prediction_id is not None
    from app.services.predictions import list_predictions
    records = list_predictions(user_id=user_id, limit=1)
    assert records[0]['current_price'] == 100.0
    assert records[0]['current_price_observed_at_utc'] == '2026-10-09T10:00:00Z'
