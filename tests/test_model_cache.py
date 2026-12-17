import numpy as np


def test_model_cache_round_trips_weights_and_scalers(tmp_path, monkeypatch):
    import app.services.predictor as predictor
    from app.model.network import NeuralNetwork

    monkeypatch.setattr(predictor, 'MODELS_DIR', tmp_path)
    model = NeuralNetwork(input_size=12, hidden_size=64, seed=12)
    x = np.linspace(-1, 1, 24).reshape(2, 12)
    before = model.predict(x)
    trained = {
        'model': model, 'x_mean': np.arange(12, dtype=float), 'x_std': np.ones(12),
        'y_mean': 0.1, 'y_std': 0.2, 'validation_mae_pct': 1.2,
        'baseline_validation_mae_pct': 1.3, 'baseline_return': 0.02,
        'test_mae_pct': 1.4, 'baseline_test_mae_pct': 1.5,
        'strategy': 'NeuralNetwork',
    }
    predictor._save_model_cache('test-model-key', trained)
    loaded = predictor._load_model_cache('test-model-key')
    assert loaded is not None
    assert np.allclose(loaded['model'].predict(x), before)
    assert np.allclose(loaded['x_mean'], trained['x_mean'])
    assert loaded['strategy'] == 'NeuralNetwork'
    assert loaded['baseline_return'] == 0.02
