from config import COINS


def _signup(client, username='caleb_test'):
    return client.post('/signup', data={'username': username, 'password': 'valid-password-123'}, follow_redirects=False)


def test_public_pages_load_and_private_prediction_page_requires_login(client):
    for path in ('/', '/model', '/market', '/charts', '/about', '/login', '/signup'):
        assert client.get(path).status_code == 200
    response = client.get('/predict', follow_redirects=False)
    assert response.status_code == 302
    assert response.headers['location'] == '/login'


def test_coin_catalog_has_exactly_50_unique_ids(client):
    assert len(COINS) == 50
    ids = [coin['id'] for coin in COINS]
    assert len(ids) == len(set(ids))
    response = client.get('/api/coins')
    assert response.status_code == 200
    assert response.json()['count'] == 50


def test_signup_login_and_session_cookie(client):
    response = _signup(client)
    assert response.status_code == 303
    assert 'session=' in response.headers.get('set-cookie', '')
    assert client.get('/predict').status_code == 200
    client.get('/logout')
    assert client.get('/predict', follow_redirects=False).status_code == 302
    response = client.post('/login', data={'username': 'caleb_test', 'password': 'valid-password-123'}, follow_redirects=False)
    assert response.status_code == 303
    assert client.get('/predict').status_code == 200


def test_signup_rejects_weak_password_and_invalid_username(client):
    weak = client.post('/signup', data={'username': 'valid_user', 'password': 'short'}, follow_redirects=False)
    assert weak.status_code == 400
    bad_name = client.post('/signup', data={'username': 'x', 'password': 'valid-password-123'}, follow_redirects=False)
    assert bad_name.status_code == 400


def test_api_validation_rejects_unknown_coin_and_bad_horizon_after_auth(client):
    _signup(client, 'api_test')
    unknown = client.post('/api/predict', json={'coin_id': 'not-a-coin', 'interval': 'hourly', 'horizon': 1})
    assert unknown.status_code == 400
    horizon = client.post('/api/predict', json={'coin_id': 'bitcoin', 'interval': 'hourly', 'horizon': 999})
    assert horizon.status_code == 400


def test_private_api_rejects_unauthenticated_requests(client):
    assert client.post('/api/predict', json={'coin_id': 'bitcoin', 'interval': 'hourly', 'horizon': 1}).status_code == 401
    assert client.get('/api/predictions').status_code == 401


def test_backtest_endpoint_returns_metrics_for_valid_request(client, monkeypatch):
    import app.main as main
    _signup(client, 'backtest_test')
    monkeypatch.setattr(main, 'walk_forward_backtest', lambda coin_id, interval, horizon: {
        'coin_id': coin_id, 'interval': interval, 'horizon': horizon,
        'metrics': {'mae_pct': 1.0, 'rmse_pct': 2.0, 'directional_accuracy_pct': 50.0,
                    'baseline_mae_pct': 1.1, 'baseline_rmse_pct': 2.1,
                    'baseline_directional_accuracy_pct': 49.0,
                    'model_beats_baseline_mae': True,
                    'model_beats_baseline_rmse': True,
                    'model_beats_baseline_directional_accuracy': True},
        'interpretation': 'test'
    })
    response = client.post('/api/backtest', json={'coin_id': 'bitcoin', 'interval': 'hourly', 'horizon': 1})
    assert response.status_code == 200
    assert response.json()['metrics']['model_beats_baseline_mae'] is True


def test_data_queue_endpoint_has_expected_shape(client):
    response = client.get('/api/data-queue')
    assert response.status_code == 200
    assert {'pending', 'ready', 'items'} <= response.json().keys()


def test_xrp_alias_is_accepted_after_auth(client, monkeypatch):
    import app.main as main
    from app.services.predictor import PredictionResult
    _signup(client, 'xrp_test')
    def fake_predict(coin_id, interval, horizon, user_id):
        return PredictionResult(
            predicted_price=3.1, current_price=3.0, change_pct=3.33, direction='UP',
            interval=interval, horizon=horizon, horizon_label='1 hour', strategy='RecentReturnBaseline',
            validation_mae_pct=0.1, baseline_validation_mae_pct=0.1,
            current_price_observed_at_utc='2026-10-09T10:00:00Z', target_time_utc='2026-10-09T11:00:00Z')
    monkeypatch.setattr(main, 'predict', fake_predict)
    response = client.post('/api/predict', json={'coin_id': 'xrp', 'interval': 'hourly', 'horizon': 1})
    assert response.status_code == 200
    assert response.json()['coin_id'] == 'ripple'
    assert response.json()['symbol'] == 'XRP'
