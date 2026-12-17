def test_prediction_form_renders_result_for_authenticated_user(client, monkeypatch):
    import app.main as main
    from app.services.predictor import PredictionResult

    client.post('/signup', data={'username': 'form_test', 'password': 'valid-password-123'}, follow_redirects=False)

    def fake_predict(coin_id, interval, horizon, user_id):
        result = PredictionResult(
            predicted_price=105.0, current_price=100.0, change_pct=5.0, direction='UP',
            interval=interval, horizon=horizon, horizon_label='1 hour', strategy='NeuralNetwork',
            validation_mae_pct=0.1, baseline_validation_mae_pct=0.2,
            current_price_observed_at_utc='2026-10-09T10:00:00Z', target_time_utc='2026-10-09T11:00:00Z')
        result.prediction_id = 1
        return result

    monkeypatch.setattr(main, 'predict', fake_predict)
    response = client.post('/predict', data={'coin_id': 'bitcoin', 'interval': 'hourly', 'horizon': '1'}, follow_redirects=False)
    assert response.status_code == 200
    assert 'Prediction completed.' in response.text
    assert 'Bitcoin (BTC)' in response.text
    assert '105.00' in response.text
