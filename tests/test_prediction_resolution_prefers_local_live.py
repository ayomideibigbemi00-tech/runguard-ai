from datetime import datetime, timezone, timedelta


def test_resolution_uses_live_observation_at_target_not_prediction_time(client, isolated_database, tmp_path, monkeypatch):
    from app.db import get_db
    from app.services.predictions import save_prediction, resolve_due_predictions
    import app.services.live_prices as live

    conn = get_db()
    try:
        cur = conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', ('resolve_test', 'test-hash'))
        conn.commit()
        user_id = cur.lastrowid
    finally:
        conn.close()

    monkeypatch.setattr(live, 'LIVE_PRICES_DIR', tmp_path / 'live')
    monkeypatch.setattr(live, 'LIVE_PRICES_PATH', tmp_path / 'live' / 'live_prices.jsonl')
    monkeypatch.setattr(live, 'LIVE_PRICES_CSV_PATH', tmp_path / 'live' / 'live_price_history.csv')
    target = datetime.now(timezone.utc) - timedelta(minutes=1)
    save_prediction(user_id, 'bitcoin', 'hourly', 1, 105.0, 100.0, '1 hour', 'NeuralNetwork', 1.0, 2.0,
                    target.isoformat(), current_price_observed_at_utc=(target - timedelta(hours=1)).isoformat())
    live.record_price_snapshot({'bitcoin': {'price': 108.0}}, observed_at=target + timedelta(seconds=5))

    def should_not_call(*args, **kwargs):
        raise AssertionError('A matching local live observation should avoid a historical data request.')
    monkeypatch.setattr('app.services.data.load_candles', should_not_call)
    resolved = resolve_due_predictions(user_id=user_id)
    assert len(resolved) == 1
    assert resolved[0]['actual_price'] == 108.0
    assert resolved[0]['direction_correct'] == 1
