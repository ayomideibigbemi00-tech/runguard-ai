from datetime import UTC, datetime, timedelta


def test_prediction_record_persists_and_resolves_from_target_observation(client, isolated_database, tmp_path, monkeypatch):
    import app.services.live_prices as live
    from app.db import get_db
    from app.services.predictions import (
        list_predictions,
        resolve_due_predictions,
        save_prediction,
    )

    conn = get_db()
    try:
        cur = conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', ('storage_test', 'test-hash'))
        conn.commit()
        user_id = cur.lastrowid
    finally:
        conn.close()

    monkeypatch.setattr(live, 'LIVE_PRICES_DIR', tmp_path / 'live')
    monkeypatch.setattr(live, 'LIVE_PRICES_PATH', tmp_path / 'live' / 'live_prices.jsonl')
    monkeypatch.setattr(live, 'LIVE_PRICES_CSV_PATH', tmp_path / 'live' / 'live_price_history.csv')
    target = datetime.now(UTC) - timedelta(minutes=1)
    saved = save_prediction(user_id, 'ripple', 'hourly', 1, 3.3, 3.0, '1 hour', 'RecentReturnBaseline',
                            1.0, 1.1, target.isoformat(), current_price_observed_at_utc=(target - timedelta(hours=1)).isoformat())
    assert saved['prediction_id']
    assert list_predictions(user_id, limit=1)[0]['status'] == 'pending'
    live.record_price_snapshot({'ripple': {'price': 3.5}}, observed_at=target + timedelta(seconds=10))
    resolved = resolve_due_predictions(user_id=user_id)
    assert len(resolved) == 1
    assert resolved[0]['actual_price'] == 3.5
    assert resolved[0]['status'] == 'resolved'
    assert list_predictions(user_id, limit=1)[0]['direction_correct'] == 1


def test_resolution_never_uses_a_pre_target_candle_as_actual(monkeypatch):
    from datetime import datetime, timedelta

    import pandas as pd

    from app.services import data
    from app.services.predictions import _actual_at_target

    target = datetime.now(UTC) - timedelta(hours=2)
    old_candle = pd.DataFrame({
        'timestamp': [pd.Timestamp(target - timedelta(hours=1))],
        'close': [99.0],
    })
    monkeypatch.setattr(data, 'load_candles', lambda *args, **kwargs: (old_candle, False))
    monkeypatch.setattr(data, 'fetch_current_prices', lambda *args, **kwargs: {})
    result = _actual_at_target('bitcoin', 'hourly', target)
    assert result is None
