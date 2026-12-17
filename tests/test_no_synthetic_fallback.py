import pytest

from app.services import data


def test_default_candle_loading_never_returns_synthetic_data(monkeypatch, tmp_path):
    monkeypatch.setattr(data, 'CACHE_DIR', tmp_path)
    monkeypatch.setattr(data, 'RETRY_QUEUE_PATH', tmp_path / 'retry_queue.json')
    monkeypatch.setattr(data, 'RATE_STATE_PATH', tmp_path / 'rate_state.json')
    monkeypatch.setattr(data, '_fetch_market_chart', lambda *args, **kwargs: (_ for _ in ()).throw(data.RetryableCoinGeckoError('offline')))
    with pytest.raises(data.RetryableCoinGeckoError):
        data.load_candles('bitcoin', 'hourly', force_refresh=True)
    assert not data._cache_path('bitcoin', 'hourly').exists()
    assert data.get_retry_queue()
