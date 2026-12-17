"""Unit tests for the decoupled RunGuard time-series engine and DataSource contract."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.engine import (
    backtest_series,
    fingerprint_series,
    forecast_series,
    load_artifact,
    save_artifact,
    train_forecaster,
)
from app.services.sources import (
    CoinGeckoDataSource,
    DataSource,
    LiveAnchor,
    TimeSeriesFrame,
)


class _MemoryTelemetrySource:
    """Minimal non-OHLCV DataSource (CPU % + temperature covariate) with zero values."""

    name = 'memory_telemetry'

    def __init__(self, df: pd.DataFrame, *, target_mode: str = 'delta', gap_policy: str = 'interpolate'):
        self._df = df
        self._target_mode = target_mode
        self._gap_policy = gap_policy

    def load_series(self, series_key: str, **kwargs) -> TimeSeriesFrame:
        return TimeSeriesFrame.from_dataframe(
            self._df,
            series_id=f'telemetry_{series_key}',
            source_name='local_telemetry_test',
            timestamp_col='timestamp',
            target_col='cpu_pct',
            covariate_cols=('temp_c',),
            frequency='1h',
            target_mode=self._target_mode,  # type: ignore[arg-type]
            value_bounds=(0.0, 100.0),
            gap_policy=self._gap_policy,  # type: ignore[arg-type]
            is_synthetic=False,
        )

    def get_live_anchor(self, series_key: str, **kwargs) -> LiveAnchor | None:
        return LiveAnchor(
            value=42.5,
            observed_at_utc='2026-06-01T12:00:00Z',
            source='live_psutil',
        )

    def list_series(self) -> list[dict]:
        return [{'series_key': 'cpu_pct', 'source': self.name}]


def _make_telemetry_df(n: int = 240, *, drop_slice: tuple[int, int] | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    ts = pd.date_range('2026-05-01T00:00:00Z', periods=n, freq='1h')
    t = np.arange(n, dtype=float)
    # Include exact zeros to prove zero-safe target handling.
    cpu = np.clip(35.0 + 25.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0, 3.0, n), 0.0, 100.0)
    cpu[10:15] = 0.0
    temp = 45.0 + 0.35 * cpu + rng.normal(0, 0.8, n)
    df = pd.DataFrame({'timestamp': ts, 'cpu_pct': cpu, 'temp_c': temp})
    if drop_slice is not None:
        start, stop = drop_slice
        df = pd.concat([df.iloc[:start], df.iloc[stop:]], ignore_index=True)
    return df


def test_datasource_protocol_conformance():
    assert isinstance(CoinGeckoDataSource(), DataSource)
    assert isinstance(_MemoryTelemetrySource(_make_telemetry_df(50)), DataSource)


def test_generic_engine_trains_caches_and_forecasts_non_ohlcv_series(tmp_path):
    df = _make_telemetry_df(260)
    source = _MemoryTelemetrySource(df, target_mode='delta', gap_policy='ignore')

    result = forecast_series(source, 'cpu_pct', horizon=3, models_dir=tmp_path, use_cache=True)
    assert result.series_id == 'telemetry_cpu_pct'
    assert result.target_mode == 'delta'
    assert 0.0 <= result.predicted_value <= 100.0
    assert result.current_value == 42.5
    assert np.isfinite(result.val_residual_mean)
    assert np.isfinite(result.val_residual_std) and result.val_residual_std >= 0.0
    assert np.isfinite(result.val_residual_p95) and result.val_residual_p95 >= 0.0
    assert result.target_time_utc == '2026-06-01T15:00:00+00:00'

    # Verify .npz artifact persisted and round-trips validation residual stats with allow_pickle=False.
    frame = source.load_series('cpu_pct')
    cache_key = fingerprint_series(frame, horizon=3)
    loaded = load_artifact(cache_key, models_dir=tmp_path)
    assert loaded is not None
    assert loaded.target_mode == 'delta'
    assert np.isclose(loaded.val_residual_mean, result.val_residual_mean)
    assert np.isclose(loaded.val_residual_std, result.val_residual_std)
    assert np.isclose(loaded.val_residual_p95, result.val_residual_p95)
    assert 'cpu_pct' in loaded.feature_cols
    assert 'temp_c' in loaded.feature_cols


def test_generic_engine_level_mode_and_backtest():
    df = _make_telemetry_df(260)
    source = _MemoryTelemetrySource(df, target_mode='level', gap_policy='ignore')

    report = backtest_series(source, 'cpu_pct', horizon=6, test_fraction=0.15, require_real_data=True)
    assert report['series_id'] == 'telemetry_cpu_pct'
    assert report['target_mode'] == 'level'
    assert report['strategy'] in {'NeuralNetwork', 'NaivePersistenceBaseline'}
    assert report['validation']['residual_std'] >= 0.0
    assert report['validation']['residual_p95'] >= 0.0
    assert np.isfinite(report['metrics']['selected']['mae'])
    assert np.isfinite(report['metrics']['baseline']['rmse'])


def test_timeseries_frame_explicit_gap_policies():
    # Simulate a 5-hour laptop sleep gap in hourly telemetry.
    gapped_df = _make_telemetry_df(120, drop_slice=(50, 55))

    ignored = TimeSeriesFrame.from_dataframe(
        gapped_df, series_id='g1', source_name='test', target_col='cpu_pct', frequency='1h', gap_policy='ignore'
    )
    assert ignored.metadata['gap_info']['gap_count'] == 1
    assert ignored.metadata['gap_info']['max_gap_steps'] >= 6.0
    assert len(ignored.df) == 115

    flagged = TimeSeriesFrame.from_dataframe(
        gapped_df, series_id='g2', source_name='test', target_col='cpu_pct', frequency='1h', gap_policy='flag'
    )
    assert 'gap_steps' in flagged.covariate_cols
    assert float(flagged.df['gap_steps'].max()) >= 6.0

    interpolated = TimeSeriesFrame.from_dataframe(
        gapped_df, series_id='g3', source_name='test', target_col='cpu_pct', frequency='1h', gap_policy='interpolate'
    )
    assert interpolated.metadata['gap_info']['imputed_rows'] == 5
    assert len(interpolated.df) == 120
    # After interpolation, every step is strictly 1 hour so horizon stays consistent.
    diffs = interpolated.df['timestamp'].diff().dropna()
    assert (diffs == pd.Timedelta(hours=1)).all()

    ffilled = TimeSeriesFrame.from_dataframe(
        gapped_df, series_id='g4', source_name='test', target_col='cpu_pct', frequency='1h', gap_policy='ffill'
    )
    assert ffilled.metadata['gap_info']['imputed_rows'] == 5
    assert len(ffilled.df) == 120


def test_validation_residual_stats_round_trip_artifact(tmp_path):
    frame = TimeSeriesFrame.from_dataframe(
        _make_telemetry_df(240),
        series_id='res_test',
        source_name='test',
        target_col='cpu_pct',
        covariate_cols=('temp_c',),
        frequency='1h',
        target_mode='delta',
        value_bounds=(0.0, 100.0),
    )
    trained = train_forecaster(frame, horizon=2)
    save_artifact('res_test_key', trained, models_dir=tmp_path)
    loaded = load_artifact('res_test_key', models_dir=tmp_path)
    assert loaded is not None
    assert np.isclose(loaded.val_residual_mean, trained.val_residual_mean)
    assert np.isclose(loaded.val_residual_std, trained.val_residual_std)
    assert np.isclose(loaded.val_residual_p95, trained.val_residual_p95)
