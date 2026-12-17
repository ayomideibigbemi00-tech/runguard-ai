"""Tests for Phase 2: RunGuard Ops local telemetry, forecasting, alerts, and JSON API."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from app.services import ops, telemetry
from app.services.sources import DataSource, TelemetryDataSource


def _seed_hourly_telemetry(
    n_hours: int = 220,
    *,
    ram_trend: bool = False,
    include_gpu: bool = True,
    sleep_gap: tuple[int, int] | None = None,
) -> int:
    rng = np.random.default_rng(123)
    ts = pd.date_range('2026-05-01T00:00:00Z', periods=n_hours, freq='1h')
    rows: list[dict] = []
    for i, t in enumerate(ts):
        if sleep_gap is not None and sleep_gap[0] <= i < sleep_gap[1]:
            continue
        diurnal = np.sin(2.0 * np.pi * i / 24.0)
        cpu = float(np.clip(30.0 + 18.0 * diurnal + rng.normal(0, 2.5), 0.0, 100.0))
        ram = float(np.clip((55.0 + 0.16 * i if ram_trend else 52.0) + 5.0 * diurnal + rng.normal(0, 1.2), 0.0, 100.0))
        vram = float(np.clip(40.0 + 10.0 * diurnal + rng.normal(0, 2.0), 0.0, 100.0)) if include_gpu else None
        temp = float(np.clip(52.0 + 8.0 * diurnal + rng.normal(0, 1.0), 25.0, 100.0)) if include_gpu else None
        util = float(np.clip(35.0 + 15.0 * diurnal + rng.normal(0, 3.0), 0.0, 100.0)) if include_gpu else None
        rows.append({
            'timestamp_utc': t.isoformat().replace('+00:00', 'Z'),
            'cpu_pct': round(cpu, 3),
            'ram_pct': round(ram, 3),
            'gpu_vram_pct': None if vram is None else round(vram, 3),
            'gpu_temp_c': None if temp is None else round(temp, 3),
            'gpu_util_pct': None if util is None else round(util, 3),
            'disk_read_mb_s': round(max(0.0, 12.0 + rng.normal(0, 3.0)), 3),
            'disk_write_mb_s': round(max(0.0, 8.0 + rng.normal(0, 2.0)), 3),
        })
    return telemetry.insert_telemetry_batch(rows)


def test_collect_gpu_metrics_parses_nvidia_smi_and_handles_missing(monkeypatch):
    def fake_ok(*_args, **_kwargs):
        return SimpleNamespace(returncode=0, stdout='4096, 8192, 68, 55\n2048, 8192, 62, 35\n')

    monkeypatch.setattr(telemetry.subprocess, 'run', fake_ok)
    gpu = telemetry.collect_gpu_metrics()
    assert gpu['gpu_vram_pct'] == 50.0
    assert gpu['gpu_temp_c'] == 68.0
    assert gpu['gpu_util_pct'] == 45.0

    def fake_missing(*_args, **_kwargs):
        raise FileNotFoundError('nvidia-smi not found')

    monkeypatch.setattr(telemetry.subprocess, 'run', fake_missing)
    empty = telemetry.collect_gpu_metrics()
    assert empty == {'gpu_vram_pct': None, 'gpu_temp_c': None, 'gpu_util_pct': None}


def test_telemetry_datasource_handles_sleep_gaps_and_cpu_only_hosts(isolated_database):
    _seed_hourly_telemetry(140, include_gpu=False, sleep_gap=(60, 65))
    source = TelemetryDataSource()
    assert isinstance(source, DataSource)

    frame = source.load_series('ram_pct', frequency='1h', gap_policy='interpolate')
    assert frame.target_col == 'ram_pct'
    assert 'gpu_vram_pct' not in frame.covariate_cols
    assert 'cpu_pct' in frame.covariate_cols
    assert frame.metadata['gap_info']['imputed_rows'] == 5
    assert len(frame.df) == 140


def test_ops_multi_horizon_forecast_and_exhaustion_plus_residual_alerts(isolated_database, tmp_path):
    _seed_hourly_telemetry(220, ram_trend=True, include_gpu=True)

    # Anchor live RAM right below warning threshold with a sudden spike so both
    # residual anomaly and forecasted threshold exhaustion alerts can be tested.
    def fake_snap():
        return {
            'timestamp_utc': '2026-05-10T04:00:00Z',
            'cpu_pct': 45.0,
            'ram_pct': 94.0,
            'gpu_vram_pct': 50.0,
            'gpu_temp_c': 62.0,
            'gpu_util_pct': 40.0,
            'disk_read_mb_s': 10.0,
            'disk_write_mb_s': 8.0,
        }

    source = TelemetryDataSource(snapshot_collector=fake_snap)
    report = ops.forecast_ops_metric(
        'ram_pct',
        horizons=(1, 6, 12, 24),
        source=source,
        models_dir=tmp_path,
        use_cache=True,
        warn_threshold=85.0,
        critical_threshold=95.0,
    )
    assert report['status'] == 'ok'
    assert [f['horizon_hours'] for f in report['forecasts']] == [1, 6, 12, 24]
    for fc in report['forecasts']:
        assert 0.0 <= fc['lower_bound_95'] <= fc['predicted_value'] <= fc['upper_bound_95'] <= 100.0
        assert fc['val_residual_std'] >= 0.0
        assert fc['val_residual_p95'] >= 0.0

    alert_types = {a['type'] for a in report['alerts']}
    assert 'threshold_current' in alert_types
    assert 'threshold_forecast' in alert_types
    assert report['residual_check'] is not None


def test_detect_residual_anomaly_triggers_on_outlier():
    normal = ops.detect_residual_anomaly(
        observed_value=51.0,
        expected_value=50.0,
        val_residual_mean=0.0,
        val_residual_std=2.0,
        val_residual_p95=3.8,
    )
    assert normal['is_anomaly'] is False

    spike = ops.detect_residual_anomaly(
        observed_value=68.0,
        expected_value=50.0,
        val_residual_mean=0.0,
        val_residual_std=2.0,
        val_residual_p95=3.8,
    )
    assert spike['is_anomaly'] is True
    assert spike['z_score'] >= 3.0


def test_ops_api_endpoints_for_tinsel_connect(client, monkeypatch, tmp_path):
    import app.main as main_mod

    fake_snapshot = {
        'timestamp_utc': '2026-05-10T04:00:00Z',
        'cpu_pct': 33.5,
        'ram_pct': 61.2,
        'gpu_vram_pct': 42.0,
        'gpu_temp_c': 60.0,
        'gpu_util_pct': 30.0,
        'disk_read_mb_s': 4.5,
        'disk_write_mb_s': 2.1,
    }
    monkeypatch.setattr(main_mod, 'collect_snapshot', lambda: fake_snapshot)
    monkeypatch.setattr(telemetry, 'collect_snapshot', lambda: fake_snapshot)
    monkeypatch.setattr(ops, 'collect_snapshot', lambda: fake_snapshot)
    monkeypatch.setattr(ops, 'MODELS_DIR', tmp_path)

    # Ops HTML dashboard page renders cleanly
    ops_page = client.get('/ops')
    assert ops_page.status_code == 200
    assert 'Live Host' in ops_page.text

    # Empty DB: summary degrades gracefully with insufficient_history status.
    res_empty = client.get('/api/ops/summary?horizons=1,6&metrics=cpu_pct,ram_pct')
    assert res_empty.status_code == 200
    body_empty = res_empty.json()
    assert body_empty['service'] == 'runguard_ops'
    assert body_empty['status'] == 'ok'
    assert body_empty['metrics']['ram_pct']['status'] == 'insufficient_history'

    # Record a live snapshot via /api/ops/current?record=true
    res_curr = client.get('/api/ops/current?record=true')
    assert res_curr.status_code == 200
    assert res_curr.json()['recorded'] is True
    assert telemetry.telemetry_sample_count() == 1

    # Seed full history and test /api/ops/history, /api/ops/forecast, and /api/ops/summary
    _seed_hourly_telemetry(220, include_gpu=True)

    res_metrics = client.get('/api/ops/metrics')
    assert res_metrics.status_code == 200
    assert res_metrics.json()['sample_count'] >= 220

    res_hist = client.get('/api/ops/history?metric=ram_pct&limit=20')
    assert res_hist.status_code == 200
    assert res_hist.json()['count'] == 20

    res_fc = client.get('/api/ops/forecast?metric=ram_pct&horizons=1,6')
    assert res_fc.status_code == 200
    fc_body = res_fc.json()
    assert fc_body['metric'] == 'ram_pct'
    assert len(fc_body['forecasts']) == 2

    res_sum = client.get('/api/ops/summary?horizons=1,6&metrics=cpu_pct,ram_pct')
    assert res_sum.status_code == 200
    sum_body = res_sum.json()
    assert sum_body['metrics']['cpu_pct']['status'] == 'ok'
    assert sum_body['metrics']['ram_pct']['status'] == 'ok'
