"""Tests for Phase 3: Custom CSV Forecasting & Backtesting Workbench."""
from __future__ import annotations

import io
import sys
from types import ModuleType

import numpy as np
import pandas as pd

from app.services import workbench
from app.services.sources import (
    CsvDataSource,
    DataSource,
    inspect_csv_dataframe,
    parse_csv_bytes,
)


def test_csv_source_conforms_to_protocol_and_flags_weekend_gaps():
    # Business-day-only series (skips weekends) to verify explicit gap detection.
    dates = pd.bdate_range('2025-01-01', periods=160, tz='UTC')
    sales = 500.0 + np.arange(len(dates)) * 1.5 + 30.0 * np.sin(np.arange(len(dates)) * 2 * np.pi / 5.0)
    df = pd.DataFrame({'date': dates.strftime('%Y-%m-%d'), 'sales': sales, 'promo': (np.arange(len(dates)) % 5 == 0).astype(int)})
    csv_bytes = df.to_csv(index=False).encode('utf-8')

    parsed = parse_csv_bytes(csv_bytes)
    schema = inspect_csv_dataframe(parsed)
    assert schema['suggested_timestamp_col'] == 'date'
    assert schema['suggested_target_col'] == 'sales'
    assert 'promo' in schema['suggested_covariates']

    source = CsvDataSource.from_bytes(csv_bytes, dataset_name='retail_bday.csv', gap_policy='flag')
    assert isinstance(source, DataSource)
    frame = source.load_series()
    assert frame.target_col == 'sales'
    assert 'promo' in frame.covariate_cols
    assert 'gap_steps' in frame.covariate_cols
    assert frame.metadata['gap_info']['gap_count'] > 0


def test_workbench_benchmarks_four_models_and_exports_csv(tmp_path):
    csv_text = workbench.generate_sample_sales_csv(days=220)
    source = CsvDataSource.from_bytes(csv_text, dataset_name='sample_sales.csv', target_mode='delta', gap_policy='flag')
    frame = source.load_series()

    report = workbench.run_csv_workbench(
        frame,
        horizon=3,
        forecast_steps=10,
        test_fraction=0.15,
        workbench_dir=tmp_path,
    )
    assert report['horizon'] == 3
    assert report['splits']['purge_gap'] == 3
    assert report['winner'] in {'NaivePersistence', 'SeasonalNaive', 'DenseNetwork', 'LightGBM'}
    assert report['tree_backend'] in {'lightgbm', 'numpy_ridge_fallback'}
    assert len(report['models']) == 4

    # Verify validation-only winner selection chose the lowest validation MAE.
    best_val = min(m['validation_mae'] for m in report['models'])
    winner_row = next(m for m in report['models'] if m['key'] == report['winner'])
    assert winner_row['validation_mae'] == best_val

    assert len(report['future_forecast']) == 10
    assert len(report['test_series']['actual']) == report['splits']['test']
    saved_csv = workbench.load_workbench_csv(report['run_id'], workbench_dir=tmp_path)
    assert saved_csv is not None
    exported = pd.read_csv(io.StringIO(saved_csv))
    assert list(exported.columns) == ['timestamp_utc', 'step', 'predicted_value', 'lower_bound_95', 'upper_bound_95', 'model']
    assert len(exported) == 10


def test_workbench_uses_lightgbm_when_available(monkeypatch, tmp_path):
    class _FakeLGBMRegressor:
        def __init__(self, **_kwargs):
            self._mean = 0.0

        def fit(self, X, y):
            self._mean = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self._mean, dtype=np.float64)

    fake_mod = ModuleType('lightgbm')
    fake_mod.LGBMRegressor = _FakeLGBMRegressor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'lightgbm', fake_mod)

    csv_text = workbench.generate_sample_sales_csv(days=200)
    frame = CsvDataSource.from_bytes(csv_text, dataset_name='lgb_test.csv').load_series()
    report = workbench.run_csv_workbench(frame, horizon=1, forecast_steps=5, workbench_dir=tmp_path)
    assert report['tree_backend'] == 'lightgbm'
    lgb_entry = next(m for m in report['models'] if m['key'] == 'LightGBM')
    assert lgb_entry['label'] == 'LightGBM'


def test_workbench_fastapi_ui_and_api_endpoints(client, monkeypatch, tmp_path):
    monkeypatch.setattr(workbench, 'WORKBENCH_DIR', tmp_path)

    page = client.get('/workbench')
    assert page.status_code == 200
    assert 'CSV Forecasting' in page.text

    sample = client.get('/api/workbench/sample-csv')
    assert sample.status_code == 200
    assert 'daily_sales' in sample.text

    files = {'file': ('sales.csv', sample.content, 'text/csv')}
    insp = client.post('/api/workbench/inspect', files=files)
    assert insp.status_code == 200
    insp_body = insp.json()
    assert insp_body['suggested_timestamp_col'] == 'date'
    assert insp_body['suggested_target_col'] == 'daily_sales'

    run_resp = client.post(
        '/api/workbench/run',
        files={'file': ('sales.csv', sample.content, 'text/csv')},
        data={
            'timestamp_col': 'date',
            'target_col': 'daily_sales',
            'covariate_cols': 'marketing_spend,promo_active',
            'horizon': '1',
            'forecast_steps': '7',
            'target_mode': 'delta',
            'gap_policy': 'flag',
        },
    )
    assert run_resp.status_code == 200
    run_body = run_resp.json()
    assert len(run_body['models']) == 4
    assert len(run_body['future_forecast']) == 7

    dl = client.get(run_body['download_url'])
    assert dl.status_code == 200
    assert 'text/csv' in dl.headers['content-type']
    assert 'predicted_value' in dl.text
