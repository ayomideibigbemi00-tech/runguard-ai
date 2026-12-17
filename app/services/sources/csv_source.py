"""Custom CSV DataSource adapter for business time-series forecasting."""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.sources.base import (
    GapPolicy,
    LiveAnchor,
    TargetMode,
    TimeSeriesFrame,
    _infer_step_timedelta,
)

_TIMESTAMP_HINTS = ('timestamp', 'date', 'datetime', 'time', 'ds', 'period', 'day', 'hour')


def _safe_series_id(name: str) -> str:
    stem = Path(name).stem if name else 'dataset'
    cleaned = re.sub(r'[^A-Za-z0-9_-]+', '_', stem).strip('_').lower()
    return f'csv_{cleaned[:40] or "dataset"}'


def parse_csv_bytes(raw: bytes | str) -> pd.DataFrame:
    """Decode and parse CSV content into a pandas DataFrame."""
    if isinstance(raw, bytes):
        text = raw.decode('utf-8-sig', errors='replace')
    else:
        text = str(raw)
    if not text.strip():
        raise ValueError('Uploaded CSV is empty.')
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise ValueError(f'Could not parse CSV file: {exc}') from exc
    if df.empty or len(df.columns) < 2:
        raise ValueError('CSV must contain at least a timestamp column and one numeric target column.')
    df.columns = [str(c).strip() for c in df.columns]
    return df


def inspect_csv_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Auto-detect timestamp column, numeric candidates, and inferred cadence."""
    columns = list(df.columns)
    timestamp_col: str | None = None

    # 1. Prefer columns whose name hints at a timestamp and parse cleanly.
    for col in columns:
        if any(hint in col.lower() for hint in _TIMESTAMP_HINTS):
            parsed = pd.to_datetime(df[col], utc=True, errors='coerce')
            if parsed.notna().mean() >= 0.8:
                timestamp_col = col
                break

    # 2. Fallback: first column that parses cleanly as datetime.
    if timestamp_col is None:
        for col in columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                continue
            parsed = pd.to_datetime(df[col], utc=True, errors='coerce')
            if parsed.notna().mean() >= 0.8:
                timestamp_col = col
                break

    if timestamp_col is None:
        timestamp_col = columns[0]

    numeric_cols: list[str] = []
    for col in columns:
        if col == timestamp_col:
            continue
        coerced = pd.to_numeric(df[col], errors='coerce')
        if coerced.notna().mean() >= 0.6:
            numeric_cols.append(col)

    inferred_freq = None
    parsed_ts = pd.to_datetime(df[timestamp_col], utc=True, errors='coerce').dropna().sort_values()
    step = _infer_step_timedelta(parsed_ts)
    if step is not None:
        total_sec = round(step.total_seconds())
        if total_sec == 3600:
            inferred_freq = '1h'
        elif total_sec == 86400:
            inferred_freq = '1D'
        elif total_sec == 60:
            inferred_freq = '1min'
        elif total_sec > 0:
            inferred_freq = f'{total_sec}s'

    suggested_target = numeric_cols[0] if numeric_cols else None
    suggested_covariates = numeric_cols[1:] if len(numeric_cols) > 1 else []
    return {
        'rows': len(df),
        'columns': columns,
        'suggested_timestamp_col': timestamp_col,
        'numeric_columns': numeric_cols,
        'suggested_target_col': suggested_target,
        'suggested_covariates': suggested_covariates,
        'inferred_frequency': inferred_freq or '1D',
    }


class CsvDataSource:
    """Pluggable DataSource adapter wrapping an uploaded or local CSV time series."""

    name = 'csv'

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        dataset_name: str = 'uploaded.csv',
        timestamp_col: str,
        target_col: str,
        covariate_cols: tuple[str, ...] | list[str] = (),
        frequency: str | None = None,
        target_mode: TargetMode = 'delta',
        gap_policy: GapPolicy = 'flag',
        value_bounds: tuple[float | None, float | None] = (None, None),
    ) -> None:
        self._df = df.copy()
        self.dataset_name = dataset_name
        self.timestamp_col = timestamp_col
        self.target_col = target_col
        self.covariate_cols = tuple(c for c in covariate_cols if c != target_col)
        self.frequency = frequency
        self.target_mode: TargetMode = target_mode
        self.gap_policy: GapPolicy = gap_policy
        self.value_bounds = value_bounds

    @classmethod
    def from_bytes(
        cls,
        raw: bytes | str,
        *,
        dataset_name: str = 'uploaded.csv',
        timestamp_col: str | None = None,
        target_col: str | None = None,
        covariate_cols: tuple[str, ...] | list[str] | None = None,
        frequency: str | None = None,
        target_mode: TargetMode = 'delta',
        gap_policy: GapPolicy = 'flag',
        value_bounds: tuple[float | None, float | None] = (None, None),
    ) -> CsvDataSource:
        df = parse_csv_bytes(raw)
        schema = inspect_csv_dataframe(df)
        ts_col = timestamp_col or schema['suggested_timestamp_col']
        tgt_col = target_col or schema['suggested_target_col']
        if not tgt_col:
            raise ValueError('No numeric target column found in CSV.')
        covs = (
            list(covariate_cols)
            if covariate_cols is not None
            else [c for c in schema['numeric_columns'] if c != tgt_col]
        )
        return cls(
            df,
            dataset_name=dataset_name,
            timestamp_col=ts_col,
            target_col=tgt_col,
            covariate_cols=covs,
            frequency=frequency or schema['inferred_frequency'],
            target_mode=target_mode,
            gap_policy=gap_policy,
            value_bounds=value_bounds,
        )

    def load_series(self, series_key: str = '', **kwargs: Any) -> TimeSeriesFrame:
        key = series_key or self.target_col
        freq = kwargs.get('frequency', self.frequency)
        gap_policy: GapPolicy = kwargs.get('gap_policy', self.gap_policy)
        target_mode: TargetMode = kwargs.get('target_mode', self.target_mode)
        return TimeSeriesFrame.from_dataframe(
            self._df,
            series_id=f'{_safe_series_id(self.dataset_name)}_{key}',
            source_name=f'CSV ({self.dataset_name})',
            timestamp_col=self.timestamp_col,
            target_col=self.target_col,
            covariate_cols=self.covariate_cols,
            frequency=freq,
            target_mode=target_mode,
            value_bounds=self.value_bounds,
            gap_policy=gap_policy,
            is_synthetic=False,
            metadata={'dataset_name': self.dataset_name},
        )

    def get_live_anchor(self, series_key: str = '', **_: Any) -> LiveAnchor | None:
        return None

    def list_series(self) -> list[dict[str, Any]]:
        return [
            {
                'series_key': self.target_col,
                'dataset_name': self.dataset_name,
                'covariates': list(self.covariate_cols),
                'source': self.name,
            }
        ]
