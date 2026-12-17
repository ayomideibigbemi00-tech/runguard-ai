"""Telemetry DataSource adapter for local edge system & GPU metrics."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from app.services.sources.base import GapPolicy, LiveAnchor, TimeSeriesFrame
from app.services.telemetry import (
    TELEMETRY_COLUMNS,
    collect_snapshot,
    query_telemetry_samples,
)

TELEMETRY_METRIC_SPECS: dict[str, dict[str, Any]] = {
    'cpu_pct': {
        'label': 'CPU Utilization',
        'unit': '%',
        'bounds': (0.0, 100.0),
        'warn_threshold': 85.0,
        'critical_threshold': 95.0,
    },
    'ram_pct': {
        'label': 'RAM Utilization',
        'unit': '%',
        'bounds': (0.0, 100.0),
        'warn_threshold': 85.0,
        'critical_threshold': 95.0,
    },
    'gpu_vram_pct': {
        'label': 'GPU VRAM Utilization',
        'unit': '%',
        'bounds': (0.0, 100.0),
        'warn_threshold': 85.0,
        'critical_threshold': 95.0,
    },
    'gpu_temp_c': {
        'label': 'GPU Temperature',
        'unit': 'C',
        'bounds': (0.0, 115.0),
        'warn_threshold': 80.0,
        'critical_threshold': 90.0,
    },
    'gpu_util_pct': {
        'label': 'GPU Core Utilization',
        'unit': '%',
        'bounds': (0.0, 100.0),
        'warn_threshold': 90.0,
        'critical_threshold': 98.0,
    },
    'disk_read_mb_s': {
        'label': 'Disk Read Throughput',
        'unit': 'MB/s',
        'bounds': (0.0, None),
        'warn_threshold': 250.0,
        'critical_threshold': 500.0,
    },
    'disk_write_mb_s': {
        'label': 'Disk Write Throughput',
        'unit': 'MB/s',
        'bounds': (0.0, None),
        'warn_threshold': 250.0,
        'critical_threshold': 500.0,
    },
}


def validate_telemetry_metric(metric: str) -> str:
    cleaned = str(metric).strip().lower()
    if cleaned not in TELEMETRY_METRIC_SPECS:
        raise ValueError(
            f"Unsupported telemetry metric '{metric}'. "
            f"Supported: {', '.join(TELEMETRY_METRIC_SPECS)}"
        )
    return cleaned


class TelemetryDataSource:
    """DataSource adapter reading local SQLite telemetry samples into TimeSeriesFrame."""

    name = 'telemetry'

    def __init__(
        self,
        *,
        sample_loader: Callable[..., pd.DataFrame] | None = None,
        snapshot_collector: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._sample_loader = sample_loader or query_telemetry_samples
        self._snapshot_collector = snapshot_collector or collect_snapshot

    def load_series(
        self,
        series_key: str,
        *,
        frequency: str = '1h',
        gap_policy: GapPolicy = 'interpolate',
        limit: int = 10000,
        since_utc: str | None = None,
        **_: Any,
    ) -> TimeSeriesFrame:
        metric = validate_telemetry_metric(series_key)
        spec = TELEMETRY_METRIC_SPECS[metric]

        raw = self._sample_loader(limit=limit, since_utc=since_utc)
        if raw is None or raw.empty:
            raise ValueError(f"No telemetry samples stored yet for metric '{metric}'.")
        if metric not in raw.columns or raw[metric].dropna().empty:
            raise ValueError(f"Telemetry metric '{metric}' has no non-null observations.")

        # Aggregate sub-hourly polls onto the forecasting cadence (e.g., 1h buckets).
        work = raw.copy()
        work['timestamp'] = pd.to_datetime(work['timestamp'], utc=True, errors='coerce')
        work = work.dropna(subset=['timestamp']).sort_values('timestamp')
        numeric_present = [c for c in TELEMETRY_COLUMNS if c in work.columns and work[c].notna().any()]
        resampled = (
            work.set_index('timestamp')[numeric_present]
            .resample(frequency)
            .mean()
            .dropna(subset=[metric])
            .reset_index()
        )
        if resampled.empty:
            raise ValueError(f"No valid resampled telemetry buckets for '{metric}' at frequency '{frequency}'.")

        # Only include covariates that have complete (or interpolatable) data alongside target.
        covariates = tuple(
            col
            for col in numeric_present
            if col != metric and resampled[col].notna().mean() >= 0.8
        )
        for col in covariates:
            resampled[col] = resampled[col].interpolate(method='linear').ffill().bfill()

        return TimeSeriesFrame.from_dataframe(
            resampled,
            series_id=f'telemetry_{metric}_{frequency}',
            source_name='RunGuard Local Edge Telemetry (SQLite)',
            timestamp_col='timestamp',
            target_col=metric,
            covariate_cols=covariates,
            frequency=frequency,
            target_mode='delta',
            value_bounds=spec['bounds'],
            gap_policy=gap_policy,
            is_synthetic=False,
            metadata={
                'metric': metric,
                'label': spec['label'],
                'unit': spec['unit'],
                'warn_threshold': spec['warn_threshold'],
                'critical_threshold': spec['critical_threshold'],
            },
        )

    def get_live_anchor(self, series_key: str, **_: Any) -> LiveAnchor | None:
        metric = validate_telemetry_metric(series_key)
        try:
            snap = self._snapshot_collector()
            val = snap.get(metric)
            if val is not None:
                return LiveAnchor(
                    value=float(val),
                    observed_at_utc=str(snap['timestamp_utc']),
                    source='live_telemetry',
                )
        except RuntimeError:
            pass

        # Fallback to the latest persisted SQLite sample if live polling is unavailable.
        recent = self._sample_loader(limit=1)
        if recent is not None and not recent.empty and metric in recent.columns:
            val = recent[metric].iloc[-1]
            if pd.notna(val):
                ts = pd.Timestamp(recent['timestamp'].iloc[-1])
                if ts.tzinfo is None:
                    ts = ts.tz_localize('UTC')
                return LiveAnchor(
                    value=float(val),
                    observed_at_utc=ts.tz_convert('UTC').isoformat().replace('+00:00', 'Z'),
                    source='sqlite_latest_telemetry',
                )
        return None

    def list_series(self) -> list[dict[str, Any]]:
        return [
            {
                'series_key': metric,
                'source': self.name,
                **spec,
            }
            for metric, spec in TELEMETRY_METRIC_SPECS.items()
        ]
