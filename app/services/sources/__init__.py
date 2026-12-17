"""Pluggable time-series data source contracts and adapters."""
from __future__ import annotations

from app.services.sources.base import (
    DataSource,
    GapPolicy,
    LiveAnchor,
    TargetMode,
    TimeSeriesFrame,
    normalize_timeseries_df,
)
from app.services.sources.coingecko import CoinGeckoDataSource
from app.services.sources.csv_source import (
    CsvDataSource,
    inspect_csv_dataframe,
    parse_csv_bytes,
)
from app.services.sources.telemetry import TELEMETRY_METRIC_SPECS, TelemetryDataSource

__all__ = [
    'TELEMETRY_METRIC_SPECS',
    'CoinGeckoDataSource',
    'CsvDataSource',
    'DataSource',
    'GapPolicy',
    'LiveAnchor',
    'TargetMode',
    'TelemetryDataSource',
    'TimeSeriesFrame',
    'inspect_csv_dataframe',
    'normalize_timeseries_df',
    'parse_csv_bytes',
]
