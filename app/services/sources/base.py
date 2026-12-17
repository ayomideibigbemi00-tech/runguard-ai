"""Normalized time-series contracts and explicit timestamp-gap handling."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd

TargetMode = Literal['pct_return', 'delta', 'level']
GapPolicy = Literal['ignore', 'ffill', 'interpolate', 'flag']


def _parse_frequency_timedelta(frequency: str | None) -> pd.Timedelta | None:
    if not frequency:
        return None
    try:
        return pd.Timedelta(frequency)
    except (TypeError, ValueError):
        try:
            offset = pd.tseries.frequencies.to_offset(frequency)
            return pd.Timedelta(offset)
        except (TypeError, ValueError):
            return None


def _infer_step_timedelta(timestamps: pd.Series) -> pd.Timedelta | None:
    if len(timestamps) < 2:
        return None
    diffs = timestamps.diff().dropna()
    positive = diffs[diffs > pd.Timedelta(0)]
    if positive.empty:
        return None
    return pd.Timedelta(positive.median())


def normalize_timeseries_df(
    df: pd.DataFrame,
    *,
    timestamp_col: str = 'timestamp',
    target_col: str = 'value',
    covariate_cols: tuple[str, ...] = (),
    frequency: str | None = None,
    gap_policy: GapPolicy = 'ignore',
    max_fill_steps: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, sort, deduplicate, and apply explicit gap handling to a time series.

    Gap policies:
    - ``ignore``: Keep original timestamps; still record gap diagnostics in metadata.
    - ``flag``: Keep original timestamps and add a ``gap_steps`` feature column
      (1.0 for normal step, >1.0 when samples were missed) so the model sees elapsed time.
    - ``ffill``: Reindex to a regular grid at ``frequency`` (or inferred median step)
      and forward-fill missing rows (optionally bounded by ``max_fill_steps``).
    - ``interpolate``: Reindex to a regular grid and time-interpolate numeric values
      (optionally bounded by ``max_fill_steps``).
    """
    if df is None or df.empty:
        raise ValueError('Time-series DataFrame must not be empty.')
    if timestamp_col not in df.columns:
        raise ValueError(f"Missing required timestamp column '{timestamp_col}'.")
    if target_col not in df.columns:
        raise ValueError(f"Missing required target column '{target_col}'.")

    numeric_cols = [target_col] + [c for c in covariate_cols if c != target_col]
    missing_covs = [c for c in numeric_cols if c not in df.columns]
    if missing_covs:
        raise ValueError(f'Missing required numeric columns: {missing_covs}')

    work = df[[timestamp_col, *numeric_cols]].copy()
    if timestamp_col != 'timestamp':
        work = work.rename(columns={timestamp_col: 'timestamp'})

    work['timestamp'] = pd.to_datetime(work['timestamp'], utc=True, errors='coerce')
    work = work.dropna(subset=['timestamp'])
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors='coerce')
    work = work.replace([np.inf, -np.inf], np.nan)
    work = work.sort_values('timestamp').drop_duplicates(subset=['timestamp'], keep='last').reset_index(drop=True)

    step = _parse_frequency_timedelta(frequency) or _infer_step_timedelta(work['timestamp'])
    gap_count = 0
    max_gap_steps = 1.0
    imputed_rows = 0

    if step is not None and step > pd.Timedelta(0) and len(work) >= 2:
        step_sec = step.total_seconds()
        raw_steps = work['timestamp'].diff().dt.total_seconds() / step_sec
        # Treat >1.5x the expected cadence as a timestamp gap.
        gap_mask = raw_steps > 1.5
        gap_count = int(gap_mask.sum())
        if gap_count > 0:
            max_gap_steps = float(raw_steps[gap_mask].max())

        if gap_policy == 'flag':
            work['gap_steps'] = raw_steps.fillna(1.0).clip(lower=1.0)
        elif gap_policy in {'ffill', 'interpolate'}:
            full_index = pd.date_range(
                start=work['timestamp'].iloc[0],
                end=work['timestamp'].iloc[-1],
                freq=step,
                tz='UTC',
            )
            indexed = work.set_index('timestamp')
            # Align slightly jittered timestamps (e.g., psutil polling) to nearest grid point
            # when an exact reindex would drop observations, while preserving exact grids.
            if not indexed.index.isin(full_index).all():
                tolerance = step / 2
                reindexed = indexed.reindex(full_index, method='nearest', tolerance=tolerance)
            else:
                reindexed = indexed.reindex(full_index)
            before_missing = int(reindexed[target_col].isna().sum())
            if gap_policy == 'ffill':
                reindexed = reindexed.ffill(limit=max_fill_steps)
            else:
                reindexed = reindexed.interpolate(method='time', limit=max_fill_steps).ffill(limit=max_fill_steps)
            after_missing = int(reindexed[target_col].isna().sum())
            imputed_rows = max(0, before_missing - after_missing)
            work = reindexed.reset_index().rename(columns={'index': 'timestamp'})
    elif gap_policy == 'flag':
        work['gap_steps'] = 1.0

    work = work.dropna(subset=numeric_cols).reset_index(drop=True)
    if work.empty:
        raise ValueError('No valid numeric rows remained after time-series normalization.')

    gap_info = {
        'gap_policy': gap_policy,
        'inferred_step_seconds': float(step.total_seconds()) if step is not None else None,
        'gap_count': gap_count,
        'max_gap_steps': round(max_gap_steps, 3),
        'imputed_rows': imputed_rows,
        'rows': len(work),
    }
    return work, gap_info


@dataclass(frozen=True)
class LiveAnchor:
    """Optional real-time observation used to anchor a forecast."""

    value: float
    observed_at_utc: str
    source: str


@dataclass
class TimeSeriesFrame:
    """Normalized, domain-agnostic time-series container for the RunGuard engine."""

    series_id: str
    source_name: str
    df: pd.DataFrame
    target_col: str = 'value'
    covariate_cols: tuple[str, ...] = ()
    frequency: str = '1h'
    target_mode: TargetMode = 'delta'
    value_bounds: tuple[float | None, float | None] = (None, None)
    gap_policy: GapPolicy = 'ignore'
    is_synthetic: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.target_mode not in {'pct_return', 'delta', 'level'}:
            raise ValueError(f"Unsupported target_mode '{self.target_mode}'.")
        if self.gap_policy not in {'ignore', 'ffill', 'interpolate', 'flag'}:
            raise ValueError(f"Unsupported gap_policy '{self.gap_policy}'.")
        self.covariate_cols = tuple(self.covariate_cols)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        series_id: str,
        source_name: str,
        timestamp_col: str = 'timestamp',
        target_col: str = 'value',
        covariate_cols: tuple[str, ...] = (),
        frequency: str | None = None,
        target_mode: TargetMode = 'delta',
        value_bounds: tuple[float | None, float | None] = (None, None),
        gap_policy: GapPolicy = 'ignore',
        max_fill_steps: int | None = None,
        is_synthetic: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> TimeSeriesFrame:
        normalized_df, gap_info = normalize_timeseries_df(
            df,
            timestamp_col=timestamp_col,
            target_col=target_col,
            covariate_cols=covariate_cols,
            frequency=frequency,
            gap_policy=gap_policy,
            max_fill_steps=max_fill_steps,
        )
        effective_covs = list(covariate_cols)
        if gap_policy == 'flag' and 'gap_steps' in normalized_df.columns and 'gap_steps' not in effective_covs:
            effective_covs.append('gap_steps')
        inferred_sec = gap_info.get('inferred_step_seconds')
        resolved_freq = frequency or (f'{round(inferred_sec)}s' if inferred_sec else '1h')
        merged_meta = {**(metadata or {}), 'gap_info': gap_info}
        return cls(
            series_id=series_id,
            source_name=source_name,
            df=normalized_df,
            target_col=target_col,
            covariate_cols=tuple(effective_covs),
            frequency=resolved_freq,
            target_mode=target_mode,
            value_bounds=value_bounds,
            gap_policy=gap_policy,
            is_synthetic=is_synthetic,
            metadata=merged_meta,
        )

    @property
    def step_timedelta(self) -> pd.Timedelta:
        parsed = _parse_frequency_timedelta(self.frequency)
        if parsed is not None and parsed > pd.Timedelta(0):
            return parsed
        inferred = _infer_step_timedelta(self.df['timestamp']) if 'timestamp' in self.df.columns else None
        return inferred if inferred is not None else pd.Timedelta(hours=1)

    @property
    def all_value_cols(self) -> tuple[str, ...]:
        cols = [self.target_col]
        for col in self.covariate_cols:
            if col not in cols:
                cols.append(col)
        return tuple(cols)


@runtime_checkable
class DataSource(Protocol):
    """Adapter interface implemented by every pluggable RunGuard data source."""

    name: str

    def load_series(self, series_key: str, **kwargs: Any) -> TimeSeriesFrame:
        """Load and return a normalized TimeSeriesFrame for ``series_key``."""
        ...

    def get_live_anchor(self, series_key: str, **kwargs: Any) -> LiveAnchor | None:
        """Return an optional real-time anchor observation, or None to use the last row."""
        ...

    def list_series(self) -> list[dict[str, Any]]:
        """Return metadata dictionaries describing available series from this source."""
        ...
