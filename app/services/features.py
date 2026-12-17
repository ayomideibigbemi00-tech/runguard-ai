"""Domain-agnostic feature engineering and supervised window construction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.sources.base import TargetMode, TimeSeriesFrame
from config import FEATURES, WINDOW_SIZE

_OHLCV_SET = {'open', 'high', 'low', 'close', 'volume'}


def _is_ohlcv_pct_return(df: pd.DataFrame, target_col: str, target_mode: TargetMode) -> bool:
    return target_mode == 'pct_return' and target_col == 'close' and _OHLCV_SET.issubset(df.columns)


def build_features(
    df: pd.DataFrame,
    *,
    target_col: str = 'value',
    covariate_cols: tuple[str, ...] = (),
    target_mode: TargetMode = 'delta',
    include_time_features: bool | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Generate leakage-free rolling/lag features for any timestamped time series.

    Preserves the exact 12-feature OHLCV schema when called on crypto candles in
    ``pct_return`` mode, while using zero-safe differences and optional cyclical
    time encodings for general telemetry and business time series.
    """
    if target_col not in df.columns:
        raise ValueError(f"Missing target column '{target_col}'.")

    work = df.copy()
    target = work[target_col].astype(float)

    if _is_ohlcv_pct_return(work, target_col, target_mode):
        work['return_1'] = target.pct_change(1)
        work['return_3'] = target.pct_change(3)
        work['return_6'] = target.pct_change(6)
        work['sma_7'] = target.rolling(window=7).mean()
        work['sma_20'] = target.rolling(window=20).mean()
        work['volatility_7'] = target.pct_change().rolling(window=7).std()
        work['range_pct'] = (work['high'] - work['low']) / target.replace(0, np.nan)
        feature_cols = list(FEATURES)
        extra_covs = [c for c in covariate_cols if c not in feature_cols and c in work.columns]
        feature_cols.extend(extra_covs)
        return work, feature_cols

    base_cols = [target_col] + [c for c in covariate_cols if c != target_col and c in work.columns]
    engineered_cols: list[str] = []

    if target_mode == 'pct_return':
        safe_target = target.replace(0, np.nan)
        work['return_1'] = safe_target.pct_change(1)
        work['return_3'] = safe_target.pct_change(3)
        work['return_6'] = safe_target.pct_change(6)
        work['sma_7'] = target.rolling(window=7).mean()
        work['sma_20'] = target.rolling(window=20).mean()
        work['volatility_7'] = safe_target.pct_change().rolling(window=7).std()
        engineered_cols.extend(['return_1', 'return_3', 'return_6', 'sma_7', 'sma_20', 'volatility_7'])
    else:
        work['diff_1'] = target.diff(1)
        work['diff_3'] = target.diff(3)
        work['diff_6'] = target.diff(6)
        work['sma_7'] = target.rolling(window=7).mean()
        work['sma_20'] = target.rolling(window=20).mean()
        work['std_7'] = target.rolling(window=7).std()
        engineered_cols.extend(['diff_1', 'diff_3', 'diff_6', 'sma_7', 'sma_20', 'std_7'])

    use_time = True if include_time_features is None else bool(include_time_features)
    if use_time and 'timestamp' in work.columns:
        ts = pd.to_datetime(work['timestamp'], utc=True, errors='coerce')
        if ts.notna().all():
            hour_angle = 2.0 * np.pi * (ts.dt.hour + ts.dt.minute / 60.0) / 24.0
            dow_angle = 2.0 * np.pi * ts.dt.dayofweek / 7.0
            work['hour_sin'] = np.sin(hour_angle)
            work['hour_cos'] = np.cos(hour_angle)
            work['dow_sin'] = np.sin(dow_angle)
            work['dow_cos'] = np.cos(dow_angle)
            engineered_cols.extend(['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos'])

    feature_cols = base_cols + engineered_cols
    return work, feature_cols


def build_supervised_windows(
    frame: TimeSeriesFrame,
    horizon: int,
    *,
    window_size: int = WINDOW_SIZE,
    include_time_features: bool | None = None,
    min_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """Construct flattened sliding windows and horizon targets for a TimeSeriesFrame."""
    if horizon < 1:
        raise ValueError('horizon must be >= 1')
    if window_size < 1:
        raise ValueError('window_size must be >= 1')

    featured_df, feature_cols = build_features(
        frame.df,
        target_col=frame.target_col,
        covariate_cols=frame.covariate_cols,
        target_mode=frame.target_mode,
        include_time_features=include_time_features,
    )

    target_series = frame.df[frame.target_col].astype(float)
    future_target = target_series.shift(-horizon)
    if frame.target_mode == 'pct_return':
        y_series = ((future_target / target_series.replace(0, np.nan)) - 1.0).rename('target')
    elif frame.target_mode == 'delta':
        y_series = (future_target - target_series).rename('target')
    else:
        y_series = future_target.rename('target')

    combined = pd.concat([featured_df[feature_cols], y_series], axis=1)
    combined = combined.replace([np.inf, -np.inf], np.nan).dropna()

    required_rows = min_samples if min_samples is not None else max(80, horizon + window_size + 40)
    if len(combined) < required_rows:
        raise ValueError(
            f'Not enough clean historical samples for a {horizon}-step forecast '
            f'(got {len(combined)}, need at least {required_rows}).'
        )

    feature_values = combined[feature_cols].to_numpy(dtype=np.float64)
    targets = combined['target'].to_numpy(dtype=np.float64)
    anchors = combined[frame.target_col].to_numpy(dtype=np.float64)

    windows = []
    window_targets = []
    window_anchors = []
    for end in range(window_size - 1, len(combined)):
        windows.append(feature_values[end - window_size + 1:end + 1].reshape(-1))
        window_targets.append(targets[end])
        window_anchors.append(anchors[end])

    return (
        np.asarray(windows, dtype=np.float64),
        np.asarray(window_targets, dtype=np.float64),
        np.asarray(window_anchors, dtype=np.float64),
        feature_cols,
        combined,
    )


def build_latest_window(
    frame: TimeSeriesFrame,
    *,
    window_size: int = WINDOW_SIZE,
    expected_feature_cols: list[str] | tuple[str, ...] | None = None,
    include_time_features: bool | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Extract the most recent flattened feature window for inference."""
    featured_df, feature_cols = build_features(
        frame.df,
        target_col=frame.target_col,
        covariate_cols=frame.covariate_cols,
        target_mode=frame.target_mode,
        include_time_features=include_time_features,
    )
    cols = list(expected_feature_cols) if expected_feature_cols is not None else feature_cols
    latest_df = featured_df[cols].tail(window_size)
    if len(latest_df) != window_size:
        raise ValueError(f'At least {window_size} clean feature rows are required.')
    arr = latest_df.to_numpy(dtype=np.float64).reshape(1, -1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr, cols


# --- Legacy OHLCV helpers retained for backward compatibility ---


def engineer_features(candles: pd.DataFrame) -> pd.DataFrame:
    df, _ = build_features(
        candles,
        target_col='close',
        covariate_cols=('open', 'high', 'low', 'volume'),
        target_mode='pct_return',
        include_time_features=False,
    )
    return df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def make_supervised(candles: pd.DataFrame, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    if horizon < 1:
        raise ValueError('horizon must be >= 1')
    df = engineer_features(candles)
    if len(df) < WINDOW_SIZE + horizon + 20:
        raise ValueError('Not enough candle data for this horizon.')

    values = df[FEATURES].to_numpy(dtype=np.float64)
    closes = df['close'].to_numpy(dtype=np.float64)
    x, y, target_close = [], [], []
    for end in range(WINDOW_SIZE - 1, len(df) - horizon):
        x.append(values[end - WINDOW_SIZE + 1:end + 1].reshape(-1))
        y.append((closes[end + horizon] / closes[end]) - 1.0)
        target_close.append(closes[end + horizon])
    return np.asarray(x), np.asarray(y), np.asarray(target_close), df
