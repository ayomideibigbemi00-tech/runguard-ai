"""Domain-agnostic time-series forecasting, caching, and backtesting engine."""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.model.network import DenseNetwork, NeuralNetwork
from app.services.features import build_latest_window, build_supervised_windows
from app.services.sources.base import (
    DataSource,
    LiveAnchor,
    TargetMode,
    TimeSeriesFrame,
)
from config import MODELS_DIR, WINDOW_SIZE


def _apply_bounds(values: np.ndarray, bounds: tuple[float | None, float | None]) -> np.ndarray:
    low, high = bounds
    out = np.asarray(values, dtype=np.float64)
    if low is not None:
        out = np.maximum(out, float(low))
    if high is not None:
        out = np.minimum(out, float(high))
    return out


def _reconstruct_levels(
    anchors: np.ndarray,
    targets: np.ndarray,
    target_mode: TargetMode,
    bounds: tuple[float | None, float | None] = (None, None),
) -> np.ndarray:
    if target_mode == 'pct_return':
        levels = anchors * (1.0 + targets)
    elif target_mode == 'delta':
        levels = anchors + targets
    else:
        levels = targets.copy()
    return _apply_bounds(levels, bounds)


def _level_mae(actual_levels: np.ndarray, pred_levels: np.ndarray) -> float:
    return float(np.mean(np.abs(pred_levels - actual_levels)))


def _level_mae_pct(anchor: np.ndarray, pred_returns: np.ndarray, actual_returns: np.ndarray) -> float:
    actual_level = anchor * (1.0 + actual_returns)
    predicted_level = anchor * (1.0 + pred_returns)
    denom = np.maximum(np.abs(actual_level), 1e-12)
    return float(np.mean(np.abs(predicted_level - actual_level) / denom) * 100.0)


def compute_level_metrics(
    actual_levels: np.ndarray,
    predicted_levels: np.ndarray,
    anchors: np.ndarray | None = None,
) -> dict[str, float]:
    """Scale-safe evaluation metrics in level space (safe when actuals contain zeros)."""
    actual = np.asarray(actual_levels, dtype=np.float64).reshape(-1)
    pred = np.asarray(predicted_levels, dtype=np.float64).reshape(-1)
    if actual.shape != pred.shape or actual.size == 0:
        raise ValueError('actual_levels and predicted_levels must be non-empty arrays with equal shape')

    error = pred - actual
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    smape_denom = np.maximum(np.abs(actual) + np.abs(pred), 1e-8)
    smape_pct = float(np.mean(2.0 * np.abs(error) / smape_denom) * 100.0)
    if anchors is not None:
        anc = np.asarray(anchors, dtype=np.float64).reshape(-1)
        direction_pct = float(np.mean(np.sign(pred - anc) == np.sign(actual - anc)) * 100.0)
    else:
        direction_pct = float(np.mean(np.sign(pred) == np.sign(actual)) * 100.0)
    return {
        'mae': mae,
        'rmse': rmse,
        'smape_pct': smape_pct,
        'directional_accuracy_pct': direction_pct,
    }


@dataclass
class TrainedForecaster:
    """Trained NumPy MLP + scalers + validation-only selection & residual stats."""

    model: DenseNetwork
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float
    strategy: str
    target_mode: TargetMode
    window_size: int
    feature_cols: tuple[str, ...]
    baseline_value: float
    validation_mae: float
    baseline_validation_mae: float
    test_mae: float
    baseline_test_mae: float
    # Leakage-free residual statistics computed strictly on the validation split.
    val_residual_mean: float
    val_residual_std: float
    val_residual_p95: float
    # Percentage-error fields retained for pct_return compatibility.
    validation_mae_pct: float = 0.0
    baseline_validation_mae_pct: float = 0.0
    test_mae_pct: float = 0.0
    baseline_test_mae_pct: float = 0.0
    # Diagnostic test-split arrays (not persisted in .npz cache).
    test_actual_targets: np.ndarray | None = None
    test_model_targets: np.ndarray | None = None
    test_selected_targets: np.ndarray | None = None
    test_baseline_targets: np.ndarray | None = None
    test_anchors: np.ndarray | None = None
    test_actual_levels: np.ndarray | None = None
    test_model_levels: np.ndarray | None = None
    test_selected_levels: np.ndarray | None = None
    test_baseline_levels: np.ndarray | None = None

    def to_legacy_dict(self) -> dict[str, Any]:
        """Return the dict shape expected by legacy crypto predictor/backtest callers."""
        data: dict[str, Any] = {
            'model': self.model,
            'x_mean': self.x_mean,
            'x_std': self.x_std,
            'y_mean': self.y_mean,
            'y_std': self.y_std,
            'validation_mae_pct': float(self.validation_mae_pct),
            'baseline_validation_mae_pct': float(self.baseline_validation_mae_pct),
            'strategy': self.strategy,
            'baseline_return': float(self.baseline_value),
            'test_mae_pct': float(self.test_mae_pct),
            'baseline_test_mae_pct': float(self.baseline_test_mae_pct),
            'val_residual_mean': float(self.val_residual_mean),
            'val_residual_std': float(self.val_residual_std),
            'val_residual_p95': float(self.val_residual_p95),
            'target_mode': self.target_mode,
            'window_size': int(self.window_size),
            'feature_cols': list(self.feature_cols),
        }
        if self.test_actual_targets is not None:
            data['test_actual_returns'] = self.test_actual_targets.copy()
        if self.test_model_targets is not None:
            data['test_model_returns'] = self.test_model_targets.copy()
        if self.test_selected_targets is not None:
            data['test_selected_returns'] = self.test_selected_targets.copy()
        if self.test_baseline_targets is not None:
            data['test_baseline_returns'] = self.test_baseline_targets.copy()
        return data


@dataclass
class ForecastResult:
    """Domain-agnostic forecast output produced by the RunGuard engine."""

    series_id: str
    source_name: str
    target_col: str
    target_mode: TargetMode
    horizon: int
    frequency: str
    current_value: float
    predicted_value: float
    change: float
    change_pct: float | None
    direction: str
    strategy: str
    validation_mae: float
    baseline_validation_mae: float
    val_residual_mean: float
    val_residual_std: float
    val_residual_p95: float
    observed_at_utc: str
    target_time_utc: str
    metadata: dict[str, Any] = field(default_factory=dict)


def train_forecaster(
    frame: TimeSeriesFrame,
    horizon: int,
    *,
    window_size: int = WINDOW_SIZE,
    test_fraction: float = 0.15,
    hidden_size: int = 64,
    learning_rate: float = 0.001,
    epochs: int = 180,
    patience: int = 24,
    batch_size: int = 64,
    seed: int = 7,
    include_time_features: bool | None = None,
) -> TrainedForecaster:
    """Train a NumPy MLP with horizon-purged chronological splits and validation-only selection.

    Strategy selection and residual statistics (``val_residual_mean``, ``val_residual_std``,
    ``val_residual_p95``) are computed strictly on the validation region, never the test split.
    """
    if horizon < 1:
        raise ValueError('horizon must be positive')
    if not 0.10 <= float(test_fraction) <= 0.30:
        raise ValueError('test_fraction must be between 0.10 and 0.30')

    X, y, anchors, feature_cols, _ = build_supervised_windows(
        frame,
        horizon,
        window_size=window_size,
        include_time_features=include_time_features,
    )
    n = len(X)
    train_boundary = min(int(n * 0.70), n - horizon - 20)
    validation_boundary = max(int(n * (1.0 - float(test_fraction))), train_boundary + horizon + 10)
    validation_boundary = min(validation_boundary, n - 10)
    train_stop = train_boundary - horizon
    validation_stop = validation_boundary - horizon
    validation_start = train_boundary
    test_start = validation_boundary
    if train_stop < 30 or validation_stop - validation_start < 10 or n - test_start < 10:
        raise ValueError('Not enough samples after purging overlapping forecast horizons.')

    X_train_raw, y_train = X[:train_stop], y[:train_stop]
    X_val_raw = X[validation_start:validation_stop]
    y_val = y[validation_start:validation_stop]
    anchor_val = anchors[validation_start:validation_stop]
    X_test_raw = X[test_start:]
    y_test = y[test_start:]
    anchor_test = anchors[test_start:]

    x_mean = X_train_raw.mean(axis=0)
    raw_std = X_train_raw.std(axis=0)
    x_std = np.where(raw_std < 1e-8, 1.0, raw_std)

    def _scale_x(values: np.ndarray) -> np.ndarray:
        return np.clip((values - x_mean) / x_std, -5.0, 5.0)

    X_train, X_val, X_test = _scale_x(X_train_raw), _scale_x(X_val_raw), _scale_x(X_test_raw)

    y_mean = float(y_train.mean())
    y_std = float(y_train.std())
    if y_std < 1e-8:
        y_std = 1.0
    y_train_scaled = (y_train - y_mean) / y_std
    y_val_scaled = (y_val - y_mean) / y_std

    model = NeuralNetwork(
        input_size=X_train.shape[1],
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        seed=seed,
    )
    model.train(
        X_train,
        y_train_scaled,
        epochs=epochs,
        X_val=X_val,
        y_val=y_val_scaled,
        patience=patience,
        batch_size=batch_size,
    )

    val_pred_scaled = np.nan_to_num(model.predict(X_val), nan=0.0, posinf=5.0, neginf=-5.0)
    val_pred_target = val_pred_scaled * y_std + y_mean
    test_pred_scaled = np.nan_to_num(model.predict(X_test), nan=0.0, posinf=5.0, neginf=-5.0)
    test_pred_target = test_pred_scaled * y_std + y_mean

    if frame.target_mode == 'pct_return':
        val_pred_target = np.clip(val_pred_target, -0.9, 5.0)
        test_pred_target = np.clip(test_pred_target, -0.9, 5.0)
        lookback = min(max(2, horizon), len(y_train))
        baseline_value = float(np.mean(y_train[-lookback:]))
        baseline_val_target = np.full_like(y_val, baseline_value)
        baseline_test_target = np.full_like(y_test, baseline_value)
        baseline_name = 'RecentReturnBaseline'
    elif frame.target_mode == 'delta':
        baseline_value = 0.0
        baseline_val_target = np.zeros_like(y_val)
        baseline_test_target = np.zeros_like(y_test)
        baseline_name = 'NaivePersistenceBaseline'
    else:
        # Level mode: persistence baseline predicts the current anchor.
        baseline_value = float(y_train[-1])
        baseline_val_target = anchor_val.copy()
        baseline_test_target = anchor_test.copy()
        baseline_name = 'NaivePersistenceBaseline'

    actual_val_levels = _reconstruct_levels(anchor_val, y_val, frame.target_mode, frame.value_bounds)
    model_val_levels = _reconstruct_levels(anchor_val, val_pred_target, frame.target_mode, frame.value_bounds)
    baseline_val_levels = _reconstruct_levels(anchor_val, baseline_val_target, frame.target_mode, frame.value_bounds)

    if frame.target_mode == 'pct_return':
        val_mae_pct = _level_mae_pct(anchor_val, val_pred_target, y_val)
        base_val_mae_pct = _level_mae_pct(anchor_val, baseline_val_target, y_val)
        strategy = 'NeuralNetwork' if val_mae_pct <= base_val_mae_pct else baseline_name
        val_mae = _level_mae(actual_val_levels, model_val_levels)
        base_val_mae = _level_mae(actual_val_levels, baseline_val_levels)
    else:
        val_mae = _level_mae(actual_val_levels, model_val_levels)
        base_val_mae = _level_mae(actual_val_levels, baseline_val_levels)
        strategy = 'NeuralNetwork' if val_mae <= base_val_mae else baseline_name
        val_mae_pct = compute_level_metrics(actual_val_levels, model_val_levels, anchor_val)['smape_pct']
        base_val_mae_pct = compute_level_metrics(actual_val_levels, baseline_val_levels, anchor_val)['smape_pct']

    # Validation-split residual statistics for leakage-free anomaly detection (Phase 2).
    selected_val_levels = model_val_levels if strategy == 'NeuralNetwork' else baseline_val_levels
    val_residuals = actual_val_levels - selected_val_levels
    val_residual_mean = float(np.mean(val_residuals))
    val_residual_std = float(np.std(val_residuals))
    val_residual_p95 = float(np.percentile(np.abs(val_residuals), 95))

    # Held-out test metrics are diagnostic only; they never influence strategy choice.
    selected_test_target = test_pred_target if strategy == 'NeuralNetwork' else baseline_test_target
    actual_test_levels = _reconstruct_levels(anchor_test, y_test, frame.target_mode, frame.value_bounds)
    model_test_levels = _reconstruct_levels(anchor_test, test_pred_target, frame.target_mode, frame.value_bounds)
    baseline_test_levels = _reconstruct_levels(anchor_test, baseline_test_target, frame.target_mode, frame.value_bounds)
    selected_test_levels = _reconstruct_levels(anchor_test, selected_test_target, frame.target_mode, frame.value_bounds)

    test_mae = _level_mae(actual_test_levels, selected_test_levels)
    baseline_test_mae = _level_mae(actual_test_levels, baseline_test_levels)
    if frame.target_mode == 'pct_return':
        test_mae_pct = _level_mae_pct(anchor_test, selected_test_target, y_test)
        baseline_test_mae_pct = _level_mae_pct(anchor_test, baseline_test_target, y_test)
    else:
        test_mae_pct = compute_level_metrics(actual_test_levels, selected_test_levels, anchor_test)['smape_pct']
        baseline_test_mae_pct = compute_level_metrics(actual_test_levels, baseline_test_levels, anchor_test)['smape_pct']

    return TrainedForecaster(
        model=model,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        strategy=strategy,
        target_mode=frame.target_mode,
        window_size=window_size,
        feature_cols=tuple(feature_cols),
        baseline_value=baseline_value,
        validation_mae=val_mae,
        baseline_validation_mae=base_val_mae,
        test_mae=test_mae,
        baseline_test_mae=baseline_test_mae,
        val_residual_mean=val_residual_mean,
        val_residual_std=val_residual_std,
        val_residual_p95=val_residual_p95,
        validation_mae_pct=val_mae_pct,
        baseline_validation_mae_pct=base_val_mae_pct,
        test_mae_pct=test_mae_pct,
        baseline_test_mae_pct=baseline_test_mae_pct,
        test_actual_targets=y_test.copy(),
        test_model_targets=test_pred_target.copy(),
        test_selected_targets=selected_test_target.copy(),
        test_baseline_targets=baseline_test_target.copy(),
        test_anchors=anchor_test.copy(),
        test_actual_levels=actual_test_levels.copy(),
        test_model_levels=model_test_levels.copy(),
        test_selected_levels=selected_test_levels.copy(),
        test_baseline_levels=baseline_test_levels.copy(),
    )


def _safe_prefix(value: str) -> str:
    cleaned = ''.join(ch if ch.isalnum() or ch in {'-', '_'} else '_' for ch in value)
    return cleaned[:48] or 'series'


def fingerprint_series(
    frame: TimeSeriesFrame,
    horizon: int,
    *,
    window_size: int = WINDOW_SIZE,
) -> str:
    """Compute a deterministic cache key for any TimeSeriesFrame + horizon."""
    cols = [c for c in ('timestamp', *frame.all_value_cols) if c in frame.df.columns]
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(frame.df[cols], index=False).values.tobytes()
    ).hexdigest()
    versioned = hashlib.sha256(
        f'mlp-engine-v3|{frame.series_id}|{frame.target_mode}|{window_size}|{horizon}|{digest}'.encode()
    ).hexdigest()[:16]
    return f'{_safe_prefix(frame.series_id)}_{horizon}_{versioned}'


def save_artifact(
    cache_key: str,
    trained: TrainedForecaster,
    *,
    models_dir: Path = MODELS_DIR,
) -> Path:
    """Persist trained NumPy weights, scalers, and validation residual stats without pickle."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model = trained.model
    payload: dict[str, Any] = {
        'x_mean': trained.x_mean,
        'x_std': trained.x_std,
        'y_mean': np.asarray(trained.y_mean),
        'y_std': np.asarray(trained.y_std),
        'validation_mae': np.asarray(trained.validation_mae),
        'baseline_validation_mae': np.asarray(trained.baseline_validation_mae),
        'validation_mae_pct': np.asarray(trained.validation_mae_pct),
        'baseline_validation_mae_pct': np.asarray(trained.baseline_validation_mae_pct),
        'baseline_return': np.asarray(trained.baseline_value),
        'test_mae': np.asarray(trained.test_mae),
        'baseline_test_mae': np.asarray(trained.baseline_test_mae),
        'test_mae_pct': np.asarray(trained.test_mae_pct),
        'baseline_test_mae_pct': np.asarray(trained.baseline_test_mae_pct),
        'val_residual_mean': np.asarray(trained.val_residual_mean),
        'val_residual_std': np.asarray(trained.val_residual_std),
        'val_residual_p95': np.asarray(trained.val_residual_p95),
        'strategy': np.asarray(trained.strategy),
        'target_mode': np.asarray(trained.target_mode),
        'window_size': np.asarray(trained.window_size),
        'feature_cols': np.asarray(list(trained.feature_cols), dtype='U64'),
        'hidden_sizes': np.asarray(list(model.hidden_sizes), dtype=np.int64),
        'layer_count': np.asarray(len(model.weights)),
    }
    for index, (weight, bias) in enumerate(zip(model.weights, model.biases)):
        payload[f'weight_{index}'] = weight
        payload[f'bias_{index}'] = bias

    path = models_dir / f'{cache_key}.npz'
    fd, temp_name = tempfile.mkstemp(prefix=f'.{cache_key}-', suffix='.npz', dir=models_dir)
    try:
        with os.fdopen(fd, 'wb') as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temp_name, path)
        prefix = cache_key.rsplit('_', 1)[0] + '_'
        for stale_path in models_dir.glob(prefix + '*.npz'):
            if stale_path != path:
                try:
                    stale_path.unlink()
                except OSError:
                    pass
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return path


def load_artifact(
    cache_key: str,
    *,
    models_dir: Path = MODELS_DIR,
) -> TrainedForecaster | None:
    """Load a cached TrainedForecaster from ``.npz`` with ``allow_pickle=False``."""
    path = models_dir / f'{cache_key}.npz'
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            layer_count = int(stored['layer_count'])
            first_weight = stored['weight_0']
            hidden_sizes = (
                tuple(int(n) for n in stored['hidden_sizes'].tolist())
                if 'hidden_sizes' in stored
                else (64, 32)
            )
            model = DenseNetwork(
                input_size=first_weight.shape[0],
                hidden_sizes=hidden_sizes,
                seed=7,
            )
            model.weights = [stored[f'weight_{i}'].copy() for i in range(layer_count)]
            model.biases = [stored[f'bias_{i}'].copy() for i in range(layer_count)]
            feature_cols = (
                tuple(str(c) for c in stored['feature_cols'].tolist())
                if 'feature_cols' in stored
                else ()
            )
            target_mode = str(stored['target_mode'].item()) if 'target_mode' in stored else 'pct_return'
            window_size = int(stored['window_size']) if 'window_size' in stored else WINDOW_SIZE
            val_mae_pct = float(stored['validation_mae_pct'])
            base_val_mae_pct = float(stored['baseline_validation_mae_pct'])
            test_mae_pct = float(stored['test_mae_pct'])
            base_test_mae_pct = float(stored['baseline_test_mae_pct'])
            return TrainedForecaster(
                model=model,
                x_mean=stored['x_mean'].copy(),
                x_std=stored['x_std'].copy(),
                y_mean=float(stored['y_mean']),
                y_std=float(stored['y_std']),
                strategy=str(stored['strategy'].item()),
                target_mode=target_mode,  # type: ignore[arg-type]
                window_size=window_size,
                feature_cols=feature_cols,
                baseline_value=float(stored['baseline_return']),
                validation_mae=float(stored['validation_mae']) if 'validation_mae' in stored else val_mae_pct,
                baseline_validation_mae=(
                    float(stored['baseline_validation_mae'])
                    if 'baseline_validation_mae' in stored
                    else base_val_mae_pct
                ),
                test_mae=float(stored['test_mae']) if 'test_mae' in stored else test_mae_pct,
                baseline_test_mae=(
                    float(stored['baseline_test_mae'])
                    if 'baseline_test_mae' in stored
                    else base_test_mae_pct
                ),
                val_residual_mean=float(stored['val_residual_mean']) if 'val_residual_mean' in stored else 0.0,
                val_residual_std=float(stored['val_residual_std']) if 'val_residual_std' in stored else 0.0,
                val_residual_p95=float(stored['val_residual_p95']) if 'val_residual_p95' in stored else 0.0,
                validation_mae_pct=val_mae_pct,
                baseline_validation_mae_pct=base_val_mae_pct,
                test_mae_pct=test_mae_pct,
                baseline_test_mae_pct=base_test_mae_pct,
            )
    except (OSError, KeyError, ValueError, TypeError):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def forecast_frame(
    frame: TimeSeriesFrame,
    horizon: int,
    *,
    anchor: LiveAnchor | None = None,
    window_size: int = WINDOW_SIZE,
    models_dir: Path = MODELS_DIR,
    use_cache: bool = True,
    include_time_features: bool | None = None,
) -> ForecastResult:
    """Forecast a normalized TimeSeriesFrame using cached or freshly trained weights."""
    cache_key = fingerprint_series(frame, horizon, window_size=window_size)
    trained = load_artifact(cache_key, models_dir=models_dir) if use_cache else None
    if trained is None:
        trained = train_forecaster(
            frame,
            horizon,
            window_size=window_size,
            include_time_features=include_time_features,
        )
        if use_cache:
            try:
                save_artifact(cache_key, trained, models_dir=models_dir)
            except OSError:
                pass

    latest_raw, _ = build_latest_window(
        frame,
        window_size=trained.window_size,
        expected_feature_cols=trained.feature_cols or None,
        include_time_features=include_time_features,
    )
    latest = np.clip((latest_raw - trained.x_mean) / trained.x_std, -5.0, 5.0)

    if anchor is not None:
        current_value = float(anchor.value)
        observed_at_utc = anchor.observed_at_utc
    else:
        current_value = float(frame.df[frame.target_col].iloc[-1])
        last_ts = pd.Timestamp(frame.df['timestamp'].iloc[-1])
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize('UTC')
        observed_at_utc = last_ts.tz_convert('UTC').isoformat().replace('+00:00', 'Z')

    if trained.strategy == 'NeuralNetwork':
        scaled = float(np.nan_to_num(trained.model.predict(latest)[0], nan=0.0, posinf=5.0, neginf=-5.0))
        pred_target = scaled * trained.y_std + trained.y_mean
        if not np.isfinite(pred_target):
            pred_target = trained.baseline_value if trained.target_mode != 'level' else current_value
    else:
        pred_target = trained.baseline_value if trained.target_mode != 'level' else current_value

    if frame.target_mode == 'pct_return':
        pred_target = float(np.clip(pred_target, -0.9, 5.0))

    predicted_value = float(
        _reconstruct_levels(
            np.asarray([current_value], dtype=np.float64),
            np.asarray([pred_target], dtype=np.float64),
            frame.target_mode,
            frame.value_bounds,
        )[0]
    )
    change = predicted_value - current_value
    change_pct = (change / abs(current_value) * 100.0) if abs(current_value) > 1e-12 else None
    direction = 'UP' if predicted_value > current_value else ('DOWN' if predicted_value < current_value else 'FLAT')

    try:
        base_time = datetime.fromisoformat(str(observed_at_utc))
        if base_time.tzinfo is None:
            base_time = base_time.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        base_time = datetime.now(UTC)
    target_time = base_time + frame.step_timedelta * int(horizon)

    return ForecastResult(
        series_id=frame.series_id,
        source_name=frame.source_name,
        target_col=frame.target_col,
        target_mode=frame.target_mode,
        horizon=int(horizon),
        frequency=frame.frequency,
        current_value=current_value,
        predicted_value=predicted_value,
        change=change,
        change_pct=change_pct,
        direction=direction,
        strategy=trained.strategy,
        validation_mae=trained.validation_mae,
        baseline_validation_mae=trained.baseline_validation_mae,
        val_residual_mean=trained.val_residual_mean,
        val_residual_std=trained.val_residual_std,
        val_residual_p95=trained.val_residual_p95,
        observed_at_utc=observed_at_utc,
        target_time_utc=target_time.isoformat(),
        metadata={
            'gap_info': frame.metadata.get('gap_info', {}),
            'value_bounds': frame.value_bounds,
        },
    )


def forecast_series(
    source: DataSource,
    series_key: str,
    horizon: int,
    *,
    window_size: int = WINDOW_SIZE,
    models_dir: Path = MODELS_DIR,
    use_cache: bool = True,
    source_kwargs: dict[str, Any] | None = None,
) -> ForecastResult:
    """Load a series from any DataSource adapter and produce a ForecastResult."""
    kwargs = source_kwargs or {}
    frame = source.load_series(series_key, **kwargs)
    anchor = source.get_live_anchor(series_key, **kwargs)
    return forecast_frame(
        frame,
        horizon,
        anchor=anchor,
        window_size=window_size,
        models_dir=models_dir,
        use_cache=use_cache,
    )


def backtest_frame(
    frame: TimeSeriesFrame,
    horizon: int,
    *,
    window_size: int = WINDOW_SIZE,
    test_fraction: float = 0.15,
    require_real_data: bool = True,
    include_time_features: bool | None = None,
) -> dict[str, Any]:
    """Run leakage-free chronological holdout backtesting on any TimeSeriesFrame."""
    if require_real_data and frame.is_synthetic:
        raise RuntimeError('Refusing synthetic backtest: only real data is acceptable for evaluation.')

    trained = train_forecaster(
        frame,
        horizon,
        window_size=window_size,
        test_fraction=test_fraction,
        include_time_features=include_time_features,
    )
    assert trained.test_actual_levels is not None
    assert trained.test_model_levels is not None
    assert trained.test_baseline_levels is not None
    assert trained.test_selected_levels is not None
    assert trained.test_anchors is not None

    model_metrics = compute_level_metrics(trained.test_actual_levels, trained.test_model_levels, trained.test_anchors)
    baseline_metrics = compute_level_metrics(
        trained.test_actual_levels, trained.test_baseline_levels, trained.test_anchors
    )
    selected_metrics = compute_level_metrics(
        trained.test_actual_levels, trained.test_selected_levels, trained.test_anchors
    )

    return {
        'series_id': frame.series_id,
        'source_name': frame.source_name,
        'target_col': frame.target_col,
        'target_mode': frame.target_mode,
        'frequency': frame.frequency,
        'horizon': int(horizon),
        'strategy': trained.strategy,
        'validation': {
            'model_mae': trained.validation_mae,
            'baseline_mae': trained.baseline_validation_mae,
            'residual_mean': trained.val_residual_mean,
            'residual_std': trained.val_residual_std,
            'residual_p95': trained.val_residual_p95,
        },
        'metrics': {
            'selected': selected_metrics,
            'mlp': model_metrics,
            'baseline': baseline_metrics,
            'model_beats_baseline_mae': bool(model_metrics['mae'] < baseline_metrics['mae']),
            'model_beats_baseline_rmse': bool(model_metrics['rmse'] < baseline_metrics['rmse']),
        },
        'gap_info': frame.metadata.get('gap_info', {}),
        'synthetic_data_used': bool(frame.is_synthetic),
        'evaluation_method': 'chronological holdout with horizon purging; validation-only strategy selection',
    }


def backtest_series(
    source: DataSource,
    series_key: str,
    horizon: int,
    *,
    window_size: int = WINDOW_SIZE,
    test_fraction: float = 0.15,
    require_real_data: bool = True,
    source_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a series from any DataSource adapter and run leakage-free backtesting."""
    frame = source.load_series(series_key, **(source_kwargs or {}))
    return backtest_frame(
        frame,
        horizon,
        window_size=window_size,
        test_fraction=test_fraction,
        require_real_data=require_real_data,
    )
