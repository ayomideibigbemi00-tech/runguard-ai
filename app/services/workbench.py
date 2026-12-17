"""Custom CSV Forecasting & Backtesting Workbench (Baselines vs NumPy MLP vs LightGBM)."""
from __future__ import annotations

import io
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.model.network import NeuralNetwork
from app.services.engine import _reconstruct_levels, compute_level_metrics
from app.services.features import build_latest_window, build_supervised_windows
from app.services.sources.base import TimeSeriesFrame
from config import DATA_DIR, WINDOW_SIZE

WORKBENCH_DIR = DATA_DIR / 'workbench'
_RUN_ID_RE = re.compile(r'^[a-f0-9]{12,32}$')


class NumpyRidgeRegressor:
    """Pure-NumPy L2-regularized linear regressor used as a zero-dependency LightGBM fallback."""

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> NumpyRidgeRegressor:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        x_mean = X_arr.mean(axis=0)
        y_mean = float(y_arr.mean())
        Xc = X_arr - x_mean
        yc = y_arr - y_mean
        n_features = Xc.shape[1]
        gram = Xc.T @ Xc + self.alpha * np.eye(n_features, dtype=np.float64)
        self.coef_ = np.linalg.solve(gram, Xc.T @ yc)
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError('NumpyRidgeRegressor must be fitted before predict().')
        X_arr = np.asarray(X, dtype=np.float64)
        return (X_arr @ self.coef_ + self.intercept_).reshape(-1)


class _NativeLightGBMRegressor:
    """Zero-sklearn wrapper around LightGBM's native Dataset/train Booster API."""

    def __init__(self, lgb_mod: Any, *, seed: int = 7, num_boost_round: int = 140) -> None:
        self._lgb = lgb_mod
        self._seed = int(seed)
        self._num_boost_round = int(num_boost_round)
        self._booster: Any = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> _NativeLightGBMRegressor:
        ds = self._lgb.Dataset(np.asarray(X, dtype=np.float64), label=np.asarray(y, dtype=np.float64).reshape(-1))
        params = {
            'objective': 'regression',
            'metric': 'l1',
            'learning_rate': 0.05,
            'num_leaves': 31,
            'min_data_in_leaf': max(5, min(20, len(X) // 10)),
            'seed': self._seed,
            'verbose': -1,
            'force_col_wise': True,
        }
        self._booster = self._lgb.train(params, ds, num_boost_round=self._num_boost_round)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._booster is None:
            raise RuntimeError('LightGBM booster must be fitted before predict().')
        return np.asarray(self._booster.predict(np.asarray(X, dtype=np.float64)), dtype=np.float64).reshape(-1)


def _create_tree_or_fallback_model(seed: int = 7) -> tuple[Any, str, str]:
    """Return (model, display_name, backend_id), using native LightGBM when installed."""
    try:
        import lightgbm as lgb  # type: ignore[import-not-found]

        if hasattr(lgb, 'Dataset') and hasattr(lgb, 'train'):
            return _NativeLightGBMRegressor(lgb, seed=seed), 'LightGBM', 'lightgbm'
        model = lgb.LGBMRegressor(
            n_estimators=140,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            random_state=seed,
            verbose=-1,
        )
        return model, 'LightGBM', 'lightgbm'
    except (ImportError, Exception):  # noqa: BLE001
        return NumpyRidgeRegressor(alpha=15.0), 'RidgeRegression (LightGBM fallback)', 'numpy_ridge_fallback'


def _infer_seasonal_period(frame: TimeSeriesFrame, explicit: int | None = None) -> int:
    if explicit is not None and explicit >= 2:
        return int(explicit)
    step_sec = frame.step_timedelta.total_seconds()
    if step_sec <= 3600:
        return 24  # Daily cycle on hourly data
    if step_sec <= 86400:
        return 7  # Weekly cycle on daily data
    return 4


def _seasonal_naive_levels(
    full_target_values: np.ndarray,
    combined_positions: np.ndarray,
    horizon: int,
    seasonal_period: int,
) -> np.ndarray:
    """Leakage-free seasonal naive forecast using the most recent seasonal match <= t."""
    k = (horizon + seasonal_period - 1) // seasonal_period
    offset = k * seasonal_period - horizon  # >= 0, so pos - offset <= pos (strictly historical)
    preds = np.empty(len(combined_positions), dtype=np.float64)
    for i, pos in enumerate(combined_positions):
        src = int(pos) - int(offset)
        preds[i] = full_target_values[src] if src >= 0 else full_target_values[int(pos)]
    return preds


def _fit_and_predict_models(
    frame: TimeSeriesFrame,
    horizon: int,
    *,
    window_size: int,
    test_fraction: float,
    seasonal_period: int,
    seed: int = 7,
) -> dict[str, Any]:
    X, y, anchors, feature_cols, combined_df = build_supervised_windows(
        frame,
        horizon,
        window_size=window_size,
    )
    n = len(X)
    train_boundary = min(int(n * 0.70), n - horizon - 20)
    validation_boundary = max(int(n * (1.0 - float(test_fraction))), train_boundary + horizon + 10)
    validation_boundary = min(validation_boundary, n - 10)
    train_stop = train_boundary - horizon
    validation_stop = validation_boundary - horizon
    validation_start = train_boundary
    test_start = validation_boundary
    if train_stop < 25 or validation_stop - validation_start < 8 or n - test_start < 8:
        raise ValueError(
            'Not enough samples after purging overlapping forecast horizons. '
            'Try a smaller horizon, smaller window_size, or upload more rows.'
        )

    # Map each supervised window back to its row index in frame.df for timestamps & seasonal lookups.
    window_end_indices = combined_df.index.to_numpy()[window_size - 1:]
    df_index_to_pos = {idx: pos for pos, idx in enumerate(frame.df.index)}
    window_positions = np.asarray([df_index_to_pos[idx] for idx in window_end_indices], dtype=np.int64)
    full_target_values = frame.df[frame.target_col].to_numpy(dtype=np.float64)
    full_timestamps = pd.to_datetime(frame.df['timestamp'], utc=True)

    X_train_raw, y_train = X[:train_stop], y[:train_stop]
    X_val_raw, y_val = X[validation_start:validation_stop], y[validation_start:validation_stop]
    anchor_val = anchors[validation_start:validation_stop]
    pos_val = window_positions[validation_start:validation_stop]

    X_test_raw, y_test = X[test_start:], y[test_start:]
    anchor_test = anchors[test_start:]
    pos_test = window_positions[test_start:]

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

    # 1. Naive Persistence Baseline
    actual_val_levels = _reconstruct_levels(anchor_val, y_val, frame.target_mode, frame.value_bounds)
    actual_test_levels = _reconstruct_levels(anchor_test, y_test, frame.target_mode, frame.value_bounds)
    naive_val_levels = anchor_val.copy()
    naive_test_levels = anchor_test.copy()

    # 2. Seasonal Naive Baseline
    seasonal_val_levels = _seasonal_naive_levels(full_target_values, pos_val, horizon, seasonal_period)
    seasonal_test_levels = _seasonal_naive_levels(full_target_values, pos_test, horizon, seasonal_period)

    # 3. Pure-NumPy DenseNetwork
    mlp = NeuralNetwork(input_size=X_train.shape[1], hidden_size=64, learning_rate=0.001, seed=seed)
    mlp.train(X_train, y_train_scaled, epochs=160, X_val=X_val, y_val=y_val_scaled, patience=20, batch_size=64)
    mlp_val_target = np.nan_to_num(mlp.predict(X_val), nan=0.0, posinf=5.0, neginf=-5.0) * y_std + y_mean
    mlp_test_target = np.nan_to_num(mlp.predict(X_test), nan=0.0, posinf=5.0, neginf=-5.0) * y_std + y_mean
    mlp_val_levels = _reconstruct_levels(anchor_val, mlp_val_target, frame.target_mode, frame.value_bounds)
    mlp_test_levels = _reconstruct_levels(anchor_test, mlp_test_target, frame.target_mode, frame.value_bounds)

    # 4. LightGBM (or pure-NumPy Ridge fallback)
    tree_model, tree_label, tree_backend = _create_tree_or_fallback_model(seed=seed)
    tree_model.fit(X_train, y_train)
    tree_val_target = np.nan_to_num(np.asarray(tree_model.predict(X_val), dtype=np.float64), nan=0.0)
    tree_test_target = np.nan_to_num(np.asarray(tree_model.predict(X_test), dtype=np.float64), nan=0.0)
    tree_val_levels = _reconstruct_levels(anchor_val, tree_val_target, frame.target_mode, frame.value_bounds)
    tree_test_levels = _reconstruct_levels(anchor_test, tree_test_target, frame.target_mode, frame.value_bounds)

    candidates = [
        ('NaivePersistence', 'Naive Persistence', naive_val_levels, naive_test_levels),
        ('SeasonalNaive', f'Seasonal Naive (P={seasonal_period})', seasonal_val_levels, seasonal_test_levels),
        ('DenseNetwork', 'NumPy DenseNetwork (MLP)', mlp_val_levels, mlp_test_levels),
        ('LightGBM', tree_label, tree_val_levels, tree_test_levels),
    ]

    model_summaries: list[dict[str, Any]] = []
    val_residuals_by_key: dict[str, np.ndarray] = {}
    test_preds_by_key: dict[str, np.ndarray] = {}
    for key, label, val_lvl, test_lvl in candidates:
        val_m = compute_level_metrics(actual_val_levels, val_lvl, anchor_val)
        test_m = compute_level_metrics(actual_test_levels, test_lvl, anchor_test)
        val_residuals_by_key[key] = actual_val_levels - val_lvl
        test_preds_by_key[key] = test_lvl
        model_summaries.append({
            'key': key,
            'label': label,
            'validation_mae': round(val_m['mae'], 4),
            'validation_rmse': round(val_m['rmse'], 4),
            'test_mae': round(test_m['mae'], 4),
            'test_rmse': round(test_m['rmse'], 4),
            'test_smape_pct': round(test_m['smape_pct'], 3),
            'test_directional_accuracy_pct': round(test_m['directional_accuracy_pct'], 2),
        })

    # Validation-only winner selection (test window is never used for selection).
    winner_entry = min(model_summaries, key=lambda m: m['validation_mae'])
    winner_key = winner_entry['key']
    win_res = val_residuals_by_key[winner_key]
    val_res_mean = float(np.mean(win_res))
    val_res_std = float(np.std(win_res))
    val_res_p95 = float(np.percentile(np.abs(win_res), 95))

    # Target timestamps on the test window (anchor timestamp + horizon * step).
    test_target_ts = [
        (full_timestamps.iloc[int(p)] + frame.step_timedelta * horizon).isoformat().replace('+00:00', 'Z')
        for p in pos_test
    ]

    return {
        'models': model_summaries,
        'winner': winner_key,
        'winner_label': winner_entry['label'],
        'tree_backend': tree_backend,
        'feature_cols': feature_cols,
        'splits': {
            'total_windows': n,
            'train': train_stop,
            'purge_gap': horizon,
            'validation': validation_stop - validation_start,
            'test': n - test_start,
        },
        'validation_residuals': {
            'mean': round(val_res_mean, 4),
            'std': round(val_res_std, 4),
            'p95': round(val_res_p95, 4),
        },
        'test_series': {
            'timestamps': test_target_ts,
            'actual': [round(float(v), 4) for v in actual_test_levels],
            'predictions': {
                key: [round(float(v), 4) for v in arr]
                for key, arr in test_preds_by_key.items()
            },
        },
        'fitted': {
            'mlp': mlp,
            'tree': tree_model,
            'x_mean': x_mean,
            'x_std': x_std,
            'y_mean': y_mean,
            'y_std': y_std,
            'feature_cols': feature_cols,
        },
    }


def _generate_future_forecast(
    frame: TimeSeriesFrame,
    *,
    winner_key: str,
    winner_label: str,
    forecast_steps: int,
    window_size: int,
    seasonal_period: int,
    val_res_std: float,
    val_res_p95: float,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Produce a multi-step future forecast curve using the validation-selected winner."""
    work_df = frame.df.copy()
    last_ts = pd.to_datetime(work_df['timestamp'].iloc[-1], utc=True)
    step_td = frame.step_timedelta
    target_col = frame.target_col
    base_band = max(1.96 * val_res_std, val_res_p95)

    # For ML winners, fit a 1-step-ahead model on the full cleaned history for smooth recursive rollout.
    rollout_bundle = None
    if winner_key in {'DenseNetwork', 'LightGBM'}:
        X1, y1, _, fcols1, _ = build_supervised_windows(frame, horizon=1, window_size=window_size)
        x_mean = X1.mean(axis=0)
        raw_std = X1.std(axis=0)
        x_std = np.where(raw_std < 1e-8, 1.0, raw_std)
        X1_scaled = np.clip((X1 - x_mean) / x_std, -5.0, 5.0)
        y_mean = float(y1.mean())
        y_std = float(y1.std()) if float(y1.std()) >= 1e-8 else 1.0

        if winner_key == 'DenseNetwork':
            split = max(20, int(len(X1_scaled) * 0.85))
            model = NeuralNetwork(input_size=X1_scaled.shape[1], hidden_size=64, learning_rate=0.001, seed=seed)
            model.train(
                X1_scaled[:split],
                (y1[:split] - y_mean) / y_std,
                epochs=140,
                X_val=X1_scaled[split:] if split < len(X1_scaled) else None,
                y_val=((y1[split:] - y_mean) / y_std) if split < len(X1_scaled) else None,
                patience=18,
                batch_size=64,
            )
            rollout_bundle = ('mlp', model, x_mean, x_std, y_mean, y_std, fcols1)
        else:
            tree_model, _, _ = _create_tree_or_fallback_model(seed=seed)
            tree_model.fit(X1_scaled, y1)
            rollout_bundle = ('tree', tree_model, x_mean, x_std, y_mean, y_std, fcols1)

    rows: list[dict[str, Any]] = []
    for step in range(1, forecast_steps + 1):
        next_ts = last_ts + step_td * step
        current_anchor = float(work_df[target_col].iloc[-1])

        if winner_key == 'NaivePersistence':
            pred_level = current_anchor
        elif winner_key == 'SeasonalNaive':
            idx = len(work_df) - seasonal_period
            pred_level = float(work_df[target_col].iloc[idx]) if idx >= 0 else current_anchor
        else:
            assert rollout_bundle is not None
            kind, model, x_mean, x_std, y_mean, y_std, fcols = rollout_bundle
            temp_frame = TimeSeriesFrame(
                series_id=frame.series_id,
                source_name=frame.source_name,
                df=work_df,
                target_col=frame.target_col,
                covariate_cols=frame.covariate_cols,
                frequency=frame.frequency,
                target_mode=frame.target_mode,
                value_bounds=frame.value_bounds,
                gap_policy='ignore',
            )
            latest_raw, _ = build_latest_window(temp_frame, window_size=window_size, expected_feature_cols=fcols)
            latest = np.clip((latest_raw - x_mean) / x_std, -5.0, 5.0)
            if kind == 'mlp':
                scaled = float(np.nan_to_num(model.predict(latest)[0], nan=0.0, posinf=5.0, neginf=-5.0))
                pred_target = scaled * y_std + y_mean
            else:
                pred_target = float(np.nan_to_num(model.predict(latest)[0], nan=0.0))
            if frame.target_mode == 'pct_return':
                pred_target = float(np.clip(pred_target, -0.9, 5.0))
            pred_level = float(
                _reconstruct_levels(
                    np.asarray([current_anchor], dtype=np.float64),
                    np.asarray([pred_target], dtype=np.float64),
                    frame.target_mode,
                    frame.value_bounds,
                )[0]
            )

        # Confidence interval widens smoothly with horizon step (~sqrt(step)).
        step_band = base_band * float(np.sqrt(step))
        low_b, high_b = frame.value_bounds
        lower_95 = pred_level - step_band
        upper_95 = pred_level + step_band
        if low_b is not None:
            lower_95 = max(float(low_b), lower_95)
            pred_level = max(float(low_b), pred_level)
        if high_b is not None:
            upper_95 = min(float(high_b), upper_95)
            pred_level = min(float(high_b), pred_level)

        rows.append({
            'timestamp_utc': next_ts.isoformat().replace('+00:00', 'Z'),
            'step': step,
            'predicted_value': round(pred_level, 4),
            'lower_bound_95': round(lower_95, 4),
            'upper_bound_95': round(upper_95, 4),
            'model': winner_label,
        })

        # Append predicted row (carrying forward covariates) for recursive next-step features.
        new_row = work_df.iloc[-1].to_dict()
        new_row['timestamp'] = next_ts
        new_row[target_col] = pred_level
        if 'gap_steps' in new_row:
            new_row['gap_steps'] = 1.0
        work_df = pd.concat([work_df, pd.DataFrame([new_row])], ignore_index=True)

    return rows


def forecast_rows_to_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


def save_workbench_csv(run_id: str, csv_text: str, *, workbench_dir: Path = WORKBENCH_DIR) -> Path:
    workbench_dir.mkdir(parents=True, exist_ok=True)
    path = workbench_dir / f'{run_id}.csv'
    path.write_text(csv_text, encoding='utf-8')
    return path


def load_workbench_csv(run_id: str, *, workbench_dir: Path = WORKBENCH_DIR) -> str | None:
    if not _RUN_ID_RE.fullmatch(run_id):
        return None
    path = workbench_dir / f'{run_id}.csv'
    if not path.is_file():
        return None
    return path.read_text(encoding='utf-8')


def run_csv_workbench(
    frame: TimeSeriesFrame,
    *,
    horizon: int = 1,
    forecast_steps: int = 14,
    window_size: int = WINDOW_SIZE,
    test_fraction: float = 0.15,
    seasonal_period: int | None = None,
    seed: int = 7,
    workbench_dir: Path = WORKBENCH_DIR,
) -> dict[str, Any]:
    """Execute full 4-model leakage-free backtest + future forecast + downloadable CSV."""
    horizon = max(1, int(horizon))
    forecast_steps = max(1, min(int(forecast_steps), 90))
    # Adapt window_size gracefully for shorter business CSVs while defaulting to 30.
    effective_window = max(5, min(int(window_size), max(5, len(frame.df) // 6)))
    period = _infer_seasonal_period(frame, explicit=seasonal_period)

    bench = _fit_and_predict_models(
        frame,
        horizon,
        window_size=effective_window,
        test_fraction=test_fraction,
        seasonal_period=period,
        seed=seed,
    )
    future_rows = _generate_future_forecast(
        frame,
        winner_key=bench['winner'],
        winner_label=bench['winner_label'],
        forecast_steps=forecast_steps,
        window_size=effective_window,
        seasonal_period=period,
        val_res_std=bench['validation_residuals']['std'],
        val_res_p95=bench['validation_residuals']['p95'],
        seed=seed,
    )

    run_id = uuid.uuid4().hex[:16]
    csv_text = forecast_rows_to_csv(future_rows)
    try:
        save_workbench_csv(run_id, csv_text, workbench_dir=workbench_dir)
    except OSError:
        pass

    return {
        'run_id': run_id,
        'series_id': frame.series_id,
        'source_name': frame.source_name,
        'target_col': frame.target_col,
        'covariate_cols': list(frame.covariate_cols),
        'target_mode': frame.target_mode,
        'frequency': frame.frequency,
        'horizon': horizon,
        'window_size': effective_window,
        'seasonal_period': period,
        'tree_backend': bench['tree_backend'],
        'winner': bench['winner'],
        'winner_label': bench['winner_label'],
        'splits': bench['splits'],
        'validation_residuals': bench['validation_residuals'],
        'gap_info': frame.metadata.get('gap_info', {}),
        'models': bench['models'],
        'test_series': bench['test_series'],
        'future_forecast': future_rows,
        'download_url': f'/api/workbench/runs/{run_id}/forecast.csv',
        'evaluation_method': (
            'chronological holdout with horizon-sized purge gaps; '
            'validation-only model selection across Naive, Seasonal Naive, NumPy MLP, and LightGBM/Ridge'
        ),
    }


def generate_sample_sales_csv(days: int = 240) -> str:
    """Generate a realistic daily retail sales CSV with weekly seasonality & promo covariate."""
    rng = np.random.default_rng(2026)
    dates = pd.date_range('2025-07-01', periods=days, freq='1D', tz='UTC')
    t = np.arange(days, dtype=float)
    weekly = 180.0 * np.sin(2.0 * np.pi * t / 7.0)
    trend = 0.85 * t
    promo = (rng.random(days) < 0.18).astype(float)
    marketing_spend = np.round(250.0 + 180.0 * promo + rng.normal(0, 25.0, days), 2)
    sales = np.round(np.maximum(50.0, 1200.0 + trend + weekly + 210.0 * promo + rng.normal(0, 45.0, days)), 2)
    df = pd.DataFrame({
        'date': dates.strftime('%Y-%m-%d'),
        'daily_sales': sales,
        'marketing_spend': np.maximum(0.0, marketing_spend),
        'promo_active': promo.astype(int),
    })
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()
