"""RunGuard Ops: multi-horizon edge resource forecasting and anomaly alerting."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.services.engine import forecast_frame
from app.services.sources.telemetry import (
    TELEMETRY_METRIC_SPECS,
    TelemetryDataSource,
    validate_telemetry_metric,
)
from app.services.telemetry import collect_snapshot, telemetry_sample_count
from config import MODELS_DIR, WINDOW_SIZE

OPS_DEFAULT_HORIZONS = (1, 6, 12, 24)
OPS_DEFAULT_METRICS = ('cpu_pct', 'ram_pct', 'gpu_vram_pct', 'gpu_temp_c', 'disk_write_mb_s')


def _clamp(value: float, bounds: tuple[float | None, float | None]) -> float:
    low, high = bounds
    if low is not None:
        value = max(float(low), value)
    if high is not None:
        value = min(float(high), value)
    return float(value)


def parse_horizons(horizons: tuple[int, ...] | list[int] | str | None) -> tuple[int, ...]:
    """Validate and normalize requested Ops forecast horizons (1h-24h)."""
    if horizons is None:
        return OPS_DEFAULT_HORIZONS
    if isinstance(horizons, str):
        raw = [part.strip() for part in horizons.split(',') if part.strip()]
        parsed = [int(item) for item in raw]
    else:
        parsed = [int(item) for item in horizons]
    cleaned = sorted({h for h in parsed if 1 <= h <= 24})
    if not cleaned:
        raise ValueError('horizons must contain integers between 1 and 24.')
    return tuple(cleaned)


def detect_residual_anomaly(
    *,
    observed_value: float,
    expected_value: float,
    val_residual_mean: float,
    val_residual_std: float,
    val_residual_p95: float,
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """Evaluate whether an observation is anomalous relative to validation-split residuals."""
    residual = float(observed_value - expected_value)
    centered = residual - float(val_residual_mean)
    abs_residual = abs(residual)
    if val_residual_std > 1e-6:
        z_score = abs(centered) / float(val_residual_std)
    else:
        z_score = 0.0

    exceeds_p95 = bool(val_residual_p95 > 1e-6 and abs_residual > float(val_residual_p95) * 1.25)
    exceeds_z = bool(val_residual_std > 1e-6 and z_score >= z_threshold)
    is_anomaly = bool(exceeds_p95 or exceeds_z)

    return {
        'is_anomaly': is_anomaly,
        'residual': round(residual, 4),
        'z_score': round(z_score, 3),
        'val_residual_mean': round(float(val_residual_mean), 4),
        'val_residual_std': round(float(val_residual_std), 4),
        'val_residual_p95': round(float(val_residual_p95), 4),
    }


def _threshold_alerts_for_metric(
    metric: str,
    current_value: float,
    horizon_forecasts: list[dict[str, Any]],
    *,
    warn_threshold: float | None = None,
    critical_threshold: float | None = None,
) -> list[dict[str, Any]]:
    spec = TELEMETRY_METRIC_SPECS[metric]
    label = spec['label']
    unit = spec['unit']
    warn = spec['warn_threshold'] if warn_threshold is None else float(warn_threshold)
    crit = spec['critical_threshold'] if critical_threshold is None else float(critical_threshold)
    alerts: list[dict[str, Any]] = []

    if current_value >= crit:
        alerts.append({
            'metric': metric,
            'type': 'threshold_current',
            'severity': 'critical',
            'eta_hours': 0,
            'current_value': round(current_value, 3),
            'threshold': crit,
            'unit': unit,
            'message': f'{label} is critically high at {current_value:.1f}{unit} (critical >= {crit:.1f}{unit}).',
        })
    elif current_value >= warn:
        alerts.append({
            'metric': metric,
            'type': 'threshold_current',
            'severity': 'warning',
            'eta_hours': 0,
            'current_value': round(current_value, 3),
            'threshold': warn,
            'unit': unit,
            'message': f'{label} is elevated at {current_value:.1f}{unit} (warning >= {warn:.1f}{unit}).',
        })

    # Find the earliest forecasted horizon projected to breach critical or warning thresholds.
    earliest_crit = None
    earliest_warn = None
    for item in sorted(horizon_forecasts, key=lambda x: x['horizon_hours']):
        pred = float(item['predicted_value'])
        upper = float(item['upper_bound_95'])
        if earliest_crit is None and (pred >= crit or upper >= crit):
            earliest_crit = item
        if earliest_warn is None and (pred >= warn or upper >= warn):
            earliest_warn = item

    if earliest_crit is not None:
        h = earliest_crit['horizon_hours']
        alerts.append({
            'metric': metric,
            'type': 'threshold_forecast',
            'severity': 'critical',
            'eta_hours': h,
            'current_value': round(current_value, 3),
            'predicted_value': earliest_crit['predicted_value'],
            'upper_bound_95': earliest_crit['upper_bound_95'],
            'threshold': crit,
            'unit': unit,
            'message': (
                f'{label} projected to reach {earliest_crit["predicted_value"]:.1f}{unit} '
                f'(95% upper {earliest_crit["upper_bound_95"]:.1f}{unit}) within {h}h '
                f'(critical >= {crit:.1f}{unit}).'
            ),
        })
    elif earliest_warn is not None:
        h = earliest_warn['horizon_hours']
        alerts.append({
            'metric': metric,
            'type': 'threshold_forecast',
            'severity': 'warning',
            'eta_hours': h,
            'current_value': round(current_value, 3),
            'predicted_value': earliest_warn['predicted_value'],
            'upper_bound_95': earliest_warn['upper_bound_95'],
            'threshold': warn,
            'unit': unit,
            'message': (
                f'{label} projected to reach {earliest_warn["predicted_value"]:.1f}{unit} '
                f'(95% upper {earliest_warn["upper_bound_95"]:.1f}{unit}) within {h}h '
                f'(warning >= {warn:.1f}{unit}).'
            ),
        })

    return alerts


def forecast_ops_metric(
    metric: str,
    *,
    horizons: tuple[int, ...] | list[int] | str | None = None,
    frequency: str = '1h',
    window_size: int = WINDOW_SIZE,
    source: TelemetryDataSource | None = None,
    models_dir: Path = MODELS_DIR,
    use_cache: bool = True,
    warn_threshold: float | None = None,
    critical_threshold: float | None = None,
) -> dict[str, Any]:
    """Generate multi-horizon forecasts and threshold/residual alerts for one telemetry metric."""
    metric = validate_telemetry_metric(metric)
    spec = TELEMETRY_METRIC_SPECS[metric]
    resolved_horizons = parse_horizons(horizons)
    adapter = source or TelemetryDataSource()

    frame = adapter.load_series(metric, frequency=frequency, gap_policy='interpolate')
    anchor = adapter.get_live_anchor(metric)
    current_value = float(anchor.value) if anchor is not None else float(frame.df[metric].iloc[-1])

    horizon_results: list[dict[str, Any]] = []
    shortest_result = None
    for h in resolved_horizons:
        fc = forecast_frame(
            frame,
            horizon=h,
            anchor=anchor,
            window_size=window_size,
            models_dir=models_dir,
            use_cache=use_cache,
        )
        band = max(1.96 * fc.val_residual_std, fc.val_residual_p95)
        lower_95 = _clamp(fc.predicted_value - band, frame.value_bounds)
        upper_95 = _clamp(fc.predicted_value + band, frame.value_bounds)
        entry = {
            'horizon_hours': h,
            'predicted_value': round(fc.predicted_value, 3),
            'lower_bound_95': round(lower_95, 3),
            'upper_bound_95': round(upper_95, 3),
            'change': round(fc.change, 3),
            'direction': fc.direction,
            'strategy': fc.strategy,
            'validation_mae': round(fc.validation_mae, 4),
            'baseline_validation_mae': round(fc.baseline_validation_mae, 4),
            'val_residual_mean': round(fc.val_residual_mean, 4),
            'val_residual_std': round(fc.val_residual_std, 4),
            'val_residual_p95': round(fc.val_residual_p95, 4),
            'target_time_utc': fc.target_time_utc,
        }
        horizon_results.append(entry)
        if shortest_result is None:
            shortest_result = fc

    alerts = _threshold_alerts_for_metric(
        metric,
        current_value,
        horizon_results,
        warn_threshold=warn_threshold,
        critical_threshold=critical_threshold,
    )

    # Residual anomaly check against the previous bucket using validation residual stats.
    residual_check: dict[str, Any] | None = None
    if shortest_result is not None and len(frame.df) >= 2:
        prev_val = float(frame.df[metric].iloc[-2])
        residual_check = detect_residual_anomaly(
            observed_value=current_value,
            expected_value=prev_val,
            val_residual_mean=shortest_result.val_residual_mean,
            val_residual_std=shortest_result.val_residual_std,
            val_residual_p95=shortest_result.val_residual_p95,
        )
        if residual_check['is_anomaly']:
            alerts.append({
                'metric': metric,
                'type': 'residual_anomaly',
                'severity': 'warning',
                'eta_hours': 0,
                'current_value': round(current_value, 3),
                'residual': residual_check['residual'],
                'z_score': residual_check['z_score'],
                'unit': spec['unit'],
                'message': (
                    f'{spec["label"]} showed an anomalous jump of {residual_check["residual"]:+.1f}{spec["unit"]} '
                    f'(z={residual_check["z_score"]:.2f}, val p95={residual_check["val_residual_p95"]:.2f}{spec["unit"]}).'
                ),
            })

    return {
        'metric': metric,
        'label': spec['label'],
        'unit': spec['unit'],
        'status': 'ok',
        'current_value': round(current_value, 3),
        'observed_at_utc': anchor.observed_at_utc if anchor is not None else str(frame.df['timestamp'].iloc[-1]),
        'frequency': frequency,
        'history_buckets': len(frame.df),
        'gap_info': frame.metadata.get('gap_info', {}),
        'thresholds': {
            'warning': spec['warn_threshold'] if warn_threshold is None else float(warn_threshold),
            'critical': spec['critical_threshold'] if critical_threshold is None else float(critical_threshold),
        },
        'forecasts': horizon_results,
        'residual_check': residual_check,
        'alerts': alerts,
    }


def get_ops_summary(
    *,
    metrics: tuple[str, ...] | list[str] | None = None,
    horizons: tuple[int, ...] | list[int] | str | None = (1, 6, 24),
    frequency: str = '1h',
    window_size: int = WINDOW_SIZE,
    source: TelemetryDataSource | None = None,
    models_dir: Path = MODELS_DIR,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Unified local-tool JSON summary for Tinsel Connect and Ops dashboards."""
    resolved_horizons = parse_horizons(horizons)
    target_metrics = tuple(validate_telemetry_metric(m) for m in (metrics or OPS_DEFAULT_METRICS))
    adapter = source or TelemetryDataSource()

    try:
        current_snapshot: dict[str, Any] | None = collect_snapshot()
    except RuntimeError:
        current_snapshot = None

    forecasts_by_metric: dict[str, Any] = {}
    all_alerts: list[dict[str, Any]] = []

    for metric in target_metrics:
        try:
            report = forecast_ops_metric(
                metric,
                horizons=resolved_horizons,
                frequency=frequency,
                window_size=window_size,
                source=adapter,
                models_dir=models_dir,
                use_cache=use_cache,
            )
            forecasts_by_metric[metric] = report
            all_alerts.extend(report['alerts'])
        except ValueError as exc:
            # Gracefully report insufficient history while still checking current thresholds.
            live_val = None if current_snapshot is None else current_snapshot.get(metric)
            fallback_alerts = (
                _threshold_alerts_for_metric(metric, float(live_val), [])
                if live_val is not None
                else []
            )
            all_alerts.extend(fallback_alerts)
            forecasts_by_metric[metric] = {
                'metric': metric,
                'label': TELEMETRY_METRIC_SPECS[metric]['label'],
                'unit': TELEMETRY_METRIC_SPECS[metric]['unit'],
                'status': 'insufficient_history',
                'detail': str(exc),
                'current_value': None if live_val is None else round(float(live_val), 3),
                'forecasts': [],
                'alerts': fallback_alerts,
            }

    severity_rank = {'critical': 0, 'warning': 1, 'info': 2}
    all_alerts.sort(key=lambda a: (severity_rank.get(a.get('severity', 'info'), 9), a.get('eta_hours', 99)))

    if any(a.get('severity') == 'critical' for a in all_alerts):
        overall_status = 'critical'
    elif any(a.get('severity') == 'warning' for a in all_alerts):
        overall_status = 'warning'
    else:
        overall_status = 'ok'

    return {
        'service': 'runguard_ops',
        'status': overall_status,
        'generated_at_utc': datetime.now(UTC).isoformat().replace('+00:00', 'Z'),
        'sample_count': telemetry_sample_count(),
        'horizons_hours': list(resolved_horizons),
        'current': current_snapshot,
        'alert_count': len(all_alerts),
        'alerts': all_alerts,
        'metrics': forecasts_by_metric,
    }
