from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from app.db import get_db


def save_prediction(user_id, coin_id, interval, horizon, predicted_price, current_price, horizon_label,
                    strategy, validation_mae_pct, baseline_validation_mae_pct, target_time_utc,
                    current_price_observed_at_utc=None):
    conn = get_db()
    try:
        cur = conn.execute('''
            INSERT INTO predictions (
                user_id, coin_id, interval, horizon, predicted_price, current_price,
                current_price_observed_at_utc, horizon_label, strategy, validation_mae_pct,
                baseline_validation_mae_pct, target_time_utc, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
        ''', (
            int(user_id), coin_id, interval, int(horizon), float(predicted_price), float(current_price),
            current_price_observed_at_utc, horizon_label, strategy, float(validation_mae_pct),
            float(baseline_validation_mae_pct), target_time_utc,
        ))
        conn.commit()
        return {'prediction_id': cur.lastrowid}
    finally:
        conn.close()


def list_predictions(user_id: int, limit: int = 100, status: Optional[str] = None,
                     coin_id: Optional[str] = None) -> list[dict]:
    limit = max(1, min(int(limit), 500))
    conn = get_db()
    try:
        query = "SELECT * FROM predictions WHERE user_id = ?"
        params = [int(user_id)]
        if coin_id:
            query += " AND coin_id = ?"
            params.append(coin_id)
        if status:
            if status not in {'pending', 'resolved'}:
                raise ValueError("status must be 'pending' or 'resolved'")
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at_utc DESC, id DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(query, params).fetchall()
        records = []
        for row in rows:
            record = dict(row)
            record['prediction_id'] = record.pop('id')
            records.append(record)
        return records
    finally:
        conn.close()


def _actual_at_target(coin_id: str, interval: str, target_dt: datetime):
    """Find an actual price observed at or after the target time.

    Prefer a recorded live observation. If the resolver wakes shortly after the
    target, make one live-price request. For older targets, use a refreshed real
    historical candle at/after the target. Never use a price from before the target
    as if it were the realized outcome.
    """
    max_distance = 90 * 60 if interval == 'hourly' else 36 * 60 * 60
    broad_live_observation = None
    try:
        from app.services.live_prices import find_nearest_observation
        precise = find_nearest_observation(coin_id, target_dt, max_distance_seconds=10 * 60, after_target_only=True)
        if precise:
            return float(precise[0]), str(precise[1])
        broad_live_observation = find_nearest_observation(
            coin_id, target_dt, max_distance_seconds=max_distance, after_target_only=True
        )
    except (OSError, ValueError, TypeError):
        pass

    now = datetime.now(timezone.utc)
    elapsed = (now - target_dt).total_seconds()
    if 0 <= elapsed <= 10 * 60:
        try:
            from app.services.data import fetch_current_prices
            live_price = fetch_current_prices().get(coin_id)
            if live_price and live_price.get('price') is not None:
                observed_at = datetime.fromisoformat(str(live_price['observed_at_utc']).replace('Z', '+00:00'))
                if observed_at.tzinfo is None:
                    observed_at = observed_at.replace(tzinfo=timezone.utc)
                if target_dt <= observed_at and (observed_at - target_dt).total_seconds() <= 10 * 60:
                    return float(live_price['price']), observed_at.isoformat().replace('+00:00', 'Z')
        except Exception:
            pass

    try:
        from app.services.data import load_candles
        df, synthetic = load_candles(coin_id, interval, force_refresh=True, allow_fallback=False)
        if df is not None and not df.empty and not synthetic:
            timestamps = df['timestamp']
            timestamps = timestamps.dt.tz_localize('UTC') if timestamps.dt.tz is None else timestamps.dt.tz_convert('UTC')
            after_target = timestamps >= target_dt
            if after_target.any():
                candidates = timestamps[after_target]
                distances = candidates - target_dt
                idx = distances.idxmin()
                if distances.loc[idx].total_seconds() <= max_distance:
                    return float(df.loc[idx, 'close']), timestamps.loc[idx].isoformat().replace('+00:00', 'Z')
    except Exception:
        pass
    # Last resort: use a nearby post-target observation, but preserve its exact
    # timestamp so evaluation remains auditable rather than pretending it is exact.
    if broad_live_observation:
        return float(broad_live_observation[0]), str(broad_live_observation[1])
    return None


def resolve_due_predictions(user_id: int | None = None) -> list[dict]:
    now = datetime.now(timezone.utc)
    conn = get_db()
    try:
        if user_id is None:
            rows = conn.execute("SELECT * FROM predictions WHERE status = 'pending'").fetchall()
        else:
            rows = conn.execute("SELECT * FROM predictions WHERE user_id = ? AND status = 'pending'", (int(user_id),)).fetchall()
        resolved = []
        for row in rows:
            target_time = row['target_time_utc']
            if not target_time:
                continue
            try:
                target_dt = datetime.fromisoformat(str(target_time).replace('Z', '+00:00'))
                if target_dt.tzinfo is None:
                    target_dt = target_dt.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                continue
            if now < target_dt:
                continue
            actual = _actual_at_target(row['coin_id'], row['interval'], target_dt)
            if actual is None:
                continue
            actual_price, observed_at = actual
            if actual_price <= 0:
                continue
            predicted = float(row['predicted_price'])
            abs_error = abs(predicted - actual_price)
            accuracy = max(0.0, 100.0 - (abs_error / actual_price * 100.0))
            predicted_delta = predicted - float(row['current_price'])
            actual_delta = actual_price - float(row['current_price'])
            predicted_direction = 1 if predicted_delta > 0 else (-1 if predicted_delta < 0 else 0)
            actual_direction = 1 if actual_delta > 0 else (-1 if actual_delta < 0 else 0)
            direction_correct = predicted_direction == actual_direction
            conn.execute('''
                UPDATE predictions
                SET status = 'resolved', actual_price = ?, actual_observation_time_utc = ?,
                    absolute_error = ?, percentage_accuracy = ?, direction_correct = ?
                WHERE id = ? AND status = 'pending'
            ''', (actual_price, observed_at, abs_error, round(accuracy, 2), int(direction_correct), row['id']))
            record = dict(row)
            record.update({
                'status': 'resolved', 'actual_price': actual_price,
                'actual_observation_time_utc': observed_at, 'absolute_error': abs_error,
                'percentage_accuracy': round(accuracy, 2), 'direction_correct': int(direction_correct),
            })
            resolved.append(record)
        conn.commit()
        return resolved
    finally:
        conn.close()


def prediction_summary(user_id: int) -> dict:
    conn = get_db()
    try:
        total = conn.execute("SELECT COUNT(*) FROM predictions WHERE user_id = ?", (int(user_id),)).fetchone()[0]
        resolved = conn.execute("SELECT COUNT(*) FROM predictions WHERE user_id = ? AND status = 'resolved'", (int(user_id),)).fetchone()[0]
        pending = total - resolved
        accuracies = conn.execute("SELECT percentage_accuracy FROM predictions WHERE user_id = ? AND percentage_accuracy IS NOT NULL", (int(user_id),)).fetchall()
        avg_acc = round(sum(float(a[0]) for a in accuracies) / len(accuracies), 2) if accuracies else None
        correct_count = conn.execute("SELECT COUNT(*) FROM predictions WHERE user_id = ? AND direction_correct = 1", (int(user_id),)).fetchone()[0]
        return {'total': total, 'resolved': resolved, 'pending': pending, 'avg_accuracy': avg_acc,
                'correct_count': correct_count, 'total_resolved': resolved}
    finally:
        conn.close()
