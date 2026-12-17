"""Local-first edge system and GPU telemetry collector backed by SQLite."""
from __future__ import annotations

import subprocess
import threading
import time
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from app.db import get_db

_DISK_LOCK = threading.Lock()
_LAST_DISK_COUNTERS: tuple[float, int, int] | None = None

TELEMETRY_COLUMNS = (
    'cpu_pct',
    'ram_pct',
    'gpu_vram_pct',
    'gpu_temp_c',
    'gpu_util_pct',
    'disk_read_mb_s',
    'disk_write_mb_s',
)


def _parse_optional_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {'N/A', '[N/A]', 'NONE', '[NOT SUPPORTED]'}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def collect_gpu_metrics(timeout_seconds: float = 3.0) -> dict[str, float | None]:
    """Query NVIDIA GPU VRAM %, temperature, and utilization via nvidia-smi."""
    empty: dict[str, float | None] = {
        'gpu_vram_pct': None,
        'gpu_temp_c': None,
        'gpu_util_pct': None,
    }
    try:
        completed = subprocess.run(
            [
                'nvidia-smi',
                '--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu',
                '--format=csv,noheader,nounits',
            ],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return empty

    if completed.returncode != 0 or not completed.stdout.strip():
        return empty

    vram_pcts: list[float] = []
    temps: list[float] = []
    utils: list[float] = []
    for line in completed.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 4:
            continue
        mem_used = _parse_optional_float(parts[0])
        mem_total = _parse_optional_float(parts[1])
        temp = _parse_optional_float(parts[2])
        util = _parse_optional_float(parts[3])
        if mem_used is not None and mem_total is not None and mem_total > 0:
            vram_pcts.append(round(min(100.0, max(0.0, (mem_used / mem_total) * 100.0)), 3))
        if temp is not None:
            temps.append(round(temp, 3))
        if util is not None:
            utils.append(round(min(100.0, max(0.0, util)), 3))

    return {
        'gpu_vram_pct': max(vram_pcts) if vram_pcts else None,
        'gpu_temp_c': max(temps) if temps else None,
        'gpu_util_pct': round(sum(utils) / len(utils), 3) if utils else None,
    }


def _compute_disk_io_mb_s(psutil_mod: Any) -> tuple[float, float]:
    global _LAST_DISK_COUNTERS
    try:
        counters = psutil_mod.disk_io_counters()
    except (OSError, RuntimeError):
        return 0.0, 0.0
    if counters is None:
        return 0.0, 0.0

    now = time.monotonic()
    read_bytes = int(counters.read_bytes)
    write_bytes = int(counters.write_bytes)

    with _DISK_LOCK:
        prev = _LAST_DISK_COUNTERS
        _LAST_DISK_COUNTERS = (now, read_bytes, write_bytes)

    if prev is None:
        return 0.0, 0.0

    elapsed = max(1e-6, now - prev[0])
    read_mb_s = max(0.0, (read_bytes - prev[1]) / (1024.0 * 1024.0) / elapsed)
    write_mb_s = max(0.0, (write_bytes - prev[2]) / (1024.0 * 1024.0) / elapsed)
    return round(read_mb_s, 4), round(write_mb_s, 4)


def collect_snapshot() -> dict[str, Any]:
    """Capture a single local host + GPU telemetry snapshot."""
    try:
        import psutil  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            'psutil is required for local telemetry collection. Install it with: pip install psutil'
        ) from exc

    cpu_pct = round(float(psutil.cpu_percent(interval=None)), 3)
    ram_pct = round(float(psutil.virtual_memory().percent), 3)
    disk_read_mb_s, disk_write_mb_s = _compute_disk_io_mb_s(psutil)
    gpu = collect_gpu_metrics()

    return {
        'timestamp_utc': datetime.now(UTC).isoformat().replace('+00:00', 'Z'),
        'cpu_pct': cpu_pct,
        'ram_pct': ram_pct,
        'gpu_vram_pct': gpu['gpu_vram_pct'],
        'gpu_temp_c': gpu['gpu_temp_c'],
        'gpu_util_pct': gpu['gpu_util_pct'],
        'disk_read_mb_s': disk_read_mb_s,
        'disk_write_mb_s': disk_write_mb_s,
    }


def record_telemetry_sample(sample: dict[str, Any] | None = None) -> dict[str, Any]:
    """Persist one telemetry snapshot to SQLite and return the stored row."""
    row = dict(sample) if sample is not None else collect_snapshot()
    if 'timestamp_utc' not in row:
        row['timestamp_utc'] = datetime.now(UTC).isoformat().replace('+00:00', 'Z')

    conn = get_db()
    try:
        cur = conn.execute(
            """
            INSERT INTO telemetry_samples (
                timestamp_utc, cpu_pct, ram_pct, gpu_vram_pct,
                gpu_temp_c, gpu_util_pct, disk_read_mb_s, disk_write_mb_s
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(row['timestamp_utc']),
                float(row['cpu_pct']),
                float(row['ram_pct']),
                None if row.get('gpu_vram_pct') is None else float(row['gpu_vram_pct']),
                None if row.get('gpu_temp_c') is None else float(row['gpu_temp_c']),
                None if row.get('gpu_util_pct') is None else float(row['gpu_util_pct']),
                float(row.get('disk_read_mb_s', 0.0)),
                float(row.get('disk_write_mb_s', 0.0)),
            ),
        )
        conn.commit()
        row['id'] = cur.lastrowid
    finally:
        conn.close()
    return row


def insert_telemetry_batch(rows: list[dict[str, Any]]) -> int:
    """Bulk-insert telemetry rows into SQLite inside a single transaction."""
    if not rows:
        return 0
    params = [
        (
            str(r['timestamp_utc']),
            float(r['cpu_pct']),
            float(r['ram_pct']),
            None if r.get('gpu_vram_pct') is None else float(r['gpu_vram_pct']),
            None if r.get('gpu_temp_c') is None else float(r['gpu_temp_c']),
            None if r.get('gpu_util_pct') is None else float(r['gpu_util_pct']),
            float(r.get('disk_read_mb_s', 0.0)),
            float(r.get('disk_write_mb_s', 0.0)),
        )
        for r in rows
    ]
    conn = get_db()
    try:
        conn.executemany(
            """
            INSERT INTO telemetry_samples (
                timestamp_utc, cpu_pct, ram_pct, gpu_vram_pct,
                gpu_temp_c, gpu_util_pct, disk_read_mb_s, disk_write_mb_s
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )
        conn.commit()
        return len(params)
    finally:
        conn.close()


def query_telemetry_samples(*, limit: int = 5000, since_utc: str | None = None) -> pd.DataFrame:
    """Load timestamped telemetry rows from SQLite ordered chronologically."""
    limit = max(1, min(int(limit), 50000))
    conn = get_db()
    try:
        if since_utc:
            rows = conn.execute(
                """
                SELECT timestamp_utc, cpu_pct, ram_pct, gpu_vram_pct,
                       gpu_temp_c, gpu_util_pct, disk_read_mb_s, disk_write_mb_s
                FROM telemetry_samples
                WHERE timestamp_utc >= ?
                ORDER BY timestamp_utc DESC
                LIMIT ?
                """,
                (since_utc, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT timestamp_utc, cpu_pct, ram_pct, gpu_vram_pct,
                       gpu_temp_c, gpu_util_pct, disk_read_mb_s, disk_write_mb_s
                FROM telemetry_samples
                ORDER BY timestamp_utc DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    finally:
        conn.close()

    if not rows:
        return pd.DataFrame(columns=['timestamp', *TELEMETRY_COLUMNS])

    records = [dict(r) for r in reversed(rows)]
    df = pd.DataFrame(records).rename(columns={'timestamp_utc': 'timestamp'})
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
    return df.dropna(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)


def telemetry_sample_count() -> int:
    """Return the total number of stored telemetry samples."""
    conn = get_db()
    try:
        row = conn.execute('SELECT COUNT(*) AS cnt FROM telemetry_samples').fetchone()
        return int(row['cnt']) if row else 0
    finally:
        conn.close()
