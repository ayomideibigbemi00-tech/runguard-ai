"""SQLite persistence with paths that work locally and on a mounted host volume."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env", override=False)


def _data_dir() -> Path:
    explicit = os.getenv("DATA_DIR") or os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.getenv("RAILWAY_ENVIRONMENT"):
        # Railway services should mount a persistent volume here, or set DATA_DIR.
        return Path("/app/data")
    return PROJECT_DIR / "data"


DATA_DIR = _data_dir()
DB_PATH = Path(os.getenv("DATABASE_PATH", str(DATA_DIR / "app.db"))).expanduser()


def get_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 15000")
    return conn


def init_db() -> None:
    """Create tables and safely add columns introduced by later app versions."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = get_db()
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        user_columns = {row[1] for row in conn.execute("PRAGMA table_info(users)")}
        if "created_at" not in user_columns:
            conn.execute("ALTER TABLE users ADD COLUMN created_at TEXT")
        conn.execute("UPDATE users SET created_at = CURRENT_TIMESTAMP WHERE created_at IS NULL")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                coin_id TEXT NOT NULL,
                interval TEXT NOT NULL,
                horizon INTEGER NOT NULL,
                predicted_price REAL NOT NULL,
                current_price REAL NOT NULL,
                current_price_observed_at_utc TEXT,
                horizon_label TEXT,
                strategy TEXT,
                validation_mae_pct REAL,
                baseline_validation_mae_pct REAL,
                target_time_utc TEXT,
                created_at_utc TEXT DEFAULT CURRENT_TIMESTAMP,
                status TEXT DEFAULT 'pending',
                actual_price REAL,
                actual_observation_time_utc TEXT,
                absolute_error REAL,
                percentage_accuracy REAL,
                direction_correct INTEGER,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
        """)
        # SQLite's CREATE TABLE IF NOT EXISTS does not update existing schemas.
        existing = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
        migrations = {
            "horizon_label": "TEXT",
            "current_price_observed_at_utc": "TEXT",
            "actual_observation_time_utc": "TEXT",
            "strategy": "TEXT",
            "validation_mae_pct": "REAL",
            "baseline_validation_mae_pct": "REAL",
            "target_time_utc": "TEXT",
            "created_at_utc": "TEXT",
            "status": "TEXT DEFAULT 'pending'",
            "actual_price": "REAL",
            "absolute_error": "REAL",
            "percentage_accuracy": "REAL",
            "direction_correct": "INTEGER",
        }
        for column, definition in migrations.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {column} {definition}")
        conn.execute("UPDATE predictions SET created_at_utc = CURRENT_TIMESTAMP WHERE created_at_utc IS NULL")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_user_created ON predictions(user_id, created_at_utc DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_status_target ON predictions(status, target_time_utc)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS telemetry_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                cpu_pct REAL NOT NULL,
                ram_pct REAL NOT NULL,
                gpu_vram_pct REAL,
                gpu_temp_c REAL,
                gpu_util_pct REAL,
                disk_read_mb_s REAL NOT NULL DEFAULT 0.0,
                disk_write_mb_s REAL NOT NULL DEFAULT 0.0
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry_samples(timestamp_utc)")
        conn.commit()
    finally:
        conn.close()
