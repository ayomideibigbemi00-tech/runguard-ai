import os
import tempfile
from pathlib import Path

import pytest

# Isolate all automated-test persistence from a developer's real local database.
_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix='runguard-ai-tests-'))
os.environ['DATA_DIR'] = str(_TEST_DATA_DIR)
os.environ['SECRET_KEY'] = 'test-only-secret-key-never-use-in-production-2026'
os.environ.setdefault('TELEMETRY_ENABLED', 'false')
os.environ.pop('RAILWAY_ENVIRONMENT', None)


@pytest.fixture
def isolated_database(tmp_path, monkeypatch):
    from app import db
    monkeypatch.setattr(db, 'DB_PATH', tmp_path / 'app.db')
    db.init_db()
    return db


@pytest.fixture
def client(isolated_database):
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as test_client:
        yield test_client


def create_test_user(db, username='test_user', password='valid-password-123'):
    from app.auth import hash_password
    conn = db.get_db()
    try:
        cur = conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)',
                           (username, hash_password(password)))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()
