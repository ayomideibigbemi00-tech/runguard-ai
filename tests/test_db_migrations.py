import sqlite3


def test_database_migrates_older_prediction_schema(tmp_path, monkeypatch):
    import app.db as db
    path = tmp_path / 'legacy.db'
    conn = sqlite3.connect(path)
    conn.execute('CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL)')
    conn.execute('''CREATE TABLE predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, coin_id TEXT NOT NULL,
        interval TEXT NOT NULL, horizon INTEGER NOT NULL, predicted_price REAL NOT NULL,
        current_price REAL NOT NULL, status TEXT DEFAULT 'pending', actual_price REAL
    )''')
    conn.commit()
    conn.close()
    monkeypatch.setattr(db, 'DB_PATH', path)
    db.init_db()
    conn = db.get_db()
    try:
        columns = {row['name'] for row in conn.execute('PRAGMA table_info(predictions)')}
        assert {'current_price_observed_at_utc', 'target_time_utc', 'created_at_utc',
                'actual_observation_time_utc', 'percentage_accuracy', 'direction_correct'} <= columns
        user_columns = {row['name'] for row in conn.execute('PRAGMA table_info(users)')}
        assert 'created_at' in user_columns
    finally:
        conn.close()
