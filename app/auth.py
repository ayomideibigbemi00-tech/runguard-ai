"""Password hashing and signed-cookie sessions."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets

from fastapi import Request
from itsdangerous import BadSignature, URLSafeTimedSerializer

from app.db import DATA_DIR, get_db

try:  # bcrypt remains supported for accounts created by previous releases.
    import bcrypt  # type: ignore
except ImportError:  # standard-library fallback keeps local setup usable offline.
    bcrypt = None


def _secret_key() -> str:
    configured = os.getenv("SECRET_KEY", "").strip()
    if configured:
        return configured
    if os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("RENDER"):
        # Startup validation will stop the app with a clear message if this is unset.
        return secrets.token_urlsafe(48)
    # Never use a fixed source-code fallback. Persist a random local secret instead.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / ".session_secret"
    try:
        if path.exists():
            existing = path.read_text(encoding="utf-8").strip()
            if len(existing) >= 32:
                return existing
        secret = secrets.token_urlsafe(48)
        temp = path.with_suffix(".tmp")
        temp.write_text(secret, encoding="utf-8")
        try:
            os.chmod(temp, 0o600)
        except OSError:
            pass
        temp.replace(path)
        return secret
    except OSError as exc:
        raise RuntimeError("Set SECRET_KEY in the environment; a persistent local session secret could not be created.") from exc


SECRET_KEY = _secret_key()
serializer = URLSafeTimedSerializer(SECRET_KEY, salt="runguard-session-v1")


def validate_secret_configuration() -> None:
    if os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("RENDER"):
        configured = os.getenv("SECRET_KEY", "").strip()
        if len(configured) < 32:
            raise RuntimeError("Set SECRET_KEY to a strong random value of at least 32 characters in the deployment environment.")


def hash_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")
    raw = password.encode("utf-8")
    if bcrypt is not None:
        return bcrypt.hashpw(raw[:72], bcrypt.gensalt(rounds=12)).decode("utf-8")
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(raw, salt=salt, n=2**14, r=8, p=1, dklen=32)
    return "scrypt$" + salt.hex() + "$" + derived.hex()


def verify_password(password: str, hashed: str) -> bool:
    try:
        if hashed.startswith("$2"):
            return bool(bcrypt is not None and bcrypt.checkpw(password.encode("utf-8")[:72], hashed.encode("utf-8")))
        if hashed.startswith("scrypt$"):
            _, salt_hex, expected_hex = hashed.split("$", 2)
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(expected_hex)
            actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=len(expected))
            return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError, MemoryError):
        return False
    return False


def create_session_token(user_id: int) -> str:
    return serializer.dumps({"user_id": int(user_id)})


def get_current_user(request: Request):
    token = request.cookies.get("session")
    if not token:
        return None
    try:
        data = serializer.loads(token, max_age=86400)
        user_id = data.get("user_id")
        if not isinstance(user_id, int):
            return None
    except (BadSignature, TypeError, ValueError):
        return None
    conn = get_db()
    try:
        user = conn.execute("SELECT id, username, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(user) if user else None
    finally:
        conn.close()
