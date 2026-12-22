"""Shared fixtures for the Flask backend smoke tests.

Every database is pointed at a throwaway folder (DB_DIR) BEFORE the app
is imported, so tests never touch the real accounts.db or
health_profiles.db. Email codes come back in the response via
AUTH_DEV_MODE, and no real Groq call is ever made.
"""

import os
import sqlite3
import sys
import tempfile

import pytest

_DB_DIR = tempfile.mkdtemp(prefix="herhealth-test-db-")
os.environ["DB_DIR"] = _DB_DIR
os.environ["BACKUP_DIR"] = os.path.join(_DB_DIR, "backups")
os.environ["AUTH_DEV_MODE"] = "1"
for _name in ("SMTP_HOST", "BREVO_API_KEY", "HEALTH_DATA_KEY", "GROQ_API_KEY", "GROQ_MODEL"):
    os.environ.pop(_name, None)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import auth_utils  # noqa: E402
import main_flask  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_state():
    """Empty every table and forget rate-limit counters between tests."""
    conn = sqlite3.connect(os.path.join(_DB_DIR, "accounts.db"))
    with conn:
        for table in (
            "accounts", "sessions", "verification_codes", "premium", "chat_usage"
        ):
            conn.execute(f"DELETE FROM {table}")
    conn.close()
    conn = sqlite3.connect(os.path.join(_DB_DIR, "health_profiles.db"))
    with conn:
        conn.execute("DELETE FROM health_profiles")
        conn.execute("DELETE FROM cycle_data")
    conn.close()
    auth_utils._attempts.clear()
    yield


@pytest.fixture
def client():
    main_flask.app.config["TESTING"] = True
    return main_flask.app.test_client()


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def make_user(client):
    """Signs up and verifies an account; returns its name, user_id,
    token, email and password."""

    def _make(email="user@example.com", password="secret123", name="Test User"):
        r = client.post("/signup", json={"name": name, "email": email, "password": password})
        assert r.status_code == 200, r.get_json()
        r = client.post("/verify_email/request", json={"email": email, "purpose": "signup"})
        assert r.status_code == 200, r.get_json()
        code = r.get_json()["dev_code"]
        r = client.post(
            "/verify_email/confirm", json={"email": email, "purpose": "signup", "code": code}
        )
        assert r.status_code == 200, r.get_json()
        user = r.get_json()
        user.update(email=email, password=password)
        return user

    return _make
