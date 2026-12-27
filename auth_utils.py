"""
auth_utils.py

Shared session-token verification, rate limiting and request parsing,
used by main_flask.py, health_profile_api.py, chat_api.py,
insights_api.py and premium.py.

Split into its own module rather than living in main_flask.py because
health_profile_api.py and chat_api.py are imported BY main_flask.py --
putting shared auth code there would create a circular import.

Tokens are opaque random strings (not JWTs) looked up in the
`sessions` table below -- there's nothing that needs to be *decoded*
client-side, so a random token looked up in SQLite is simpler and
just as secure. This table lives in the same accounts.db file that
main_flask.py's `accounts` table uses, so a session's account_user_id
can be looked up in the same place it was issued.

SECURITY NOTE for your viva: rate limiting below is a sliding-window
counter kept in the same accounts.db, so restarting the server doesn't
hand out fresh guesses and several worker processes share one count.
"""

import hashlib
import os
import secrets
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from functools import wraps

from flask import g, jsonify, request

# DB_DIR lets tests point every database at a temp folder; unset in production.
DB_PATH = os.path.join(os.environ.get("DB_DIR") or os.path.dirname(os.path.abspath(__file__)), "accounts.db")
SESSION_TTL_DAYS = 30


def _get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _init_sessions_table():
    conn = _get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            account_user_id TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            expires_at TEXT NOT NULL
        )
        """
    )
    # Password reset and account deletion look sessions up by account.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS sessions_account_user_id ON sessions (account_user_id)"
    )
    # One row per counted attempt; see check_rate_limit.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS rate_limits (key_hash TEXT NOT NULL, at REAL NOT NULL)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS rate_limits_key ON rate_limits (key_hash, at)")
    conn.execute("CREATE INDEX IF NOT EXISTS rate_limits_at ON rate_limits (at)")
    conn.commit()
    conn.close()


# Run at import time, same pattern as health_profile_api.py's init_db().
_init_sessions_table()


# ---------------------------------------------------------------
# Reading requests
# ---------------------------------------------------------------

def json_body() -> dict:
    """The request's JSON object, or {} when the body is missing, isn't
    valid JSON, or is some other JSON value (a list, text, a number)."""
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def text_field(data: dict, name: str) -> str:
    """data[name] when it is text, otherwise "" -- so a wrongly typed
    field is reported as missing instead of crashing the route."""
    value = data.get(name)
    if not isinstance(value, str):
        return ""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return ""  # half an emoji: can't be stored or hashed
    return value


# ---------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------
#
# Only a SHA-256 hash of each token is stored, so a leaked or copied
# accounts.db can't be used to sign in as anyone. The app still holds
# the real token. Rows written before this change hold the raw token;
# verify_token() accepts those too, so nobody is signed out by the
# upgrade, and they expire on their own within SESSION_TTL_DAYS.

def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _now_iso() -> str:
    """Now, in the exact format expires_at is stored in. SQLite's own
    datetime('now') is written differently, and comparing the two as
    text kept expired sessions alive until midnight UTC."""
    return datetime.now(timezone.utc).isoformat()


def issue_session(account_user_id: str) -> tuple[str, str]:
    """Creates and stores a new session token. Returns (token, expires_at_iso)."""
    token = secrets.token_urlsafe(32)
    expires_at_iso = (
        datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS)
    ).isoformat()

    conn = _get_connection()
    conn.execute(
        "INSERT INTO sessions (token, account_user_id, expires_at) VALUES (?, ?, ?)",
        (_hash_token(token), account_user_id, expires_at_iso),
    )
    # Opportunistic cleanup -- piggybacks on every login instead of
    # needing a separate cron job for an app this size.
    conn.execute("DELETE FROM sessions WHERE expires_at < ?", (_now_iso(),))
    conn.commit()
    conn.close()
    return token, expires_at_iso


def verify_token(token: str) -> str | None:
    """Returns the account_user_id for a valid, unexpired token, or
    None if the token is missing/expired."""
    if not token:
        return None
    conn = _get_connection()
    row = conn.execute(
        "SELECT account_user_id FROM sessions "
        "WHERE token IN (?, ?) AND expires_at > ?",
        (_hash_token(token), token, _now_iso()),
    ).fetchone()
    conn.close()
    return row["account_user_id"] if row else None


def invalidate_session(token: str) -> None:
    conn = _get_connection()
    conn.execute("DELETE FROM sessions WHERE token IN (?, ?)", (_hash_token(token), token))
    conn.commit()
    conn.close()


def invalidate_all_sessions_for_account(account_user_id: str) -> None:
    """Used on password reset -- forces every other device/session for
    this account to sign in again with the new password."""
    conn = _get_connection()
    conn.execute("DELETE FROM sessions WHERE account_user_id = ?", (account_user_id,))
    conn.commit()
    conn.close()


def require_auth(f):
    """Route decorator: verifies `Authorization: Bearer <token>` and
    stashes the resulting account_user_id on flask.g.current_user_id
    for the route to use. Returns 401 if missing/invalid/expired.
    Lets CORS preflight (OPTIONS) requests through untouched."""

    @wraps(f)
    def wrapper(*args, **kwargs):
        if request.method == "OPTIONS":
            return f(*args, **kwargs)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return jsonify({
                "detail": "Missing or invalid Authorization header. Please sign in again."
            }), 401

        token = auth_header[len("Bearer "):].strip()
        account_user_id = verify_token(token)
        if account_user_id is None:
            return jsonify({"detail": "Your session has expired. Please sign in again."}), 401

        g.current_user_id = account_user_id
        return f(*args, **kwargs)

    return wrapper


# ---------------------------------------------------------------
# Rate limiting -- sliding window per key
# ---------------------------------------------------------------

class RateLimitError(Exception):
    def __init__(self, detail: str):
        self.detail = detail


_LONGEST_WINDOW_SECONDS = 3600


def check_rate_limit(key: str, max_attempts: int, window_seconds: int) -> None:
    """Counts one attempt for [key]; raises RateLimitError when there have
    already been max_attempts in the last window_seconds."""
    now = time.time()
    # Keys contain emails and IP addresses, so only a hash is stored.
    key_hash = _hash_token(key)
    conn = _get_connection()
    try:
        with conn:
            # Lock before counting, so attempts sent at the same moment
            # can't all see the same low count.
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM rate_limits WHERE at < ?", (now - _LONGEST_WINDOW_SECONDS,)
            )
            (count,) = conn.execute(
                "SELECT COUNT(*) FROM rate_limits WHERE key_hash = ? AND at >= ?",
                (key_hash, now - window_seconds),
            ).fetchone()
            if count < max_attempts:
                conn.execute("INSERT INTO rate_limits VALUES (?, ?)", (key_hash, now))
    finally:
        conn.close()
    if count >= max_attempts:
        raise RateLimitError("Too many attempts. Please wait a few minutes and try again.")


def client_ip() -> str:
    """Best-effort client IP for rate limiting.

    Behind a hosting proxy, request.remote_addr is the proxy's address,
    so every user would share ONE rate-limit bucket (five sign-ups per
    ten minutes for the whole world). PythonAnywhere puts the real
    address in X-Real-IP, so that header is used there automatically.
    Other hosts can name their header in TRUSTED_IP_HEADER. The header
    is only read when configured, because a client can set any header
    it likes when nothing in front of the app overwrites it."""
    header = os.environ.get("TRUSTED_IP_HEADER", "").strip()
    if not header and os.environ.get("PYTHONANYWHERE_DOMAIN"):
        header = "X-Real-IP"
    if header:
        value = request.headers.get(header, "")
        # X-Forwarded-For style lists: the proxy appends the real client last.
        value = value.split(",")[-1].strip()
        if value:
            return value
    return request.remote_addr or "unknown"


def clear_rate_limit(key: str) -> None:
    conn = _get_connection()
    try:
        with conn:
            conn.execute("DELETE FROM rate_limits WHERE key_hash = ?", (_hash_token(key),))
    finally:
        conn.close()