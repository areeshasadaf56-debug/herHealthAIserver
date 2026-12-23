"""
health_profile_api.py

Stores and retrieves each user's HealthProfile (the "diary" described in
health_profile.dart) as a JSON blob in SQLite, keyed by the signed-in
account's user_id (see auth_utils.py / main_flask.py's /signup, /signin).

OWNERSHIP: every route below now requires a valid `Authorization:
Bearer <token>` header (see auth_utils.require_auth), and checks that
the token's account matches the user_id in the URL. Previously this
was keyed by an anonymous device id generated client-side with NO
auth check at all -- anyone who knew or guessed a user_id could read,
overwrite, or delete that profile, including self-reported stress
levels, diary entries, and PCOS results.

Deliberately schema-light: the profile is stored as a single JSON text
column rather than one column per field. This means adding new fields to
the Dart model (lifestyle, mental health flags, conversation log, etc.)
never requires a database migration here -- the backend just stores
whatever JSON it's given and hands it back unchanged. If you eventually
need to query/filter profiles server-side (e.g. "find all users flagged
high PCOS risk"), that's the point to introduce real columns for the
specific fields you need to query on -- not before.

Wire this into main_flask.py with:

    from health_profile_api import health_profile_bp
    app.register_blueprint(health_profile_bp)

Run once (or let init_db() below run automatically on import) to create
the table on first use -- no separate migration step needed for this
lightweight schema.
"""

import os
import re
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from flask import Blueprint, request, jsonify, g

from auth_utils import require_auth

# DB_DIR lets tests point every database at a temp folder; unset in production.
DB_PATH = os.path.join(
    os.environ.get("DB_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_deployment"),
    "health_profiles.db",
)

MAX_PROFILE_BYTES = 300_000  # ~300 KB -- generous for the diary/profile JSON blob

health_profile_bp = Blueprint("health_profile", __name__)


def _get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Creates the health_profiles table if it doesn't exist yet."""
    conn = _get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS health_profiles (
            user_id TEXT PRIMARY KEY,
            profile_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    # Period dates and cycle settings (see /cycle below).
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cycle_data (
            user_id TEXT PRIMARY KEY,
            cycle_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


# Run at import time so the table exists as soon as main.py starts,
# without needing a separate manual setup step (mirrors how
# pcos_app_model.joblib is loaded once at startup in main.py).
init_db()


def _forbidden_unless_owner(user_id: str):
    """Returns a 403 response if the authenticated caller (set by
    require_auth on g.current_user_id) doesn't match the user_id in
    the URL, otherwise None."""
    if g.current_user_id != user_id:
        return jsonify({"detail": "You don't have permission to access this profile."}), 403
    return None


@health_profile_bp.route("/profile/<user_id>", methods=["GET"])
@require_auth
def get_profile(user_id):
    """
    Returns the stored profile for this user_id, or a 404 if none
    exists yet (the Flutter service falls back to a blank local profile
    in that case -- see health_profile_service.dart's loadProfile()).
    Requires the caller's session to belong to this same user_id.
    """
    forbidden = _forbidden_unless_owner(user_id)
    if forbidden:
        return forbidden

    conn = _get_connection()
    row = conn.execute(
        "SELECT profile_json FROM health_profiles WHERE user_id = ?",
        (user_id,),
    ).fetchone()
    conn.close()

    if row is None:
        return jsonify({"detail": "No profile found for this user_id"}), 404

    return jsonify(json.loads(row["profile_json"]))


@health_profile_bp.route("/profile/<user_id>", methods=["PUT"])
@require_auth
def save_profile(user_id):
    """
    Upserts (creates or fully replaces) the profile for this user_id.
    The Flutter service always sends the FULL profile object on save
    (not a partial patch), so a straightforward replace is correct here
    -- partial-update logic lives client-side in
    HealthProfileService.updateProfile(). Requires the caller's
    session to belong to this same user_id.
    """
    forbidden = _forbidden_unless_owner(user_id)
    if forbidden:
        return forbidden

    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return jsonify({"detail": "Profile must be a JSON object."}), 400

    # Basic sanity check -- don't silently accept a payload for a
    # different user_id than the URL says.
    if body.get("user_id") and body["user_id"] != user_id:
        return jsonify({
            "detail": f"user_id in body ('{body.get('user_id')}') does not match URL ('{user_id}')"
        }), 422

    body["user_id"] = user_id
    try:
        profile_json = json.dumps(body, allow_nan=False)
    except ValueError:
        # Python accepts NaN and Infinity, but they aren't valid JSON:
        # the app could never read the saved profile back.
        return jsonify({"detail": "Profile contains an invalid number."}), 400

    if len(profile_json.encode("utf-8")) > MAX_PROFILE_BYTES:
        return jsonify({"detail": "Profile payload is too large."}), 413

    updated_at = datetime.now(timezone.utc).isoformat()

    conn = _get_connection()
    conn.execute(
        """
        INSERT INTO health_profiles (user_id, profile_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            profile_json = excluded.profile_json,
            updated_at = excluded.updated_at
        """,
        (user_id, profile_json, updated_at),
    )
    conn.commit()
    conn.close()

    return jsonify({"status": "ok", "user_id": user_id, "updated_at": updated_at})


@health_profile_bp.route("/profile/<user_id>", methods=["DELETE"])
@require_auth
def delete_profile(user_id):
    """
    Wipes a user's stored profile. Requires the caller's session to
    belong to this same user_id -- previously this had no auth check
    at all, meaning anyone who knew a user_id could delete that
    person's entire health diary.
    """
    forbidden = _forbidden_unless_owner(user_id)
    if forbidden:
        return forbidden

    delete_profile_for_user(user_id)
    return jsonify({"status": "deleted", "user_id": user_id})


def delete_profile_for_user(user_id: str) -> None:
    """Removes a user's stored profile and period dates, if any. Shared by
    DELETE /profile/<user_id> and DELETE /account (main_flask.py).
    No auth check here: callers must have checked ownership first."""
    conn = _get_connection()
    try:
        with conn:  # both go, or neither does
            conn.execute("DELETE FROM health_profiles WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM cycle_data WHERE user_id = ?", (user_id,))
    finally:
        conn.close()


# ---- Period dates (/cycle) ----------------------------------------------
#
# Kept apart from the profile document on purpose. The profile is replaced
# whole on every save, so two phones could overwrite each other's period
# dates. Here every date carries the time it was last changed ("at",
# milliseconds since 1970) and the newest change to EACH date wins, so
# dates logged on two phones are combined. A removed date is kept with
# "on": false, otherwise a phone that hasn't heard about the removal would
# bring it back.
#
#   {"starts": {"2026-12-01": {"on": true, "at": 1796083200000}, ...},
#    "cycle_length":  {"value": 28, "at": 1796083200000} or null,
#    "period_length": {"value": 5,  "at": 1796083200000} or null}

MAX_CYCLE_STARTS = 1000  # removed dates included; decades of periods
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# Same limits as the app's Cycle Data screen.
_CYCLE_SETTINGS = {"cycle_length": (21, 45), "period_length": (2, 10)}


class _BadCycleData(ValueError):
    pass


def _clean_at(value, now_ms: int) -> int:
    if type(value) is not int or value < 0:
        raise _BadCycleData("Each change needs a valid time.")
    # A phone whose clock runs ahead must not win over every later change.
    return min(value, now_ms)


def _storable_date(text: str) -> bool:
    if not _DATE_RE.fullmatch(text):
        return False
    try:
        day = date.fromisoformat(text)
    except ValueError:
        return False
    # One day of slack: it is already tomorrow in some time zones.
    latest = datetime.now(timezone.utc).date() + timedelta(days=1)
    return date(1950, 1, 1) <= day <= latest


def _clean_cycle(body) -> dict:
    """Validates a phone's copy. Raises _BadCycleData if it is malformed.
    A date that can't be a period start (impossible, or in the future) is
    left out, so one such date doesn't stop the rest from being saved."""
    if not isinstance(body, dict):
        raise _BadCycleData("Cycle data must be a JSON object.")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    raw_starts = body.get("starts", {})
    if not isinstance(raw_starts, dict):
        raise _BadCycleData("starts must be a JSON object.")
    starts = {}
    for day, entry in raw_starts.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("on"), bool):
            raise _BadCycleData("Each period date needs on: true or false.")
        at = _clean_at(entry.get("at"), now_ms)
        if _storable_date(day):
            starts[day] = {"on": entry["on"], "at": at}

    clean = {"starts": starts}
    for name, (low, high) in _CYCLE_SETTINGS.items():
        entry = body.get(name)
        if entry is None:
            clean[name] = None
            continue
        value = entry.get("value") if isinstance(entry, dict) else None
        if type(value) is not int or not low <= value <= high:
            raise _BadCycleData(f"{name} must be between {low} and {high}.")
        clean[name] = {"value": value, "at": _clean_at(entry.get("at"), now_ms)}
    return clean


def _newer(stored, incoming):
    if stored is None or incoming is None:
        return stored or incoming
    return incoming if incoming["at"] > stored["at"] else stored


def _merge_cycle(stored: dict, incoming: dict) -> dict:
    merged = {"starts": dict(stored["starts"])}
    for day, entry in incoming["starts"].items():
        merged["starts"][day] = _newer(merged["starts"].get(day), entry)
    for name in _CYCLE_SETTINGS:
        merged[name] = _newer(stored.get(name), incoming[name])
    return merged


def _read_cycle(conn, user_id: str):
    """The stored period dates, or None. With _write_cycle, the only
    place that touches cycle_json."""
    row = conn.execute(
        "SELECT cycle_json FROM cycle_data WHERE user_id = ?", (user_id,)
    ).fetchone()
    return json.loads(row["cycle_json"]) if row else None


def _write_cycle(conn, user_id: str, cycle: dict) -> None:
    conn.execute(
        """
        INSERT INTO cycle_data (user_id, cycle_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            cycle_json = excluded.cycle_json,
            updated_at = excluded.updated_at
        """,
        (user_id, json.dumps(cycle), datetime.now(timezone.utc).isoformat()),
    )


@health_profile_bp.route("/cycle", methods=["GET"])
@require_auth
def get_cycle():
    """Returns the signed-in account's period dates, or 404 if none are
    stored. The account always comes from the session token."""
    conn = _get_connection()
    try:
        stored = _read_cycle(conn, g.current_user_id)
    finally:
        conn.close()
    if stored is None:
        return jsonify({"detail": "No cycle data saved yet."}), 404
    return jsonify(stored)


@health_profile_bp.route("/cycle", methods=["PUT"])
@require_auth
def save_cycle():
    """Combines the phone's period dates with the stored ones and returns
    the result, which the phone then shows."""
    try:
        incoming = _clean_cycle(request.get_json(force=True, silent=True))
    except _BadCycleData as e:
        return jsonify({"detail": str(e)}), 400

    user_id = g.current_user_id
    conn = _get_connection()
    try:
        with conn:
            # Lock before reading, so two phones saving at the same moment
            # can't both start from the same old copy.
            conn.execute("BEGIN IMMEDIATE")
            stored = _read_cycle(conn, user_id)
            merged = _merge_cycle(stored, incoming) if stored else incoming
            if len(merged["starts"]) > MAX_CYCLE_STARTS:
                return jsonify({"detail": "Too many period dates."}), 413
            _write_cycle(conn, user_id, merged)
    finally:
        conn.close()
    return jsonify(merged)
