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

Both JSON columns are encrypted when HEALTH_DATA_KEY is set: read and
write them only through the _read_*/_write_* helpers below. See
field_crypto.py and docs/ENCRYPTION.md.
"""

import os
import re
import json
import logging
import sqlite3
from datetime import date, datetime, timedelta, timezone
from flask import Blueprint, request, jsonify, g

import field_crypto
from auth_utils import require_auth

# DB_DIR lets tests point every database at a temp folder; unset in production.
DB_PATH = os.path.join(
    os.environ.get("DB_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_deployment"),
    "health_profiles.db",
)

MAX_PROFILE_BYTES = 300_000  # ~300 KB -- generous for the diary/profile JSON blob

health_profile_bp = Blueprint("health_profile", __name__)
log = logging.getLogger(__name__)

# The encrypted column of each table (field_crypto.py).
_ENCRYPTED_COLUMNS = {"health_profiles": "profile_json", "cycle_data": "cycle_json"}


@health_profile_bp.errorhandler(field_crypto.CryptoError)
def _crypto_error(error):
    """Nothing was read or overwritten; the app keeps her data on the
    phone and tries again later."""
    log.error("Health data encryption problem: %s", error)
    return jsonify({
        "detail": "Your saved data isn't available right now. Please try again later."
    }), 503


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
    encrypt_existing_data()


def encrypt_existing_data() -> None:
    """Encrypts the values that were stored as plain text before
    HEALTH_DATA_KEY was set. All of them or none: if anything goes wrong
    the database is left as it was and it is tried again at the next
    start. Never raises."""
    if not field_crypto.enabled():
        log.warning("HEALTH_DATA_KEY is not set: health data is stored without encryption.")
        return
    conn = _get_connection()
    try:
        changed = 0
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            for table, column in _ENCRYPTED_COLUMNS.items():
                rows = conn.execute(f"SELECT user_id, {column} AS value FROM {table}").fetchall()
                for row in rows:
                    user_id, value = row["user_id"], row["value"]
                    # Also proves the key fits the rows already encrypted.
                    plain = field_crypto.decrypt(value, column, user_id)
                    if field_crypto.is_encrypted(value):
                        continue
                    sealed = field_crypto.encrypt(plain, column, user_id)
                    if field_crypto.decrypt(sealed, column, user_id) != plain:
                        raise field_crypto.CryptoError("a value did not survive encryption")
                    conn.execute(
                        f"UPDATE {table} SET {column} = ? WHERE user_id = ?", (sealed, user_id)
                    )
                    changed += 1
        if changed:
            # SQLite leaves old text in unused parts of the file.
            conn.execute("VACUUM")
            log.warning("Encrypted %d stored health records.", changed)
    except (field_crypto.CryptoError, sqlite3.Error):
        log.exception("Could not encrypt the stored health data")
    finally:
        conn.close()


def encryption_status() -> str:
    """"on", "off" (no key set), or "error" (the key is wrong, or some
    value isn't stored the way the setting says). Shown on the health
    check page so the setup can be checked from a browser."""
    wrong_kind = "NOT LIKE" if field_crypto.enabled() else "LIKE"
    conn = _get_connection()
    try:
        for table, column in _ENCRYPTED_COLUMNS.items():
            if conn.execute(
                f"SELECT 1 FROM {table} WHERE {column} {wrong_kind} ? LIMIT 1",
                (field_crypto.PREFIX + "%",),
            ).fetchone():
                return "error"
            row = conn.execute(f"SELECT user_id, {column} AS value FROM {table} LIMIT 1").fetchone()
            if row:
                field_crypto.decrypt(row["value"], column, row["user_id"])
        field_crypto.encrypt("", "", "")  # the key itself is usable
    except (field_crypto.CryptoError, sqlite3.Error):
        return "error"
    finally:
        conn.close()
    return "on" if field_crypto.enabled() else "off"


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


def _read_profile(conn, user_id: str) -> str | None:
    """The stored profile as JSON text, or None."""
    row = conn.execute(
        "SELECT profile_json FROM health_profiles WHERE user_id = ?", (user_id,)
    ).fetchone()
    return field_crypto.decrypt(row["profile_json"], "profile_json", user_id) if row else None


def _profile_version(conn, user_id: str) -> str:
    """Changes with every save; "" when nothing is stored."""
    row = conn.execute(
        "SELECT updated_at FROM health_profiles WHERE user_id = ?", (user_id,)
    ).fetchone()
    return row["updated_at"] if row else ""


def _write_profile(conn, user_id: str, profile_json: str, updated_at: str) -> None:
    # Raises if the stored copy can't be decrypted: with a wrong or missing
    # key, saving must not replace data the right key could still open.
    _read_profile(conn, user_id)
    conn.execute(
        """
        INSERT INTO health_profiles (user_id, profile_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            profile_json = excluded.profile_json,
            updated_at = excluded.updated_at
        """,
        (user_id, field_crypto.encrypt(profile_json, "profile_json", user_id), updated_at),
    )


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
    try:
        conn.execute("BEGIN")  # both reads see the same saved copy
        profile_json = _read_profile(conn, user_id)
        version = _profile_version(conn, user_id)
    finally:
        conn.close()

    if profile_json is None:
        return jsonify({"detail": "No profile found for this user_id"}), 404

    return jsonify({**json.loads(profile_json), "server_version": version})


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

    So that two phones can't overwrite each other, the app also sends
    `base_version`: the `server_version` its copy already includes ("" for
    none). If another phone has saved since, nothing is stored and the
    answer is 409 with the current profile; the app combines the two and
    sends the result. Older versions of the app don't send it and replace
    the profile as before.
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

    base_version = body.pop("base_version", None)
    if base_version is not None and not isinstance(base_version, str):
        return jsonify({"detail": "base_version must be text."}), 400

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
    try:
        with conn:
            # Lock before comparing, so two phones saving at the same
            # moment can't both pass.
            conn.execute("BEGIN IMMEDIATE")
            current = _profile_version(conn, user_id)
            if base_version is not None and base_version != current:
                stored = _read_profile(conn, user_id)
                return jsonify({
                    "detail": "Another device saved this profile first.",
                    "profile": json.loads(stored) if stored else None,
                    "server_version": current,
                }), 409
            _write_profile(conn, user_id, profile_json, updated_at)
    finally:
        conn.close()

    return jsonify({
        "status": "ok",
        "user_id": user_id,
        "updated_at": updated_at,
        "server_version": updated_at,
    })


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


# ---- Period dates and daily logs (/cycle) -------------------------------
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
#    "period_length": {"value": 5,  "at": 1796083200000} or null,
#    "logs": {"2026-12-01": {"mood": {"value": "Happy", "at": ...},
#                            "symptoms": {"value": ["Cramps"], "at": ...},
#                            "flow": {"value": null, "at": ...}}, ...}}
#
# In "logs" each part of a day has its own time, and null means she cleared
# it. The phone sends only the days that changed; the reply has all of them.
# Older versions of the app send no "logs", which leaves the stored ones alone.

MAX_CYCLE_STARTS = 1000  # removed dates included; decades of periods
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# Same limits as the app's Cycle Data screen.
_CYCLE_SETTINGS = {"cycle_length": (21, 45), "period_length": (2, 10)}
MAX_LOG_DAYS = 5000  # over 13 years of daily entries
_LOG_FIELDS = ("mood", "symptoms", "flow")
_MAX_LOG_TEXT = 60
_MAX_SYMPTOMS = 50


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


def _storable_log_value(field: str, value) -> bool:
    def short_text(v):
        return isinstance(v, str) and 0 < len(v) <= _MAX_LOG_TEXT

    if value is None:
        return True
    if field == "symptoms":
        return (
            isinstance(value, list)
            and 0 < len(value) <= _MAX_SYMPTOMS
            and all(short_text(v) for v in value)
        )
    return short_text(value)


def _clean_logs(raw_logs, now_ms: int) -> dict:
    if not isinstance(raw_logs, dict):
        raise _BadCycleData("logs must be a JSON object.")
    logs = {}
    for day, fields in raw_logs.items():
        if not isinstance(fields, dict):
            raise _BadCycleData("Each day in logs must be a JSON object.")
        clean = {}
        for field in _LOG_FIELDS:
            entry = fields.get(field)
            if entry is None:
                continue
            if not isinstance(entry, dict):
                raise _BadCycleData(f"{field} must be a JSON object.")
            at = _clean_at(entry.get("at"), now_ms)
            value = entry.get("value")
            if _storable_log_value(field, value):
                clean[field] = {"value": value, "at": at}
        if clean and _storable_date(day):
            logs[day] = clean
    return logs


def _clean_cycle(body) -> dict:
    """Validates a phone's copy. Raises _BadCycleData if it is malformed.
    A date that can't be stored (impossible, or in the future) or a log that
    is too long is left out, so it doesn't stop the rest from being saved."""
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

    clean = {"starts": starts, "logs": _clean_logs(body.get("logs", {}), now_ms)}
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
    # Rows saved before daily logs were synced have no "logs".
    merged["logs"] = dict(stored.get("logs", {}))
    for day, fields in incoming["logs"].items():
        have = dict(merged["logs"].get(day, {}))
        for field, entry in fields.items():
            have[field] = _newer(have.get(field), entry)
        merged["logs"][day] = have
    return merged


def _read_cycle(conn, user_id: str):
    """The stored period dates, or None. With _write_cycle, the only
    place that touches cycle_json."""
    row = conn.execute(
        "SELECT cycle_json FROM cycle_data WHERE user_id = ?", (user_id,)
    ).fetchone()
    if row is None:
        return None
    return json.loads(field_crypto.decrypt(row["cycle_json"], "cycle_json", user_id))


def _write_cycle(conn, user_id: str, cycle: dict) -> None:
    cycle_json = field_crypto.encrypt(json.dumps(cycle), "cycle_json", user_id)
    conn.execute(
        """
        INSERT INTO cycle_data (user_id, cycle_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            cycle_json = excluded.cycle_json,
            updated_at = excluded.updated_at
        """,
        (user_id, cycle_json, datetime.now(timezone.utc).isoformat()),
    )


@health_profile_bp.route("/cycle", methods=["GET"])
@require_auth
def get_cycle():
    """Returns the signed-in account's period dates and daily logs, or 404 if none are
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
    """Combines the phone's dates and logs with the stored ones and returns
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
            if len(merged["logs"]) > MAX_LOG_DAYS:
                return jsonify({"detail": "Too many daily logs."}), 413
            _write_cycle(conn, user_id, merged)
    finally:
        conn.close()
    return jsonify(merged)
