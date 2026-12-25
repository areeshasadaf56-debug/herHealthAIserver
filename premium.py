"""
premium.py

Wellness Saheli Premium: who has it, what it unlocks on the server, and
the seam where real payments plug in later.

What the server enforces (so the app can't simply be patched around):
  * /insights (weekly "Saheli noticed")  -> Premium only (402).
  * /chat                                -> free accounts get
    FREE_CHAT_PER_DAY replies a day (429 once used up); Premium is
    unlimited. A message that looks like a crisis is never refused: it
    gets CRISIS_CHAT_EXTRA_PER_DAY more AI replies, and after those a
    fixed reply with helplines that doesn't use the AI quota.

What the app gates on its own (the work happens on the phone, but it
asks GET /premium for the flag): the doctor report PDF, long-range
cycle trends.

PAYMENTS ARE NOT LIVE. Premium is switched on in one of two ways:
  * POST /premium/demo -- a clearly labelled test switch, only when
    PREMIUM_DEMO_ENABLED is "1". It is off by default, and while it is
    on ANY signed-in user can give themselves Premium for free, so use
    it for testing only. Turning it off also ends Premium that was
    switched on this way.
  * POST /premium/verify_purchase -- the place a real store receipt
    (Google Play Billing, Apple App Store, or Stripe on the web) will be
    checked with the store's server API before calling grant(). It
    answers 501 until that is built. See docs/PREMIUM_PAYMENTS.md.

Tables live in accounts.db next to accounts and sessions.
"""

import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from functools import wraps

from flask import Blueprint, g, jsonify, request

from auth_utils import DB_PATH, json_body, require_auth, text_field

premium_bp = Blueprint("premium", __name__)

PLANS = {"monthly": 31, "yearly": 366}


def free_chat_per_day() -> int:
    try:
        return max(0, int(os.environ.get("FREE_CHAT_PER_DAY", "15")))
    except ValueError:
        return 15


def crisis_chat_extra_per_day() -> int:
    """AI replies a free account can still get for crisis messages after
    the daily allowance is used up."""
    try:
        return max(0, int(os.environ.get("CRISIS_CHAT_EXTRA_PER_DAY", "10")))
    except ValueError:
        return 10


def demo_enabled() -> bool:
    return os.environ.get("PREMIUM_DEMO_ENABLED", "0") == "1"


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _init_tables():
    conn = _conn()
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS premium (
                user_id TEXT PRIMARY KEY,
                plan TEXT NOT NULL,
                source TEXT NOT NULL,          -- 'demo' | 'google_play' | 'app_store' | 'stripe'
                expires_at TEXT,               -- ISO UTC; NULL = no end date
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_usage (
                user_id TEXT NOT NULL,
                day TEXT NOT NULL,             -- UTC date, YYYY-MM-DD
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, day)
            )
            """
        )
    conn.close()


_init_tables()


def _now():
    return datetime.now(timezone.utc)


def _today():
    return _now().strftime("%Y-%m-%d")


# ---------------------------------------------------------------
# Status
# ---------------------------------------------------------------

def status(user_id: str) -> dict:
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT plan, source, expires_at FROM premium WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    finally:
        conn.close()
    active = False
    if row is not None:
        exp = row["expires_at"]
        active = exp is None or datetime.fromisoformat(exp) > _now()
        if row["source"] == "demo" and not demo_enabled():
            active = False
    return {
        "premium": active,
        "plan": row["plan"] if row and active else None,
        "source": row["source"] if row and active else None,
        "expires_at": row["expires_at"] if row and active else None,
    }


def is_premium(user_id: str) -> bool:
    return status(user_id)["premium"]


def grant(user_id: str, plan: str, source: str) -> None:
    days = PLANS.get(plan, PLANS["monthly"])
    expires = (_now() + timedelta(days=days)).isoformat()
    conn = _conn()
    with conn:
        conn.execute(
            """
            INSERT INTO premium (user_id, plan, source, expires_at, updated_at)
            VALUES (?, ?, ?, ?, datetime('now'))
            ON CONFLICT(user_id) DO UPDATE SET
                plan = excluded.plan, source = excluded.source,
                expires_at = excluded.expires_at, updated_at = excluded.updated_at
            """,
            (user_id, plan, source, expires),
        )
    conn.close()


def revoke(user_id: str) -> None:
    conn = _conn()
    with conn:
        conn.execute("DELETE FROM premium WHERE user_id = ?", (user_id,))
    conn.close()


def delete_user(user_id: str) -> None:
    """Called when an account is deleted."""
    conn = _conn()
    with conn:
        conn.execute("DELETE FROM premium WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM chat_usage WHERE user_id = ?", (user_id,))
    conn.close()


# ---------------------------------------------------------------
# Gates
# ---------------------------------------------------------------

PREMIUM_REQUIRED = {
    "detail": "This is a Premium feature.",
    "code": "premium_required",
}


def require_premium(f):
    """Route decorator, used after require_auth: 402 for free accounts."""

    @wraps(f)
    def wrapper(*args, **kwargs):
        if request.method == "OPTIONS":
            return f(*args, **kwargs)
        if not is_premium(g.current_user_id):
            return jsonify(PREMIUM_REQUIRED), 402
        return f(*args, **kwargs)

    return wrapper


# Someone in distress must always reach Saheli (and her support
# resources), whatever her plan. Deliberately broad. Covers English, Urdu
# and Urdu typed in English letters; keep it in step with the app's list
# in lib/services/safety_filter.dart.
_CRISIS = re.compile(
    r"suicid|\bkill(ing)? myself|end my life|end it all|self[- ]?harm|"
    r"(hurt|harm)(ing)? myself|want to die|don'?t want to live|"
    r"no reason to live|better off without me|"
    r"خود[ \u200c]?کشی|خود کو نقصان|مرنا چاہت|جینا نہیں|اپنی جان لین|زندگی ختم کر|"
    r"khud ?kushi|marna chaht|jeena nahi",
    re.IGNORECASE,
)


def looks_like_crisis(text: str) -> bool:
    # Phone keyboards type a curly apostrophe in "don't".
    return bool(_CRISIS.search((text or "").replace("\u2019", "'")))


def chats_used_today(user_id: str) -> int:
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT count FROM chat_usage WHERE user_id = ? AND day = ?",
            (user_id, _today()),
        ).fetchone()
    finally:
        conn.close()
    return row["count"] if row else 0


def chat_access(user_id: str, message: str) -> str:
    """How /chat should answer this message:
      "ai"      -- a normal AI reply.
      "support" -- the fixed crisis reply, without calling the AI.
      "limit"   -- refuse, today's free replies are used up.

    Crisis messages get extra AI replies, but not endless ones: otherwise
    adding one word to every message would skip the limit and use up the
    AI quota everyone shares."""
    if is_premium(user_id):
        return "ai"
    used, limit = chats_used_today(user_id), free_chat_per_day()
    if used < limit:
        return "ai"
    if not looks_like_crisis(message):
        return "limit"
    return "ai" if used < limit + crisis_chat_extra_per_day() else "support"


def record_chat(user_id: str) -> None:
    conn = _conn()
    with conn:
        conn.execute(
            """
            INSERT INTO chat_usage (user_id, day, count) VALUES (?, ?, 1)
            ON CONFLICT(user_id, day) DO UPDATE SET count = count + 1
            """,
            (user_id, _today()),
        )
        # Keep the table small: only recent days matter.
        conn.execute(
            "DELETE FROM chat_usage WHERE day < ?",
            ((_now() - timedelta(days=7)).strftime("%Y-%m-%d"),),
        )
    conn.close()


def chat_limit_response():
    return jsonify({
        "detail": (
            "You've used today's free chats with Saheli. They refresh "
            "tomorrow, or get unlimited chats with Premium."
        ),
        "code": "chat_limit",
        "limit": free_chat_per_day(),
    }), 429


# ---------------------------------------------------------------
# Routes
# ---------------------------------------------------------------

def _status_body(user_id):
    body = status(user_id)
    body.update(
        free_chat_per_day=free_chat_per_day(),
        chats_used_today=chats_used_today(user_id),
        demo_available=demo_enabled(),
        payments_live=False,
    )
    return body


@premium_bp.route("/premium", methods=["GET", "OPTIONS"])
@require_auth
def get_premium():
    if request.method == "OPTIONS":
        return "", 204
    return jsonify(_status_body(g.current_user_id))


@premium_bp.route("/premium/demo", methods=["POST", "OPTIONS"])
@require_auth
def premium_demo():
    """TEST ONLY. Body: {"enabled": bool, "plan": "monthly"|"yearly"}.
    Turns Premium on or off for the signed-in account without payment.
    Refused (403) when PREMIUM_DEMO_ENABLED is not "1"."""
    if request.method == "OPTIONS":
        return "", 204
    if not demo_enabled():
        return jsonify({"detail": "Demo Premium is turned off on this server."}), 403
    body = json_body()
    user_id = g.current_user_id
    if body.get("enabled"):
        plan = text_field(body, "plan")
        if plan not in PLANS:
            plan = "monthly"
        grant(user_id, plan, "demo")
    else:
        revoke(user_id)
    return jsonify(_status_body(user_id))


@premium_bp.route("/premium/verify_purchase", methods=["POST", "OPTIONS"])
@require_auth
def verify_purchase():
    """The real-payments seam. Body: {"platform": "google_play" |
    "app_store" | "stripe", "product_id": str, "purchase_token": str}.

    To make it live: verify purchase_token with the store's server API
    (Google Play Developer API purchases.subscriptionsv2.get, Apple App
    Store Server API, or a Stripe Checkout session / webhook), then call
    grant(user_id, plan, platform) with the plan that product_id maps
    to, and return _status_body(user_id). Never trust the app's word
    that a purchase happened."""
    if request.method == "OPTIONS":
        return "", 204
    return jsonify({
        "detail": "Payments aren't set up yet.",
        "code": "payments_not_live",
    }), 501
