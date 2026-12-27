"""
main_flask.py

Flask backend that serves the app-matched PCOS model
(app_deployment/pcos_app_model.joblib) to the Flutter app.

Written directly in Flask (native WSGI) so it runs reliably on
PythonAnywhere's free tier without needing an ASGI-to-WSGI bridge.

Exposes a single POST endpoint /predict that accepts the 22 form
fields (raw, human-readable values), checks them, applies the same
scaling used during training, runs the model, and returns a prediction +
probability. The model lives in pcos_model.py and is loaded on the first
check, so a broken model can't stop the rest of the server.

Also registers two additional blueprints (added for the Health Profile
diary + AI check-in feature):
    - health_profile_bp: /profile/<user_id> diary storage and /cycle
      period date endpoints
    - chat_bp: /chat AI check-in endpoint

Both live as flat files in this same folder (health_profile_api.py,
chat_api.py) and are imported directly by filename. This Flask app is
the only backend: the old FastAPI copy (app_backend/) was removed.

ACCOUNTS + SESSIONS: signup/signin now issue a real session token
(see auth_utils.py) tied to a per-account `user_id` -- previously
signup/signin returned only {"name": ...} with no token at all, and
/profile was keyed by an anonymous, unauthenticated device id that
anyone could read or overwrite if they knew or guessed it. The
Flutter app now uses the account's user_id (not the device id) once
signed in, and sends the token back as `Authorization: Bearer
<token>` on every request that touches personal data.

EMAIL VERIFICATION + PASSWORD RESET: new accounts must confirm a
6-digit emailed code (POST /verify_email/request + /verify_email/confirm)
before /signin will issue a token; until then /signin answers 403
{"needs_verification": true}. /reset_password requires a valid,
unexpired, single-use code for purpose "reset". Codes live in
email_verification.py; see its docstring for Brevo / SMTP / AUTH_DEV_MODE setup.

ACCOUNT DELETION: DELETE /account (Bearer token required) permanently
removes the signed-in account and everything tied to it: the health
profile, every session token, pending verification/reset codes, and the
accounts row. Required by Google Play's account deletion policy.
"""

import os
import re
import secrets
import sqlite3
from flask import Flask, g, request, jsonify
from werkzeug.exceptions import HTTPException
from werkzeug.security import generate_password_hash, check_password_hash
from health_profile_api import health_profile_bp, delete_profile_for_user, encryption_status
from chat_api import chat_bp
from insights_api import insights_bp
from legal_pages import legal_bp
from premium import premium_bp, delete_user as delete_premium_for_user
import db_backup
from auth_utils import (
    RateLimitError,
    check_rate_limit,
    clear_rate_limit,
    client_ip,
    invalidate_all_sessions_for_account,
    invalidate_session,
    issue_session,
    json_body,
    require_auth,
    text_field,
)
import email_verification as ev
import pcos_model

# All 22 fields the Flutter app must send in the JSON body of /predict.
# Note: "prg" holds the Progesterone value (ng/mL) -- the abbreviation
# stays as the field/key name so nothing sending this JSON shape breaks,
# only the human-facing label in the app itself was unclear before.
REQUIRED_FIELDS = [
    "age_yrs", "weight_kg", "height_cm", "cycle_regularity",
    "cycle_length_days", "prl", "vit_d3", "prg", "rbs",
    "bp_systolic", "bp_diastolic", "follicle_no_l", "follicle_no_r",
    "avg_f_size_l", "avg_f_size_r", "endometrium", "weight_gain",
    "hair_growth", "skin_darkening", "hair_loss", "pimples",
    "fast_food", "regular_exercise",
]

app = Flask(__name__)

# Refuse request bodies over 12 MB before reading them. The biggest
# legitimate body is a chat attachment (capped at 8 MB of file, which is
# about 11 MB once base64-encoded); without a cap one request could fill
# the server's memory.
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


@app.errorhandler(413)
def _too_large(_error):
    return jsonify({"detail": "That upload is too large. Please send a smaller file."}), 413


@app.errorhandler(HTTPException)
def _http_error(error):
    """Errors Flask raises itself (unknown address, wrong method, an
    unexpected crash) as JSON, like every other answer. The app can't
    read Flask's default HTML pages."""
    messages = {
        404: "That address doesn't exist on this server.",
        405: "That request method isn't supported here.",
    }
    detail = messages.get(error.code, "Something went wrong. Please try again.")
    return jsonify({"detail": detail}), error.code or 500


# These two were missing from the live server entirely -- both files
# (health_profile_api.py, chat_api.py) need to be uploaded to this same
# folder for these imports to succeed.
app.register_blueprint(health_profile_bp)
app.register_blueprint(chat_bp)
app.register_blueprint(insights_bp)
app.register_blueprint(premium_bp)
app.register_blueprint(legal_bp)

# Copies the databases to ~/backups once a day.
db_backup.init_app(app)

# ---- Simple on-server accounts store (SQLite) ----
# Storing accounts here (instead of only on the phone) means a user's
# account survives reinstalling the app, switching phones, etc. -- the
# app itself only keeps a "remember me" flag locally for convenience.
# DB_DIR lets tests point every database at a temp folder; unset in production.
DB_PATH = os.path.join(os.environ.get("DB_DIR") or os.path.dirname(os.path.abspath(__file__)), "accounts.db")


def _init_accounts_table() -> None:
    """Creates the accounts table if it doesn't exist, and migrates in
    the `user_id` column for deployments created before session tokens
    existed (accounts made before this column existed get one
    backfilled here so they can still sign in and get a token)."""
    conn = sqlite3.connect(DB_PATH)
    # One worker at a time: two that both find a column missing would both
    # add it, and the second would crash while starting.
    conn.execute("BEGIN IMMEDIATE")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS accounts (
            email TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            name TEXT NOT NULL
        )
        """
    )
    existing_cols = [row[1] for row in conn.execute("PRAGMA table_info(accounts)")]
    if "user_id" not in existing_cols:
        conn.execute("ALTER TABLE accounts ADD COLUMN user_id TEXT")
    if "email_verified" not in existing_cols:
        # Accounts that existed before email verification was added are
        # grandfathered in as verified, so nobody already using the app
        # gets locked out. Only accounts created from now on start at 0.
        conn.execute(
            "ALTER TABLE accounts ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0"
        )
        conn.execute("UPDATE accounts SET email_verified = 1")
    if "password_replaced" not in existing_cols:
        # 1 while an unverified account's password isn't the first one it
        # was signed up with (see verify_email_confirm).
        conn.execute(
            "ALTER TABLE accounts ADD COLUMN password_replaced INTEGER NOT NULL DEFAULT 0"
        )

    # Backfill any pre-existing accounts that don't have a user_id yet.
    rows = conn.execute(
        "SELECT email FROM accounts WHERE user_id IS NULL OR user_id = ''"
    ).fetchall()
    for (email,) in rows:
        conn.execute(
            "UPDATE accounts SET user_id = ? WHERE email = ?",
            (secrets.token_hex(16), email),
        )
    # Account deletion looks the account up by user_id.
    conn.execute("CREATE INDEX IF NOT EXISTS accounts_user_id ON accounts (user_id)")
    conn.commit()
    conn.close()


# Run once at import time, same pattern as health_profile_api.py's init_db().
_init_accounts_table()


def get_db():
    """Opens a connection to the accounts database."""
    return sqlite3.connect(DB_PATH)


def normalize_email(email: str) -> str:
    return email.strip().lower()


MAX_EMAIL_CHARS = 254  # the longest address mail servers accept
MAX_NAME_CHARS = 100
MAX_PASSWORD_CHARS = 200
MIN_PASSWORD_CHARS = 8

_EMAIL = re.compile(r"[^\s@]+@[^\s@.]+(\.[^\s@.]+)+")


def is_valid_email(email: str) -> bool:
    """Shape check only (name@domain.tld, no spaces or line breaks).
    Whether the mailbox exists is proved by the emailed code."""
    return len(email) <= MAX_EMAIL_CHARS and _EMAIL.fullmatch(email) is not None


# Checked when an email has no account, so that answer takes as long as a
# wrong password and timing doesn't reveal which emails are registered.
_DUMMY_PASSWORD_HASH = generate_password_hash(secrets.token_hex(8))


def _code_field(data: dict) -> str:
    """The emailed code, which may arrive as text or as a number."""
    value = data.get("code")
    return str(value) if type(value) is int else text_field(data, "code")


def _password_problem(password: str) -> str | None:
    """Why this can't be chosen as a new password, or None if it can.
    Not used at sign-in, so older, shorter passwords keep working."""
    if len(password) > MAX_PASSWORD_CHARS:
        return f"Password must be at most {MAX_PASSWORD_CHARS} characters."
    if len(password) < MIN_PASSWORD_CHARS:
        return f"Password must be at least {MIN_PASSWORD_CHARS} characters."
    return None


def _client_key() -> str:
    """Best-effort client identifier for rate limiting."""
    return client_ip()


@app.route("/signup", methods=["POST", "OPTIONS"])
def signup():
    """Creates a new, UNVERIFIED account. No session is issued here: the
    app next calls /verify_email/request (purpose "signup") and gets its
    first token from /verify_email/confirm.
    Body: {name, email, password}.
    Returns: {name, user_id, needs_verification: true}."""
    if request.method == "OPTIONS":
        return "", 204

    try:
        check_rate_limit(f"signup:{_client_key()}", max_attempts=5, window_seconds=600)
    except RateLimitError as e:
        return jsonify({"detail": e.detail}), 429

    data = json_body()
    name = text_field(data, "name").strip()
    email = normalize_email(text_field(data, "email"))
    password = text_field(data, "password")

    if not name or not email or not password:
        return jsonify({"detail": "Name, email, and password are all required."}), 422

    if not is_valid_email(email):
        return jsonify({"detail": "Please enter a valid email address."}), 422

    if len(name) > MAX_NAME_CHARS:
        return jsonify({"detail": f"Name must be at most {MAX_NAME_CHARS} characters."}), 422

    problem = _password_problem(password)
    if problem:
        return jsonify({"detail": problem}), 422

    conn = get_db()
    try:
        # An existing row that was never verified: nobody proved they own
        # this address, so it holds no data and grants no access. Let the
        # new sign-up replace its name/password -- otherwise anyone could
        # squat an email address by signing up with it first. One
        # statement, so two sign-ups at the same moment can't collide.
        # The newer password may be a stranger's, so password_replaced
        # records the change for /verify_email/confirm.
        earlier = conn.execute(
            "SELECT password_hash FROM accounts WHERE email = ?", (email,)
        ).fetchone()
        unchanged = earlier is not None and check_password_hash(earlier[0], password)
        conn.execute(
            "INSERT INTO accounts (email, password_hash, name, user_id, email_verified) "
            "VALUES (?, ?, ?, ?, 0) "
            "ON CONFLICT(email) DO UPDATE SET "
            "password_hash = excluded.password_hash, name = excluded.name, "
            "password_replaced = CASE WHEN accounts.password_hash = ? "
            "THEN accounts.password_replaced ELSE 1 END "
            "WHERE email_verified = 0",
            (
                email, generate_password_hash(password), name, secrets.token_hex(16),
                earlier[0] if unchanged else None,
            ),
        )
        conn.commit()
        user_id, verified = conn.execute(
            "SELECT user_id, email_verified FROM accounts WHERE email = ?", (email,)
        ).fetchone()
        if verified:
            return jsonify({
                "detail": "An account with this email already exists. Try signing in instead."
            }), 409
    finally:
        conn.close()

    return jsonify({"name": name, "user_id": user_id, "needs_verification": True})


@app.route("/signin", methods=["POST", "OPTIONS"])
def signin():
    """Validates credentials and issues a session.
    Body: {email, password}.
    Returns: {name, user_id, token, expires_at}."""
    if request.method == "OPTIONS":
        return "", 204

    data = json_body()
    email = normalize_email(text_field(data, "email"))
    password = text_field(data, "password")

    rate_key = f"signin:{_client_key()}:{email}"
    # Also capped per account, whatever the IP, so guessing one person's
    # password from many addresses doesn't get unlimited tries.
    account_rate_key = f"signin-account:{email}"
    try:
        check_rate_limit(rate_key, max_attempts=8, window_seconds=300)
        check_rate_limit(account_rate_key, max_attempts=30, window_seconds=900)
    except RateLimitError as e:
        return jsonify({"detail": e.detail}), 429

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT password_hash, name, user_id, email_verified FROM accounts WHERE email = ?",
            (email,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        check_password_hash(_DUMMY_PASSWORD_HASH, password)
        # Same message as a wrong password below -- distinguishing them
        # lets an attacker enumerate which emails have accounts.
        return jsonify({"detail": "Incorrect email or password."}), 401

    password_hash, name, user_id, email_verified = row
    if not check_password_hash(password_hash, password):
        return jsonify({"detail": "Incorrect email or password."}), 401

    clear_rate_limit(rate_key)
    clear_rate_limit(account_rate_key)

    # Only reached with the correct password, so this doesn't reveal
    # anything to someone who doesn't already know it.
    if not email_verified:
        return jsonify({
            "detail": "Please verify your email first. We'll send you a 6-digit code.",
            "needs_verification": True,
        }), 403

    token, expires_at = issue_session(user_id)
    return jsonify({"name": name, "user_id": user_id, "token": token, "expires_at": expires_at})


@app.route("/logout", methods=["POST", "OPTIONS"])
def logout():
    """Best-effort: invalidates the session if a valid token was sent.
    Always returns ok so the app can clear its local state regardless."""
    if request.method == "OPTIONS":
        return "", 204

    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        invalidate_session(auth_header[len("Bearer "):].strip())
    return jsonify({"status": "ok"})


def _parse_purpose(data: dict) -> str | None:
    purpose = text_field(data, "purpose").strip().lower()
    return purpose if purpose in ev.PURPOSES else None


@app.route("/verify_email/request", methods=["POST", "OPTIONS"])
def verify_email_request():
    """Emails a 6-digit code. Body: {email, purpose: "signup"|"reset"}.
    A code is only created when it makes sense (purpose "signup": the
    account exists and is unverified; "reset": the account exists), but
    the response is the same generic {"status": "ok"} either way, so this
    can't be used to find out which emails are registered.
    In AUTH_DEV_MODE (local dev only, no email service) the response also carries
    {"dev_code": "123456"}."""
    if request.method == "OPTIONS":
        return "", 204

    data = json_body()
    email = normalize_email(text_field(data, "email"))
    purpose = _parse_purpose(data)
    if not is_valid_email(email) or purpose is None:
        return jsonify({"detail": "A valid email and purpose are required."}), 422

    try:
        # Per-IP cap stops one client spraying codes at many inboxes;
        # per-email cap stops one inbox being flooded. The app shows a
        # 60s resend cooldown, so 5 per 15 minutes is generous.
        check_rate_limit(f"vreq-ip:{_client_key()}", max_attempts=20, window_seconds=3600)
        check_rate_limit(f"vreq:{purpose}:{email}", max_attempts=5, window_seconds=900)
    except RateLimitError as e:
        return jsonify({"detail": e.detail}), 429

    if not ev.can_send():
        app.logger.error("verify_email/request: no email service is set up (BREVO_API_KEY or SMTP_HOST)")
        return jsonify({
            "detail": "We can't send emails right now. Please try again later."
        }), 503

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT email_verified FROM accounts WHERE email = ?", (email,)
        ).fetchone()
    finally:
        conn.close()

    should_send = row is not None and (purpose == "reset" or not row[0])
    response = {"status": "ok"}
    if should_send:
        code = ev.create_code(email, purpose)
        try:
            dev_code = ev.send_code(email, purpose, code)
        except (ev.EmailSendError, ev.EmailNotConfiguredError):
            ev.delete_code(email, purpose)
            return jsonify({
                "detail": "We couldn't send the email. Please try again in a few minutes."
            }), 502
        if dev_code is not None:
            response["dev_code"] = dev_code

    return jsonify(response)


@app.route("/verify_email/confirm", methods=["POST", "OPTIONS"])
def verify_email_confirm():
    """Checks a code. Body: {email, purpose, code, password (optional)}.
    purpose "signup": consumes the code, marks the email verified and
    returns the account's first session: {name, user_id, token, expires_at}.
    `password` (signup only) is the one she signed up with. The code
    proves the mailbox is hers, but anyone could have signed up with her
    address again meanwhile and left their own password on the account.
    So hers is stored when it is sent; when it isn't, a password that was
    replaced stops working and she sets a new one with "Forgot password".
    purpose "reset": only checks the code (it is consumed later by
    /reset_password) and returns {"status": "ok"}."""
    if request.method == "OPTIONS":
        return "", 204

    data = json_body()
    email = normalize_email(text_field(data, "email"))
    purpose = _parse_purpose(data)
    code = _code_field(data)
    if not email or purpose is None or not code:
        return jsonify({"detail": "Email, purpose, and code are required."}), 422

    password = None
    if purpose == "signup" and data.get("password") is not None:
        password = text_field(data, "password")
        problem = _password_problem(password)
        if problem:
            return jsonify({"detail": problem}), 422

    try:
        check_rate_limit(f"vconf-ip:{_client_key()}", max_attempts=30, window_seconds=900)
    except RateLimitError as e:
        return jsonify({"detail": e.detail}), 429

    invalid = jsonify({
        "detail": "That code is invalid or has expired. Please request a new one."
    }), 400

    if purpose == "reset":
        if not ev.check_code(email, "reset", code, consume=False):
            return invalid
        return jsonify({"status": "ok"})

    if not ev.check_code(email, "signup", code, consume=True):
        return invalid

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT name, user_id FROM accounts WHERE email = ?", (email,)
        ).fetchone()
        if row is None:
            return invalid
        if password is not None:
            conn.execute(
                "UPDATE accounts SET password_hash = ?, password_replaced = 0, "
                "email_verified = 1 WHERE email = ?",
                (generate_password_hash(password), email),
            )
        else:
            # An empty hash matches no password.
            conn.execute(
                "UPDATE accounts SET email_verified = 1, password_replaced = 0, "
                "password_hash = CASE WHEN password_replaced THEN '' ELSE password_hash END "
                "WHERE email = ?",
                (email,),
            )
        conn.commit()
    finally:
        conn.close()

    name, user_id = row
    token, expires_at = issue_session(user_id)
    return jsonify({"name": name, "user_id": user_id, "token": token, "expires_at": expires_at})


@app.route("/reset_password", methods=["POST", "OPTIONS"])
def reset_password():
    """Sets a new password, but only with a valid emailed code.
    Body: {email, code, new_password}. Get the code first from
    /verify_email/request with purpose "reset". The code is single use.
    On success every existing session for the account is signed out, and
    the email counts as verified (the code proved mailbox ownership)."""
    if request.method == "OPTIONS":
        return "", 204

    data = json_body()
    email = normalize_email(text_field(data, "email"))
    code = _code_field(data)
    new_password = text_field(data, "new_password")

    try:
        check_rate_limit(f"reset:{_client_key()}:{email}", max_attempts=10, window_seconds=900)
    except RateLimitError as e:
        return jsonify({"detail": e.detail}), 429

    if not email or not code:
        return jsonify({"detail": "Email and the 6-digit code are required."}), 422

    problem = _password_problem(new_password)
    if problem:
        return jsonify({"detail": problem}), 422

    if not ev.check_code(email, "reset", code, consume=True):
        return jsonify({
            "detail": "That code is invalid or has expired. Please request a new one."
        }), 400

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT user_id FROM accounts WHERE email = ?", (email,)
        ).fetchone()
        if row is not None:
            conn.execute(
                "UPDATE accounts SET password_hash = ?, password_replaced = 0, "
                "email_verified = 1 WHERE email = ?",
                (generate_password_hash(new_password), email),
            )
            conn.commit()
    finally:
        conn.close()

    if row is None:
        return jsonify({
            "detail": "That code is invalid or has expired. Please request a new one."
        }), 400

    # Force every existing session for this account to re-authenticate.
    invalidate_all_sessions_for_account(row[0])
    return jsonify({"status": "ok"})


@app.route("/account", methods=["DELETE", "OPTIONS"])
@require_auth
def delete_account():
    """Permanently deletes the signed-in account and all of its data.
    The account is taken from the session token, never from the request,
    so a caller can only ever delete their own account.

    Removes: the synced health profile and period dates
    (health_profiles.db), every
    session for the account (so all devices are signed out), any pending
    verification / reset codes for its email, and the accounts row.
    The /chat endpoint stores nothing server-side, so there is nothing
    to remove there.

    Returns {"status": "deleted"} on success, 401 if the token is
    missing or expired (handled by require_auth)."""
    if request.method == "OPTIONS":
        return "", 204

    user_id = g.current_user_id

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT email FROM accounts WHERE user_id = ?", (user_id,)
        ).fetchone()
    finally:
        conn.close()
    email = row[0] if row else None

    try:
        # Profile first: it lives in a separate database file, so it
        # can't share the transaction below. If anything later fails the
        # account still exists and the app can simply retry -- every
        # step here is safe to repeat.
        delete_profile_for_user(user_id)
        delete_premium_for_user(user_id)

        conn = get_db()
        try:
            with conn:  # one transaction: all of these go, or none do
                if email is not None:
                    conn.execute(
                        "DELETE FROM verification_codes WHERE email = ?", (email,)
                    )
                conn.execute(
                    "DELETE FROM sessions WHERE account_user_id = ?", (user_id,)
                )
                conn.execute("DELETE FROM accounts WHERE user_id = ?", (user_id,))
        finally:
            conn.close()
    except sqlite3.Error:
        app.logger.exception("delete_account failed")
        return jsonify({
            "detail": "We couldn't delete your account right now. Please try again."
        }), 500

    return jsonify({"status": "deleted"})


@app.after_request
def add_cors_headers(response):
    """Allow requests from the Flutter app (any origin, mirrors the
    original CORSMiddleware(allow_origins=["*"]) behavior). No
    Access-Control-Allow-Credentials header is set -- auth here is a
    Bearer token in the Authorization header, not a cookie, so there's
    no session-cookie/CSRF risk that flag would normally guard
    against."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "*"
    # Basic hardening headers. HSTS tells browsers (the web build) to
    # only ever use HTTPS for this host; the rest stop a JSON response
    # being sniffed as HTML, framed, or cached by shared caches.
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.route("/", methods=["GET"])
def health_check():
    """Simple endpoint to confirm the API is running."""
    return jsonify({
        "status": "ok",
        "model": pcos_model.model_name(),
        "health_data_encryption": encryption_status(),
        "email_service": ev.service_status(),
    })


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    """
    Runs the PCOS model on the submitted form data.

    Expects a JSON body with the 22 fields from the Flutter app.
    Returns JSON: {prediction, pcos_probability, model_used}.
    """
    # Browsers send a CORS "preflight" OPTIONS request before the real
    # POST -- just acknowledge it, no body needed.
    if request.method == "OPTIONS":
        return "", 204

    try:
        check_rate_limit(f"predict:{_client_key()}", max_attempts=60, window_seconds=60)
    except RateLimitError as e:
        return jsonify({"detail": e.detail}), 429

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"detail": "Request body must be valid JSON."}), 400

    missing = [field for field in REQUIRED_FIELDS if field not in data]
    if missing:
        return jsonify({"detail": f"Missing required field(s): {', '.join(missing)}"}), 422

    try:
        model = pcos_model.get_model()
    except pcos_model.ModelUnavailableError:
        app.logger.exception("predict: the PCOS model could not be loaded")
        return jsonify({
            "detail": "The PCOS check isn't available right now. Please try again later."
        }), 503

    try:
        features = model.feature_vector(data)
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 422

    try:
        has_pcos, probability = model.predict(features)
    except Exception:
        # Never leak model/library internals in the response.
        app.logger.exception("predict: the PCOS model failed")
        return jsonify({
            "detail": "Could not process the prediction. Please check your inputs and try again."
        }), 500

    return jsonify({
        "prediction": "PCOS Detected" if has_pcos else "No PCOS Detected",
        "pcos_probability": round(probability, 4),
        "model_used": model.name,
    })


# ============================================================
# Contraceptive eligibility reference data
# ============================================================
# Modeled on the WHO Medical Eligibility Criteria for Contraceptive
# Use (5th edition, 2015) -- a well-established, publicly documented
# global health standard. The underlying medical facts (which
# conditions affect which methods, and how severely) are not
# copyrightable; only WHO's specific wording/artwork is, and none of
# that is reproduced here.
#
# NOTE: This is an expanded, curated reference covering 60 commonly
# referenced conditions against all 9 real WHO method categories --
# built for general educational use in this app, not as a clinical
# decision tool, and not pulled from an official machine-readable
# dataset file. Categories:
#   1 = Use in any circumstance
#   2 = Generally use the method
#   3 = Use with caution / not usually recommended unless no better option
#   4 = Method should not be used
# Where the published tables split a condition into sub-groups that this
# list doesn't, the most restrictive sub-group's category is used.

METHODS = [
    {"id": "chc", "label": "Combined hormonal contraceptives"},
    {"id": "pop", "label": "Progestogen-only pills"},
    {"id": "inj", "label": "Progestogen-only injectables"},
    {"id": "imp", "label": "Implants"},
    {"id": "lng_iud", "label": "Levonorgestrel IUD"},
    {"id": "cu_iud", "label": "Copper intrauterine device"},
    {"id": "barrier", "label": "Barrier methods"},
    {"id": "lam", "label": "Lactational amenorrhoea method"},
    {"id": "sterilization", "label": "Female sterilization"},
]

CONDITIONS = [
    # ---- Original 18 ----
    {"id": "smoking_35_plus", "label": "Smoking (age 35 or older)"},
    {"id": "obesity_bmi30", "label": "Obesity (BMI 30 or above)"},
    {"id": "multiple_cvd_risk", "label": "Multiple risk factors for cardiovascular disease"},
    {"id": "hypertension_controlled", "label": "Hypertension, adequately controlled"},
    {"id": "hypertension_uncontrolled", "label": "Hypertension, uncontrolled (\u2265160/100)"},
    {"id": "vte_history", "label": "History of DVT/PE (blood clots)"},
    {"id": "migraine_no_aura", "label": "Migraine without aura"},
    {"id": "migraine_with_aura", "label": "Migraine with aura"},
    {"id": "diabetes_no_vascular", "label": "Diabetes, no vascular disease"},
    {"id": "diabetes_with_vascular", "label": "Diabetes with vascular disease"},
    {"id": "breastfeeding_lt6weeks", "label": "Breastfeeding, less than 6 weeks postpartum"},
    {"id": "postpartum_non_breastfeeding", "label": "Postpartum (not breastfeeding), under 21 days"},
    {"id": "current_breast_cancer", "label": "Current breast cancer"},
    {"id": "past_breast_cancer_5yrs", "label": "Past breast cancer, none for 5+ years"},
    {"id": "cervical_cancer_awaiting_treatment", "label": "Cervical cancer, awaiting treatment"},
    {"id": "viral_hepatitis_active", "label": "Viral hepatitis (active/flare)"},
    {"id": "high_risk_hiv_sti", "label": "High risk of HIV/STI exposure"},
    {"id": "known_hiv_on_art", "label": "Known HIV infection, on treatment"},

    # ---- New: expanded to match the reference tool ----
    {"id": "anticonvulsant_certain", "label": "Anticonvulsant therapy (phenytoin, carbamazepine, barbiturates, primidone, topiramate, oxcarbazepine)"},
    {"id": "anticonvulsant_lamotrigine", "label": "Anticonvulsant therapy (lamotrigine)"},
    {"id": "antimicrobial_rifampicin", "label": "Antimicrobial therapy (rifampicin or rifabutin)"},
    {"id": "antimicrobial_broad_spectrum", "label": "Antimicrobial therapy (broad-spectrum antibiotics)"},
    {"id": "antiretroviral_therapy", "label": "Antiretroviral therapy (ART)"},
    {"id": "benign_ovarian_tumours", "label": "Benign ovarian tumours (including cysts)"},
    {"id": "bp_unavailable", "label": "Blood pressure measurement unavailable"},
    {"id": "breast_undiagnosed_mass", "label": "Breast disease: undiagnosed mass"},
    {"id": "breast_benign_disease", "label": "Breast disease: benign breast disease"},
    {"id": "breast_family_history_cancer", "label": "Family history of breast cancer"},
    {"id": "breastfeeding_6wk_6mo", "label": "Breastfeeding, 6 weeks to under 6 months (primarily breastfeeding)"},
    {"id": "breastfeeding_6mo_plus", "label": "Breastfeeding, 6 months or more postpartum"},
    {"id": "cardiovascular_disease", "label": "Cardiovascular disease (current or history)"},
    {"id": "cervical_ectropion", "label": "Cervical ectropion"},
    {"id": "cin", "label": "Cervical intraepithelial neoplasia (CIN)"},
    {"id": "cirrhosis_mild", "label": "Cirrhosis, mild (compensated)"},
    {"id": "cirrhosis_severe", "label": "Cirrhosis, severe (decompensated)"},
    {"id": "history_cholestasis", "label": "History of cholestasis (pregnancy-related)"},
    {"id": "history_pregnancy_hypertension", "label": "History of high blood pressure during pregnancy (current BP normal)"},
    {"id": "history_pelvic_surgery", "label": "History of pelvic surgery"},
    {"id": "iron_deficient_anaemia", "label": "Iron-deficient anaemia"},
    {"id": "known_dyslipidaemias", "label": "Known dyslipidaemias (without other cardiovascular risk factors)"},
    {"id": "known_thrombogenic_mutations", "label": "Known thrombogenic mutations (e.g. Factor V Leiden)"},
    {"id": "liver_tumours_benign", "label": "Liver tumours, benign (focal nodular hyperplasia)"},
    {"id": "liver_tumours_malignant", "label": "Liver tumours, malignant (hepatocellular)"},
    {"id": "severe_dysmenorrhoea", "label": "Severe dysmenorrhoea"},
    {"id": "sti_current_purulent", "label": "Current purulent cervicitis, chlamydia, or gonorrhoea"},
    {"id": "sti_other", "label": "Other STIs (excluding HIV and hepatitis)"},
    {"id": "sickle_cell_disease", "label": "Sickle cell disease"},
    {"id": "smoking_under_35", "label": "Smoking, under age 35"},
    {"id": "stroke_history", "label": "History of stroke"},
    {"id": "varicose_veins", "label": "Varicose veins"},
    {"id": "superficial_venous_thrombosis", "label": "Superficial venous thrombosis (SVT)"},
    {"id": "sle_antiphospholipid_positive", "label": "Systemic lupus erythematosus (SLE), positive/unknown antiphospholipid antibodies"},
    {"id": "unexplained_vaginal_bleeding", "label": "Unexplained vaginal bleeding (suspicious for serious condition)"},
    {"id": "uterine_fibroids_no_distortion", "label": "Uterine fibroids, without distortion of the uterine cavity"},
    {"id": "uterine_fibroids_with_distortion", "label": "Uterine fibroids, with distortion of the uterine cavity"},
    {"id": "vaginal_bleeding_irregular", "label": "Irregular vaginal bleeding pattern, without heavy bleeding"},
    {"id": "vaginal_bleeding_heavy", "label": "Heavy or prolonged vaginal bleeding"},
    {"id": "valvular_heart_disease_uncomplicated", "label": "Valvular heart disease, uncomplicated"},
    {"id": "valvular_heart_disease_complicated", "label": "Valvular heart disease, complicated (pulmonary hypertension, atrial fibrillation risk, history of endocarditis)"},
    {"id": "viral_hepatitis_carrier", "label": "Viral hepatitis, carrier or chronic (mild)"},

    # ---- New: round 2, matching additional reference screens ----
    {"id": "diabetes_gestational_history", "label": "Diabetes: history of gestational disease"},
    {"id": "diabetes_nephropathy", "label": "Diabetes with nephropathy, retinopathy, or neuropathy"},
    {"id": "diabetes_other_vascular_20yrs", "label": "Diabetes: other vascular disease, or diabetes of over 20 years' duration"},
    {"id": "endometrial_cancer", "label": "Endometrial cancer"},
    {"id": "endometriosis", "label": "Endometriosis"},
    {"id": "epilepsy", "label": "Epilepsy (not on anticonvulsant therapy)"},
    {"id": "gall_bladder_disease", "label": "Gall bladder disease"},
    {"id": "gestational_trophoblastic_disease", "label": "Gestational trophoblastic disease"},
    {"id": "hiv_high_risk", "label": "High risk of HIV"},
    {"id": "hiv_mild_stage", "label": "HIV, asymptomatic or mild clinical disease (WHO Stage 1 or 2)"},
    {"id": "hiv_severe_stage", "label": "HIV, severe or advanced clinical disease (WHO Stage 3 or 4)"},
]

# condition_id -> { method_id: category }
ELIGIBILITY_MATRIX = {
    # ---- Original 18 ----
    "smoking_35_plus": {"chc": 4, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "obesity_bmi30": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "multiple_cvd_risk": {"chc": 4, "pop": 2, "inj": 3, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "hypertension_controlled": {"chc": 3, "pop": 1, "inj": 2, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "hypertension_uncontrolled": {"chc": 4, "pop": 2, "inj": 3, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "vte_history": {"chc": 4, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "migraine_no_aura": {"chc": 3, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "migraine_with_aura": {"chc": 4, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "diabetes_no_vascular": {"chc": 2, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "diabetes_with_vascular": {"chc": 4, "pop": 2, "inj": 3, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "breastfeeding_lt6weeks": {"chc": 4, "pop": 2, "inj": 3, "imp": 2, "lng_iud": 3, "cu_iud": 3, "barrier": 1, "lam": 1, "sterilization": 1},
    "postpartum_non_breastfeeding": {"chc": 4, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 3, "cu_iud": 3, "barrier": 1, "lam": 4, "sterilization": 1},
    "current_breast_cancer": {"chc": 4, "pop": 4, "inj": 4, "imp": 4, "lng_iud": 4, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "past_breast_cancer_5yrs": {"chc": 3, "pop": 3, "inj": 3, "imp": 3, "lng_iud": 3, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "cervical_cancer_awaiting_treatment": {"chc": 2, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 4, "cu_iud": 4, "barrier": 1, "lam": 1, "sterilization": 3},
    "viral_hepatitis_active": {"chc": 3, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "high_risk_hiv_sti": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 2, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 1},
    "known_hiv_on_art": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 2, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 2},

    # ---- New: expanded to match the reference tool ----
    "anticonvulsant_certain": {"chc": 3, "pop": 3, "inj": 1, "imp": 2, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "anticonvulsant_lamotrigine": {"chc": 3, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "antimicrobial_rifampicin": {"chc": 3, "pop": 3, "inj": 1, "imp": 2, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "antimicrobial_broad_spectrum": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "antiretroviral_therapy": {"chc": 2, "pop": 2, "inj": 1, "imp": 2, "lng_iud": 2, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 2},
    "benign_ovarian_tumours": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "bp_unavailable": {"chc": 3, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "breast_undiagnosed_mass": {"chc": 2, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "breast_benign_disease": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "breast_family_history_cancer": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "breastfeeding_6wk_6mo": {"chc": 3, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "breastfeeding_6mo_plus": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "cardiovascular_disease": {"chc": 4, "pop": 2, "inj": 3, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "cervical_ectropion": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "cin": {"chc": 2, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "cirrhosis_mild": {"chc": 3, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "cirrhosis_severe": {"chc": 4, "pop": 3, "inj": 3, "imp": 3, "lng_iud": 3, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "history_cholestasis": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "history_pregnancy_hypertension": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "history_pelvic_surgery": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "iron_deficient_anaemia": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 2, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 2},
    "known_dyslipidaemias": {"chc": 2, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "known_thrombogenic_mutations": {"chc": 4, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "liver_tumours_benign": {"chc": 2, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "liver_tumours_malignant": {"chc": 4, "pop": 3, "inj": 3, "imp": 3, "lng_iud": 3, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "severe_dysmenorrhoea": {"chc": 1, "pop": 1, "inj": 1, "imp": 2, "lng_iud": 1, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 1},
    "sti_current_purulent": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 4, "cu_iud": 4, "barrier": 1, "lam": 1, "sterilization": 3},
    "sti_other": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 2, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 1},
    "sickle_cell_disease": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 2},
    "smoking_under_35": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "stroke_history": {"chc": 4, "pop": 2, "inj": 3, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "varicose_veins": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "superficial_venous_thrombosis": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "sle_antiphospholipid_positive": {"chc": 4, "pop": 3, "inj": 3, "imp": 3, "lng_iud": 3, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "unexplained_vaginal_bleeding": {"chc": 3, "pop": 3, "inj": 3, "imp": 3, "lng_iud": 4, "cu_iud": 4, "barrier": 1, "lam": 1, "sterilization": 3},
    "uterine_fibroids_no_distortion": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 2, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 2},
    "uterine_fibroids_with_distortion": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 4, "cu_iud": 4, "barrier": 1, "lam": 1, "sterilization": 3},
    "vaginal_bleeding_irregular": {"chc": 1, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "vaginal_bleeding_heavy": {"chc": 2, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 1},
    "valvular_heart_disease_uncomplicated": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "valvular_heart_disease_complicated": {"chc": 4, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 4},
    "viral_hepatitis_carrier": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},

    # ---- New: round 2 ----
    "diabetes_gestational_history": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "diabetes_nephropathy": {"chc": 4, "pop": 2, "inj": 3, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "diabetes_other_vascular_20yrs": {"chc": 4, "pop": 2, "inj": 3, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 3},
    "endometrial_cancer": {"chc": 2, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 4, "cu_iud": 4, "barrier": 1, "lam": 1, "sterilization": 3},
    "endometriosis": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 2},
    "epilepsy": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 1, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 1},
    "gall_bladder_disease": {"chc": 3, "pop": 2, "inj": 2, "imp": 2, "lng_iud": 2, "cu_iud": 1, "barrier": 1, "lam": 1, "sterilization": 2},
    "gestational_trophoblastic_disease": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 4, "cu_iud": 4, "barrier": 1, "lam": 1, "sterilization": 3},
    "hiv_high_risk": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 2, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 1},
    "hiv_mild_stage": {"chc": 1, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 2, "cu_iud": 2, "barrier": 1, "lam": 1, "sterilization": 2},
    "hiv_severe_stage": {"chc": 2, "pop": 1, "inj": 1, "imp": 1, "lng_iud": 3, "cu_iud": 3, "barrier": 1, "lam": 1, "sterilization": 3},
}

# Typical-use failure rates (% of users who become pregnant in a year
# of typical use). Public health statistics, not copyrightable.
EFFECTIVENESS = [
    {"method": "Implants", "typical_use_failure_percent": 0.05,
     "note": "After procedure, little or nothing to do or remember."},
    {"method": "Female sterilization", "typical_use_failure_percent": 0.5,
     "note": "After procedure, little or nothing to do or remember."},
    {"method": "Vasectomy", "typical_use_failure_percent": 0.15,
     "note": "Use another method for the first 3 months."},
    {"method": "IUD (hormonal or copper)", "typical_use_failure_percent": 0.8,
     "note": "After procedure, little or nothing to do or remember."},
    {"method": "Injectables", "typical_use_failure_percent": 6,
     "note": "Repeat injection on schedule, every 2\u20133 months."},
    {"method": "Lactational amenorrhoea method (LAM)", "typical_use_failure_percent": 2,
     "note": "Fully effective only for the first 6 months, with exclusive breastfeeding."},
    {"method": "Patch & vaginal ring", "typical_use_failure_percent": 9,
     "note": "Change/replace on schedule (weekly or monthly)."},
    {"method": "Pills (combined or progestogen-only)", "typical_use_failure_percent": 9,
     "note": "Take at the same time every day."},
    {"method": "Male condom", "typical_use_failure_percent": 18,
     "note": "Use correctly every time you have sex."},
    {"method": "Female condom", "typical_use_failure_percent": 21,
     "note": "Use correctly every time you have sex."},
    {"method": "Withdrawal", "typical_use_failure_percent": 22,
     "note": "Use correctly every time you have sex."},
    {"method": "Fertility awareness methods", "typical_use_failure_percent": 24,
     "note": "Abstain from sex or use condoms on fertile days."},
    {"method": "Spermicides", "typical_use_failure_percent": 28,
     "note": "Use correctly every time you have sex."},
    {"method": "Diaphragm", "typical_use_failure_percent": 12,
     "note": "Use correctly every time you have sex."},
]


@app.route("/conditions", methods=["GET"])
def get_conditions():
    """Returns the list of selectable conditions for the eligibility tool."""
    return jsonify(CONDITIONS)


@app.route("/methods_reference", methods=["GET"])
def get_methods_reference():
    """Returns the list of the 9 WHO-modeled contraceptive methods."""
    return jsonify(METHODS)


@app.route("/effectiveness", methods=["GET"])
def get_effectiveness():
    """Returns typical-use failure rates for common methods."""
    return jsonify(EFFECTIVENESS)


@app.route("/eligibility", methods=["POST", "OPTIONS"])
def check_eligibility():
    """
    Given a list of selected condition IDs, returns the eligibility
    category (1-4) for each of the 9 methods -- taking the most
    restrictive (highest-numbered) category across all selected
    conditions for each method, which is the standard approach when
    someone has more than one relevant condition.

    Body: {"condition_ids": ["smoking_35_plus", "vte_history", ...]}
    """
    if request.method == "OPTIONS":
        return "", 204

    data = json_body()
    if not isinstance(request.get_json(silent=True) or {}, dict):
        return jsonify({"detail": "Please send the condition ids as a JSON object."}), 422

    selected_ids = data.get("condition_ids") or []
    if not isinstance(selected_ids, list) or not all(isinstance(c, str) for c in selected_ids):
        return jsonify({"detail": "condition_ids must be a list of condition ids."}), 422

    valid_ids = {c["id"] for c in CONDITIONS}
    unknown = [cid for cid in selected_ids if cid not in valid_ids]
    if unknown:
        return jsonify({"detail": f"Unknown condition id(s): {', '.join(unknown)}"}), 422

    results = []
    for method in METHODS:
        method_id = method["id"]
        worst_category = 1
        for cid in selected_ids:
            cat = ELIGIBILITY_MATRIX.get(cid, {}).get(method_id, 1)
            if cat > worst_category:
                worst_category = cat
        results.append({
            "method_label": method["label"],
            "category": worst_category,
        })

    return jsonify(results)


if __name__ == "__main__":
    # Only used for local testing; PythonAnywhere runs this via WSGI directly.
    app.run(host="0.0.0.0", port=8080)
