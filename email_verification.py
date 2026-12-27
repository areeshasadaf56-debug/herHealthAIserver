"""
email_verification.py

6-digit one-time codes for (a) verifying a new account's email and
(b) proving mailbox ownership before a password reset.

Codes are:
  * random (secrets.randbelow), 6 digits;
  * stored only as a salted hash, never in plain text;
  * valid for CODE_TTL_MINUTES (10, matching the app's copy);
  * single use: consumed on success, and a newer request replaces the
    older code for the same email + purpose;
  * locked after MAX_WRONG_ATTEMPTS wrong guesses. This counter lives in
    the database, so unlike the in-memory rate limiter it survives
    restarts. With 1,000,000 possible codes and 5 guesses per code, a
    guessing attacker's odds are 1 in 200,000 per emailed code.

Sending:
  * If BREVO_API_KEY is set, the code is sent by Brevo, an email service
    made for this (free for 300 emails a day). Setup: docs/EMAIL_SETUP.md.
        os.environ["BREVO_API_KEY"] = "xkeysib-..."
        os.environ["EMAIL_FROM"] = "<the sender address verified in Brevo>"
    PythonAnywhere's free plan allows api.brevo.com. It is a plain HTTPS
    call, because that plan only allows SMTP to Gmail.
  * Otherwise, if SMTP_HOST is set, over SMTP (see smtp_configured() for
    the env vars). This is how codes were sent from a Gmail account
    before Brevo; it keeps working until BREVO_API_KEY is set.
  * Otherwise, if AUTH_DEV_MODE=1, the code is NOT emailed: it's printed
    to the server console and returned to the app as `dev_code` so the
    flow is testable without an inbox. Never set AUTH_DEV_MODE on the
    live server: it hands out codes to whoever asks.
  * With none of these, sending fails with a clear server-side error.

The display name is "Wellness Saheli", so inboxes show the app's name.
Override it with EMAIL_FROM_NAME (Brevo) or SMTP_FROM_NAME (SMTP).
"""

import http.client
import json
import os
import secrets
import smtplib
import sqlite3
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import formataddr, parseaddr

from werkzeug.security import check_password_hash, generate_password_hash

# DB_DIR lets tests point every database at a temp folder; unset in production.
DB_PATH = os.path.join(os.environ.get("DB_DIR") or os.path.dirname(os.path.abspath(__file__)), "accounts.db")

DEFAULT_FROM_NAME = "Wellness Saheli"

BREVO_URL = "https://api.brevo.com/v3/smtp/email"

CODE_TTL_MINUTES = 10
MAX_WRONG_ATTEMPTS = 5
PURPOSES = ("signup", "reset")


class EmailNotConfiguredError(Exception):
    """Neither Brevo, SMTP nor dev mode is configured."""


class EmailSendError(Exception):
    """An email service is configured but sending failed."""


def _get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_codes_table() -> None:
    conn = _get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS verification_codes (
            email TEXT NOT NULL,
            purpose TEXT NOT NULL,
            code_hash TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            wrong_attempts INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (email, purpose)
        )
        """
    )
    conn.commit()
    conn.close()


init_codes_table()


# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------

def brevo_configured() -> bool:
    """BREVO_API_KEY is the switch. Also read: EMAIL_FROM (required, a
    sender verified in Brevo) and EMAIL_FROM_NAME."""
    return bool(os.environ.get("BREVO_API_KEY", "").strip())


def smtp_configured() -> bool:
    """SMTP_HOST is the switch. Also read: SMTP_PORT (default 587),
    SMTP_USERNAME, SMTP_PASSWORD, SMTP_FROM (defaults to SMTP_USERNAME),
    SMTP_FROM_NAME (display name, defaults to "Wellness Saheli"),
    SMTP_USE_SSL=1 for implicit TLS (port 465) instead of STARTTLS."""
    return bool(os.environ.get("SMTP_HOST", "").strip())


def dev_mode() -> bool:
    return os.environ.get("AUTH_DEV_MODE", "").strip().lower() in ("1", "true", "yes")


def can_send() -> bool:
    return brevo_configured() or smtp_configured() or dev_mode()


def service_status() -> str:
    """What send_code() uses: "brevo", "smtp", "dev" or "off", or "error"
    when Brevo is on without a sender address. Shown on the health check
    page. It reads the settings only; whether an email arrives has to be
    tried."""
    if brevo_configured():
        return "brevo" if os.environ.get("EMAIL_FROM", "").strip() else "error"
    if smtp_configured():
        return "smtp"
    return "dev" if dev_mode() else "off"


# ---------------------------------------------------------------
# Codes
# ---------------------------------------------------------------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def create_code(email: str, purpose: str) -> str:
    """Generates a fresh code, replacing any earlier one for this
    email + purpose, and returns it in plain text (for sending only)."""
    code = f"{secrets.randbelow(1_000_000):06d}"
    expires_at = (_now() + timedelta(minutes=CODE_TTL_MINUTES)).isoformat()
    conn = _get_connection()
    conn.execute(
        """
        INSERT OR REPLACE INTO verification_codes
            (email, purpose, code_hash, expires_at, wrong_attempts)
        VALUES (?, ?, ?, ?, 0)
        """,
        (email, purpose, generate_password_hash(code), expires_at),
    )
    # Opportunistic cleanup of stale codes.
    conn.execute("DELETE FROM verification_codes WHERE expires_at < ?", (_now().isoformat(),))
    conn.commit()
    conn.close()
    return code


def delete_code(email: str, purpose: str) -> None:
    conn = _get_connection()
    conn.execute(
        "DELETE FROM verification_codes WHERE email = ? AND purpose = ?", (email, purpose)
    )
    conn.commit()
    conn.close()


def check_code(email: str, purpose: str, code: str, consume: bool) -> bool:
    """True if `code` is the live code for this email + purpose. A wrong
    guess counts toward MAX_WRONG_ATTEMPTS; hitting the limit deletes
    the code so a new one must be requested. With consume=True a
    correct code is deleted (single use)."""
    code = (code or "").strip()
    conn = _get_connection()
    try:
        row = conn.execute(
            "SELECT code_hash, expires_at, wrong_attempts FROM verification_codes "
            "WHERE email = ? AND purpose = ?",
            (email, purpose),
        ).fetchone()
        if row is None:
            # Still do a hash check so timing doesn't reveal whether a
            # code exists for this email.
            check_password_hash(_DUMMY_HASH, code)
            return False

        if datetime.fromisoformat(row["expires_at"]) < _now() or (
            row["wrong_attempts"] >= MAX_WRONG_ATTEMPTS
        ):
            conn.execute(
                "DELETE FROM verification_codes WHERE email = ? AND purpose = ?",
                (email, purpose),
            )
            conn.commit()
            return False

        well_formed = len(code) == 6 and code.isdigit()
        if well_formed and check_password_hash(row["code_hash"], code):
            if consume:
                conn.execute(
                    "DELETE FROM verification_codes WHERE email = ? AND purpose = ?",
                    (email, purpose),
                )
                conn.commit()
            return True

        attempts = row["wrong_attempts"] + 1
        if attempts >= MAX_WRONG_ATTEMPTS:
            conn.execute(
                "DELETE FROM verification_codes WHERE email = ? AND purpose = ?",
                (email, purpose),
            )
        else:
            conn.execute(
                "UPDATE verification_codes SET wrong_attempts = ? "
                "WHERE email = ? AND purpose = ?",
                (attempts, email, purpose),
            )
        conn.commit()
        return False
    finally:
        conn.close()


_DUMMY_HASH = generate_password_hash(secrets.token_hex(8))


# ---------------------------------------------------------------
# Sending
# ---------------------------------------------------------------

_SUBJECTS = {
    "signup": "Your Wellness Saheli verification code",
    "reset": "Your Wellness Saheli password reset code",
}

_BODIES = {
    "signup": (
        "Welcome to Wellness Saheli!\n\n"
        "Your verification code is: {code}\n\n"
        "Enter it in the app to activate your account. "
        "It expires in {ttl} minutes.\n\n"
        "If you didn't create an account, you can ignore this email."
    ),
    "reset": (
        "We received a request to reset your Wellness Saheli password.\n\n"
        "Your reset code is: {code}\n\n"
        "It expires in {ttl} minutes. If you didn't ask for this, you can "
        "ignore this email and your password will stay the same."
    ),
}


def send_code(email: str, purpose: str, code: str) -> str | None:
    """Delivers the code. Returns the code itself only in dev mode
    (to be passed back as `dev_code`), otherwise None."""
    subject = _SUBJECTS[purpose]
    body = _BODIES[purpose].format(code=code, ttl=CODE_TTL_MINUTES)
    if brevo_configured():
        _send_brevo(email, subject, body)
        return None
    if smtp_configured():
        _send_smtp(email, subject, body)
        return None
    if dev_mode():
        print(f"[AUTH_DEV_MODE] {purpose} code for {email}: {code}", flush=True)
        return code
    raise EmailNotConfiguredError(
        "No email delivery configured: set BREVO_API_KEY and EMAIL_FROM, or AUTH_DEV_MODE=1 for local dev."
    )


def _send_brevo(to_addr: str, subject: str, body: str) -> None:
    sender = os.environ.get("EMAIL_FROM", "").strip()
    if not sender:
        print("Brevo: EMAIL_FROM is not set; it must be the sender verified in Brevo", flush=True)
        raise EmailSendError("EMAIL_FROM is not set")
    name = os.environ.get("EMAIL_FROM_NAME", "").strip() or DEFAULT_FROM_NAME
    request = urllib.request.Request(
        BREVO_URL,
        method="POST",
        headers={
            "api-key": os.environ["BREVO_API_KEY"].strip(),
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        data=json.dumps({
            "sender": {"name": name, "email": sender},
            "to": [{"email": to_addr}],
            "subject": subject,
            "textContent": body,
        }).encode("utf-8"),
    )
    try:
        with urllib.request.urlopen(request, timeout=20):
            pass
    except urllib.error.HTTPError as e:
        # Brevo's own explanation (bad key, blocked IP, unknown sender...).
        reason = e.read(500).decode("utf-8", "replace")
        print(f"Brevo refused the email (HTTP {e.code}): {reason}", flush=True)
        raise EmailSendError(f"Brevo answered HTTP {e.code}") from e
    except (OSError, ValueError, http.client.HTTPException) as e:
        print(f"Could not reach Brevo: {e!r}", flush=True)
        raise EmailSendError(str(e)) from e


def _from_header(configured: str) -> str:
    """'Wellness Saheli <address>' for the From header. A display name
    already given in SMTP_FROM ('Name <addr>') is kept; otherwise
    SMTP_FROM_NAME, defaulting to the app's name, is used."""
    name, addr = parseaddr(configured.strip())
    if not addr:
        return configured.strip()
    if not name:
        name = os.environ.get("SMTP_FROM_NAME", "").strip() or DEFAULT_FROM_NAME
    return formataddr((name, addr))


def _send_smtp(to_addr: str, subject: str, body: str) -> None:
    host = os.environ["SMTP_HOST"].strip()
    username = os.environ.get("SMTP_USERNAME", "")
    password = os.environ.get("SMTP_PASSWORD", "")
    from_header = _from_header(os.environ.get("SMTP_FROM", "") or username)
    use_ssl = os.environ.get("SMTP_USE_SSL", "").strip().lower() in ("1", "true", "yes")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_header
    msg["To"] = to_addr
    msg.set_content(body)

    try:
        port = int(os.environ.get("SMTP_PORT", "587"))  # ValueError if mistyped
        if use_ssl:
            server = smtplib.SMTP_SSL(host, port, timeout=20)
        else:
            server = smtplib.SMTP(host, port, timeout=20)
            server.starttls()
        with server:
            if username:
                server.login(username, password)
            server.send_message(msg)
    except (smtplib.SMTPException, OSError, ValueError) as e:
        print(f"SMTP send to {to_addr} failed: {e!r}", flush=True)
        raise EmailSendError(str(e)) from e

