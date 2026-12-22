"""QA audit: sign-in, session, privacy and upload security."""

import base64
import io
import sqlite3
import zipfile
from datetime import datetime, timedelta, timezone

import pytest

import auth_utils
import chat_api
import main_flask
from conftest import bearer


# --- BUG-S04: any text with "@" counted as an email address ---

@pytest.mark.parametrize("email", [
    "@", "a@", "@b.com", "a b@example.com", "a@b@example.com", "a@example",
    "a@example.com\nBcc: other@example.com", "x" * 300 + "@example.com",
])
def test_invalid_emails_are_refused(client, email):
    r = client.post("/signup", json={"name": "A", "email": email, "password": "secret123"})
    assert r.status_code == 422, r.status_code
    r = client.post("/verify_email/request", json={"email": email, "purpose": "reset"})
    assert r.status_code == 422, r.status_code


@pytest.mark.parametrize("email", [
    "ayesha@example.com", "a.b+tag@mail.example.co.uk", "o'neil@example.org",
])
def test_ordinary_emails_are_accepted(client, email):
    r = client.post("/signup", json={"name": "A", "email": email, "password": "secret123"})
    assert r.status_code == 200


# --- BUG-S05: names and passwords had no upper limit ---

@pytest.mark.parametrize("field", ["name", "password"])
def test_oversized_signup_fields_are_refused(client, field):
    body = {"name": "A", "email": "a@example.com", "password": "secret123"}
    body[field] = "x" * 100_000
    assert client.post("/signup", json=body).status_code == 422


# --- BUG-S06: an expired session kept working until midnight UTC ---

def test_a_session_ends_when_it_expires(client, make_user):
    user = make_user()
    now = datetime.now(timezone.utc)
    # Always the same UTC day as now, which is when the bug showed.
    expired = (now - timedelta(seconds=2)).isoformat()
    conn = sqlite3.connect(auth_utils.DB_PATH)
    with conn:
        conn.execute("UPDATE sessions SET expires_at = ?", (expired,))
    conn.close()
    assert auth_utils.verify_token(user["token"]) is None


# --- BUG-S07: many IP addresses could keep guessing one password ---

def test_password_guessing_is_limited_per_account_across_ips(client, make_user, monkeypatch):
    user = make_user()
    ips = iter(f"10.0.{i // 250}.{i % 250}" for i in range(1000))
    monkeypatch.setattr(main_flask, "client_ip", lambda: next(ips))
    codes = [
        client.post("/signin", json={"email": user["email"], "password": "wrong-pass"}).status_code
        for _ in range(40)
    ]
    assert codes[0] == 401
    assert codes[-1] == 429


# --- BUG-S08: an unknown email answered much faster than a wrong password ---

def test_signin_does_the_same_hash_work_for_unknown_emails(client, make_user, monkeypatch):
    user = make_user()
    calls = []
    real = main_flask.check_password_hash
    monkeypatch.setattr(
        main_flask, "check_password_hash", lambda *a: calls.append(1) or real(*a)
    )
    client.post("/signin", json={"email": user["email"], "password": "wrong-pass"})
    known = len(calls)
    client.post("/signin", json={"email": "nobody@example.com", "password": "wrong-pass"})
    assert len(calls) - known == known


# --- BUG-S09: a small Word file could unzip to fill the server's memory ---

def _docx_bomb(unzipped_mb):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", b" " * (unzipped_mb * 1024 * 1024))
    return base64.b64encode(buf.getvalue()).decode()


DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def test_a_docx_that_unzips_too_large_is_never_opened(monkeypatch):
    opened = []
    monkeypatch.setattr(chat_api.docx_lib, "Document", lambda f: opened.append(1))
    note, text = chat_api._extract_attachment_text(
        {"file_name": "x.docx", "mime_type": DOCX, "data_base64": _docx_bomb(120)}
    )
    assert not opened
    assert text is None and "too large" in note


def test_an_ordinary_docx_is_still_read():
    doc = chat_api.docx_lib.Document()
    doc.add_paragraph("Hello from the report")
    buf = io.BytesIO()
    doc.save(buf)
    _, text = chat_api._extract_attachment_text({
        "file_name": "x.docx", "mime_type": DOCX,
        "data_base64": base64.b64encode(buf.getvalue()).decode(),
    })
    assert "Hello from the report" in text


# --- BUG-S10: setup instructions were sent to app users ---

@pytest.mark.parametrize("path,body", [
    ("/chat", {"message": "hi"}), ("/insights", {"summary": {"logged_days": 3}}),
])
def test_missing_ai_key_does_not_leak_setup_details(client, make_user, monkeypatch, path, body):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(chat_api, "_client", None)
    monkeypatch.setenv("PREMIUM_DEMO_ENABLED", "1")
    headers = bearer(make_user()["token"])
    client.post("/premium/demo", json={"enabled": True}, headers=headers)
    r = client.post(path, json=body, headers=headers)
    assert r.status_code == 503
    text = r.get_data(as_text=True)
    assert "GROQ" not in text and "WSGI" not in text


# --- BUG-S11: NaN in a saved profile made it unreadable for the app ---

def test_profile_with_nan_is_refused(client, make_user):
    user = make_user()
    r = client.put(
        f"/profile/{user['user_id']}", data='{"weight": NaN}',
        content_type="application/json", headers=bearer(user["token"]),
    )
    assert r.status_code == 400


# --- Working protections that must stay ---

SQLI = ["' OR '1'='1", "a@example.com' --", "'; DROP TABLE accounts; --"]


@pytest.mark.parametrize("payload", SQLI)
def test_sql_injection_does_not_sign_in_or_damage_tables(client, make_user, payload):
    user = make_user()
    r = client.post("/signin", json={"email": payload, "password": payload})
    assert r.status_code in (401, 422)
    r = client.get(f"/profile/{payload}", headers=bearer(user["token"]))
    assert r.status_code in (403, 404)
    r = client.post("/signin", json={"email": user["email"], "password": user["password"]})
    assert r.status_code == 200


def test_every_private_route_refuses_missing_and_wrong_tokens(client):
    routes = [
        ("get", "/profile/abc"), ("put", "/profile/abc"), ("delete", "/profile/abc"),
        ("post", "/chat"), ("post", "/insights"), ("get", "/premium"),
        ("post", "/premium/demo"), ("post", "/premium/verify_purchase"),
        ("delete", "/account"),
    ]
    for method, path in routes:
        for headers in ({}, bearer("made-up"), {"Authorization": "Basic abc"}):
            r = getattr(client, method)(path, json={}, headers=headers)
            assert r.status_code == 401, (method, path)


def test_one_user_cannot_read_change_or_delete_anothers_profile(client, make_user):
    a, b = make_user("a@example.com"), make_user("b@example.com")
    path = f"/profile/{a['user_id']}"
    client.put(path, json={"note": "private"}, headers=bearer(a["token"]))
    for method in ("get", "put", "delete"):
        r = getattr(client, method)(path, json={}, headers=bearer(b["token"]))
        assert r.status_code == 403
    assert client.get(path, headers=bearer(a["token"])).get_json()["note"] == "private"


def test_passwords_and_tokens_are_never_stored_readable(client, make_user):
    user = make_user()
    raw = open(auth_utils.DB_PATH, "rb").read()
    assert user["password"].encode() not in raw
    assert user["token"].encode() not in raw


def test_logout_ends_the_session_and_only_that_one(client, make_user):
    user = make_user()
    body = {"email": user["email"], "password": user["password"]}
    second = client.post("/signin", json=body).get_json()["token"]
    client.post("/logout", headers=bearer(user["token"]))
    assert client.get("/premium", headers=bearer(user["token"])).status_code == 401
    assert client.get("/premium", headers=bearer(second)).status_code == 200
