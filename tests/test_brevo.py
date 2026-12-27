"""Codes are emailed through Brevo's API when BREVO_API_KEY is set."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import email_verification as ev


@pytest.fixture
def brevo(monkeypatch):
    """A local stand-in for Brevo that records what it is sent."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        status = 201

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append((self.headers["api-key"], json.loads(body)))
            self.send_response(Handler.status)
            self.end_headers()
            self.wfile.write(b'{"code":"unauthorized","message":"Key not found"}')

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(ev, "BREVO_URL", f"http://127.0.0.1:{server.server_port}/v3/smtp/email")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("BREVO_API_KEY", "test-key")
    monkeypatch.setenv("EMAIL_FROM", "codes@example.com")
    Handler.calls = calls
    yield Handler
    server.shutdown()
    server.server_close()


def request_code(client):
    client.post("/signup", json={"name": "A", "email": "a@example.com", "password": "secret123"})
    return client.post("/verify_email/request", json={"email": "a@example.com", "purpose": "signup"})


def test_code_is_sent_by_brevo_and_works(client, brevo, monkeypatch):
    # Brevo wins even while the old Gmail settings are still there.
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")
    r = request_code(client)
    assert r.status_code == 200
    assert "dev_code" not in r.get_json()
    [(key, mail)] = brevo.calls
    assert key == "test-key"
    assert mail["sender"] == {"name": "Wellness Saheli", "email": "codes@example.com"}
    assert mail["to"] == [{"email": "a@example.com"}]
    code = mail["textContent"].split("code is: ")[1][:6]
    r = client.post("/verify_email/confirm", json={
        "email": "a@example.com", "purpose": "signup", "code": code})
    assert r.status_code == 200


def test_brevo_refusing_gives_a_clear_error_and_logs_the_reason(client, brevo, capfd):
    brevo.status = 401
    r = request_code(client)
    assert r.status_code == 502
    out = capfd.readouterr().out
    assert "HTTP 401" in out and "Key not found" in out
    assert "test-key" not in out


def test_brevo_unreachable(client, brevo, monkeypatch):
    monkeypatch.setattr(ev, "BREVO_URL", "http://127.0.0.1:1/")
    assert request_code(client).status_code == 502


def test_missing_sender_address_is_explained_in_the_log(client, brevo, monkeypatch, capfd):
    monkeypatch.delenv("EMAIL_FROM")
    assert request_code(client).status_code == 502
    assert "EMAIL_FROM" in capfd.readouterr().out
    assert brevo.calls == []


@pytest.mark.parametrize("settings, expected", [
    ({"BREVO_API_KEY": "k", "EMAIL_FROM": "a@example.com", "SMTP_HOST": "h"}, "brevo"),
    ({"BREVO_API_KEY": "k", "SMTP_HOST": "h"}, "error"),
    ({"SMTP_HOST": "h", "AUTH_DEV_MODE": "1"}, "smtp"),
    ({"AUTH_DEV_MODE": "1"}, "dev"),
    ({}, "off"),
])
def test_health_check_names_the_email_service(client, monkeypatch, settings, expected):
    for name in ("BREVO_API_KEY", "EMAIL_FROM", "SMTP_HOST", "AUTH_DEV_MODE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    assert client.get("/").get_json()["email_service"] == expected
