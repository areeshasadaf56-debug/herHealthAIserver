"""The verification email's From header shows the app's name, not a bare
(possibly personal) Gmail address."""

import email_verification as ev


class _FakeSMTP:
    sent = []

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self):
        pass

    def login(self, *a):
        pass

    def send_message(self, msg):
        _FakeSMTP.sent.append(msg)


def _send(monkeypatch, **env):
    for name in ("SMTP_FROM", "SMTP_FROM_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_USERNAME", "saheli.app@gmail.com")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ev.smtplib, "SMTP", _FakeSMTP)
    _FakeSMTP.sent.clear()
    ev.send_code("person@example.com", "signup", "123456")
    return _FakeSMTP.sent[-1]


def test_from_shows_app_name_by_default(monkeypatch):
    msg = _send(monkeypatch)
    assert msg["From"] == "Wellness Saheli <saheli.app@gmail.com>"
    assert msg["To"] == "person@example.com"


def test_from_uses_smtp_from_address_and_custom_name(monkeypatch):
    msg = _send(monkeypatch, SMTP_FROM="no-reply@saheli.app", SMTP_FROM_NAME="Saheli Team")
    assert msg["From"] == "Saheli Team <no-reply@saheli.app>"


def test_from_keeps_display_name_given_in_smtp_from(monkeypatch):
    msg = _send(monkeypatch, SMTP_FROM="Saheli <no-reply@saheli.app>")
    assert msg["From"] == "Saheli <no-reply@saheli.app>"
