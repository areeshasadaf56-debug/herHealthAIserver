"""/insights with the Groq client replaced by a fake (no network, no key)."""

import json
from types import SimpleNamespace

import pytest

import chat_api
from conftest import bearer

SUMMARY = {
    "days_covered": 90,
    "logged_days": 30,
    "cycle_lengths": [28, 40],
    "patterns": ["Headache: 5 of 6 logs in the luteal phase"],
}


def _fake(monkeypatch, content=None, raises=False):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if raises:
            raise RuntimeError("secret upstream detail")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(chat_api, "_get_client", lambda: client)
    return calls


@pytest.fixture
def premium_user(make_user, client):
    def _make():
        user = make_user()
        r = client.post("/premium/demo", json={"enabled": True}, headers=bearer(user["token"]))
        assert r.status_code == 200 and r.get_json()["premium"] is True
        return user

    return _make


def test_requires_auth(client):
    assert client.post("/insights", json={"summary": SUMMARY}).status_code == 401


def test_requires_summary(premium_user, client, monkeypatch):
    _fake(monkeypatch, "{}")
    user = premium_user()
    r = client.post("/insights", json={}, headers=bearer(user["token"]))
    assert r.status_code == 422


def test_returns_cleaned_insights(premium_user, client, monkeypatch):
    reply = {
        "headline": "Your headaches follow a rhythm",
        "insights": [
            {"title": "Headaches before your period", "body": "Most came in the luteal phase."},
            {"title": "", "body": "dropped: no title"},
        ],
        "see_doctor": True,
        "see_doctor_reason": "One cycle was 40 days.",
    }
    calls = _fake(monkeypatch, "```json\n" + json.dumps(reply) + "\n```")
    user = premium_user()
    r = client.post(
        "/insights", json={"summary": SUMMARY, "language": "ur"}, headers=bearer(user["token"])
    )
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert len(body["insights"]) == 1
    assert body["see_doctor"] is True
    assert "Urdu" in calls[0]["messages"][0]["content"]
    assert "Headache" in calls[0]["messages"][1]["content"]


def test_upstream_error_is_not_leaked(premium_user, client, monkeypatch):
    _fake(monkeypatch, raises=True)
    user = premium_user()
    r = client.post("/insights", json={"summary": SUMMARY}, headers=bearer(user["token"]))
    assert r.status_code == 502
    assert "secret" not in r.get_json()["detail"]


def test_unusable_reply_is_502(premium_user, client, monkeypatch):
    _fake(monkeypatch, "sorry, no json")
    user = premium_user()
    r = client.post("/insights", json={"summary": SUMMARY}, headers=bearer(user["token"]))
    assert r.status_code == 502


def test_chat_upstream_error_is_not_leaked(make_user, client, monkeypatch):
    _fake(monkeypatch, raises=True)
    user = make_user()
    r = client.post("/chat", json={"message": "hi"}, headers=bearer(user["token"]))
    assert r.status_code == 502
    assert "secret" not in r.get_json()["detail"]
