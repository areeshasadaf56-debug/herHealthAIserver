"""Premium flag, demo switch, payment seam and the server-side gates."""

from types import SimpleNamespace

import pytest

import chat_api
import premium
from conftest import bearer
from test_chat import fake_groq  # noqa: F401  (fixture)

SUMMARY = {"days_covered": 90, "logged_days": 30, "patterns": []}


@pytest.fixture
def fake_ai(monkeypatch):
    def create(**kwargs):
        content = '{"headline": "Hi", "insights": [{"title": "T", "body": "B"}]}'
        message = SimpleNamespace(content=content, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(chat_api, "_get_client", lambda: client)


@pytest.fixture
def demo_on(monkeypatch):
    monkeypatch.setenv("PREMIUM_DEMO_ENABLED", "1")


def test_status_requires_auth(client):
    assert client.get("/premium").status_code == 401


def test_new_account_is_free(make_user, client):
    user = make_user()
    body = client.get("/premium", headers=bearer(user["token"])).get_json()
    assert body["premium"] is False
    assert body["free_chat_per_day"] == premium.free_chat_per_day()
    assert body["payments_live"] is False


def test_demo_switch_on_and_off(make_user, client, demo_on):
    user = make_user()
    h = bearer(user["token"])
    body = client.post("/premium/demo", json={"enabled": True, "plan": "yearly"}, headers=h).get_json()
    assert body["premium"] is True and body["plan"] == "yearly" and body["source"] == "demo"
    assert client.get("/premium", headers=h).get_json()["premium"] is True
    body = client.post("/premium/demo", json={"enabled": False}, headers=h).get_json()
    assert body["premium"] is False


def test_demo_switch_is_off_by_default(make_user, client):
    user = make_user()
    h = bearer(user["token"])
    r = client.post("/premium/demo", json={"enabled": True}, headers=h)
    assert r.status_code == 403
    body = client.get("/premium", headers=h).get_json()
    assert body["premium"] is False
    assert body["demo_available"] is False


def test_turning_demo_off_ends_demo_premium_only(make_user, client, monkeypatch):
    demo, paid = make_user(email="demo@example.com"), make_user(email="paid@example.com")
    premium.grant(demo["user_id"], "yearly", "demo")
    premium.grant(paid["user_id"], "yearly", "google_play")
    assert client.get("/premium", headers=bearer(demo["token"])).get_json()["premium"] is False
    r = client.post("/insights", json={"summary": SUMMARY}, headers=bearer(demo["token"]))
    assert r.status_code == 402
    assert client.get("/premium", headers=bearer(paid["token"])).get_json()["premium"] is True
    monkeypatch.setenv("PREMIUM_DEMO_ENABLED", "1")
    assert client.get("/premium", headers=bearer(demo["token"])).get_json()["premium"] is True


def test_purchase_verification_not_live_yet(make_user, client):
    user = make_user()
    r = client.post(
        "/premium/verify_purchase",
        json={"platform": "google_play", "product_id": "x", "purchase_token": "y"},
        headers=bearer(user["token"]),
    )
    assert r.status_code == 501
    assert client.get("/premium", headers=bearer(user["token"])).get_json()["premium"] is False


def test_insights_are_premium_only(make_user, client, fake_ai, demo_on):
    user = make_user()
    h = bearer(user["token"])
    r = client.post("/insights", json={"summary": SUMMARY}, headers=h)
    assert r.status_code == 402
    assert r.get_json()["code"] == "premium_required"
    client.post("/premium/demo", json={"enabled": True}, headers=h)
    assert client.post("/insights", json={"summary": SUMMARY}, headers=h).status_code == 200


def test_free_chat_daily_limit(make_user, client, fake_ai, demo_on, monkeypatch):
    monkeypatch.setenv("FREE_CHAT_PER_DAY", "2")
    user = make_user()
    h = bearer(user["token"])
    for _ in range(2):
        assert client.post("/chat", json={"message": "hi"}, headers=h).status_code == 200
    r = client.post("/chat", json={"message": "hi"}, headers=h)
    assert r.status_code == 429
    assert r.get_json()["code"] == "chat_limit"
    # A crisis message always gets through.
    r = client.post("/chat", json={"message": "I want to hurt myself"}, headers=h)
    assert r.status_code == 200
    # Premium lifts the limit.
    client.post("/premium/demo", json={"enabled": True}, headers=h)
    assert client.post("/chat", json={"message": "hi"}, headers=h).status_code == 200


@pytest.mark.parametrize("language, words", [("en", "real person"), ("ur", "ہیلپ لائن")])
def test_crisis_words_cannot_use_up_the_ai_quota(
    make_user, client, fake_groq, monkeypatch, language, words  # noqa: F811
):
    monkeypatch.setenv("FREE_CHAT_PER_DAY", "1")
    monkeypatch.setenv("CRISIS_CHAT_EXTRA_PER_DAY", "2")
    user = make_user()
    h = bearer(user["token"])
    message = {"message": "I feel suicidal", "language": language}
    replies = [client.post("/chat", json=message, headers=h) for _ in range(6)]
    # Every message is answered, but only 1 + 2 of them by the AI.
    assert [r.status_code for r in replies] == [200] * 6
    assert len(fake_groq.calls) == 3
    support = replies[-1].get_json()
    assert support["crisis_concern"] is True
    assert "0311 7786264" in support["reply"] and words in support["reply"]
    # The app recognises this wording and keeps it out of later history.
    assert "befrienders worldwide" in support["reply"].lower()
    # Ordinary messages stay limited.
    assert client.post("/chat", json={"message": "hi"}, headers=h).status_code == 429


def test_expired_premium_is_free(make_user, client):
    user = make_user()
    premium.grant(user["user_id"], "monthly", "google_play")
    assert premium.is_premium(user["user_id"]) is True
    import sqlite3

    conn = sqlite3.connect(premium.DB_PATH)
    with conn:
        conn.execute("UPDATE premium SET expires_at = '2000-01-01T00:00:00+00:00'")
    conn.close()
    assert premium.is_premium(user["user_id"]) is False


def test_delete_account_removes_premium(make_user, client):
    user = make_user()
    h = bearer(user["token"])
    premium.grant(user["user_id"], "monthly", "google_play")
    assert client.delete("/account", headers=h).status_code == 200
    assert premium.status(user["user_id"])["premium"] is False
