"""/chat with the Groq client replaced by a fake (no network, no key)."""

from types import SimpleNamespace

import pytest

import chat_api
from conftest import bearer


class _FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content="Thanks for sharing. How has your sleep been?", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def fake_groq(monkeypatch):
    completions = _FakeCompletions()
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(chat_api, "_get_client", lambda: fake_client)
    return completions


def test_chat_requires_auth(client):
    r = client.post("/chat", json={"message": "hi"})
    assert r.status_code == 401


def test_chat_requires_message(make_user, client, fake_groq):
    user = make_user()
    r = client.post("/chat", json={"message": "  "}, headers=bearer(user["token"]))
    assert r.status_code == 422


def test_chat_reply(make_user, client, fake_groq):
    user = make_user()
    r = client.post(
        "/chat",
        json={"message": "I've been stressed", "history": [], "language": "en"},
        headers=bearer(user["token"]),
    )
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["reply"]
    assert body["crisis_concern"] is False
    assert fake_groq.calls[0]["model"] == chat_api.MODEL_NAME


def test_chat_without_api_key_is_a_friendly_error(make_user, client):
    user = make_user()
    chat_api._client = None
    r = client.post("/chat", json={"message": "hi"}, headers=bearer(user["token"]))
    assert r.status_code == 503
    assert "GROQ_API_KEY" not in r.get_json()["detail"]
