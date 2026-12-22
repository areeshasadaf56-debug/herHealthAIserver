"""QA audit: Saheli chat behaviour, medical safety and the database."""

import json
import sqlite3
import threading
from types import SimpleNamespace as NS

import pytest

import auth_utils
import chat_api
import main_flask
import premium
from conftest import bearer


def _reply(text="", calls=()):
    tool_calls = [
        NS(id=f"c{i}", function=NS(name="record_checkin_insights", arguments=a))
        for i, a in enumerate(calls)
    ]
    return NS(choices=[NS(message=NS(content=text, tool_calls=tool_calls or None))])


@pytest.fixture
def ai(monkeypatch):
    """A stand-in AI: queue replies in ai.replies, read requests in ai.sent."""
    state = NS(replies=[], sent=[])

    def create(**kwargs):
        state.sent.append(kwargs)
        item = state.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    fake = NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(chat_api, "_get_client", lambda: fake)
    return state


@pytest.fixture
def ask(client, make_user):
    headers = bearer(make_user()["token"])
    return lambda message="hello", **extra: client.post(
        "/chat", json={"message": message, **extra}, headers=headers
    )


# --- BUG-S12: a later AI note could switch the crisis warning back off ---

def test_crisis_flag_survives_a_second_tool_call(ask, ai):
    ai.replies = [_reply("I'm here.", ['{"crisis_concern": true}', '{"lifestyle": {"regular_exercise": true}}'])]
    body = ask("I feel unsafe at home").get_json()
    assert body["crisis_concern"] is True
    assert body["profile_updates"] == {"lifestyle": {"regular_exercise": True}}


# --- BUG-S13: her own crisis words were ignored if the AI missed them ---

@pytest.mark.parametrize("text", ["I want to die", "میں خودکشی کرنا چاہتی ہوں"])
def test_crisis_words_always_raise_the_flag(ask, ai, text):
    ai.replies = [_reply("Tell me more.")]
    assert ask(text).get_json()["crisis_concern"] is True


# --- BUG-S14: common crisis wording (and phone apostrophes) went unnoticed ---

@pytest.mark.parametrize("text", [
    "I don\u2019t want to live", "thinking of killing myself", "I want to end it all",
    "there is no reason to live", "everyone is better off without me",
    "I keep harming myself", "میں مرنا چاہتی ہوں", "میں اپنی جان لینا چاہتی ہوں",
])
def test_crisis_wording_is_recognised(text):
    assert premium.looks_like_crisis(text)


@pytest.mark.parametrize("text", [
    "My cramps are killing me", "I want to live healthier", "How do I end a period early?",
    "میں صحت مند رہنا چاہتی ہوں",
])
def test_ordinary_messages_are_not_a_crisis(text):
    assert not premium.looks_like_crisis(text)


# --- BUG-S15: unusual AI replies crashed the chat or gave an empty bubble ---

@pytest.mark.parametrize("arguments", ["[1, 2]", '"text"', "null", "5", "not json"])
def test_odd_tool_arguments_do_not_crash(ask, ai, arguments):
    ai.replies = [_reply("Hello", [arguments])]
    r = ask()
    assert r.status_code == 200
    assert r.get_json()["reply"] == "Hello"
    assert r.get_json()["profile_updates"] is None


def test_an_answer_without_choices_is_a_friendly_error(ask, ai):
    ai.replies = [NS(choices=[])]
    assert ask().status_code == 502


@pytest.mark.parametrize("replies", [
    [_reply("")], [_reply("", ["{}"]), _reply("")], [_reply(None)],
])
def test_the_reply_is_never_blank(ask, ai, replies):
    ai.replies = list(replies)
    r = ask()
    assert r.status_code == 200
    assert r.get_json()["reply"].strip()


def test_unknown_suggested_tab_is_dropped(ask, ai):
    ai.replies = [_reply("Hi", ['{"suggested_tab": "surgery", "suggested_tab_reason": "x"}'])]
    assert ask().get_json()["suggested_tab"] is None


# --- BUG-S16: "AI can read my diary" did nothing ---

DIARY = {"recent_diary_entries": [
    {"date": "2026-12-01T10:00:00", "mood": "Tired", "symptom_tags": ["Cramps"], "text": "Long day at the clinic"},
]}


def _prompt(ai):
    return json.dumps(ai.sent[0]["messages"], ensure_ascii=False)


def test_shared_diary_entries_reach_the_ai(ask, ai):
    ai.replies = [_reply("Hi")]
    ask(profile_context=DIARY)
    assert "Long day at the clinic" in _prompt(ai)
    assert "Cramps" in _prompt(ai)


def test_other_health_details_are_not_passed_on(ask, ai):
    ai.replies = [_reply("Hi")]
    ask(profile_context={"mental_health": {"notes": "PRIVATE-NOTE"}, "demographics": {"age_yrs": 24}})
    assert "PRIVATE-NOTE" not in _prompt(ai)


@pytest.mark.parametrize("context", [5, "x", [1], {"recent_diary_entries": "x"}, {"recent_diary_entries": [1, None]}])
def test_malformed_context_is_ignored(ask, ai, context):
    ai.replies = [_reply("Hi")]
    assert ask(profile_context=context).status_code == 200


def test_diary_context_is_size_limited(ask, ai):
    ai.replies = [_reply("Hi")]
    ask(profile_context={"recent_diary_entries": [{"text": "z" * 50_000}] * 50})
    assert len(_prompt(ai)) < 20_000


# --- Medical safety wording the AI is always given ---

def test_the_ai_is_told_about_urgent_symptoms_and_not_to_diagnose(ask, ai):
    """BUG-S17: nothing told the AI what to do about urgent physical symptoms."""
    ai.replies = [_reply("Hi")]
    ask()
    system = ai.sent[0]["messages"][0]["content"].lower()
    assert "not a doctor" in system and "never diagnose" in system
    assert "emergency" in system and "chest pain" in system


@pytest.mark.parametrize("arguments,expected", [('{"medical_emergency_concern": true}', True), ("{}", False)])
def test_urgent_symptom_flag_reaches_the_app(ask, ai, arguments, expected):
    ai.replies = [_reply("Please get help now.", [arguments])]
    assert ask("heavy bleeding and fainting").get_json()["medical_emergency_concern"] is expected


# --- AI failures ---

@pytest.mark.parametrize("error", [TimeoutError("slow"), ConnectionError("down"), ValueError("bad")])
def test_ai_failure_is_friendly_and_not_counted(ask, ai, client, error):
    ai.replies = [error]
    r = ask()
    assert r.status_code == 502
    assert type(error).__name__ not in r.get_data(as_text=True)
    conn = sqlite3.connect(auth_utils.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM chat_usage").fetchone()[0] == 0
    conn.close()


def test_the_ai_client_gives_up_before_the_app_does(monkeypatch):
    """BUG-S18: the AI library waits 60s and retries; the app gives up at 30s."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(chat_api, "_client", None)
    client = chat_api._get_client()
    monkeypatch.setattr(chat_api, "_client", None)
    assert float(client.timeout) * (client.max_retries + 1) < 30


# --- Database ---

def test_lookups_by_user_id_use_an_index():
    """BUG-S19: deleting an account or its sessions scanned whole tables."""
    conn = sqlite3.connect(auth_utils.DB_PATH)
    for sql in (
        "SELECT email FROM accounts WHERE user_id = 'x'",
        "DELETE FROM sessions WHERE account_user_id = 'x'",
    ):
        plan = " ".join(str(r) for r in conn.execute("EXPLAIN QUERY PLAN " + sql))
        assert "USING" in plan and "INDEX" in plan, plan
    conn.close()


def test_two_signups_at_once_do_not_crash(client):
    """BUG-S20: the loser of the race got a server error."""
    codes = []

    def go():
        c = main_flask.app.test_client()
        codes.append(c.post("/signup", json={
            "name": "A", "email": "race@example.com", "password": "secret123",
        }).status_code)

    threads = [threading.Thread(target=go) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(codes) == 5 and all(c < 500 for c in codes), codes
    conn = sqlite3.connect(auth_utils.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 1
    conn.close()


def test_profile_create_read_update_delete(client, make_user):
    user = make_user()
    path, headers = f"/profile/{user['user_id']}", bearer(user["token"])
    assert client.get(path, headers=headers).status_code == 404
    client.put(path, json={"note": "ایک"}, headers=headers)
    assert client.get(path, headers=headers).get_json()["note"] == "ایک"
    client.put(path, json={"note": "two"}, headers=headers)
    assert client.get(path, headers=headers).get_json()["note"] == "two"
    assert client.delete(path, headers=headers).status_code == 200
    assert client.get(path, headers=headers).status_code == 404
