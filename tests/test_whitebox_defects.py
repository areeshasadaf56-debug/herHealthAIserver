"""White box testing: faults found by reading the code path by path.

The WB ids match QA_Documentation/White_Box_Test_Report.md.
"""

import http.client
import json
import smtplib
import urllib.request

import pytest

import chat_api
import email_verification as ev
import insights_api
import premium
from conftest import bearer

HERS = {"name": "Her", "email": "her@example.com", "password": "her-password"}
THEIRS = {"name": "X", "email": "her@example.com", "password": "their-password"}


def _signin(client, account):
    return client.post(
        "/signin", json={"email": account["email"], "password": account["password"]}
    ).status_code


def _code(client):
    r = client.post("/verify_email/request", json={"email": HERS["email"], "purpose": "signup"})
    return r.get_json()["dev_code"]


def _confirm(client, code, **extra):
    return client.post(
        "/verify_email/confirm",
        json={"email": HERS["email"], "purpose": "signup", "code": code, **extra},
    )


# --- WB-S01: someone else's password could end up on her new account ---

def test_a_second_signup_cannot_plant_a_password(client):
    client.post("/signup", json=HERS)
    code = _code(client)
    client.post("/signup", json=THEIRS)  # before she has typed the code

    assert _confirm(client, code, password=HERS["password"]).status_code == 200
    assert _signin(client, THEIRS) == 401
    assert _signin(client, HERS) == 200


def test_without_her_password_a_replaced_one_stops_working(client):
    """Older apps, and an app restarted half way, don't send the password."""
    client.post("/signup", json=HERS)
    client.post("/signup", json=THEIRS)
    r = _confirm(client, _code(client))

    assert r.status_code == 200 and r.get_json()["token"]
    assert _signin(client, THEIRS) == 401


def test_signing_up_twice_with_the_same_password_keeps_it(client):
    client.post("/signup", json=HERS)
    client.post("/signup", json=HERS)
    assert _confirm(client, _code(client)).status_code == 200
    assert _signin(client, HERS) == 200


def test_resetting_the_password_after_a_replaced_signup(client):
    client.post("/signup", json=HERS)
    client.post("/signup", json=THEIRS)
    _confirm(client, _code(client))
    r = client.post("/verify_email/request", json={"email": HERS["email"], "purpose": "reset"})
    r = client.post("/reset_password", json={
        "email": HERS["email"], "code": r.get_json()["dev_code"], "new_password": "her-password",
    })
    assert r.status_code == 200
    assert _signin(client, HERS) == 200


@pytest.mark.parametrize("password", ["short", "x" * 201, 12345678])
def test_a_bad_password_does_not_use_up_the_code(client, password):
    client.post("/signup", json=HERS)
    code = _code(client)
    assert _confirm(client, code, password=password).status_code == 422
    assert _confirm(client, code, password=HERS["password"]).status_code == 200


# --- WB-S02: ratings milder than the strictest WHO sub-group ---
# WHO Medical Eligibility Criteria, 5th edition (2015).

@pytest.mark.parametrize("condition,method,expected", [
    ("smoking_35_plus", "Combined hormonal contraceptives", 4),  # 15+ cigarettes a day
    ("postpartum_non_breastfeeding", "Combined hormonal contraceptives", 4),  # other clot risks
    ("postpartum_non_breastfeeding", "Copper intrauterine device", 3),  # 48 hours to 4 weeks
    ("postpartum_non_breastfeeding", "Levonorgestrel IUD", 3),
    ("breastfeeding_lt6weeks", "Copper intrauterine device", 3),
    ("breastfeeding_lt6weeks", "Levonorgestrel IUD", 3),
    ("migraine_no_aura", "Combined hormonal contraceptives", 3),  # age 35 or older
])
def test_ratings_use_the_strictest_sub_group(client, condition, method, expected):
    r = client.post("/eligibility", json={"condition_ids": [condition]})
    assert {m["method_label"]: m["category"] for m in r.get_json()}[method] == expected


# --- WB-S03: crisis wording the app knows but the server missed ---

@pytest.mark.parametrize("text", [
    # Every phrase in the app's lib/services/safety_filter.dart.
    "kill myself", "killing myself", "end my life", "end it all", "suicide", "suicidal",
    "self harm", "hurt myself", "harming myself", "want to die", "don't want to live",
    "dont want to live", "no reason to live", "better off without me",
    "khudkushi", "khud kushi", "marna chahti", "marna chahta",
    "jeena nahi chahti", "jeena nahi chahta",
    "خودکشی", "خود کشی", "خود\u200cکشی", "خود کو نقصان", "مرنا چاہت", "جینا نہیں چاہت",
    "اپنی جان لین", "زندگی ختم کر",
])
def test_the_server_knows_every_crisis_phrase_the_app_knows(text):
    assert premium.looks_like_crisis(text)


# --- WB-S04 / WB-S05: AI answers of an unexpected type ---

@pytest.mark.parametrize("insights", [5, True, 1.5, "text", {"title": "a"}])
def test_insights_of_the_wrong_type_are_refused_not_a_crash(insights):
    assert insights_api._parse(json.dumps({"headline": "h", "insights": insights})) is None


@pytest.mark.parametrize("value,expected", [
    (True, True), ("true", True), ("True", True), (1, True),
    (False, False), ("false", False), ("no", False), ("", False), (0, False), (None, False),
])
def test_yes_no_flags_from_the_ai(value, expected):
    parsed = insights_api._parse(json.dumps(
        {"insights": [{"title": "t", "body": "b"}], "see_doctor": value}
    ))
    assert parsed["see_doctor"] is expected

    call = type("Call", (), {"function": type("F", (), {
        "name": "record_checkin_insights",
        "arguments": json.dumps({"crisis_concern": value, "medical_emergency_concern": value}),
    })})
    result = chat_api._read_tool_calls([call])
    assert result["crisis_concern"] is expected
    assert result["medical_emergency_concern"] is expected


# --- WB-S06: a plan that isn't text crashed the demo switch ---

@pytest.mark.parametrize("plan", [[], {}, 7, None, "weekly"])
def test_demo_with_a_bad_plan_uses_monthly(client, make_user, monkeypatch, plan):
    monkeypatch.setenv("PREMIUM_DEMO_ENABLED", "1")
    r = client.post(
        "/premium/demo", json={"enabled": True, "plan": plan}, headers=bearer(make_user()["token"])
    )
    assert r.status_code == 200
    assert r.get_json()["plan"] == "monthly"


# --- WB-S07: half an emoji (a lone surrogate) crashed the database call ---

HALF_EMOJI = "\ud83d"


@pytest.mark.parametrize("path,body", [
    ("/signup", {"name": "A" + HALF_EMOJI, "email": "a@example.com", "password": "secret123"}),
    ("/signup", {"name": "A", "email": f"a{HALF_EMOJI}@example.com", "password": "secret123"}),
    ("/signup", {"name": "A", "email": "a@example.com", "password": "secret123" + HALF_EMOJI}),
    ("/signin", {"email": f"a{HALF_EMOJI}@example.com", "password": "secret123"}),
    ("/signin", {"email": "a@example.com", "password": HALF_EMOJI}),
    ("/verify_email/request", {"email": f"a{HALF_EMOJI}@example.com", "purpose": "reset"}),
    ("/verify_email/confirm", {"email": f"a{HALF_EMOJI}@example.com", "purpose": "reset", "code": "1"}),
    ("/verify_email/confirm", {"email": "a@example.com", "purpose": "reset", "code": HALF_EMOJI}),
    ("/reset_password", {"email": "a@example.com", "code": HALF_EMOJI, "new_password": "secret123"}),
])
def test_half_an_emoji_is_a_normal_error(client, monkeypatch, path, body):
    monkeypatch.setitem(client.application.config, "TESTING", False)
    r = client.post(path, json=body)
    assert 400 <= r.status_code < 500, r.get_json()


# --- WB-S08: some email failures became a server error ---

@pytest.fixture
def pending(client):
    client.post("/signup", json=HERS)
    client.application.config["TESTING"] = False
    return lambda: client.post(
        "/verify_email/request", json={"email": HERS["email"], "purpose": "signup"}
    )


def test_a_garbled_answer_from_brevo_is_a_send_failure(pending, monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", "k")
    monkeypatch.setenv("EMAIL_FROM", "app@example.com")

    def garbled(*_args, **_kwargs):
        raise http.client.BadStatusLine("???")

    monkeypatch.setattr(urllib.request, "urlopen", garbled)
    assert pending().status_code == 502


def test_a_mistyped_smtp_port_is_a_send_failure(pending, monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setattr(smtplib, "SMTP", lambda *a, **k: pytest.fail("must not reach the network"))
    monkeypatch.setenv("SMTP_PORT", "five")
    r = pending()
    assert r.status_code == 502
    assert not ev.check_code(HERS["email"], "signup", "000000", consume=False)
