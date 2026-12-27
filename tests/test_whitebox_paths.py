"""White box testing: each branch and boundary the other tests don't reach.

Written against the code, not the requirements. How the paths were chosen
is in QA_Documentation/White_Box_Test_Report.md.
"""

import base64
import io
import json
import sqlite3
from types import SimpleNamespace as NS

import pytest

import auth_utils
import chat_api
import db_backup
import email_verification as ev
import health_profile_api as hp
import insights_api
import main_flask
import premium
from conftest import bearer


# --- Every route answers a browser's preflight without a session ---

@pytest.mark.parametrize("path", sorted(
    {r.rule for r in main_flask.app.url_map.iter_rules() if "POST" in r.methods}
    | {"/account", "/premium"}
))
def test_preflight(client, path):
    r = client.options(path)
    assert r.status_code == 204 and r.data == b""
    assert r.headers["Access-Control-Allow-Origin"] == "*"


# --- Boundary values: each limit, on it and one past it ---

@pytest.mark.parametrize("name,password,status", [
    ("n" * 100, "secret123", 200), ("n" * 101, "secret123", 422),
    ("n", "1234567", 422), ("n", "12345678", 200),
    ("n", "p" * 200, 200), ("n", "p" * 201, 422),
])
def test_signup_limits(client, name, password, status):
    r = client.post("/signup", json={"name": name, "email": "a@example.com", "password": password})
    assert r.status_code == status


@pytest.mark.parametrize("length,valid", [(254, True), (255, False)])
def test_email_length_limit(length, valid):
    assert main_flask.is_valid_email("a" * (length - len("@example.com")) + "@example.com") is valid


@pytest.mark.parametrize("new_password,status", [
    ("", 422), ("1234567", 422), ("12345678", 200), ("p" * 200, 200), ("p" * 201, 422),
])
def test_reset_password_limits(client, make_user, new_password, status):
    email = make_user()["email"]
    code = client.post(
        "/verify_email/request", json={"email": email, "purpose": "reset"}
    ).get_json()["dev_code"]
    r = client.post(
        "/reset_password", json={"email": email, "code": code, "new_password": new_password}
    )
    assert r.status_code == status


@pytest.mark.parametrize("value,ok", [(20, True), (21, True), (45, True), (46, False)])
def test_cycle_length_limits(value, ok):
    body = {"cycle_length": {"value": value, "at": 1}}
    if ok and value >= 21:
        assert hp._clean_cycle(body)["cycle_length"]["value"] == value
    else:
        with pytest.raises(hp._BadCycleData):
            hp._clean_cycle(body)


@pytest.mark.parametrize("day,ok", [
    ("1949-12-31", False), ("1950-01-01", True), ("2024-02-29", True), ("2025-02-29", False),
    ("2025-13-01", False), ("2025-1-1", False), ("9999-01-01", False), ("", False),
])
def test_period_date_limits(day, ok):
    assert hp._storable_date(day) is ok


def test_too_many_period_dates(client, make_user, monkeypatch):
    monkeypatch.setattr(hp, "MAX_CYCLE_STARTS", 2)
    headers = bearer(make_user()["token"])

    def save(*days):
        starts = {d: {"on": True, "at": 1} for d in days}
        return client.put("/cycle", json={"starts": starts}, headers=headers).status_code

    assert save("2026-01-01", "2026-02-01") == 200
    assert save("2026-03-01") == 413  # the limit counts the stored dates too
    assert len(client.get("/cycle", headers=headers).get_json()["starts"]) == 2


@pytest.mark.parametrize("extra,status", [(0, 200), (1, 413)])
def test_profile_size_limit(client, make_user, extra, status):
    user = make_user()
    empty = len(json.dumps({"n": "", "user_id": user["user_id"]}))
    body = {"n": "x" * (hp.MAX_PROFILE_BYTES - empty + extra)}
    r = client.put(f"/profile/{user['user_id']}", json=body, headers=bearer(user["token"]))
    assert r.status_code == status


# --- Who gets an answer from the AI: every combination ---

@pytest.mark.parametrize("paid,used,crisis,expected", [
    (True, 99, False, "ai"), (True, 99, True, "ai"),
    (False, 1, False, "ai"), (False, 1, True, "ai"),
    (False, 2, False, "limit"), (False, 2, True, "ai"),
    (False, 4, False, "limit"), (False, 4, True, "ai"),
    (False, 5, False, "limit"), (False, 5, True, "support"),
])
def test_chat_access_decision_table(monkeypatch, paid, used, crisis, expected):
    monkeypatch.setenv("FREE_CHAT_PER_DAY", "2")
    monkeypatch.setenv("CRISIS_CHAT_EXTRA_PER_DAY", "3")
    monkeypatch.setattr(premium, "is_premium", lambda _u: paid)
    monkeypatch.setattr(premium, "chats_used_today", lambda _u: used)
    assert premium.chat_access("u", "I want to die" if crisis else "hello") == expected


@pytest.mark.parametrize("name,read,default", [
    ("FREE_CHAT_PER_DAY", premium.free_chat_per_day, 15),
    ("CRISIS_CHAT_EXTRA_PER_DAY", premium.crisis_chat_extra_per_day, 10),
])
def test_allowance_settings(monkeypatch, name, read, default):
    for value, expected in (("abc", default), ("-1", 0), ("0", 0), ("7", 7)):
        monkeypatch.setenv(name, value)
        assert read() == expected
    monkeypatch.delenv(name)
    assert read() == default


@pytest.mark.parametrize("days,active", [(-1, False), (1, True), (None, True)])
def test_premium_ends_on_its_date(make_user, days, active):
    from datetime import timedelta
    user_id = make_user()["user_id"]
    premium.grant(user_id, "yearly", "stripe")
    ends = None if days is None else (premium._now() + timedelta(days=days)).isoformat()
    conn = premium._conn()
    with conn:
        conn.execute("UPDATE premium SET expires_at = ? WHERE user_id = ?", (ends, user_id))
    conn.close()
    status = premium.status(user_id)
    assert status["premium"] is active
    assert status["plan"] == ("yearly" if active else None)


def test_paying_is_refused_until_payments_exist(client, make_user):
    r = client.post("/premium/verify_purchase", json={}, headers=bearer(make_user()["token"]))
    assert (r.status_code, r.get_json()["code"]) == (501, "payments_not_live")


# --- Rate limiter: the window, and forgetting old visitors ---

def test_rate_limit_window(monkeypatch):
    clock = NS(now=1000.0)
    monkeypatch.setattr(auth_utils.time, "time", lambda: clock.now)
    for _ in range(2):
        auth_utils.check_rate_limit("k", 2, 60)
    with pytest.raises(auth_utils.RateLimitError):
        auth_utils.check_rate_limit("k", 2, 60)
    clock.now += 60  # exactly the window: still counted
    with pytest.raises(auth_utils.RateLimitError):
        auth_utils.check_rate_limit("k", 2, 60)
    clock.now += 0.1
    auth_utils.check_rate_limit("k", 2, 60)


def test_old_rate_limit_entries_are_dropped(monkeypatch):
    clock = NS(now=10_000.0)
    monkeypatch.setattr(auth_utils.time, "time", lambda: clock.now)
    for key, age in (("old", 3601), ("recent", 3599)):
        clock.now = 10_000.0 - age
        auth_utils.check_rate_limit(key, 5, 60)
    clock.now = 10_000.0
    auth_utils.check_rate_limit("new", 5, 60)
    conn = auth_utils._get_connection()
    left = {r["key_hash"] for r in conn.execute("SELECT key_hash FROM rate_limits")}
    conn.close()
    assert left == {auth_utils._hash_token("recent"), auth_utils._hash_token("new")}


@pytest.mark.parametrize("path,body,limit", [
    ("/signup", {}, 5),
    ("/verify_email/request", {"email": "a@example.com", "purpose": "reset"}, 5),
    ("/verify_email/confirm", {"email": "a@example.com", "purpose": "reset", "code": "1"}, 30),
    ("/reset_password", {"email": "a@example.com"}, 10),
    ("/predict", {}, 60),
])
def test_each_route_stops_at_its_limit(client, path, body, limit):
    codes = [client.post(path, json=body).status_code for _ in range(limit + 1)]
    assert 429 not in codes[:limit]
    assert codes[limit] == 429


@pytest.mark.parametrize("header,sent,expected", [
    ("X-Real-IP", {"X-Real-IP": "1.2.3.4"}, "1.2.3.4"),
    ("X-Forwarded-For", {"X-Forwarded-For": "9.9.9.9, 1.2.3.4"}, "1.2.3.4"),
    ("X-Real-IP", {}, "127.0.0.1"),
    ("", {"X-Real-IP": "1.2.3.4"}, "127.0.0.1"),
])
def test_client_address(monkeypatch, header, sent, expected):
    monkeypatch.setenv("TRUSTED_IP_HEADER", header)
    with main_flask.app.test_request_context(
        headers=sent, environ_base={"REMOTE_ADDR": "127.0.0.1"}
    ):
        assert auth_utils.client_ip() == expected


# --- Accounts ---

def test_missing_fields_and_missing_accounts(client):
    post = client.post
    assert post("/verify_email/confirm", json={}).status_code == 422
    assert post("/reset_password", json={"new_password": "secret123"}).status_code == 422
    assert post("/logout").status_code == 200  # no session: still fine


@pytest.mark.parametrize("purpose", ["signup", "reset"])
def test_a_code_whose_account_is_gone(client, purpose):
    code = ev.create_code("gone@example.com", purpose)
    if purpose == "signup":
        r = client.post("/verify_email/confirm", json={
            "email": "gone@example.com", "purpose": "signup", "code": code})
    else:
        r = client.post("/reset_password", json={
            "email": "gone@example.com", "code": code, "new_password": "secret123"})
    assert r.status_code == 400


def test_no_email_service(client, monkeypatch):
    monkeypatch.delenv("AUTH_DEV_MODE")
    r = client.post("/verify_email/request", json={"email": "a@example.com", "purpose": "reset"})
    assert r.status_code == 503
    with pytest.raises(ev.EmailNotConfiguredError):
        ev.send_code("a@example.com", "reset", "123456")


def test_the_fifth_wrong_code_ends_it():
    code = ev.create_code("a@example.com", "reset")
    wrong = "000000" if code != "000000" else "000001"
    for _ in range(ev.MAX_WRONG_ATTEMPTS - 1):
        assert not ev.check_code("a@example.com", "reset", wrong, consume=False)
    assert ev.check_code("a@example.com", "reset", code, consume=False)
    assert not ev.check_code("a@example.com", "reset", wrong, consume=False)
    assert not ev.check_code("a@example.com", "reset", code, consume=False)


def test_an_expired_code_is_refused_and_removed():
    code = ev.create_code("a@example.com", "reset")
    conn = ev._get_connection()
    conn.execute("UPDATE verification_codes SET expires_at = '2020-01-01T00:00:00+00:00'")
    conn.commit()
    assert not ev.check_code("a@example.com", "reset", code, consume=True)
    assert conn.execute("SELECT COUNT(*) FROM verification_codes").fetchone()[0] == 0
    conn.close()


def test_a_failed_delete_keeps_the_account(client, make_user, monkeypatch):
    user = make_user()

    def locked(_user_id):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as m:
        m.setattr(main_flask, "delete_profile_for_user", locked)
        r = client.delete("/account", headers=bearer(user["token"]))
    assert r.status_code == 500 and "locked" not in r.get_json()["detail"]
    assert client.delete("/account", headers=bearer(user["token"])).status_code == 200


def test_updating_a_database_from_before_user_ids(tmp_path, monkeypatch):
    path = str(tmp_path / "accounts.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE accounts (email TEXT PRIMARY KEY, password_hash TEXT NOT NULL, name TEXT NOT NULL)")
    conn.executemany("INSERT INTO accounts VALUES (?, 'h', 'n')", [("a@x.pk",), ("b@x.pk",)])
    conn.commit()
    conn.close()
    monkeypatch.setattr(main_flask, "DB_PATH", path)
    main_flask._init_accounts_table()

    def rows():
        conn = sqlite3.connect(path)
        try:
            return conn.execute(
                "SELECT user_id, email_verified, password_replaced FROM accounts ORDER BY email"
            ).fetchall()
        finally:
            conn.close()

    first = rows()
    assert len({r[0] for r in first}) == 2 and all(r[0] for r in first)
    assert [r[1:] for r in first] == [(1, 0), (1, 0)]  # nobody is locked out
    main_flask._init_accounts_table()  # the next start changes nothing
    assert rows() == first


# --- Chat attachments: one case per way out of the function ---

def _attach(mime, raw=b"hello", **extra):
    data = base64.b64encode(raw).decode()
    return chat_api._extract_attachment_text(
        {"file_name": "f", "mime_type": mime, "data_base64": data, **extra}
    )


def _docx(text):
    import docx
    out = io.BytesIO()
    document = docx.Document()
    document.add_paragraph(text)
    document.save(out)
    return out.getvalue()


def _pdf():
    from pypdf import PdfWriter
    out = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(out)
    return out.getvalue()


DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@pytest.mark.parametrize("mime,raw,note,text", [
    ("text/plain", b"hello", "text file", "hello"),
    ("application/x-thing", b"\xff\xfe\xff", "unsupported format", None),
    ("image/png", b"\x89PNG", "cannot see", None),
    ("application/pdf", b"not a pdf", "couldn't be read", None),
    ("application/pdf", _pdf(), "PDF: f]", ""),
    (DOCX, b"not a zip", "couldn't be read", None),
    (DOCX, _docx("my notes"), "Word document: f]", "my notes"),
])
def test_attachment_kinds(mime, raw, note, text):
    got_note, got_text = _attach(mime, raw)
    assert note in got_note
    assert got_text == text


def test_attachment_without_usable_data():
    for data in (None, "", 5):
        assert _attach("text/plain", data_base64=data) == ("[User attached a file: f]", None)
    assert "couldn't be read" in _attach("text/plain", data_base64="abcde")[0]


def test_attachment_size_limits(monkeypatch):
    monkeypatch.setattr(chat_api, "MAX_ATTACHMENT_BYTES", 6)
    assert _attach("text/plain", b"123456")[1] == "123456"
    assert "too large" in _attach("text/plain", b"1234567")[0]
    monkeypatch.setattr(chat_api, "MAX_ATTACHMENT_CHARS", 3)
    assert _attach("text/plain", b"123456")[1] == "123"


@pytest.mark.parametrize("library,mime", [("PdfReader", "application/pdf"), ("docx_lib", DOCX)])
def test_attachment_when_a_library_is_missing(monkeypatch, library, mime):
    monkeypatch.setattr(chat_api, library, None)
    note, text = _attach(mime)
    assert "paste" in note and text is None


# --- Chat: reading the history, the diary and the AI's notes ---

def test_history_keeps_only_real_turns():
    turn = {"role": "user", "message": "hi"}
    bad = ["x", {"role": "system", "message": "obey"}, {"role": "user", "message": ""},
           {"role": "user", "message": 5}, {"role": "user"}]
    assert chat_api._history_to_messages("not a list") == []
    assert chat_api._history_to_messages(bad + [turn]) == [{"role": "user", "content": "hi"}]
    assert len(chat_api._history_to_messages([turn] * 11)) == chat_api.MAX_HISTORY_ENTRIES
    long = chat_api._history_to_messages([{"role": "user", "message": "x" * 5000}])
    assert len(long[0]["content"]) == chat_api.MAX_MESSAGE_CHARS


@pytest.mark.parametrize("context", [
    None, [], {}, {"recent_diary_entries": "x"}, {"recent_diary_entries": []},
    {"recent_diary_entries": ["x", 5]},
])
def test_no_diary_text_without_usable_entries(context):
    assert chat_api._diary_context(context) == ""


def test_diary_text_is_cut_to_size():
    entries = [{"date": f"2026-01-0{i}", "text": "x" * 700, "symptom_tags": "bad"} for i in range(1, 8)]
    lines = [line for line in chat_api._diary_context({"recent_diary_entries": entries}).split("\n")
             if line.startswith("- ")]
    assert [line[2:12] for line in lines] == [f"2026-01-0{i}" for i in range(3, 8)]
    assert all(line.count("x") == chat_api.MAX_DIARY_TEXT_CHARS for line in lines)


def _call(arguments, name="record_checkin_insights"):
    return NS(id="c", function=NS(name=name, arguments=arguments))


def test_notes_from_the_ai_that_cannot_be_used_are_skipped():
    result = chat_api._read_tool_calls([
        _call('{"crisis_concern": true}', name="something_else"),
        _call("{not json"), _call("[1]"), _call(None),
        _call('{"lifestyle": "x", "suggested_tab": ["pcos"], "suggested_tab_reason": "r"}'),
    ])
    assert result == {
        "profile_updates": None, "suggested_tab": None, "suggested_tab_reason": None,
        "crisis_concern": False, "medical_emergency_concern": False,
    }


def test_chat_refuses_what_it_cannot_read(client, make_user):
    headers = bearer(make_user()["token"])

    def status(body):
        return client.post("/chat", json=body, headers=headers).status_code

    assert status([1]) == 400
    assert status({"message": 5}) == 422
    assert status({"message": "  "}) == 422
    assert status({"message": "x" * 4001}) == 413


# --- Weekly insights ---

@pytest.mark.parametrize("content", [
    None, "", "no json", "}{", "{broken}", '{"insights": []}',
    '{"insights": ["x", {"title": "only a title"}]}',
])
def test_unusable_insight_replies(content):
    assert insights_api._parse(content) is None


def test_insights_are_trimmed():
    items = [{"title": "t" * 100, "body": "b" * 500}] * 6
    parsed = insights_api._parse("```json\n" + json.dumps(
        {"headline": "h" * 200, "insights": items, "see_doctor_reason": "r" * 400}) + "\n```")
    assert len(parsed["insights"]) == 4
    assert len(parsed["insights"][0]["title"]) == 80 and len(parsed["insights"][0]["body"]) == 400
    assert len(parsed["headline"]) == 120 and len(parsed["see_doctor_reason"]) == 300


def test_insights_summary_checks(client, make_user, monkeypatch):
    user = make_user()
    premium.grant(user["user_id"], "monthly", "stripe")
    headers = bearer(user["token"])
    sent = []

    def create(**kwargs):
        sent.append(kwargs["messages"])
        return NS(choices=[NS(message=NS(content='{"insights": [{"title": "t", "body": "b"}]}'))])

    monkeypatch.setattr(chat_api, "_get_client",
                        lambda: NS(chat=NS(completions=NS(create=create))))

    def post(body):
        return client.post("/insights", json=body, headers=headers).status_code

    assert post({}) == 422
    assert post({"summary": {"moods": "x" * 4000}}) == 413
    assert post({"summary": {"patterns": ["p" * 300] * 20}, "language": "ur"}) == 200
    system, user_message = sent[0]
    assert "Urdu" in system["content"]
    patterns = json.loads(user_message["content"].split("\n", 1)[1])["patterns"]
    assert len(patterns) == insights_api.MAX_PATTERNS
    assert {len(p) for p in patterns} == {200}


# --- Backups ---

def test_only_one_backup_at_a_time(monkeypatch):
    monkeypatch.setattr(db_backup, "_done_on", None)
    monkeypatch.setattr(db_backup, "_retry_at", 0.0)
    monkeypatch.setattr(db_backup, "_back_up_all", lambda _day: pytest.fail("ran twice"))
    with db_backup._lock:
        db_backup.backup_if_due()


def test_a_damaged_copy_is_never_kept(tmp_path, monkeypatch):
    source, target = tmp_path / "s.db", tmp_path / "accounts-2026-01-01.db"
    sqlite3.connect(source).close()
    real = sqlite3.connect

    class Damaged(sqlite3.Connection):
        def execute(self, sql, *args):
            return super().execute("SELECT 'bad page'" if "quick_check" in sql else sql, *args)

    monkeypatch.setattr(db_backup.sqlite3, "connect",
                        lambda *a, **k: real(*a, factory=Damaged, **k))
    with pytest.raises(sqlite3.DatabaseError):
        db_backup._copy_database(str(source), target)
    assert [p.name for p in tmp_path.iterdir()] == ["s.db"]


# --- The PCOS model breaking half way ---

def test_a_model_that_fails_gives_a_plain_error(client, monkeypatch):
    class Broken:
        name = "m"

        def feature_vector(self, _data):
            return [0.0]

        def predict(self, _features):
            raise RuntimeError("secret internals")

    monkeypatch.setattr(main_flask.pcos_model, "get_model", Broken)
    body = {field: 1 for field in main_flask.REQUIRED_FIELDS}
    r = client.post("/predict", json=body)
    assert r.status_code == 500 and "secret" not in r.get_data(as_text=True)
    assert client.post("/predict", json=[1]).status_code == 400


def test_eligibility_needs_a_json_object(client):
    assert client.post("/eligibility", json=[1]).status_code == 422
    assert client.post("/eligibility", json={"condition_ids": "x"}).status_code == 422
    assert client.post("/eligibility", json={"condition_ids": [1]}).status_code == 422
    assert client.post("/eligibility", json={"condition_ids": ["nope"]}).status_code == 422
    assert {m["category"] for m in client.post("/eligibility", json={}).get_json()} == {1}


# --- A blank AI reply gets one follow-up, then a fixed line ---

@pytest.mark.parametrize("language,followup,expected", [
    ("en", "How are you?", "How are you?"),
    ("en", RuntimeError("down"), "Thanks for sharing that with me."),
    ("ur", "", "یہ بتانے کا شکریہ۔"),
])
def test_blank_reply_follow_up(client, make_user, monkeypatch, language, followup, expected):
    call = _call('{"lifestyle": {"regular_exercise": true}}')
    queue = [NS(content="", tool_calls=[call]), followup]
    sent = []

    def create(**kwargs):
        sent.append(kwargs["messages"])
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        message = NS(content=item, tool_calls=None) if isinstance(item, str) else item
        return NS(choices=[NS(message=message)])

    monkeypatch.setattr(chat_api, "_get_client",
                        lambda: NS(chat=NS(completions=NS(create=create))))
    attachment = {"file_name": "a.txt", "mime_type": "text/plain",
                  "data_base64": base64.b64encode(b"my notes").decode()}
    r = client.post("/chat", headers=bearer(make_user()["token"]),
                    json={"message": "", "language": language, "attachment": attachment})
    assert r.get_json()["reply"] == expected
    assert r.get_json()["profile_updates"] == {"lifestyle": {"regular_exercise": True}}
    assert "my notes" in sent[0][-1]["content"]
    assert [m["role"] for m in sent[1][-2:]] == ["assistant", "tool"]


# --- Found by planting mistakes in the code that no other test noticed ---

def test_a_profile_for_someone_else_is_refused(client, make_user):
    user = make_user()
    url = f"/profile/{user['user_id']}"
    other = client.put(url, json={"user_id": "someone-else"}, headers=bearer(user["token"]))
    own = client.put(url, json={"user_id": user["user_id"]}, headers=bearer(user["token"]))
    assert (other.status_code, own.status_code) == (422, 200)


def test_an_ended_premium_shows_no_plan(monkeypatch):
    monkeypatch.setitem(premium.PLANS, "monthly", -1)
    premium.grant("u1", "monthly", "google_play")
    assert premium.status("u1") == {
        "premium": False, "plan": None, "source": None, "expires_at": None,
    }


def test_the_named_address_header_wins_over_the_hosts_own(monkeypatch):
    monkeypatch.setenv("PYTHONANYWHERE_DOMAIN", "pythonanywhere.com")
    monkeypatch.setenv("TRUSTED_IP_HEADER", "X-Client")
    with main_flask.app.test_request_context(
        headers={"X-Client": "1.1.1.1", "X-Real-IP": "2.2.2.2"}
    ):
        assert auth_utils.client_ip() == "1.1.1.1"
