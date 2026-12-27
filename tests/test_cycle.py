"""Period dates saved on the server (/cycle)."""

import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

import health_profile_api
import main_flask
from conftest import bearer


def on(at):
    return {"on": True, "at": at}


def off(at):
    return {"on": False, "at": at}


def put(client, user, **body):
    return client.put("/cycle", json=body, headers=bearer(user["token"]))


def get(client, user):
    return client.get("/cycle", headers=bearer(user["token"]))


def test_needs_sign_in(client):
    assert client.get("/cycle").status_code == 401
    assert client.put("/cycle", json={"starts": {}}).status_code == 401


def test_nothing_saved_yet(client, make_user):
    assert get(client, make_user()).status_code == 404


def test_saved_dates_come_back(client, make_user):
    user = make_user()
    body = {
        "starts": {"2026-01-05": on(100), "2026-02-02": on(200)},
        "cycle_length": {"value": 29, "at": 200},
        "period_length": {"value": 6, "at": 100},
        "logs": {},
    }
    assert put(client, user, **body).get_json() == body
    assert get(client, user).get_json() == body


def test_accounts_never_see_each_other(client, make_user):
    a, b = make_user("a@example.com"), make_user("b@example.com")
    put(client, a, starts={"2026-01-05": on(100)})
    assert get(client, b).status_code == 404
    put(client, b, starts={"2026-03-01": on(100)})
    assert list(get(client, a).get_json()["starts"]) == ["2026-01-05"]
    # The account comes from the token; a user_id in the body is ignored.
    put(client, b, user_id=a["user_id"], starts={"2026-03-02": on(100)})
    assert list(get(client, a).get_json()["starts"]) == ["2026-01-05"]


def test_dates_from_two_phones_are_combined(client, make_user):
    user = make_user()
    put(client, user, starts={"2026-01-05": on(100)})
    merged = put(client, user, starts={"2026-02-02": on(50)}).get_json()
    assert set(merged["starts"]) == {"2026-01-05", "2026-02-02"}


def test_a_removed_date_is_not_brought_back_by_an_older_copy(client, make_user):
    user = make_user()
    put(client, user, starts={"2026-01-05": on(100)})
    put(client, user, starts={"2026-01-05": off(200)})
    merged = put(client, user, starts={"2026-01-05": on(100)}).get_json()
    assert merged["starts"]["2026-01-05"] == off(200)
    # Logging it again later does bring it back.
    merged = put(client, user, starts={"2026-01-05": on(300)}).get_json()
    assert merged["starts"]["2026-01-05"] == on(300)


def test_newest_setting_wins_and_a_missing_one_is_kept(client, make_user):
    user = make_user()
    put(client, user, cycle_length={"value": 31, "at": 200})
    merged = put(client, user, cycle_length={"value": 26, "at": 100}).get_json()
    assert merged["cycle_length"]["value"] == 31
    merged = put(client, user, starts={}).get_json()
    assert merged["cycle_length"]["value"] == 31


def test_a_clock_that_runs_ahead_does_not_win_forever(client, make_user):
    user = make_user()
    far = int(time.time() * 1000) + 10**10
    stored = put(client, user, starts={"2026-01-05": on(far)}).get_json()
    assert stored["starts"]["2026-01-05"]["at"] <= int(time.time() * 1000)


def test_impossible_and_future_dates_are_left_out(client, make_user):
    future = (datetime.now(timezone.utc) + timedelta(days=3)).strftime("%Y-%m-%d")
    starts = {d: on(1) for d in ("2026-02-31", "1890-01-01", "hello", "20260105", future)}
    starts["2026-01-05"] = on(1)
    r = put(client, make_user(), starts=starts)
    assert r.status_code == 200
    assert list(r.get_json()["starts"]) == ["2026-01-05"]


@pytest.mark.parametrize("body", [
    [],
    "text",
    {"starts": []},
    {"starts": {"2026-01-05": True}},
    {"starts": {"2026-01-05": {"on": 1, "at": 1}}},
    {"starts": {"2026-01-05": {"on": True}}},
    {"starts": {"2026-01-05": {"on": True, "at": -1}}},
    {"starts": {"2026-01-05": {"on": True, "at": True}}},
    {"cycle_length": 28},
    {"cycle_length": {"value": 200, "at": 1}},
    {"period_length": {"value": 0, "at": 1}},
    {"period_length": {"value": 5.5, "at": 1}},
])
def test_malformed_data_is_refused_and_nothing_is_stored(client, make_user, body):
    user = make_user()
    r = client.put("/cycle", json=body, headers=bearer(user["token"]))
    assert r.status_code == 400
    assert get(client, user).status_code == 404


def test_too_many_dates_are_refused(client, make_user, monkeypatch):
    monkeypatch.setattr(health_profile_api, "MAX_CYCLE_STARTS", 2)
    user = make_user()
    put(client, user, starts={"2026-01-05": on(1), "2026-02-05": on(1)})
    assert put(client, user, starts={"2026-03-05": on(1)}).status_code == 413
    assert len(get(client, user).get_json()["starts"]) == 2


@pytest.mark.parametrize("route", ["profile", "account"])
def test_deleting_her_data_deletes_the_dates(client, make_user, route):
    user, other = make_user("a@example.com"), make_user("b@example.com")
    for u in (user, other):
        put(client, u, starts={"2026-01-05": on(1)})
    path = "/account" if route == "account" else f"/profile/{user['user_id']}"
    assert client.delete(path, headers=bearer(user["token"])).status_code == 200
    conn = health_profile_api._get_connection()
    left = [r["user_id"] for r in conn.execute("SELECT user_id FROM cycle_data")]
    conn.close()
    assert left == [other["user_id"]]


def test_phones_saving_at_the_same_moment_lose_nothing(make_user):
    user = make_user()
    days = [f"2026-{m:02d}-05" for m in range(1, 11)]
    codes = []

    def save(day):
        r = put(main_flask.app.test_client(), user, starts={day: on(1)})
        codes.append(r.status_code)

    threads = [threading.Thread(target=save, args=(d,)) for d in days]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [200] * 10
    assert sorted(get(main_flask.app.test_client(), user).get_json()["starts"]) == days


# --- Daily logs: symptoms, moods and flow ---


def mark(value, at):
    return {"value": value, "at": at}


def test_daily_logs_come_back(client, make_user):
    user = make_user()
    logs = {"2026-01-05": {
        "mood": mark("Happy", 10), "symptoms": mark(["Cramps", "تھکن"], 11), "flow": mark("Light", 12),
    }}
    assert put(client, user, logs=logs).get_json()["logs"] == logs
    assert get(client, user).get_json()["logs"] == logs


def test_parts_of_one_day_from_two_phones_are_combined(client, make_user):
    user = make_user()
    put(client, user, logs={"2026-01-05": {"mood": mark("Happy", 10)}})
    merged = put(client, user, logs={"2026-01-05": {
        "mood": mark("Sad", 5), "flow": mark("Heavy", 5)}}).get_json()["logs"]
    assert merged == {"2026-01-05": {"mood": mark("Happy", 10), "flow": mark("Heavy", 5)}}


def test_a_cleared_mood_stays_cleared(client, make_user):
    user = make_user()
    put(client, user, logs={"2026-01-05": {"mood": mark("Happy", 10)}})
    put(client, user, logs={"2026-01-05": {"mood": mark(None, 20)}})
    merged = put(client, user, logs={"2026-01-05": {"mood": mark("Happy", 10)}}).get_json()
    assert merged["logs"]["2026-01-05"]["mood"] == mark(None, 20)


def test_an_older_app_does_not_erase_the_logs(client, make_user):
    user = make_user()
    put(client, user, logs={"2026-01-05": {"mood": mark("Happy", 10)}})
    merged = put(client, user, starts={"2026-01-05": on(1)}).get_json()
    assert merged["logs"] == {"2026-01-05": {"mood": mark("Happy", 10)}}


def test_data_saved_before_logs_existed_still_works(client, make_user):
    user = make_user()
    old = {"starts": {"2026-01-05": on(1)}, "cycle_length": None, "period_length": None}
    conn = health_profile_api._get_connection()
    with conn:
        health_profile_api._write_cycle(conn, user["user_id"], old)
    conn.close()
    merged = put(client, user, logs={"2026-01-06": {"flow": mark("Light", 1)}}).get_json()
    assert merged["starts"] == old["starts"]
    assert list(merged["logs"]) == ["2026-01-06"]


def test_logs_that_cannot_be_stored_are_left_out(client, make_user):
    logs = {
        "2026-01-05": {"mood": mark("x" * 61, 1), "flow": mark("Light", 1)},
        "2026-01-06": {"symptoms": mark(["a"] * 51, 1)},
        "2026-01-07": {"symptoms": mark("Cramps", 1), "mood": mark(7, 1)},
        "2999-01-01": {"mood": mark("Happy", 1)},
        "2026-01-08": {"other": mark("Happy", 1)},
    }
    r = put(client, make_user(), logs=logs)
    assert r.status_code == 200
    assert r.get_json()["logs"] == {"2026-01-05": {"flow": mark("Light", 1)}}


@pytest.mark.parametrize("logs", [
    [], {"2026-01-05": []}, {"2026-01-05": {"mood": "Happy"}},
    {"2026-01-05": {"mood": {"value": "Happy"}}},
])
def test_malformed_logs_are_refused(client, make_user, logs):
    assert put(client, make_user(), logs=logs).status_code == 400


def test_too_many_log_days_are_refused(client, make_user, monkeypatch):
    monkeypatch.setattr(health_profile_api, "MAX_LOG_DAYS", 1)
    logs = {d: {"mood": mark("Happy", 1)} for d in ("2026-01-05", "2026-01-06")}
    assert put(client, make_user(), logs=logs).status_code == 413
