"""Health data is encrypted in the database, and never lost on the way."""

import base64
import json
import os
import sqlite3

import pytest

import field_crypto
import health_profile_api as api
from conftest import bearer

KEY, OTHER_KEY = (base64.urlsafe_b64encode(bytes([n]) * 32).decode() for n in (1, 2))
CYCLE = {"starts": {"2026-01-05": {"on": True, "at": 1}}}


@pytest.fixture
def user(make_user):
    return make_user()


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("HEALTH_DATA_KEY", KEY)


def save(client, user, note="secret diary note"):
    headers = bearer(user["token"])
    return (
        client.put(f"/profile/{user['user_id']}", json={"note": note}, headers=headers).status_code,
        client.put("/cycle", json=CYCLE, headers=headers).status_code,
    )


def load(client, user):
    headers = bearer(user["token"])
    return (
        client.get(f"/profile/{user['user_id']}", headers=headers),
        client.get("/cycle", headers=headers),
    )


def stored():
    conn = sqlite3.connect(api.DB_PATH)
    try:
        return [
            conn.execute("SELECT profile_json FROM health_profiles").fetchone()[0],
            conn.execute("SELECT cycle_json FROM cycle_data").fetchone()[0],
        ]
    finally:
        conn.close()


def file_bytes():
    with open(api.DB_PATH, "rb") as f:
        return f.read()


def assert_data_intact(client, user):
    profile, cycle = load(client, user)
    assert profile.get_json()["note"] == "secret diary note"
    assert list(cycle.get_json()["starts"]) == ["2026-01-05"]


def test_saved_data_is_unreadable_in_the_file_but_not_in_the_app(client, user, key):
    assert save(client, user) == (200, 200)
    assert all(field_crypto.is_encrypted(v) for v in stored())
    assert b"secret diary note" not in file_bytes()
    assert_data_intact(client, user)
    assert api.encryption_status() == "on"


def test_existing_plain_data_is_encrypted_at_start(client, user, monkeypatch):
    save(client, user)
    before = [json.loads(v) for v in stored()]
    assert b"secret diary note" in file_bytes()
    assert api.encryption_status() == "off"

    monkeypatch.setenv("HEALTH_DATA_KEY", KEY)
    assert api.encryption_status() == "error"  # not encrypted yet
    assert_data_intact(client, user)
    api.init_db()
    encrypted = stored()
    assert all(field_crypto.is_encrypted(v) for v in encrypted)
    assert b"secret diary note" not in file_bytes()
    assert api.encryption_status() == "on"
    after = [
        json.loads(field_crypto.decrypt(v, column, user["user_id"]))
        for v, column in zip(encrypted, ("profile_json", "cycle_json"))
    ]
    assert after == before

    api.init_db()  # a second start changes nothing
    assert stored() == encrypted


@pytest.mark.parametrize("bad_key", ["", OTHER_KEY, "not a key"])
def test_wrong_or_missing_key_never_overwrites_data(client, user, key, monkeypatch, bad_key):
    save(client, user)
    before = stored()
    monkeypatch.setenv("HEALTH_DATA_KEY", bad_key)
    api.init_db()
    assert save(client, user, note="new") == (503, 503)
    assert [r.status_code for r in load(client, user)] == [503, 503]
    assert stored() == before
    assert api.encryption_status() == "error"

    monkeypatch.setenv("HEALTH_DATA_KEY", KEY)
    assert_data_intact(client, user)


def test_failed_migration_leaves_every_row_as_it_was(client, make_user, monkeypatch):
    a, b = make_user("a@example.com"), make_user("b@example.com")
    save(client, a)
    save(client, b)
    monkeypatch.setenv("HEALTH_DATA_KEY", KEY)
    real, calls = field_crypto.encrypt, []

    def fail_on_third(*args):
        calls.append(1)
        if len(calls) == 3:
            raise field_crypto.CryptoError("boom")
        return real(*args)

    monkeypatch.setattr(field_crypto, "encrypt", fail_on_third)
    api.init_db()
    assert not any(field_crypto.is_encrypted(v) for v in stored())
    assert_data_intact(client, a)
    assert_data_intact(client, b)


def test_key_can_be_changed(client, user, key, monkeypatch):
    save(client, user)
    monkeypatch.setenv("HEALTH_DATA_KEY", f"{OTHER_KEY},{KEY}")
    assert_data_intact(client, user)
    save(client, user)
    monkeypatch.setenv("HEALTH_DATA_KEY", OTHER_KEY)
    assert_data_intact(client, user)


def test_a_value_moved_to_another_account_does_not_open(key):
    sealed = field_crypto.encrypt("{}", "profile_json", "alice")
    assert field_crypto.decrypt(sealed, "profile_json", "alice") == "{}"
    for column, user_id in (("profile_json", "bob"), ("cycle_json", "alice")):
        with pytest.raises(field_crypto.CryptoError):
            field_crypto.decrypt(sealed, column, user_id)


def test_deleting_works_without_the_key(client, user, key, monkeypatch):
    save(client, user)
    monkeypatch.delenv("HEALTH_DATA_KEY")
    r = client.delete("/account", headers=bearer(user["token"]))
    assert r.status_code == 200


def test_health_check_reports_encryption(client, key):
    assert client.get("/").get_json()["health_data_encryption"] == "on"


def test_the_key_command_makes_a_usable_key(monkeypatch):
    import runpy
    import contextlib
    import io

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        runpy.run_path(os.path.abspath(field_crypto.__file__), run_name="__main__")
    monkeypatch.setenv("HEALTH_DATA_KEY", out.getvalue())
    assert field_crypto.decrypt(field_crypto.encrypt("x", "c", "u"), "c", "u") == "x"
