"""Health profile ownership and account deletion."""

from concurrent.futures import ThreadPoolExecutor

import main_flask
from conftest import bearer


def test_profile_requires_auth(client):
    r = client.get("/profile/someone")
    assert r.status_code == 401


def test_profile_round_trip(make_user, client):
    user = make_user()
    path = f"/profile/{user['user_id']}"
    headers = bearer(user["token"])

    assert client.get(path, headers=headers).status_code == 404
    r = client.put(path, json={"diary": ["slept well"]}, headers=headers)
    assert r.status_code == 200
    r = client.get(path, headers=headers)
    assert r.status_code == 200
    assert r.get_json()["diary"] == ["slept well"]


def test_a_phone_with_an_old_copy_cannot_overwrite_a_newer_one(make_user, client):
    user = make_user()
    path, headers = f"/profile/{user['user_id']}", bearer(user["token"])

    def put(diary, base):
        return client.put(path, json={"diary": diary, "base_version": base}, headers=headers)

    first = put(["phone A"], "").get_json()["server_version"]
    # Phone B starts from nothing, so it is told about A's copy instead.
    r = put(["phone B"], "")
    assert r.status_code == 409
    assert r.get_json()["profile"]["diary"] == ["phone A"]
    assert r.get_json()["server_version"] == first
    assert client.get(path, headers=headers).get_json()["diary"] == ["phone A"]

    second = put(["phone A", "phone B"], first)
    assert second.status_code == 200
    assert put(["phone A again"], first).status_code == 409

    stored = client.get(path, headers=headers).get_json()
    assert stored["diary"] == ["phone A", "phone B"]
    assert stored["server_version"] == second.get_json()["server_version"] != first
    assert "base_version" not in stored


def test_a_copy_based_on_a_deleted_profile_is_refused_once(make_user, client):
    user = make_user()
    path, headers = f"/profile/{user['user_id']}", bearer(user["token"])
    version = client.put(path, json={}, headers=headers).get_json()["server_version"]
    client.delete(path, headers=headers)
    r = client.put(path, json={"base_version": version}, headers=headers)
    assert r.status_code == 409
    assert r.get_json()["profile"] is None and r.get_json()["server_version"] == ""


def test_older_apps_that_send_no_version_still_save(make_user, client):
    user = make_user()
    path, headers = f"/profile/{user['user_id']}", bearer(user["token"])
    for diary in (["one"], ["two"]):
        assert client.put(path, json={"diary": diary}, headers=headers).status_code == 200
    assert client.get(path, headers=headers).get_json()["diary"] == ["two"]
    assert client.put(path, json={"base_version": 5}, headers=headers).status_code == 400


def test_phones_saving_at_the_same_moment_lose_nothing(make_user):
    """Each phone adds its own entry, combining again after every 409."""
    user = make_user()
    path, headers = f"/profile/{user['user_id']}", bearer(user["token"])

    def phone(name):
        client = main_flask.app.test_client()
        diary, version = [name], ""
        for _ in range(50):
            r = client.put(path, json={"diary": diary, "base_version": version}, headers=headers)
            if r.status_code == 200:
                return
            assert r.status_code == 409
            diary = sorted({*diary, *r.get_json()["profile"]["diary"]})
            version = r.get_json()["server_version"]
        raise AssertionError("never saved")

    names = [f"phone {i}" for i in range(6)]
    with ThreadPoolExecutor(len(names)) as pool:
        list(pool.map(phone, names))
    stored = main_flask.app.test_client().get(path, headers=headers).get_json()
    assert stored["diary"] == names


def test_cannot_read_another_users_profile(make_user, client):
    alice = make_user(email="alice@example.com")
    bob = make_user(email="bob@example.com")
    r = client.get(f"/profile/{alice['user_id']}", headers=bearer(bob["token"]))
    assert r.status_code == 403


def test_delete_account_requires_auth(client):
    r = client.delete("/account")
    assert r.status_code == 401


def test_delete_account_removes_everything(make_user, client):
    user = make_user()
    headers = bearer(user["token"])
    client.put(f"/profile/{user['user_id']}", json={"diary": ["x"]}, headers=headers)

    r = client.delete("/account", headers=headers)
    assert r.status_code == 200
    assert r.get_json() == {"status": "deleted"}

    # Token is dead, sign-in fails, and the email can be registered again.
    r = client.get(f"/profile/{user['user_id']}", headers=headers)
    assert r.status_code == 401
    r = client.post("/signin", json={"email": user["email"], "password": user["password"]})
    assert r.status_code == 401
    new_user = make_user(email=user["email"])
    assert new_user["user_id"] != user["user_id"]
    r = client.get(f"/profile/{new_user['user_id']}", headers=bearer(new_user["token"]))
    assert r.status_code == 404


def test_delete_account_leaves_other_users_alone(make_user, client):
    alice = make_user(email="alice@example.com")
    bob = make_user(email="bob@example.com")
    client.put(f"/profile/{bob['user_id']}", json={"diary": ["b"]}, headers=bearer(bob["token"]))

    assert client.delete("/account", headers=bearer(alice["token"])).status_code == 200
    r = client.get(f"/profile/{bob['user_id']}", headers=bearer(bob["token"]))
    assert r.status_code == 200
