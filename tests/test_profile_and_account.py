"""Health profile ownership and account deletion."""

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
