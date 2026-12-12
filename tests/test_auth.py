"""Sign up, email verification, sign in, logout and password reset."""

from conftest import bearer


def test_signup_requires_fields(client):
    r = client.post("/signup", json={"email": "a@example.com"})
    assert r.status_code == 422


def test_signup_then_signin_needs_verification(client):
    r = client.post(
        "/signup", json={"name": "A", "email": "a@example.com", "password": "secret123"}
    )
    assert r.status_code == 200
    assert r.get_json()["needs_verification"] is True

    r = client.post("/signin", json={"email": "a@example.com", "password": "secret123"})
    assert r.status_code == 403
    assert r.get_json()["needs_verification"] is True


def test_verify_email_issues_session(make_user, client):
    user = make_user()
    assert user["token"] and user["user_id"]

    r = client.post("/signin", json={"email": user["email"], "password": user["password"]})
    assert r.status_code == 200
    assert r.get_json()["token"]


def test_verify_email_wrong_code(client):
    client.post("/signup", json={"name": "A", "email": "a@example.com", "password": "secret123"})
    client.post("/verify_email/request", json={"email": "a@example.com", "purpose": "signup"})
    r = client.post(
        "/verify_email/confirm",
        json={"email": "a@example.com", "purpose": "signup", "code": "000000x"},
    )
    assert r.status_code == 400


def test_verify_request_unknown_email_is_generic(client):
    r = client.post("/verify_email/request", json={"email": "nobody@example.com", "purpose": "reset"})
    assert r.status_code == 200
    assert r.get_json() == {"status": "ok"}


def test_duplicate_verified_signup_rejected(make_user, client):
    user = make_user()
    r = client.post(
        "/signup", json={"name": "B", "email": user["email"], "password": "another123"}
    )
    assert r.status_code == 409


def test_wrong_password(make_user, client):
    user = make_user()
    r = client.post("/signin", json={"email": user["email"], "password": "wrongpass"})
    assert r.status_code == 401


def test_logout_invalidates_token(make_user, client):
    user = make_user()
    r = client.post("/logout", headers=bearer(user["token"]))
    assert r.status_code == 200
    r = client.get(f"/profile/{user['user_id']}", headers=bearer(user["token"]))
    assert r.status_code == 401


def test_reset_password_flow(make_user, client):
    user = make_user()
    r = client.post("/verify_email/request", json={"email": user["email"], "purpose": "reset"})
    code = r.get_json()["dev_code"]

    r = client.post(
        "/verify_email/confirm", json={"email": user["email"], "purpose": "reset", "code": code}
    )
    assert r.status_code == 200

    r = client.post(
        "/reset_password",
        json={"email": user["email"], "code": code, "new_password": "newsecret456"},
    )
    assert r.status_code == 200

    # Old sessions are signed out, old password no longer works, new one does.
    r = client.get(f"/profile/{user['user_id']}", headers=bearer(user["token"]))
    assert r.status_code == 401
    r = client.post("/signin", json={"email": user["email"], "password": user["password"]})
    assert r.status_code == 401
    r = client.post("/signin", json={"email": user["email"], "password": "newsecret456"})
    assert r.status_code == 200

    # The code is single use.
    r = client.post(
        "/reset_password",
        json={"email": user["email"], "code": code, "new_password": "again789"},
    )
    assert r.status_code == 400


def test_reset_password_requires_code(make_user, client):
    user = make_user()
    r = client.post(
        "/reset_password",
        json={"email": user["email"], "code": "123456", "new_password": "newsecret456"},
    )
    assert r.status_code == 400
