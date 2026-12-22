"""QA audit: malformed requests, response format and API edge cases.

Each test names the bug it guards (QA_Documentation/Bug_Report.md in the
app repository)."""

import pytest

from conftest import bearer

BAD_BODIES = [["a", "list"], "text", 5, True]

PUBLIC_POSTS = [
    "/signup", "/signin", "/verify_email/request", "/verify_email/confirm",
    "/reset_password", "/predict", "/eligibility",
]
PRIVATE_POSTS = ["/chat", "/insights", "/premium/demo", "/premium/verify_purchase"]


# --- BUG-S01: a JSON body that isn't an object crashed the route ---

@pytest.mark.parametrize("path", PUBLIC_POSTS)
@pytest.mark.parametrize("body", BAD_BODIES)
def test_non_object_json_is_a_client_error(client, path, body):
    r = client.post(path, json=body)
    assert 400 <= r.status_code < 500, (path, body, r.status_code)
    assert isinstance(r.get_json()["detail"], str)


@pytest.mark.parametrize("path", PRIVATE_POSTS)
@pytest.mark.parametrize("body", BAD_BODIES)
def test_non_object_json_on_private_routes(client, make_user, monkeypatch, path, body):
    monkeypatch.setenv("PREMIUM_DEMO_ENABLED", "1")
    headers = bearer(make_user()["token"])
    client.post("/premium/demo", json={"enabled": True}, headers=headers)
    r = client.post(path, json=body, headers=headers)
    assert r.status_code != 500, (path, body)
    assert isinstance(r.get_json(), dict)


# --- BUG-S01: fields of the wrong type crashed the auth routes ---

@pytest.mark.parametrize("path,body", [
    ("/signup", {"name": 5, "email": "a@example.com", "password": "secret123"}),
    ("/signup", {"name": "A", "email": 5, "password": "secret123"}),
    ("/signup", {"name": "A", "email": "a@example.com", "password": 12345678}),
    ("/signup", {"name": ["A"], "email": {"x": 1}, "password": ["secret"]}),
    ("/signin", {"email": 5, "password": "secret123"}),
    ("/signin", {"email": ["a@example.com"], "password": "secret123"}),
    ("/verify_email/request", {"email": 5, "purpose": "signup"}),
    ("/verify_email/request", {"email": "a@example.com", "purpose": 5}),
    ("/verify_email/confirm", {"email": 5, "purpose": "signup", "code": "123456"}),
    ("/reset_password", {"email": 5, "code": "123456", "new_password": "secret123"}),
    ("/reset_password", {"email": "a@example.com", "code": "123456", "new_password": 12345678}),
])
def test_wrongly_typed_fields_are_rejected(client, path, body):
    r = client.post(path, json=body)
    assert 400 <= r.status_code < 500, r.status_code
    assert isinstance(r.get_json()["detail"], str)


def test_signin_with_a_numeric_password_for_a_real_account(client, make_user):
    user = make_user()
    r = client.post("/signin", json={"email": user["email"], "password": 123456})
    assert 400 <= r.status_code < 500


@pytest.mark.parametrize("ids", ["abc", 5, [5], [None], [["x"]], [{"id": "x"}], {"a": 1}])
def test_eligibility_rejects_malformed_condition_ids(client, ids):
    r = client.post("/eligibility", json={"condition_ids": ids})
    assert r.status_code == 422, r.status_code


# --- BUG-S02: errors raised by Flask itself were HTML pages ---

@pytest.mark.parametrize("method,path,status", [
    ("get", "/no-such-page", 404), ("get", "/signin", 405), ("delete", "/predict", 405),
])
def test_framework_errors_are_json(client, method, path, status):
    r = getattr(client, method)(path)
    assert r.status_code == status
    assert isinstance(r.get_json(silent=True), dict)
    assert r.get_json()["detail"]


def test_unexpected_server_errors_are_json_and_do_not_leak(client, monkeypatch):
    import main_flask

    monkeypatch.setitem(main_flask.app.config, "PROPAGATE_EXCEPTIONS", False)

    def boom():
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(main_flask, "get_db", boom)
    r = client.post("/signin", json={"email": "a@example.com", "password": "secret123"})
    assert r.status_code == 500
    assert r.get_json()["detail"]
    assert "secret internal" not in r.get_data(as_text=True)


# --- Working behaviour that must stay ---

def test_reference_lists_and_every_condition_has_a_rating(client):
    conditions = client.get("/conditions").get_json()
    methods = client.get("/methods_reference").get_json()
    assert len(methods) == 9
    assert len({c["id"] for c in conditions}) == len(conditions)
    for c in conditions:
        r = client.post("/eligibility", json={"condition_ids": [c["id"]]})
        assert r.status_code == 200
        assert [m["category"] in (1, 2, 3, 4) for m in r.get_json()] == [True] * 9
    for e in client.get("/effectiveness").get_json():
        assert 0 < e["typical_use_failure_percent"] < 100


def test_eligibility_takes_the_most_restrictive_category(client):
    def rate(*ids):
        r = client.post("/eligibility", json={"condition_ids": list(ids)})
        return [m["category"] for m in r.get_json()]

    a, b = rate("vte_history"), rate("endometrial_cancer")
    assert rate("vte_history", "endometrial_cancer") == [max(x) for x in zip(a, b)]


def _category(client, condition, method_label):
    r = client.post("/eligibility", json={"condition_ids": [condition]})
    return {m["method_label"]: m["category"] for m in r.get_json()}[method_label]


# --- BUG-S03: ratings lower (safer looking) than the published tables ---

@pytest.mark.parametrize("condition,method,minimum", [
    ("gestational_trophoblastic_disease", "Levonorgestrel IUD", 3),
    ("breastfeeding_lt6weeks", "Progestogen-only injectables", 3),
    ("gall_bladder_disease", "Combined hormonal contraceptives", 3),
])
def test_ratings_are_not_safer_than_the_published_guidance(client, condition, method, minimum):
    assert _category(client, condition, method) >= minimum
