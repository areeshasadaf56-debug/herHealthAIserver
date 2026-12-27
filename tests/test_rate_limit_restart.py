"""The limits on guessing must survive a server restart."""

import importlib.util
import threading

import pytest

import auth_utils


def _restarted_auth_utils():
    """A second, freshly loaded copy: what a restarted server (or another
    worker process) has in memory."""
    spec = importlib.util.spec_from_file_location("auth_utils_restarted", auth_utils.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_restart_does_not_give_fresh_guesses():
    for _ in range(3):
        auth_utils.check_rate_limit("signin:a@example.com", 3, 300)
    restarted = _restarted_auth_utils()
    with pytest.raises(restarted.RateLimitError):
        restarted.check_rate_limit("signin:a@example.com", 3, 300)
    restarted.check_rate_limit("signin:b@example.com", 3, 300)
    restarted.clear_rate_limit("signin:a@example.com")
    auth_utils.check_rate_limit("signin:a@example.com", 3, 300)


def test_guesses_sent_at_the_same_moment_are_all_counted():
    allowed = []

    def guess():
        try:
            auth_utils.check_rate_limit("k", 5, 300)
            allowed.append(1)
        except auth_utils.RateLimitError:
            pass

    threads = [threading.Thread(target=guess) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(allowed) == 5


def test_emails_and_addresses_are_not_stored_readably():
    auth_utils.check_rate_limit("reset:203.0.113.9:amna@example.com", 5, 300)
    conn = auth_utils._get_connection()
    stored = [r["key_hash"] for r in conn.execute("SELECT key_hash FROM rate_limits")]
    conn.close()
    assert len(stored) == 1
    assert "amna" not in stored[0] and "203.0.113.9" not in stored[0]


def test_an_older_short_password_still_signs_in(client, make_user):
    from werkzeug.security import generate_password_hash

    user = make_user()
    conn = auth_utils._get_connection()
    with conn:
        conn.execute(
            "UPDATE accounts SET password_hash = ? WHERE email = ?",
            (generate_password_hash("abc123"), user["email"]),
        )
    conn.close()
    r = client.post("/signin", json={"email": user["email"], "password": "abc123"})
    assert r.status_code == 200
