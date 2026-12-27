"""The public privacy policy and account deletion pages."""

import pytest

PAGES = ("/privacy", "/delete-account")


@pytest.mark.parametrize("path", PAGES)
def test_page_is_public_html(client, path):
    r = client.get(path)
    assert r.status_code == 200
    assert r.content_type.startswith("text/html")
    assert "Wellness Saheli" in r.get_data(as_text=True)


@pytest.mark.parametrize("path", PAGES)
def test_shows_the_contact_address_once_set(client, monkeypatch, path):
    monkeypatch.delenv("CONTACT_EMAIL", raising=False)
    assert "mailto:" not in client.get(path).get_data(as_text=True)
    monkeypatch.setenv("CONTACT_EMAIL", " help@example.com ")
    assert 'href="mailto:help@example.com"' in client.get(path).get_data(as_text=True)


def test_contact_address_is_escaped(client, monkeypatch):
    monkeypatch.setenv("CONTACT_EMAIL", "<script>x</script>")
    assert "<script>" not in client.get("/privacy").get_data(as_text=True)


def test_pages_link_to_each_other(client):
    assert 'href="/delete-account"' in client.get("/privacy").get_data(as_text=True)
    assert 'href="/privacy"' in client.get("/delete-account").get_data(as_text=True)
