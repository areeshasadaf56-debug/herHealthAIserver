"""
legal_pages.py

Two public web pages Google Play and the App Store ask for:

    GET /privacy         the full privacy policy
    GET /delete-account  how to delete an account, with or without the app

Both show a contact address read from the CONTACT_EMAIL setting, so no
address is written into this public repository:

    os.environ["CONTACT_EMAIL"] = "the app's email address"

Until it is set, the pages point to the in-app controls only. The stores
expect a contact address, so set it before submitting the app.

When the app's data flows change, change templates/privacy.html and
POLICY_DATE in the same pull request.
"""

import os

from flask import Blueprint, render_template

legal_bp = Blueprint("legal", __name__)

POLICY_DATE = "27 December 2026"


def _page(template: str) -> str:
    return render_template(
        template,
        contact_email=os.environ.get("CONTACT_EMAIL", "").strip(),
        policy_date=POLICY_DATE,
    )


@legal_bp.route("/privacy", methods=["GET"])
def privacy():
    return _page("privacy.html")


@legal_bp.route("/delete-account", methods=["GET"])
def delete_account_help():
    return _page("delete_account.html")
