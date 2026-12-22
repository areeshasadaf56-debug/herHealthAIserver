"""The PCOS model is loaded on first use, a broken model only affects
/predict, and nonsense form values are refused."""

import os
import shutil
import subprocess
import sys

import pytest

import pcos_model
from test_basic_routes import VALID_PREDICT_BODY

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_starting_the_server_does_not_load_the_model(tmp_path):
    code = (
        "import sys, main_flask, pcos_model\n"
        "assert pcos_model._model is None\n"
        "assert 'sklearn' not in sys.modules and 'joblib' not in sys.modules\n"
    )
    env = {**os.environ, "DB_DIR": str(tmp_path)}
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True)


def test_broken_model_only_breaks_the_pcos_check(client, make_user, monkeypatch, tmp_path):
    (tmp_path / "pcos_app_model.joblib").write_bytes(b"not a model")
    monkeypatch.setattr(pcos_model, "_model", None)
    good_dir = pcos_model.APP_DEPLOYMENT_DIR
    monkeypatch.setattr(pcos_model, "APP_DEPLOYMENT_DIR", str(tmp_path))

    r = client.post("/predict", json=VALID_PREDICT_BODY)
    assert r.status_code == 503
    assert "isn't available" in r.get_json()["detail"]
    assert client.get("/").status_code == 200
    user = make_user()
    r = client.post("/signin", json={"email": user["email"], "password": user["password"]})
    assert r.status_code == 200

    # Once the files are fixed the next check works, without a restart.
    for name in ("pcos_app_model.joblib", "pcos_app_scaler.joblib", "model_metadata.json"):
        shutil.copy(os.path.join(good_dir, name), tmp_path / name)
    assert client.post("/predict", json=VALID_PREDICT_BODY).status_code == 200


@pytest.mark.parametrize("field, value", [
    ("age_yrs", -500),
    ("age_yrs", "nan"),
    ("age_yrs", float("nan")),
    ("age_yrs", "inf"),
    ("age_yrs", 10**400),
    ("age_yrs", True),
    ("age_yrs", None),
    ("age_yrs", [28]),
    ("age_yrs", ""),
    ("height_cm", 0),
    ("weight_kg", -60),
    ("cycle_length_days", 28),
])
def test_nonsense_numbers_are_refused(client, field, value):
    r = client.post("/predict", json={**VALID_PREDICT_BODY, field: value})
    assert r.status_code == 422
    assert field in r.get_json()["detail"]


@pytest.mark.parametrize("field", pcos_model.PCOS_NUMERIC_RANGES)
def test_range_limits(client, field):
    low, high = pcos_model.PCOS_NUMERIC_RANGES[field]
    for value, status in ((low, 200), (high, 200), (low - 0.1, 422), (high + 0.1, 422)):
        r = client.post("/predict", json={**VALID_PREDICT_BODY, field: value})
        assert r.status_code == status, (field, value, r.get_json())
