"""Health check, PCOS prediction and contraception eligibility."""

VALID_PREDICT_BODY = {
    "age_yrs": 28, "weight_kg": 62, "height_cm": 160,
    "cycle_regularity": "Irregular", "cycle_length_days": 6,
    "prl": 20, "vit_d3": 25, "prg": 0.5, "rbs": 95,
    "bp_systolic": 115, "bp_diastolic": 75,
    "follicle_no_l": 12, "follicle_no_r": 13,
    "avg_f_size_l": 15, "avg_f_size_r": 16, "endometrium": 8,
    "weight_gain": "Yes", "hair_growth": "Yes", "skin_darkening": "No",
    "hair_loss": "No", "pimples": "Yes", "fast_food": "Yes",
    "regular_exercise": "No",
}


def test_health_check(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"
    assert r.get_json()["model"]


def test_predict_returns_probability(client):
    r = client.post("/predict", json=VALID_PREDICT_BODY)
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["prediction"] in ("PCOS Detected", "No PCOS Detected")
    assert 0.0 <= body["pcos_probability"] <= 1.0


def test_predict_missing_field(client):
    body = dict(VALID_PREDICT_BODY)
    del body["age_yrs"]
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert "age_yrs" in r.get_json()["detail"]


def test_predict_bad_yes_no_value(client):
    r = client.post("/predict", json={**VALID_PREDICT_BODY, "pimples": "maybe"})
    assert r.status_code == 422


def test_predict_options_preflight(client):
    r = client.options("/predict")
    assert r.status_code == 204


def test_reference_lists(client):
    for path in ("/conditions", "/methods_reference", "/effectiveness"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert isinstance(r.get_json(), list) and r.get_json(), path


def test_eligibility(client):
    condition = client.get("/conditions").get_json()[0]["id"]
    methods = client.get("/methods_reference").get_json()
    r = client.post("/eligibility", json={"condition_ids": [condition]})
    assert r.status_code == 200
    results = r.get_json()
    assert len(results) == len(methods)
    assert all(1 <= item["category"] <= 4 for item in results)


def test_eligibility_unknown_condition(client):
    r = client.post("/eligibility", json={"condition_ids": ["not_a_condition"]})
    assert r.status_code == 422
