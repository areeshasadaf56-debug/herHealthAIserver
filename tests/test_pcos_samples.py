"""Six real rows of the Kerala clinical dataset (data/cleaned/
pcos_without_infertility_clean.csv), sent through /predict exactly as
the app sends them. Pins the deployed model's answers so a retrain or a
change to the feature encoding that shifts them is noticed. The same
cases are listed for manual checking in the app in docs/PCOS_TEST_CASES.md.

The deployed model was refitted on all 540 rows, so these rows were
seen in training; its accuracy on unseen people is about 90% (see
app_deployment/model_metadata.json, held_out_test_metrics).
"""

import pytest

CASES = [
    # Kerala row Sl. No 45, diagnosis: PCOS
    (45, {"age_yrs": 29, "weight_kg": 59, "height_cm": 158, "cycle_regularity": "Irregular", "cycle_length_days": 7, "prl": 31.36, "vit_d3": 44.55, "prg": 0.76, "rbs": 100, "bp_systolic": 120, "bp_diastolic": 80, "follicle_no_l": 13, "follicle_no_r": 14, "avg_f_size_l": 16, "avg_f_size_r": 15, "endometrium": 7, "weight_gain": "Yes", "hair_growth": "Yes", "skin_darkening": "Yes", "hair_loss": "Yes", "pimples": "Yes", "fast_food": "Yes", "regular_exercise": "Yes"},
     "PCOS Detected", 0.9841),
    # Kerala row Sl. No 399, diagnosis: PCOS
    (399, {"age_yrs": 36, "weight_kg": 60, "height_cm": 154, "cycle_regularity": "Regular", "cycle_length_days": 4, "prl": 18.35, "vit_d3": 24.6, "prg": 0.48, "rbs": 92, "bp_systolic": 110, "bp_diastolic": 80, "follicle_no_l": 6, "follicle_no_r": 9, "avg_f_size_l": 19, "avg_f_size_r": 17, "endometrium": 5.8, "weight_gain": "Yes", "hair_growth": "Yes", "skin_darkening": "No", "hair_loss": "No", "pimples": "Yes", "fast_food": "Yes", "regular_exercise": "No"},
     "PCOS Detected", 0.835),
    # Kerala row Sl. No 445, diagnosis: PCOS
    (445, {"age_yrs": 27, "weight_kg": 52, "height_cm": 150, "cycle_regularity": "Regular", "cycle_length_days": 5, "prl": 9.12, "vit_d3": 23.6, "prg": 0.25, "rbs": 93, "bp_systolic": 120, "bp_diastolic": 80, "follicle_no_l": 1, "follicle_no_r": 1, "avg_f_size_l": 16, "avg_f_size_r": 17, "endometrium": 8.55, "weight_gain": "No", "hair_growth": "No", "skin_darkening": "No", "hair_loss": "No", "pimples": "No", "fast_food": "Yes", "regular_exercise": "Yes"},
     "PCOS Detected", 0.589),
    # Kerala row Sl. No 140, diagnosis: no PCOS
    (140, {"age_yrs": 35, "weight_kg": 65, "height_cm": 154, "cycle_regularity": "Regular", "cycle_length_days": 5, "prl": 6.6, "vit_d3": 25.8, "prg": 0.44, "rbs": 120, "bp_systolic": 120, "bp_diastolic": 70, "follicle_no_l": 5, "follicle_no_r": 7, "avg_f_size_l": 15, "avg_f_size_r": 13, "endometrium": 8.5, "weight_gain": "No", "hair_growth": "No", "skin_darkening": "No", "hair_loss": "No", "pimples": "No", "fast_food": "No", "regular_exercise": "No"},
     "No PCOS Detected", 0.0029),
    # Kerala row Sl. No 322, diagnosis: no PCOS
    (322, {"age_yrs": 38, "weight_kg": 50, "height_cm": 150, "cycle_regularity": "Irregular", "cycle_length_days": 3, "prl": 32.23, "vit_d3": 29.4, "prg": 0.26, "rbs": 80, "bp_systolic": 110, "bp_diastolic": 80, "follicle_no_l": 5, "follicle_no_r": 11, "avg_f_size_l": 8, "avg_f_size_r": 12, "endometrium": 10.5, "weight_gain": "No", "hair_growth": "No", "skin_darkening": "No", "hair_loss": "Yes", "pimples": "Yes", "fast_food": "Yes", "regular_exercise": "No"},
     "No PCOS Detected", 0.193),
    # Kerala row Sl. No 182, diagnosis: no PCOS
    (182, {"age_yrs": 30, "weight_kg": 59, "height_cm": 167.7, "cycle_regularity": "Regular", "cycle_length_days": 5, "prl": 35.68, "vit_d3": 39.81, "prg": 0.38, "rbs": 116, "bp_systolic": 130, "bp_diastolic": 80, "follicle_no_l": 15, "follicle_no_r": 16, "avg_f_size_l": 13, "avg_f_size_r": 14, "endometrium": 9.3, "weight_gain": "No", "hair_growth": "Yes", "skin_darkening": "Yes", "hair_loss": "No", "pimples": "No", "fast_food": "Yes", "regular_exercise": "Yes"},
     "No PCOS Detected", 0.4091),
]


@pytest.mark.parametrize("sl_no,body,prediction,probability", CASES)
def test_kerala_rows_give_pinned_result(client, sl_no, body, prediction, probability):
    res = client.post("/predict", json=body)
    assert res.status_code == 200, res.get_json()
    out = res.get_json()
    assert out["prediction"] == prediction
    assert out["pcos_probability"] == pytest.approx(probability, abs=1e-4)
