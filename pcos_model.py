"""
pcos_model.py

The deployed PCOS model: loading it, checking the form values, and
running a prediction.

The model is loaded the first time someone runs a PCOS check, not when
the server starts. scikit-learn and joblib are imported at the same
moment. So if the model files or those libraries are broken (wrong
scikit-learn version, disk quota full, half-finished install), only
/predict fails, with a 503: sign-in, chat and everything else keep
working. A failed load is not remembered, so the next check tries again.
"""

import json
import math
import os
import threading

APP_DEPLOYMENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_deployment")

# Allowed [min, max] for every numeric field. Must match _rangeFor in the
# app's lib/screens/pcos_screen.dart, which shows the same limits in the
# form. Wide on purpose: they stop typos and nonsense, not unusual people.
PCOS_NUMERIC_RANGES = {
    "age_yrs": (10, 100),
    "weight_kg": (20, 350),
    "height_cm": (100, 250),
    "cycle_length_days": (0, 15),  # period length in days, not cycle length
    "prl": (0, 1000),
    "vit_d3": (0, 200),
    "prg": (0, 1000),
    "rbs": (0, 1000),
    "bp_systolic": (50, 250),
    "bp_diastolic": (30, 150),
    "follicle_no_l": (0, 100),
    "follicle_no_r": (0, 100),
    "avg_f_size_l": (0, 50),
    "avg_f_size_r": (0, 50),
    "endometrium": (0, 50),
}


class ModelUnavailableError(Exception):
    """The PCOS model (or a library it needs) could not be loaded."""


class PcosModel:
    """The classifier, its scaler, and the metadata they were saved with."""

    def __init__(self, classifier, scaler, metadata: dict):
        self.classifier = classifier
        self.scaler = scaler
        self.name = metadata["model_name"]
        self.feature_order = metadata["feature_order"]
        self.cycle_encoding = metadata["categorical_encodings"]["Cycle(R/I)"]
        self.binary_encoding = metadata["categorical_encodings"]["binary_encoding"]

    def predict(self, features: list[float]) -> tuple[bool, float]:
        """Returns (has_pcos, probability) for a feature_vector()."""
        scaled = self.scaler.transform([features])
        has_pcos = self.classifier.predict(scaled)[0] == 1
        probability = self.classifier.predict_proba(scaled)[0][1]  # class 1 = PCOS
        return bool(has_pcos), float(probability)

    def feature_vector(self, data: dict) -> list[float]:
        """The form values in the EXACT order the model was trained on.
        Raises ValueError, with a message fit to show the user, if a
        field is not usable."""
        n = {field: parse_number(data[field], field) for field in PCOS_NUMERIC_RANGES}

        def yes_no(field):
            return _encode(data[field], field, self.binary_encoding)

        values_by_name = {
            "Age (yrs)": n["age_yrs"],
            "BMI": n["weight_kg"] / ((n["height_cm"] / 100) ** 2),
            "Cycle(R/I)": _encode(data["cycle_regularity"], "cycle_regularity", self.cycle_encoding),
            "Cycle length(days)": n["cycle_length_days"],
            "PRL(ng/mL)": n["prl"],
            "Vit D3 (ng/mL)": n["vit_d3"],
            "PRG(ng/mL)": n["prg"],
            "RBS(mg/dl)": n["rbs"],
            "BP _Systolic (mmHg)": n["bp_systolic"],
            "BP _Diastolic (mmHg)": n["bp_diastolic"],
            "Follicle No. (L)": n["follicle_no_l"],
            "Follicle No. (R)": n["follicle_no_r"],
            "Avg. F size (L) (mm)": n["avg_f_size_l"],
            "Avg. F size (R) (mm)": n["avg_f_size_r"],
            "Endometrium (mm)": n["endometrium"],
            "Weight gain(Y/N)": yes_no("weight_gain"),
            "hair growth(Y/N)": yes_no("hair_growth"),
            "Skin darkening (Y/N)": yes_no("skin_darkening"),
            "Hair loss(Y/N)": yes_no("hair_loss"),
            "Pimples(Y/N)": yes_no("pimples"),
            "Fast food (Y/N)": yes_no("fast_food"),
            "Reg.Exercise(Y/N)": yes_no("regular_exercise"),
        }
        return [float(values_by_name[name]) for name in self.feature_order]


def parse_number(value, field: str) -> float:
    """A real number inside the field's allowed range, or ValueError.
    Rejects "nan" and "inf", which float() accepts, and true/false."""
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a number.")
    low, high = PCOS_NUMERIC_RANGES[field]
    if not low <= number <= high:
        raise ValueError(f"{field} must be between {low} and {high}.")
    return number


def _encode(value, field: str, encoding: dict) -> int:
    """Turns a choice such as 'Yes' or 'Irregular' (any case) into the
    number the model was trained with."""
    normalized = str(value).strip().capitalize()
    if normalized not in encoding:
        choices = " or ".join(f"'{choice}'" for choice in encoding)
        raise ValueError(f"{field} must be {choices}.")
    return encoding[normalized]


def _load_metadata() -> dict:
    with open(os.path.join(APP_DEPLOYMENT_DIR, "model_metadata.json"), encoding="utf-8") as f:
        return json.load(f)


def model_name() -> str | None:
    """The deployed model's name, without loading the model itself."""
    try:
        return _load_metadata()["model_name"]
    except (OSError, ValueError, KeyError):
        return None


_model: PcosModel | None = None
_load_lock = threading.Lock()


def get_model() -> PcosModel:
    """The model, loaded on first use. Raises ModelUnavailableError."""
    global _model
    if _model is None:
        with _load_lock:
            if _model is None:
                try:
                    import joblib

                    _model = PcosModel(
                        joblib.load(os.path.join(APP_DEPLOYMENT_DIR, "pcos_app_model.joblib")),
                        joblib.load(os.path.join(APP_DEPLOYMENT_DIR, "pcos_app_scaler.joblib")),
                        _load_metadata(),
                    )
                except Exception as exc:
                    raise ModelUnavailableError("The PCOS model could not be loaded") from exc
    return _model
