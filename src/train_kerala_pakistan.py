"""
train_kerala_pakistan.py

Trains PCOS models one dataset at a time, the way the dataset comparison
(research/dataset_comparison/) recommended:

  1. Kerala clinical (10 hospitals in Kerala, India, clinician diagnosis),
     on the 22 inputs the app's Detection form already sends. This model
     replaces app_deployment/pcos_app_model.joblib and is what /predict
     serves.
  2. Pakistan case-control (figshare 25481623), on its 9 history and
     symptom fields. The FSH/LH flags and ovarian cyst count are left out
     because no control in that study has them, so they give the answer
     away. This model is saved to app_deployment/pakistan/ for reference
     only. It is NOT served, because the study's controls were picked
     to have regular periods, so it does not generalise (see the report).
  3. A cross-dataset check on the 4 fields both datasets share
     (age, BMI, irregular cycle, hirsutism): train on one, test on the other.

How each model is chosen and scored:
  * A stratified 20% test split is held out first and never touched
    during selection.
  * On the other 80%, every candidate is scored with 5x repeated
    stratified 5-fold cross-validation (25 splits). The best mean F1 wins.
  * The winner is wrapped in sigmoid calibration (so /predict returns a
    meaningful probability), fitted on the 80%, and scored once on the
    held-out 20%.
  * The saved model is then refitted on 100% of the rows.

Only scikit-learn models are candidates, so the server needs nothing new
installed to load the result.

Run from the repository root, after
    python research/dataset_comparison/download_datasets.py
(or just download the Pakistan file, see PAKISTAN_URL below):
    python src/train_kerala_pakistan.py

Writes:
    app_deployment/pcos_app_model.joblib, pcos_app_scaler.joblib,
    model_metadata.json                       (Kerala, served by /predict)
    app_deployment/pakistan/*                 (Pakistan, not served)
    results/kerala_pakistan/*.csv, REPORT.md  (all scores)
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             make_scorer, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KERALA_CSV = os.path.join(ROOT, "data", "cleaned", "pcos_without_infertility_clean.csv")
PAKISTAN_XLSX = os.path.join(ROOT, "research", "dataset_comparison", "data",
                             "pakistan_case_control", "PCOS data.xlsx")
PAKISTAN_URL = "https://ndownloader.figshare.com/files/45281002"
DEPLOY = os.path.join(ROOT, "app_deployment")
OUT = os.path.join(ROOT, "results", "kerala_pakistan")
SEED = 42

# The 22 inputs the app's Detection form sends, in the order /predict
# builds its feature vector (main_flask.build_feature_vector).
KERALA_FEATURES = [
    "Age (yrs)", "BMI", "Cycle(R/I)", "Cycle length(days)", "PRL(ng/mL)",
    "Vit D3 (ng/mL)", "PRG(ng/mL)", "RBS(mg/dl)", "BP _Systolic (mmHg)",
    "BP _Diastolic (mmHg)", "Follicle No. (L)", "Follicle No. (R)",
    "Avg. F size (L) (mm)", "Avg. F size (R) (mm)", "Endometrium (mm)",
    "Weight gain(Y/N)", "hair growth(Y/N)", "Skin darkening (Y/N)",
    "Hair loss(Y/N)", "Pimples(Y/N)", "Fast food (Y/N)", "Reg.Exercise(Y/N)",
]
KERALA_YES_NO = KERALA_FEATURES[15:]

PAKISTAN_FEATURES = [
    "Age", "BMI", "Marital Status", "Menstrual Irregularity", "Hirutism",
    "Family History of PCOS", "Vitamins", "Diabetes", "Blood Pressure",
]

SHARED = ["age", "bmi", "irregular_cycle", "hirsutism"]


def candidates():
    return {
        "LogisticRegression": LogisticRegression(max_iter=3000, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=400, random_state=SEED),
        "GradientBoosting": GradientBoostingClassifier(random_state=SEED),
        "SVM": SVC(kernel="rbf", random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "NaiveBayes": GaussianNB(),
    }


SCORING = {
    "accuracy": "accuracy",
    "sensitivity": "recall",
    "specificity": make_scorer(recall_score, pos_label=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": "f1",
    "auc": "roc_auc",
}


def scores(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred),
        "specificity": recall_score(y_true, y_pred, pos_label=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
    }


# ------------------------------------------------------------- datasets
def load_kerala():
    d = pd.read_csv(KERALA_CSV)
    d.loc[d["Cycle(R/I)"] == 5, "Cycle(R/I)"] = 4  # one documented data-entry typo
    X = d[KERALA_FEATURES].astype(float)
    y = d["PCOS (Y/N)"].astype(int)
    shared = pd.DataFrame({
        "age": X["Age (yrs)"], "bmi": X["BMI"],
        "irregular_cycle": (X["Cycle(R/I)"] == 4).astype(int),
        "hirsutism": X["hair growth(Y/N)"],
    })
    return X, y, shared


def load_pakistan():
    if not os.path.exists(PAKISTAN_XLSX):
        raise SystemExit(f"[ERROR] {PAKISTAN_XLSX} is missing. Download it from "
                         f"{PAKISTAN_URL} (or run download_datasets.py).")
    d = pd.read_excel(PAKISTAN_XLSX, sheet_name="Sheet2")  # numerically coded sheet
    d.columns = [str(c).strip().replace("\n", " ") for c in d.columns]
    before = len(d)
    # 80 rows repeat another row in every column except ID: drop them
    # before splitting, or copies land on both sides of the test split.
    d = d.drop_duplicates(subset=[c for c in d.columns if c != "ID"])
    print(f"[INFO] Pakistan: dropped {before - len(d)} duplicated rows, {len(d)} left.")
    # A few BMI cells use a decimal comma ("28,7").
    X = d[PAKISTAN_FEATURES].apply(lambda c: pd.to_numeric(
        c.astype(str).str.replace(",", ".", regex=False))).astype(float)
    y = d["Phenotype"].astype(int)
    shared = pd.DataFrame({
        "age": X["Age"], "bmi": X["BMI"],
        "irregular_cycle": X["Menstrual Irregularity"], "hirsutism": X["Hirutism"],
    })
    return X, y, shared


# ------------------------------------------------------------- training
def train(name, X, y):
    """Select by repeated CV on 80%, score once on the held-out 20%,
    then refit the calibrated winner on all rows."""
    print(f"\n=== {name}: {len(X)} rows, {X.shape[1]} features, "
          f"{y.mean():.0%} PCOS ===")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)

    cv_rows = []
    for model_name, est in candidates().items():
        r = cross_validate(make_pipeline(StandardScaler(), est), X_tr, y_tr,
                           cv=cv, scoring=SCORING)
        row = {"dataset": name, "model": model_name}
        for m in SCORING:
            row[m] = r[f"test_{m}"].mean()
        row["accuracy_std"] = r["test_accuracy"].std()
        cv_rows.append(row)
        print(f"  {model_name:<18} acc={row['accuracy']:.3f}±{row['accuracy_std']:.3f} "
              f"sens={row['sensitivity']:.3f} spec={row['specificity']:.3f} "
              f"f1={row['f1']:.3f} auc={row['auc']:.3f}")
    cv_df = pd.DataFrame(cv_rows)
    best = cv_df.sort_values(["f1", "auc"], ascending=False).iloc[0]["model"]
    print(f"  -> best by mean CV F1: {best}")

    def fit_calibrated(Xf, yf):
        scaler = StandardScaler().fit(Xf)
        model = CalibratedClassifierCV(clone(candidates()[best]), method="sigmoid", cv=5)
        model.fit(scaler.transform(Xf), yf)
        return scaler, model

    scaler, model = fit_calibrated(X_tr, y_tr)
    Xs = scaler.transform(X_te)
    test = scores(y_te, model.predict(Xs), model.predict_proba(Xs)[:, 1])
    test.update({"dataset": name, "model": best, "test_rows": len(X_te)})
    print("  held-out 20%: " + ", ".join(
        f"{k}={v:.3f}" for k, v in test.items() if isinstance(v, float)))

    final_scaler, final_model = fit_calibrated(X, y)
    return best, final_scaler, final_model, cv_df, test


def cross_dataset(kerala, pakistan):
    """Train on one dataset's 4 shared fields, test on the other's."""
    rows = []
    for (tr_name, (Xa, ya)), (te_name, (Xb, yb)) in [
            (("Kerala", kerala), ("Pakistan", pakistan)),
            (("Pakistan", pakistan), ("Kerala", kerala))]:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        pipe.fit(Xa[SHARED], ya)
        s = scores(yb, pipe.predict(Xb[SHARED]), pipe.predict_proba(Xb[SHARED])[:, 1])
        s.update({"trained_on": tr_name, "tested_on": te_name})
        rows.append(s)
        print(f"  train {tr_name} -> test {te_name}: acc={s['accuracy']:.3f} "
              f"sens={s['sensitivity']:.3f} spec={s['specificity']:.3f} auc={s['auc']:.3f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------- saving
def save_kerala(best, scaler, model, cv_df, test):
    joblib.dump(model, os.path.join(DEPLOY, "pcos_app_model.joblib"), compress=3)
    joblib.dump(scaler, os.path.join(DEPLOY, "pcos_app_scaler.joblib"), compress=3)
    metadata = {
        "model_name": best,
        "calibrated": True,
        "trained_on": "Kerala clinical (Kaggle prasoonkottarathil/polycystic-ovary-syndrome-pcos), 540 rows",
        "trained_with": "src/train_kerala_pakistan.py",
        "sklearn_version": sklearn.__version__,
        "feature_order": KERALA_FEATURES,
        "categorical_encodings": {
            "Cycle(R/I)": {"Regular": 2, "Irregular": 4},
            "binary_yes_no_fields": KERALA_YES_NO,
            "binary_encoding": {"Yes": 1, "No": 0},
        },
        "bmi_formula": "BMI = weight_kg / ((height_cm / 100) ** 2)",
        "selection": "best mean F1 over 5x5 repeated stratified CV on 80% of rows",
        "held_out_test_metrics": {k: v for k, v in test.items() if isinstance(v, float)},
        "all_model_metrics": {
            r["model"]: {m: r[m] for m in ["accuracy", "precision", "sensitivity",
                                           "specificity", "f1", "auc"]}
            for _, r in cv_df.iterrows()
        },
    }
    with open(os.path.join(DEPLOY, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


def save_pakistan(best, scaler, model, cv_df, test):
    out = os.path.join(DEPLOY, "pakistan")
    os.makedirs(out, exist_ok=True)
    joblib.dump(model, os.path.join(out, "pcos_pakistan_model.joblib"), compress=3)
    joblib.dump(scaler, os.path.join(out, "pcos_pakistan_scaler.joblib"), compress=3)
    metadata = {
        "model_name": best,
        "calibrated": True,
        "served": False,
        "why_not_served": ("Every control in this case-control study has regular periods, "
                           "so the model mostly learns 'irregular periods = PCOS'. "
                           "It does not transfer to other populations (see results/kerala_pakistan/REPORT.md)."),
        "trained_on": "Pakistan case-control (figshare 25481623), 240 unique rows",
        "sklearn_version": sklearn.__version__,
        "feature_order": PAKISTAN_FEATURES,
        "encoding": "Age in years, BMI in kg/m2, every other field 1 = yes / married, 0 = no",
        "held_out_test_metrics": {k: v for k, v in test.items() if isinstance(v, float)},
        "all_model_metrics": {
            r["model"]: {m: r[m] for m in ["accuracy", "precision", "sensitivity",
                                           "specificity", "f1", "auc"]}
            for _, r in cv_df.iterrows()
        },
    }
    with open(os.path.join(out, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


def pct(v):
    return f"{v * 100:.1f}%"


def write_report(cv_all, tests, cross):
    os.makedirs(OUT, exist_ok=True)
    cv_all.to_csv(os.path.join(OUT, "cv_all_models.csv"), index=False)
    tests.to_csv(os.path.join(OUT, "held_out_test.csv"), index=False)
    cross.to_csv(os.path.join(OUT, "cross_dataset.csv"), index=False)

    lines = ["# PCOS models: Kerala clinical, then Pakistan case-control", "",
             "Each dataset was trained on its own. A stratified 20% test split was held out "
             "first. Models were compared with 5x repeated stratified 5-fold CV on the other "
             "80% (25 splits), the best mean F1 was calibrated and scored once on the "
             "held-out 20%, then refitted on all rows.", "",
             "## Side by side (held-out 20% test split)", "",
             "| Dataset | Rows | Inputs | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC | Brier |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    meta = {"Kerala clinical": ("540", "22 app inputs (labs, ultrasound, symptoms)"),
            "Pakistan case-control": ("240", "9 history/symptom fields, no labs")}
    for _, t in tests.iterrows():
        rows, inputs = meta[t["dataset"]]
        lines.append(f"| {t['dataset']} | {rows} | {inputs} | {t['model']} | {pct(t['accuracy'])} | "
                     f"{pct(t['sensitivity'])} | {pct(t['specificity'])} | {pct(t['precision'])} | "
                     f"{t['f1']:.3f} | {t['auc']:.3f} | {t['brier']:.3f} |")
    lines += ["", "## Every candidate (mean over 25 CV splits on the 80% training part)", "",
              "| Dataset | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in cv_all.iterrows():
        lines.append(f"| {r['dataset']} | {r['model']} | {pct(r['accuracy'])} ±{r['accuracy_std'] * 100:.1f} | "
                     f"{pct(r['sensitivity'])} | {pct(r['specificity'])} | {pct(r['precision'])} | "
                     f"{r['f1']:.3f} | {r['auc']:.3f} |")
    lines += ["", "## Cross-dataset check (4 shared fields: age, BMI, irregular cycle, hirsutism)", "",
              "| Trained on | Tested on | Accuracy | Sensitivity | Specificity | F1 | AUC |",
              "|---|---|---|---|---|---|---|"]
    for _, c in cross.iterrows():
        lines.append(f"| {c['trained_on']} | {c['tested_on']} | {pct(c['accuracy'])} | "
                     f"{pct(c['sensitivity'])} | {pct(c['specificity'])} | {c['f1']:.3f} | {c['auc']:.3f} |")
    lines += ["", "## What is deployed", "",
              "* `/predict` now serves the **Kerala** model (`app_deployment/pcos_app_model.joblib`). "
              "Its 22 inputs are unchanged, so the app needs no update.",
              "* The **Pakistan** model is saved in `app_deployment/pakistan/` for reference and is "
              "not served. Its controls were chosen to have regular periods, so it mostly learns "
              "\"irregular periods means PCOS\", and the cross-dataset check above shows how "
              "badly that transfers.", ""]
    with open(os.path.join(OUT, "REPORT.md"), "w") as f:
        f.write("\n".join(lines))


def main():
    print(f"[INFO] scikit-learn {sklearn.__version__}")
    Xk, yk, sk = load_kerala()
    k_best, k_scaler, k_model, k_cv, k_test = train("Kerala clinical", Xk, yk)
    save_kerala(k_best, k_scaler, k_model, k_cv, k_test)
    print(f"[SAVED] Kerala {k_best} -> app_deployment/ (served by /predict)")

    Xp, yp, sp = load_pakistan()
    p_best, p_scaler, p_model, p_cv, p_test = train("Pakistan case-control", Xp, yp)
    save_pakistan(p_best, p_scaler, p_model, p_cv, p_test)
    print(f"[SAVED] Pakistan {p_best} -> app_deployment/pakistan/ (not served)")

    print("\n=== Cross-dataset check on shared fields ===")
    cross = cross_dataset((sk, yk), (sp, yp))

    write_report(pd.concat([k_cv, p_cv], ignore_index=True),
                 pd.DataFrame([k_test, p_test]), cross)
    print(f"[SAVED] {os.path.relpath(OUT, ROOT)}/REPORT.md")


if __name__ == "__main__":
    main()
