"""
train_pcos_datasets.py

Trains PCOS models one dataset at a time, then on all three merged, the
way the dataset comparison (research/dataset_comparison/) set out:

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
  3. India self-report survey (Kaggle sahilkoli04/pcos2023), on its 13
     answers. Saved to app_deployment/india/, not served (labels are
     self-reported and the app's form asks different questions).
  4. Merged: all three datasets on the 4 fields they share (age, BMI,
     irregular cycle, hirsutism). Each source keeps the same held-out 20%
     as in its own run, so merged and single-source models are scored on
     exactly the same women. Also scored leave-one-source-out (train on
     two datasets, test on the third). Saved to app_deployment/merged/,
     not served: /predict needs the app's 22 inputs.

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
(it fetches the Pakistan and India files; Kerala is already in data/):
    python src/train_pcos_datasets.py

Writes:
    app_deployment/pcos_app_model.joblib, pcos_app_scaler.joblib,
    model_metadata.json                       (Kerala, served by /predict)
    app_deployment/pakistan/*, india/*, merged/*   (not served)
    results/pcos_datasets/*.csv, REPORT.md         (all scores)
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
from sklearn.impute import SimpleImputer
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
INDIA_CSV = os.path.join(ROOT, "research", "dataset_comparison", "data",
                         "india_survey", "CLEAN- PCOS SURVEY SPREADSHEET.csv")
INDIA_URL = "https://www.kaggle.com/api/v1/datasets/download/sahilkoli04/pcos2023"
DEPLOY = os.path.join(ROOT, "app_deployment")
OUT = os.path.join(ROOT, "results", "pcos_datasets")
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

INDIA_FEATURES = [
    "age", "bmi", "months_between_periods", "periods_regular", "period_days",
    "weight_gain", "hirsutism", "skin_darkening", "hair_loss", "acne",
    "fast_food", "regular_exercise", "mood_swings",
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


def load_india():
    if not os.path.exists(INDIA_CSV):
        raise SystemExit(f"[ERROR] {INDIA_CSV} is missing. Download the zip from "
                         f"{INDIA_URL} (or run download_datasets.py).")
    d = pd.read_csv(INDIA_CSV)
    d.columns = [f"c{i}" for i in range(d.shape[1])]  # the headers are long questions
    before = len(d)
    d = d.drop_duplicates().reset_index(drop=True)
    print(f"[INFO] India: dropped {before - len(d)} duplicated rows, {len(d)} left.")
    # A few heights were typed in feet; those get BMI = NaN, filled with the
    # training median inside the pipeline.
    height_cm = d["c2"].where(d["c2"] > 100, np.nan)
    X = pd.DataFrame({
        "age": d["c0"],
        "bmi": d["c1"] / (height_cm / 100) ** 2,
        "months_between_periods": d["c4"],
        "periods_regular": d["c14"],
        "period_days": d["c15"],
        "weight_gain": d["c5"],
        "hirsutism": d["c6"],
        "skin_darkening": d["c7"],
        "hair_loss": d["c8"],
        "acne": d["c9"],
        "fast_food": d["c10"],
        "regular_exercise": d["c11"],
        "mood_swings": d["c13"],
    }).astype(float)
    y = d["c12"].astype(int)  # "Have you been diagnosed with PCOS/PCOD?"
    shared = pd.DataFrame({
        "age": X["age"], "bmi": X["bmi"],
        "irregular_cycle": ((X["periods_regular"] == 0) |
                            (X["months_between_periods"] > 1)).astype(int),
        "hirsutism": X["hirsutism"],
    })
    return X, y, shared


# ------------------------------------------------------------- training
def split(y):
    """The held-out 20% for a dataset. Same seed and stratification as
    train(), so the merged run tests on exactly the same rows."""
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=y,
                            random_state=SEED)


def prep(est):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def train(name, X, y):
    """Select by repeated CV on 80%, score once on the held-out 20%,
    then refit the calibrated winner on all rows."""
    print(f"\n=== {name}: {len(X)} rows, {X.shape[1]} features, "
          f"{y.mean():.0%} PCOS ===")
    tr, te = split(y)
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)

    cv_rows = []
    for model_name, est in candidates().items():
        r = cross_validate(prep(est), X_tr, y_tr,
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
        # Imputer + scaler are saved together as the "scaler" so the
        # server's scaler.transform() -> model.predict() flow still works.
        scaler = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xf)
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


def merged(sources):
    """All three datasets on their 4 shared fields.

    sources: {name: (shared_X, y)}. Each source keeps the held-out 20% from
    its own run. Returns the fitted merged model plus three score tables:
      per_source  merged model vs a single-source model on the same 4 fields,
                  both scored on that source's held-out 20%
      loso        leave one source out: train on two, test on all of the third
      cv          5x5 CV of every candidate on the merged 80%
    """
    parts_tr, parts_te = [], {}
    for name, (Xs, ys) in sources.items():
        tr, te = split(ys)
        parts_tr.append((name, Xs.iloc[tr], ys.iloc[tr]))
        parts_te[name] = (Xs.iloc[te], ys.iloc[te])
    X_tr = pd.concat([p[1] for p in parts_tr], ignore_index=True)
    y_tr = pd.concat([p[2] for p in parts_tr], ignore_index=True)
    print(f"\n=== Merged (3 datasets, 4 shared fields): {len(X_tr)} training rows ===")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    cv_rows = []
    for model_name, est in candidates().items():
        r = cross_validate(prep(est), X_tr, y_tr, cv=cv, scoring=SCORING)
        row = {"dataset": "Merged (4 shared fields)", "model": model_name}
        for m in SCORING:
            row[m] = r[f"test_{m}"].mean()
        row["accuracy_std"] = r["test_accuracy"].std()
        cv_rows.append(row)
        print(f"  {model_name:<18} acc={row['accuracy']:.3f} f1={row['f1']:.3f} auc={row['auc']:.3f}")
    cv_df = pd.DataFrame(cv_rows)
    best = cv_df.sort_values(["f1", "auc"], ascending=False).iloc[0]["model"]
    print(f"  -> best by mean CV F1: {best}")

    def fit(Xf, yf):
        scaler = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xf)
        model = CalibratedClassifierCV(clone(candidates()[best]), method="sigmoid", cv=5)
        model.fit(scaler.transform(Xf), yf)
        return scaler, model

    def score(scaler, model, Xe, ye):
        Xs = scaler.transform(Xe)
        return scores(ye, model.predict(Xs), model.predict_proba(Xs)[:, 1])

    m_scaler, m_model = fit(X_tr, y_tr)
    per_source = []
    all_X = pd.concat([v[0] for v in parts_te.values()], ignore_index=True)
    all_y = pd.concat([v[1] for v in parts_te.values()], ignore_index=True)
    for name, (Xe, ye) in list(parts_te.items()) + [("All three", (all_X, all_y))]:
        s_m = score(m_scaler, m_model, Xe, ye)
        s_m.update({"tested_on": name, "trained_on": "Merged (3 datasets)", "model": best})
        per_source.append(s_m)
        if name in sources:
            own = next(p for p in parts_tr if p[0] == name)
            o_scaler, o_model = fit(own[1], own[2])
            s_o = score(o_scaler, o_model, Xe, ye)
            s_o.update({"tested_on": name, "trained_on": f"{name} only", "model": best})
            per_source.append(s_o)
            print(f"  test {name}: merged acc={s_m['accuracy']:.3f} f1={s_m['f1']:.3f} | "
                  f"own-only acc={s_o['accuracy']:.3f} f1={s_o['f1']:.3f}")
        else:
            print(f"  test all three: merged acc={s_m['accuracy']:.3f} f1={s_m['f1']:.3f}")

    loso = []
    for held in sources:
        Xa = pd.concat([sources[n][0] for n in sources if n != held], ignore_index=True)
        ya = pd.concat([sources[n][1] for n in sources if n != held], ignore_index=True)
        sc, mo = fit(Xa, ya)
        s = score(sc, mo, *sources[held])
        s.update({"held_out_source": held, "train_rows": len(Xa),
                  "test_rows": len(sources[held][1])})
        loso.append(s)
        print(f"  leave out {held}: acc={s['accuracy']:.3f} sens={s['sensitivity']:.3f} "
              f"spec={s['specificity']:.3f} auc={s['auc']:.3f}")

    all_rows = pd.concat([v[0] for v in sources.values()], ignore_index=True)
    all_lab = pd.concat([v[1] for v in sources.values()], ignore_index=True)
    final_scaler, final_model = fit(all_rows, all_lab)
    return (best, final_scaler, final_model, cv_df,
            pd.DataFrame(per_source), pd.DataFrame(loso), len(all_rows))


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


def save_reference(folder, prefix, best, scaler, model, cv_df, test, trained_on,
                   features, encoding, why_not_served):
    out = os.path.join(DEPLOY, folder)
    os.makedirs(out, exist_ok=True)
    joblib.dump(model, os.path.join(out, f"pcos_{prefix}_model.joblib"), compress=3)
    joblib.dump(scaler, os.path.join(out, f"pcos_{prefix}_scaler.joblib"), compress=3)
    metadata = {
        "model_name": best,
        "calibrated": True,
        "served": False,
        "why_not_served": why_not_served,
        "trained_on": trained_on,
        "trained_with": "src/train_pcos_datasets.py",
        "sklearn_version": sklearn.__version__,
        "feature_order": features,
        "encoding": encoding,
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


def write_report(cv_all, tests, per_source, loso, merged_best):
    os.makedirs(OUT, exist_ok=True)
    cv_all.to_csv(os.path.join(OUT, "cv_all_models.csv"), index=False)
    tests.to_csv(os.path.join(OUT, "held_out_test.csv"), index=False)
    per_source.to_csv(os.path.join(OUT, "merged_vs_single.csv"), index=False)
    loso.to_csv(os.path.join(OUT, "leave_one_source_out.csv"), index=False)

    head = "| Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |"
    def cells(r):
        return (f"| {pct(r['accuracy'])} | {pct(r['sensitivity'])} | {pct(r['specificity'])} | "
                f"{pct(r['precision'])} | {r['f1']:.3f} | {r['auc']:.3f} |")

    lines = ["# PCOS models: Kerala, Pakistan, India, then all three merged", "",
             "Each dataset was first trained on its own. A stratified 20% test split was held "
             "out first. Models were compared with 5x repeated stratified 5-fold CV on the other "
             "80% (25 splits), the best mean F1 was calibrated and scored once on the "
             "held-out 20%, then refitted on all rows.", "",
             "## 1. Each dataset on its own inputs (held-out 20%)", "",
             "| Dataset | Rows | Inputs | Model " + head,
             "|---|---|---|---|---|---|---|---|---|---|"]
    meta = {"Kerala clinical": ("540", "22 app inputs (labs, ultrasound, symptoms)"),
            "Pakistan case-control": ("240", "9 history/symptom fields, no labs"),
            "India survey": ("464", "13 self-reported answers")}
    for _, t in tests.iterrows():
        rows, inputs = meta[t["dataset"]]
        lines.append(f"| {t['dataset']} | {rows} | {inputs} | {t['model']} " + cells(t))
    lines += ["", "## 2. Merged: all three on the 4 fields they share", "",
              "The only fields all three datasets have are age, BMI, irregular cycle and "
              "hirsutism. Each source keeps its held-out 20% from step 1. The merged model "
              f"({merged_best}) trains on the other 80% of all three. For a fair comparison, "
              "each row also shows a model trained on that source alone, with the same 4 fields "
              "and the same model type.", "",
              "| Tested on (held-out 20%) | Trained on " + head,
              "|---|---|---|---|---|---|---|---|"]
    for _, r in per_source.iterrows():
        lines.append(f"| {r['tested_on']} | {r['trained_on']} " + cells(r))
    lines += ["", "### Leave one source out (train on two datasets, test on all of the third)", "",
              "This is the closest test of meeting women from a new place.", "",
              "| Held-out source | Train rows | Test rows " + head,
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in loso.iterrows():
        lines.append(f"| {r['held_out_source']} | {r['train_rows']} | {r['test_rows']} " + cells(r))
    lines += ["", "## Every candidate (mean over 25 CV splits on the 80% training part)", "",
              "| Dataset | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in cv_all.iterrows():
        lines.append(f"| {r['dataset']} | {r['model']} | {pct(r['accuracy'])} ±{r['accuracy_std'] * 100:.1f} | "
                     f"{pct(r['sensitivity'])} | {pct(r['specificity'])} | {pct(r['precision'])} | "
                     f"{r['f1']:.3f} | {r['auc']:.3f} |")
    lines += ["", "## What is deployed", "",
              "* `/predict` serves the **Kerala** model (`app_deployment/pcos_app_model.joblib`). "
              "Its 22 inputs are unchanged, so the app needs no update.",
              "* The **Pakistan**, **India** and **merged** models are saved in "
              "`app_deployment/pakistan/`, `india/` and `merged/` for reference and are not served. "
              "The app's form doesn't ask their questions, Pakistan's controls were chosen to have "
              "regular periods, India's labels are self-reported, and the merged model only sees "
              "4 coarse fields.", ""]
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
    save_reference("pakistan", "pakistan", p_best, p_scaler, p_model, p_cv, p_test,
                   "Pakistan case-control (figshare 25481623), 240 unique rows",
                   PAKISTAN_FEATURES,
                   "Age in years, BMI in kg/m2, every other field 1 = yes / married, 0 = no",
                   "Every control in this case-control study has regular periods, so the model "
                   "mostly learns 'irregular periods = PCOS' and does not transfer to other "
                   "populations (see results/pcos_datasets/REPORT.md).")
    print(f"[SAVED] Pakistan {p_best} -> app_deployment/pakistan/ (not served)")

    Xi, yi, si = load_india()
    i_best, i_scaler, i_model, i_cv, i_test = train("India survey", Xi, yi)
    save_reference("india", "india", i_best, i_scaler, i_model, i_cv, i_test,
                   "India self-report survey (Kaggle sahilkoli04/pcos2023), 464 unique rows",
                   INDIA_FEATURES,
                   "age years; bmi kg/m2; months_between_periods (1 = monthly); period_days; "
                   "every other field 1 = yes, 0 = no",
                   "Labels are self-reported ('have you been diagnosed'), only 22% are PCOS, and "
                   "the app's Detection form does not ask these questions.")
    print(f"[SAVED] India {i_best} -> app_deployment/india/ (not served)")

    m_best, m_scaler, m_model, m_cv, per_source, loso, m_rows = merged({
        "Kerala clinical": (sk, yk), "Pakistan case-control": (sp, yp),
        "India survey": (si, yi)})
    m_test = per_source[(per_source["tested_on"] == "All three")].iloc[0].to_dict()
    save_reference("merged", "merged", m_best, m_scaler, m_model, m_cv, m_test,
                   f"Kerala + Pakistan + India merged on shared fields, {m_rows} rows",
                   SHARED,
                   "age years; bmi kg/m2; irregular_cycle and hirsutism 1 = yes, 0 = no",
                   "/predict takes the app's 22 inputs. This model only sees 4 coarse fields and "
                   "does worse than the Kerala model on Kerala women.")
    print(f"[SAVED] Merged {m_best} -> app_deployment/merged/ (not served)")

    write_report(pd.concat([k_cv, p_cv, i_cv, m_cv], ignore_index=True),
                 pd.DataFrame([k_test, p_test, i_test]), per_source, loso, m_best)
    print(f"[SAVED] {os.path.relpath(OUT, ROOT)}/REPORT.md")


if __name__ == "__main__":
    main()
