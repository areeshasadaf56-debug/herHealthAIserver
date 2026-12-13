"""
Compares PCOS prediction models trained on several public datasets,
separately and merged, with repeated stratified cross-validation.

Run from the repository root, after download_datasets.py:
    python research/dataset_comparison/compare_datasets.py

Outputs go to research/dataset_comparison/results/:
    all_models.csv              every model x every experiment
    best_per_experiment.csv     best model (by F1) for each experiment
    merged_per_source.csv       merged model's scores on each source
    leave_one_source_out.csv    train on 2 sources, test on the 3rd
    dataset_inventory.csv       rows, PCOS share, duplicates per dataset
    REPORT.md                   the comparison in readable form

Nothing here touches app_deployment/ or the live /predict model.
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")
SEED = 42
N_SPLITS, N_REPEATS = 5, 5

# Harmonised feature names shared across sources. Every source is mapped
# onto these names (missing ones are left as NaN in the merged set).
CORE = ["age", "bmi", "irregular_cycle", "hirsutism"]
SYMPTOMS = CORE + ["weight_gain", "skin_darkening", "hair_loss", "acne",
                   "fast_food", "regular_exercise", "period_days"]


# ---------------------------------------------------------------- loaders
def to_numeric(X):
    """Coerce every column to float; '28,7' style decimals become 28.7."""
    return X.apply(lambda c: pd.to_numeric(
        c.astype(str).str.replace(",", ".", regex=False), errors="coerce")
        if not pd.api.types.is_numeric_dtype(c) else c)


def load_kerala():
    """Kottarathil, 10 hospitals in Kerala, India. Clinician diagnosis."""
    d = pd.read_csv(os.path.join(ROOT, "data", "cleaned",
                                 "pcos_without_infertility_clean.csv"))
    d = to_numeric(d)
    d.loc[d["Cycle(R/I)"] == 5, "Cycle(R/I)"] = 4  # one documented typo
    y = d["PCOS (Y/N)"].astype(int)
    full = d.drop(columns=["Sl. No", "Patient File No.", "PCOS (Y/N)"])
    h = pd.DataFrame({
        "age": d["Age (yrs)"],
        "bmi": d["BMI"],
        "irregular_cycle": (d["Cycle(R/I)"] == 4).astype(int),
        "hirsutism": d["hair growth(Y/N)"],
        "weight_gain": d["Weight gain(Y/N)"],
        "skin_darkening": d["Skin darkening (Y/N)"],
        "hair_loss": d["Hair loss(Y/N)"],
        "acne": d["Pimples(Y/N)"],
        "fast_food": d["Fast food (Y/N)"],
        "regular_exercise": d["Reg.Exercise(Y/N)"],
        # In this dataset "Cycle length(days)" is the number of bleeding
        # days (median 5), the same thing the India survey asks.
        "period_days": d["Cycle length(days)"],
    })
    return {"full": full, "harmonised": h, "y": y}


def load_india_survey():
    """Google-Form survey of Indian women (Kaggle sahilkoli04/pcos2023).
    Label is self-reported 'diagnosed with PCOS/PCOD'."""
    f = os.path.join(DATA, "india_survey", "CLEAN- PCOS SURVEY SPREADSHEET.csv")
    d = pd.read_csv(f)
    d.columns = [f"c{i}" for i in range(d.shape[1])]
    d = d.drop_duplicates()
    y = d["c12"].astype(int)
    height_cm = d["c2"].where(d["c2"] > 100, np.nan)  # a few typed feet
    h = pd.DataFrame({
        "age": d["c0"],
        "bmi": d["c1"] / (height_cm / 100) ** 2,
        # 'Are your periods regular?' 1 = yes
        "irregular_cycle": ((d["c14"] == 0) | (d["c4"] > 1)).astype(int),
        "hirsutism": d["c6"],
        "weight_gain": d["c5"],
        "skin_darkening": d["c7"],
        "hair_loss": d["c8"],
        "acne": d["c9"],
        "fast_food": d["c10"],
        "regular_exercise": d["c11"],
        "period_days": d["c15"],
    })
    full = h.assign(mood_swings=d["c13"], blood_group=d["c3"])
    return {"full": full, "harmonised": h, "y": y}


def load_pakistan():
    """Case-control study, Pakistan, 160 PCOS + 160 controls (figshare
    25481623). Sheet2 is the numerically coded copy of Sheet1."""
    f = os.path.join(DATA, "pakistan_case_control", "PCOS data.xlsx")
    d = pd.read_excel(f, sheet_name="Sheet2")
    d.columns = [str(c).strip().replace("\n", " ") for c in d.columns]
    clinical = ["Age", "BMI", "Marital Status", "Menstrual Irregularity",
                "Hirutism", "Family History of PCOS", "Vitamins", "Diabetes",
                "Blood Pressure", "Serum FSH", "Serum LH"]
    # 80 rows repeat another row in every column except ID; drop them.
    d = d.drop_duplicates(subset=[c for c in d.columns if c != "ID"])
    d[["Age", "BMI"]] = to_numeric(d[["Age", "BMI"]])
    y = d["Phenotype"].astype(int)
    full = to_numeric(d[clinical])
    cysts = d["No. Ovarian Cysts"].replace({"NO": 0, ">2": 3}).astype(float)
    h = pd.DataFrame({
        "age": d["Age"],
        "bmi": d["BMI"],
        "irregular_cycle": d["Menstrual Irregularity"],
        "hirsutism": d["Hirutism"],
    })
    no_labs = full.drop(columns=["Serum FSH", "Serum LH"])
    return {"no_labs": no_labs, "full": full,
            "with_cysts": full.assign(ovarian_cysts=cysts),
            "harmonised": h, "y": y}


def load_synthetic_rule_based():
    f = os.path.join(DATA, "synthetic_rule_based", "pcos_dataset.csv")
    d = pd.read_csv(f)
    return {"full": d.drop(columns=["PCOS_Diagnosis"]), "y": d["PCOS_Diagnosis"]}


def load_synthetic_clinical():
    f = os.path.join(DATA, "synthetic_clinical_468", "PCOS Dataset.xlsx")
    d = pd.read_excel(f)
    return {"full": d.drop(columns=["PCOS_Diagnosis"]), "y": d["PCOS_Diagnosis"]}


def load_augmented_kerala():
    f = os.path.join(DATA, "augmented_kerala_2000", "PCOS_extended_dataset.csv")
    d = pd.read_csv(f)
    d.columns = [c.strip() for c in d.columns]
    d = to_numeric(d)
    y = d["PCOS (Y/N)"].astype(int)
    return {"full": d.drop(columns=["Sl. No", "Patient File No.", "PCOS (Y/N)"]),
            "y": y}


# ---------------------------------------------------------------- models
def models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=3000),
        "RandomForest": RandomForestClassifier(n_estimators=400, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                 subsample=0.9, eval_metric="logloss",
                                 random_state=SEED),
        "NaiveBayes": GaussianNB(),
        "SVM": SVC(kernel="rbf", C=1.0, random_state=SEED),
    }


def pipe(est):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), est)


SCORING = {
    "accuracy": "accuracy",
    "sensitivity": "recall",
    "specificity": make_scorer(recall_score, pos_label=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": "f1",
    "roc_auc": "roc_auc",
}
METRICS = list(SCORING)


def evaluate(X, y):
    X = to_numeric(X)
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                 random_state=SEED)
    rows = []
    for name, est in models().items():
        r = cross_validate(pipe(est), X, y, cv=cv, scoring=SCORING)
        row = {"model": name}
        for m in METRICS:
            row[m] = r[f"test_{m}"].mean()
            row[f"{m}_sd"] = r[f"test_{m}"].std()
        rows.append(row)
    return rows


def scores(y, pred, score):
    return {
        "accuracy": accuracy_score(y, pred),
        "sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": recall_score(y, pred, pos_label=0, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score) if len(set(y)) > 1 else np.nan,
    }


def proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def merged_per_source(X, y, source, est):
    """Cross-validated predictions on the merged set, scored per source.
    Folds are stratified on source+label so every fold has every source."""
    key = source.astype(str) + "_" + y.astype(str)
    rows = []
    for rep in range(N_REPEATS):
        pred = pd.Series(index=y.index, dtype=float)
        score = pd.Series(index=y.index, dtype=float)
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED + rep)
        for tr, te in skf.split(X, key):
            m = pipe(clone(est)).fit(X.iloc[tr], y.iloc[tr])
            pred.iloc[te] = m.predict(X.iloc[te])
            score.iloc[te] = proba(m, X.iloc[te])
        for s in sorted(source.unique()):
            mask = source == s
            rows.append({"source": s, "repeat": rep,
                         **scores(y[mask], pred[mask], score[mask])})
        rows.append({"source": "ALL (merged)", "repeat": rep,
                     **scores(y, pred, score)})
    df = pd.DataFrame(rows)
    return df.groupby("source", sort=False)[METRICS].mean().reset_index()


def leave_one_source_out(X, y, source, est):
    rows = []
    for s in sorted(source.unique()):
        tr, te = source != s, source == s
        m = pipe(clone(est)).fit(X[tr], y[tr])
        rows.append({"held_out_source": s, "train_rows": int(tr.sum()),
                     "test_rows": int(te.sum()),
                     **scores(y[te], m.predict(X[te]), proba(m, X[te]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    kerala, india, pak = load_kerala(), load_india_survey(), load_pakistan()
    syn_rule, syn_clin, aug = (load_synthetic_rule_based(),
                               load_synthetic_clinical(), load_augmented_kerala())

    # experiment id -> (dataset label, data kind, feature set label, X, y)
    exps = [
        ("1a", "Kerala clinical (India)", "real", "all 41 columns (labs + ultrasound)",
         kerala["full"], kerala["y"]),
        ("1b", "Kerala clinical (India)", "real", "11 self-reported symptoms",
         kerala["harmonised"][SYMPTOMS], kerala["y"]),
        ("2", "India self-report survey", "real", "13 self-reported answers",
         india["full"], india["y"]),
        ("3a", "Pakistan case-control", "real", "9 history/symptom fields, no labs or ultrasound",
         pak["no_labs"], pak["y"]),
        ("3b", "Pakistan case-control", "real (leaky)", "+ FSH/LH abnormal flags",
         pak["full"], pak["y"]),
        ("3c", "Pakistan case-control", "real (leaky)", "+ FSH/LH flags + ovarian cyst count",
         pak["with_cysts"], pak["y"]),
    ]

    # Merged sets: three real sources mapped onto shared names.
    parts = [("Kerala", kerala), ("India survey", india), ("Pakistan", pak)]
    merged = pd.concat(
        [p["harmonised"].reindex(columns=SYMPTOMS).assign(source=n, label=p["y"].values)
         for n, p in parts], ignore_index=True)
    merged[SYMPTOMS] = to_numeric(merged[SYMPTOMS])
    # Each source is already de-duplicated on its own full columns. Do not
    # de-duplicate again on the few harmonised columns: different women
    # can share age/BMI/symptoms. Only count rows repeated across sources.
    feat_key = pd.util.hash_pandas_object(merged[SYMPTOMS].round(4), index=False)
    per_key_sources = merged.groupby(feat_key)["source"].nunique()
    merged_dupes = int(feat_key.map(per_key_sources).gt(1).sum())
    my, msrc = merged["label"].astype(int), merged["source"]
    exps += [
        ("M1", "MERGED Kerala + India + Pakistan", "real", "4 shared: age, BMI, irregular cycle, hirsutism",
         merged[CORE], my),
        ("M2", "MERGED Kerala + India + Pakistan", "real", "11 symptoms (missing filled + flagged)",
         merged[SYMPTOMS], my),
    ]
    km = merged[msrc != "Pakistan"]
    exps += [
        ("M3", "MERGED Kerala + India", "real", "11 self-reported symptoms",
         km[SYMPTOMS], km["label"].astype(int)),
    ]
    exps += [
        ("S1", "Synthetic rule-labelled (Kaggle, 1000)", "SYNTHETIC", "5 columns",
         syn_rule["full"], syn_rule["y"]),
        ("S2", "Synthetic clinical (Kaggle, 468)", "SYNTHETIC", "51 columns",
         syn_clin["full"], syn_clin["y"]),
        ("S3", "Augmented Kerala (Kaggle, 2000)", "AUGMENTED copy of 1a", "41 columns",
         aug["full"], aug["y"]),
    ]

    inv = []
    for eid, ds, kind, fs, X, y in exps:
        inv.append({"experiment": eid, "dataset": ds, "kind": kind, "features": fs,
                    "rows": len(y), "n_features": X.shape[1],
                    "pcos_share": round(float(np.mean(y)), 3)})
    pd.DataFrame(inv).to_csv(os.path.join(OUT, "dataset_inventory.csv"), index=False)

    all_rows = []
    for eid, ds, kind, fs, X, y in exps:
        print(f"[RUN] {eid} {ds} | {fs} | {X.shape}", flush=True)
        for r in evaluate(X, y):
            all_rows.append({"experiment": eid, "dataset": ds, "kind": kind,
                             "features": fs, "rows": len(y), **r})
    allm = pd.DataFrame(all_rows)
    allm.to_csv(os.path.join(OUT, "all_models.csv"), index=False, float_format="%.4f")

    best = allm.loc[allm.groupby("experiment", sort=False)["f1"].idxmax()]
    best.to_csv(os.path.join(OUT, "best_per_experiment.csv"), index=False,
                float_format="%.4f")

    # Per-source and leave-one-source-out for the best merged-M2 model
    m2_best = best.set_index("experiment").loc["M2", "model"]
    est = models()[m2_best]
    ps = merged_per_source(merged[SYMPTOMS], my, msrc, est)
    ps.insert(0, "model", m2_best)
    ps.to_csv(os.path.join(OUT, "merged_per_source.csv"), index=False, float_format="%.4f")
    loso = leave_one_source_out(merged[SYMPTOMS], my, msrc, est)
    loso.insert(0, "model", m2_best)
    loso.to_csv(os.path.join(OUT, "leave_one_source_out.csv"), index=False,
                float_format="%.4f")

    write_report(pd.DataFrame(inv), allm, best, ps, loso, merged_dupes, m2_best)
    print(f"[DONE] results in {OUT}")


def pct(x):
    return f"{100 * x:.1f}%"


def write_report(inv, allm, best, ps, loso, merged_dupes, m2_best):
    L = ["# PCOS dataset comparison", "",
         f"Validation: {N_REPEATS}x repeated stratified {N_SPLITS}-fold cross-validation "
         f"({N_SPLITS * N_REPEATS} train/test splits per model). Scores are means over splits. "
         "Sensitivity = recall for PCOS; specificity = recall for non-PCOS.", "",
         "## Best model per experiment (chosen by F1)", "",
         "| # | Dataset | Kind | Features | Rows | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in best.iterrows():
        L.append(f"| {r.experiment} | {r.dataset} | {r.kind} | {r.features} | {r.rows} | {r.model} | "
                 f"{pct(r.accuracy)} ±{100 * r.accuracy_sd:.1f} | {pct(r.sensitivity)} | "
                 f"{pct(r.specificity)} | {pct(r.precision)} | {r.f1:.3f} | {r.roc_auc:.3f} |")
    L += ["", f"## Merged model ({m2_best}, experiment M2) scored on each source", "",
          "| Source | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |",
          "|---|---|---|---|---|---|---|"]
    for _, r in ps.iterrows():
        L.append(f"| {r.source} | {pct(r.accuracy)} | {pct(r.sensitivity)} | {pct(r.specificity)} | "
                 f"{pct(r.precision)} | {r.f1:.3f} | {r.roc_auc:.3f} |")
    L += ["", "## Leave one source out (train on two sources, test on the third)", "",
          "| Held-out source | Train rows | Test rows | Accuracy | Sensitivity | Specificity | F1 | AUC |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in loso.iterrows():
        L.append(f"| {r.held_out_source} | {r.train_rows} | {r.test_rows} | {pct(r.accuracy)} | "
                 f"{pct(r.sensitivity)} | {pct(r.specificity)} | {r.f1:.3f} | {r.roc_auc:.3f} |")
    L += ["", f"Merged set: each source was de-duplicated on its own columns first; "
          f"{merged_dupes} merged rows have an identical twin in another source (kept, "
          "since they are different women who happen to share a few coarse values).", "",
          "## All models", "",
          "| # | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in allm.iterrows():
        L.append(f"| {r.experiment} | {r.model} | {pct(r.accuracy)} | {pct(r.sensitivity)} | "
                 f"{pct(r.specificity)} | {pct(r.precision)} | {r.f1:.3f} | {r.roc_auc:.3f} |")
    with open(os.path.join(OUT, "REPORT.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
