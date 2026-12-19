# PCOS models: Kerala clinical, then Pakistan case-control

Each dataset was trained on its own. A stratified 20% test split was held out first. Models were compared with 5x repeated stratified 5-fold CV on the other 80% (25 splits), the best mean F1 was calibrated and scored once on the held-out 20%, then refitted on all rows.

## Side by side (held-out 20% test split)

| Dataset | Rows | Inputs | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| Kerala clinical | 540 | 22 app inputs (labs, ultrasound, symptoms) | RandomForest | 89.8% | 82.9% | 93.2% | 85.3% | 0.841 | 0.926 | 0.081 |
| Pakistan case-control | 240 | 9 history/symptom fields, no labs | GradientBoosting | 95.8% | 100.0% | 87.5% | 94.1% | 0.970 | 0.998 | 0.042 |

## Every candidate (mean over 25 CV splits on the 80% training part)

| Dataset | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |
|---|---|---|---|---|---|---|---|
| Kerala clinical | LogisticRegression | 89.6% ±2.8 | 81.7% | 93.4% | 86.1% | 0.836 | 0.953 |
| Kerala clinical | RandomForest | 89.8% ±3.1 | 80.1% | 94.6% | 88.1% | 0.837 | 0.958 |
| Kerala clinical | GradientBoosting | 88.5% ±3.3 | 79.9% | 92.7% | 84.4% | 0.819 | 0.942 |
| Kerala clinical | SVM | 89.1% ±3.9 | 79.3% | 93.9% | 86.6% | 0.826 | 0.951 |
| Kerala clinical | KNN | 87.6% ±3.2 | 72.5% | 95.0% | 88.1% | 0.790 | 0.927 |
| Kerala clinical | NaiveBayes | 88.5% ±2.0 | 80.0% | 92.6% | 84.8% | 0.818 | 0.952 |
| Pakistan case-control | LogisticRegression | 91.2% ±3.9 | 90.6% | 92.5% | 96.2% | 0.932 | 0.971 |
| Pakistan case-control | RandomForest | 93.5% ±2.9 | 95.9% | 88.7% | 94.6% | 0.952 | 0.985 |
| Pakistan case-control | GradientBoosting | 94.1% ±3.3 | 96.9% | 88.3% | 94.5% | 0.956 | 0.978 |
| Pakistan case-control | SVM | 92.4% ±3.4 | 92.0% | 93.1% | 96.5% | 0.941 | 0.961 |
| Pakistan case-control | KNN | 89.4% ±3.8 | 91.3% | 85.5% | 93.0% | 0.920 | 0.951 |
| Pakistan case-control | NaiveBayes | 90.7% ±4.3 | 86.7% | 98.7% | 99.4% | 0.925 | 0.973 |

## Cross-dataset check (4 shared fields: age, BMI, irregular cycle, hirsutism)

| Trained on | Tested on | Accuracy | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|---|
| Kerala | Pakistan | 75.8% | 68.8% | 90.0% | 0.791 | 0.893 |
| Pakistan | Kerala | 73.9% | 63.8% | 78.8% | 0.616 | 0.781 |

## What is deployed

* `/predict` now serves the **Kerala** model (`app_deployment/pcos_app_model.joblib`). Its 22 inputs are unchanged, so the app needs no update.
* The **Pakistan** model is saved in `app_deployment/pakistan/` for reference and is not served. Its controls were chosen to have regular periods, so it mostly learns "irregular periods means PCOS", and the cross-dataset check above shows how badly that transfers.
