# PCOS models: Kerala, Pakistan, India, then all three merged

Each dataset was first trained on its own. A stratified 20% test split was held out first. Models were compared with 5x repeated stratified 5-fold CV on the other 80% (25 splits), the best mean F1 was calibrated and scored once on the held-out 20%, then refitted on all rows.

## 1. Each dataset on its own inputs (held-out 20%)

| Dataset | Rows | Inputs | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| Kerala clinical | 540 | 22 app inputs (labs, ultrasound, symptoms) | RandomForest | 89.8% | 82.9% | 93.2% | 85.3% | 0.841 | 0.926 |
| Pakistan case-control | 240 | 9 history/symptom fields, no labs | GradientBoosting | 95.8% | 100.0% | 87.5% | 94.1% | 0.970 | 0.998 |
| India survey | 464 | 13 self-reported answers | NaiveBayes | 81.7% | 45.0% | 91.8% | 60.0% | 0.514 | 0.747 |

## 2. Merged: all three on the 4 fields they share

The only fields all three datasets have are age, BMI, irregular cycle and hirsutism. Each source keeps its held-out 20% from step 1. The merged model (NaiveBayes) trains on the other 80% of all three. For a fair comparison, each row also shows a model trained on that source alone, with the same 4 fields and the same model type.

| Tested on (held-out 20%) | Trained on | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |
|---|---|---|---|---|---|---|---|
| Kerala clinical | Merged (3 datasets) | 75.9% | 57.1% | 84.9% | 64.5% | 0.606 | 0.805 |
| Kerala clinical | Kerala clinical only | 78.7% | 48.6% | 93.2% | 77.3% | 0.596 | 0.823 |
| Pakistan case-control | Merged (3 datasets) | 91.7% | 87.5% | 100.0% | 100.0% | 0.933 | 0.949 |
| Pakistan case-control | Pakistan case-control only | 91.7% | 87.5% | 100.0% | 100.0% | 0.933 | 0.959 |
| India survey | Merged (3 datasets) | 78.5% | 50.0% | 86.3% | 50.0% | 0.500 | 0.751 |
| India survey | India survey only | 83.9% | 40.0% | 95.9% | 72.7% | 0.516 | 0.744 |
| All three | Merged (3 datasets) | 79.9% | 66.7% | 87.0% | 73.4% | 0.699 | 0.832 |

### Leave one source out (train on two datasets, test on all of the third)

This is the closest test of meeting women from a new place.

| Held-out source | Train rows | Test rows | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |
|---|---|---|---|---|---|---|---|---|
| Kerala clinical | 704 | 540 | 74.6% | 54.2% | 84.6% | 63.2% | 0.584 | 0.802 |
| Pakistan case-control | 1004 | 240 | 65.0% | 47.5% | 100.0% | 100.0% | 0.644 | 0.941 |
| India survey | 780 | 464 | 74.6% | 76.2% | 74.1% | 45.0% | 0.566 | 0.803 |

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
| India survey | LogisticRegression | 85.8% ±3.3 | 55.3% | 94.3% | 73.9% | 0.629 | 0.854 |
| India survey | RandomForest | 85.7% ±3.0 | 52.8% | 94.9% | 75.0% | 0.616 | 0.869 |
| India survey | GradientBoosting | 83.5% ±4.5 | 53.8% | 91.8% | 66.2% | 0.588 | 0.851 |
| India survey | SVM | 86.8% ±2.8 | 55.0% | 95.7% | 78.5% | 0.643 | 0.842 |
| India survey | KNN | 85.8% ±2.4 | 49.3% | 95.9% | 77.3% | 0.596 | 0.835 |
| India survey | NaiveBayes | 85.1% ±3.8 | 64.8% | 90.7% | 66.6% | 0.653 | 0.857 |
| Merged (4 shared fields) | LogisticRegression | 80.8% ±2.4 | 67.5% | 88.1% | 75.9% | 0.713 | 0.855 |
| Merged (4 shared fields) | RandomForest | 77.8% ±2.7 | 67.6% | 83.4% | 69.1% | 0.683 | 0.839 |
| Merged (4 shared fields) | GradientBoosting | 79.2% ±2.7 | 68.0% | 85.3% | 71.7% | 0.697 | 0.852 |
| Merged (4 shared fields) | SVM | 80.7% ±2.5 | 67.6% | 87.8% | 75.4% | 0.712 | 0.829 |
| Merged (4 shared fields) | KNN | 78.7% ±2.1 | 66.1% | 85.5% | 71.5% | 0.686 | 0.832 |
| Merged (4 shared fields) | NaiveBayes | 79.6% ±2.7 | 72.8% | 83.4% | 70.7% | 0.715 | 0.857 |

## What is deployed

* `/predict` serves the **Kerala** model (`app_deployment/pcos_app_model.joblib`). Its 22 inputs are unchanged, so the app needs no update.
* The **Pakistan**, **India** and **merged** models are saved in `app_deployment/pakistan/`, `india/` and `merged/` for reference and are not served. The app's form doesn't ask their questions, Pakistan's controls were chosen to have regular periods, India's labels are self-reported, and the merged model only sees 4 coarse fields.
