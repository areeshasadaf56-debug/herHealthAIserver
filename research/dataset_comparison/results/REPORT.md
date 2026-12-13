# PCOS dataset comparison

Validation: 5x repeated stratified 5-fold cross-validation (25 train/test splits per model). Scores are means over splits. Sensitivity = recall for PCOS; specificity = recall for non-PCOS.

## Best model per experiment (chosen by F1)

| # | Dataset | Kind | Features | Rows | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1a | Kerala clinical (India) | real | all 41 columns (labs + ultrasound) | 540 | RandomForest | 90.6% ±2.6 | 79.3% | 96.1% | 91.2% | 0.846 | 0.962 |
| 1b | Kerala clinical (India) | real | 11 self-reported symptoms | 540 | LogisticRegression | 84.8% ±3.4 | 73.1% | 90.5% | 79.4% | 0.759 | 0.884 |
| 2 | India self-report survey | real | 13 self-reported answers | 464 | LogisticRegression | 83.9% ±3.0 | 49.7% | 93.4% | 68.8% | 0.574 | 0.828 |
| 3a | Pakistan case-control | real | 9 history/symptom fields, no labs or ultrasound | 240 | XGBoost | 95.4% ±2.9 | 98.0% | 90.2% | 95.5% | 0.966 | 0.992 |
| 3b | Pakistan case-control | real (leaky) | + FSH/LH abnormal flags | 240 | RandomForest | 95.7% ±2.1 | 95.9% | 95.2% | 97.7% | 0.967 | 0.994 |
| 3c | Pakistan case-control | real (leaky) | + FSH/LH flags + ovarian cyst count | 240 | RandomForest | 100.0% ±0.0 | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 |
| M1 | MERGED Kerala + India + Pakistan | real | 4 shared: age, BMI, irregular cycle, hirsutism | 1244 | SVM | 80.5% ±1.8 | 67.1% | 87.8% | 75.1% | 0.708 | 0.829 |
| M2 | MERGED Kerala + India + Pakistan | real | 11 symptoms (missing filled + flagged) | 1244 | RandomForest | 84.5% ±2.0 | 71.3% | 91.7% | 82.5% | 0.765 | 0.898 |
| M3 | MERGED Kerala + India | real | 11 self-reported symptoms | 1004 | RandomForest | 82.4% ±2.4 | 56.3% | 92.5% | 74.3% | 0.637 | 0.844 |
| S1 | Synthetic rule-labelled (Kaggle, 1000) | SYNTHETIC | 5 columns | 1000 | RandomForest | 99.9% ±0.2 | 99.5% | 100.0% | 100.0% | 0.997 | 1.000 |
| S2 | Synthetic clinical (Kaggle, 468) | SYNTHETIC | 51 columns | 468 | XGBoost | 55.5% ±4.3 | 41.1% | 67.0% | 50.3% | 0.450 | 0.564 |
| S3 | Augmented Kerala (Kaggle, 2000) | AUGMENTED copy of 1a | 41 columns | 2000 | RandomForest | 99.5% ±0.4 | 98.9% | 99.7% | 99.4% | 0.992 | 1.000 |

## Merged model (RandomForest, experiment M2) scored on each source

| Source | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |
|---|---|---|---|---|---|---|
| India survey | 83.0% | 47.3% | 92.9% | 65.0% | 0.547 | 0.810 |
| Kerala | 81.4% | 60.8% | 91.5% | 77.8% | 0.682 | 0.870 |
| Pakistan | 94.2% | 97.0% | 88.5% | 94.4% | 0.957 | 0.980 |
| ALL (merged) | 84.5% | 70.9% | 91.8% | 82.5% | 0.763 | 0.897 |

## Leave one source out (train on two sources, test on the third)

| Held-out source | Train rows | Test rows | Accuracy | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|---|---|
| India survey | 780 | 464 | 68.8% | 61.4% | 70.8% | 0.461 | 0.722 |
| Kerala | 704 | 540 | 75.2% | 45.8% | 89.5% | 0.547 | 0.795 |
| Pakistan | 1004 | 240 | 36.7% | 5.0% | 100.0% | 0.095 | 0.936 |

Merged set: each source was de-duplicated on its own columns first; 0 merged rows have an identical twin in another source (kept, since they are different women who happen to share a few coarse values).

## All models

| # | Model | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |
|---|---|---|---|---|---|---|---|
| 1a | LogisticRegression | 89.3% | 81.4% | 93.2% | 86.0% | 0.833 | 0.942 |
| 1a | RandomForest | 90.6% | 79.3% | 96.1% | 91.2% | 0.846 | 0.962 |
| 1a | XGBoost | 90.1% | 81.7% | 94.2% | 87.9% | 0.844 | 0.954 |
| 1a | NaiveBayes | 82.4% | 83.5% | 81.9% | 71.3% | 0.758 | 0.906 |
| 1a | SVM | 88.6% | 74.4% | 95.5% | 89.7% | 0.809 | 0.944 |
| 1b | LogisticRegression | 84.8% | 73.1% | 90.5% | 79.4% | 0.759 | 0.884 |
| 1b | RandomForest | 83.9% | 70.1% | 90.6% | 78.8% | 0.739 | 0.891 |
| 1b | XGBoost | 82.9% | 69.2% | 89.5% | 76.8% | 0.724 | 0.884 |
| 1b | NaiveBayes | 82.1% | 77.0% | 84.6% | 71.5% | 0.739 | 0.878 |
| 1b | SVM | 84.1% | 68.5% | 91.7% | 80.5% | 0.737 | 0.880 |
| 2 | LogisticRegression | 83.9% | 49.7% | 93.4% | 68.8% | 0.574 | 0.828 |
| 2 | RandomForest | 84.8% | 43.2% | 96.4% | 78.3% | 0.551 | 0.827 |
| 2 | XGBoost | 82.5% | 46.8% | 92.4% | 64.2% | 0.538 | 0.806 |
| 2 | NaiveBayes | 22.7% | 100.0% | 1.2% | 22.0% | 0.360 | 0.834 |
| 2 | SVM | 84.8% | 45.6% | 95.8% | 76.2% | 0.566 | 0.803 |
| 3a | LogisticRegression | 92.4% | 91.6% | 94.0% | 97.0% | 0.941 | 0.973 |
| 3a | RandomForest | 94.8% | 96.6% | 91.2% | 95.8% | 0.961 | 0.992 |
| 3a | XGBoost | 95.4% | 98.0% | 90.2% | 95.5% | 0.966 | 0.992 |
| 3a | NaiveBayes | 90.0% | 85.8% | 98.5% | 99.2% | 0.919 | 0.968 |
| 3a | SVM | 92.6% | 91.8% | 94.2% | 97.1% | 0.943 | 0.971 |
| 3b | LogisticRegression | 94.1% | 93.8% | 94.8% | 97.4% | 0.955 | 0.980 |
| 3b | RandomForest | 95.7% | 95.9% | 95.2% | 97.7% | 0.967 | 0.994 |
| 3b | XGBoost | 95.2% | 96.6% | 92.2% | 96.3% | 0.964 | 0.987 |
| 3b | NaiveBayes | 92.5% | 88.8% | 100.0% | 100.0% | 0.940 | 0.973 |
| 3b | SVM | 94.6% | 93.1% | 97.5% | 98.7% | 0.958 | 0.985 |
| 3c | LogisticRegression | 99.6% | 99.4% | 100.0% | 100.0% | 0.997 | 1.000 |
| 3c | RandomForest | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 |
| 3c | XGBoost | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 |
| 3c | NaiveBayes | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 |
| 3c | SVM | 98.9% | 98.6% | 99.5% | 99.8% | 0.992 | 1.000 |
| M1 | LogisticRegression | 80.4% | 66.9% | 87.8% | 75.0% | 0.706 | 0.853 |
| M1 | RandomForest | 78.5% | 68.9% | 83.7% | 69.8% | 0.692 | 0.844 |
| M1 | XGBoost | 79.6% | 67.8% | 86.1% | 72.6% | 0.700 | 0.858 |
| M1 | NaiveBayes | 35.5% | 100.0% | 0.5% | 35.3% | 0.522 | 0.851 |
| M1 | SVM | 80.5% | 67.1% | 87.8% | 75.1% | 0.708 | 0.829 |
| M2 | LogisticRegression | 83.5% | 69.6% | 91.0% | 80.9% | 0.748 | 0.886 |
| M2 | RandomForest | 84.5% | 71.3% | 91.7% | 82.5% | 0.765 | 0.898 |
| M2 | XGBoost | 83.0% | 68.9% | 90.7% | 80.2% | 0.740 | 0.896 |
| M2 | NaiveBayes | 35.9% | 99.4% | 1.4% | 35.4% | 0.522 | 0.837 |
| M2 | SVM | 83.2% | 61.9% | 94.7% | 86.6% | 0.720 | 0.877 |
| M3 | LogisticRegression | 82.3% | 55.2% | 92.6% | 74.4% | 0.632 | 0.852 |
| M3 | RandomForest | 82.4% | 56.3% | 92.5% | 74.3% | 0.637 | 0.844 |
| M3 | XGBoost | 80.8% | 56.2% | 90.2% | 69.1% | 0.616 | 0.844 |
| M3 | NaiveBayes | 28.1% | 100.0% | 0.6% | 27.8% | 0.435 | 0.851 |
| M3 | SVM | 81.3% | 50.0% | 93.2% | 74.2% | 0.595 | 0.828 |
| S1 | LogisticRegression | 91.2% | 75.4% | 95.1% | 79.6% | 0.773 | 0.965 |
| S1 | RandomForest | 99.9% | 99.5% | 100.0% | 100.0% | 0.997 | 1.000 |
| S1 | XGBoost | 99.9% | 99.4% | 100.0% | 100.0% | 0.997 | 0.999 |
| S1 | NaiveBayes | 66.9% | 100.0% | 58.7% | 37.6% | 0.546 | 0.987 |
| S1 | SVM | 96.8% | 92.3% | 97.9% | 91.9% | 0.920 | 0.995 |
| S2 | LogisticRegression | 49.2% | 35.2% | 60.4% | 41.6% | 0.380 | 0.455 |
| S2 | RandomForest | 55.8% | 26.2% | 79.5% | 50.8% | 0.342 | 0.546 |
| S2 | XGBoost | 55.5% | 41.1% | 67.0% | 50.3% | 0.450 | 0.564 |
| S2 | NaiveBayes | 51.0% | 38.2% | 61.3% | 44.1% | 0.408 | 0.497 |
| S2 | SVM | 52.0% | 20.0% | 77.5% | 41.9% | 0.268 | 0.484 |
| S3 | LogisticRegression | 92.1% | 83.5% | 95.9% | 90.0% | 0.866 | 0.962 |
| S3 | RandomForest | 99.5% | 98.9% | 99.7% | 99.4% | 0.992 | 1.000 |
| S3 | XGBoost | 99.4% | 98.9% | 99.6% | 99.1% | 0.990 | 0.999 |
| S3 | NaiveBayes | 82.4% | 45.1% | 98.7% | 94.0% | 0.608 | 0.929 |
| S3 | SVM | 96.7% | 91.4% | 99.0% | 97.6% | 0.943 | 0.995 |
