# PCOS check: test cases with exact expected results

Six real patients from the Kerala clinical dataset (the data the live model was trained on), with the doctor's diagnosis and the exact answer the model gives. Type a column into the PCOS Detection form and compare the result card.

| | Case A | Case B | Case C | Case D | Case E | Case F |
|---|---|---|---|---|---|---|
| Dataset row (Sl. No) | 45 | 399 | 140 | 322 | 445 | 182 |
| Doctor's diagnosis | **PCOS** | **PCOS** | **No PCOS** | **No PCOS** | **PCOS** | **No PCOS** |
| Age (yrs) | 29 | 36 | 35 | 38 | 27 | 30 |
| Weight (kg) | 59 | 60 | 65 | 50 | 52 | 59 |
| Height (cm) | 158 | 154 | 154 | 150 | 150 | 167.7 |
| Period length (days) * | 7 | 4 | 5 | 3 | 5 | 5 |
| Cycle (Regular / Irregular) | Irregular | Regular | Regular | Irregular | Regular | Regular |
| PRL (ng/mL) | 31.36 | 18.35 | 6.6 | 32.23 | 9.12 | 35.68 |
| Vit D3 (ng/mL) | 44.55 | 24.6 | 25.8 | 29.4 | 23.6 | 39.81 |
| PRG (ng/mL) | 0.76 | 0.48 | 0.44 | 0.26 | 0.25 | 0.38 |
| RBS (mg/dl) | 100 | 92 | 120 | 80 | 93 | 116 |
| Systolic (mmHg) | 120 | 110 | 120 | 110 | 120 | 130 |
| Diastolic (mmHg) | 80 | 80 | 70 | 80 | 80 | 80 |
| Follicle No. (L) | 13 | 6 | 5 | 5 | 1 | 15 |
| Follicle No. (R) | 14 | 9 | 7 | 11 | 1 | 16 |
| Avg. F size (L) (mm) | 16 | 19 | 15 | 8 | 16 | 13 |
| Avg. F size (R) (mm) | 15 | 17 | 13 | 12 | 17 | 14 |
| Endometrium (mm) | 7 | 5.8 | 8.5 | 10.5 | 8.55 | 9.3 |
| Weight Gain | Yes | Yes | No | No | No | No |
| Hair Growth | Yes | Yes | No | No | No | Yes |
| Skin Darkening | Yes | No | No | No | No | Yes |
| Hair Loss | Yes | No | No | Yes | No | No |
| Pimples | Yes | Yes | No | Yes | No | No |
| Fast Food | Yes | Yes | No | Yes | Yes | Yes |
| Regular Exercise | Yes | No | No | No | Yes | Yes |
| **Expected result** | PCOS Detected | PCOS Detected | No PCOS Detected | No PCOS Detected | PCOS Detected | No PCOS Detected |
| **Likelihood shown** | 98.4% | 83.5% | 0.3% | 19.3% | 58.9% | 40.9% |
| **Band shown** | Higher likelihood | Higher likelihood | Lower likelihood | Lower likelihood | Uncertain, needs clinical review | Uncertain, needs clinical review |

How to read it:

* Cases A and B are clear PCOS, C and D clearly not. E and F are the borderline ones (the closest calls in the whole dataset); both still land on the right side of 50%, and the app correctly puts them in the "Uncertain" band.
* Typed exactly as shown, the percentage should match to the decimal. If any case differs, tell me which one.
* \* The dataset's "Cycle length(days)" column actually holds how many days the period lasts (median 5), not the 28-day cycle. The current app labels that box "Cycle length" and refuses anything under 10, so these numbers can't be typed until the app fix that renames it to "Period length (days)" is merged.

Honest caveat: the live model was refitted on all 540 rows, so it has seen these patients (it gets all 540 right). On people it has never seen, its measured accuracy is about 90% (it catches 83% of PCOS cases and correctly clears 93% of non-PCOS cases). It is a screening aid, not a diagnosis.
