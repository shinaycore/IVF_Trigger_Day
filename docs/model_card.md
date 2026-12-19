# Model card: IVF trigger-day classifier

## Summary

Binary classifiers for ovarian-stimulation monitoring visits, covering two tasks:

| Task | Question | Served models | Input |
|---|---|---|---|
| `current_visit` | Is a trigger recommended at this visit? | Decision tree (`dt`, default), XGBoost (`xgb`) | One visit |
| `next_visit` | Will the patient's next visit be the trigger day? | Logistic regression (`forecast`) | The patient's visits so far |

**Status:** educational portfolio project. Not validated for clinical use and must not inform patient care.

## Intended use

- **In scope:** demonstrating an end-to-end ML workflow (cleaning, patient-level evaluation, serving, monitoring) on a small tabular clinical-style dataset.
- **Out of scope:** any real treatment decision, and any population or protocol different from the training data.

## Data

- **Source:** `Dataset/Trigger_day_prediction.csv` (DVC-tracked), 739 visit rows for 150 patients, stimulation days 6–12. The planted errors and near-deterministic labels suggest the data is synthetic.
- **Features:** age, AMH, stimulation day, average follicle size, follicle count, estradiol, progesterone. No patient identifiers are used as features.
- **Labels:** `Trigger_Recommended (0/1)`. After cleaning, 43 of 729 visits (5.9%) are positive, one per triggering patient, always on that patient's last visit. The next-visit label marks the visit before a trigger. Each patient's last visit has no next visit, so it is excluded from that task (579 visits, 43 positive).
- **Cleaning:** see `src/ivf_trigger/preprocess.py` and `reports/preprocessing_summary.json`. Fixes: inconsistent patient IDs (15), duplicate rows (7), missing AMH filled from the same patient (22), measurement spikes interpolated (6), implausible positive labels dropped (3).

## Evaluation

- **Split:** by patient. 120 patients for training and 30 held out, the same patients for both tasks. No patient appears in both.
- **Tuning:** grid search with 5-fold `StratifiedGroupKFold`, scored by average precision.
- **Estimate:** grouped CV repeated over 5 patient shuffles, reported as mean ± standard deviation of PR AUC.
- **Threshold:** chosen on out-of-fold training predictions to maximise F2, so recall counts more than precision.
- **Selection:** the served model has the highest mean CV PR AUC (rounded to 0.001). Ties go to the smaller feature set. The test set is never used to choose.

### Current visit (test: 147 visits, 9 positive)

| Model | CV PR AUC | CV precision | CV recall | Test PR AUC | Test precision | Test recall |
|---|---|---|---|---|---|---|
| Baseline: follicle size only | 0.55 | 0.52 | 1.00 | 0.46 | 0.53 | 1.00 |
| Logistic regression | 0.82 ± 0.01 | 0.70 | 0.94 | 0.90 | 0.75 | 1.00 |
| **Decision tree (`dt`)** | 0.96 ± 0.03 | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 |
| Random forest | 1.00 ± 0.01 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |
| **XGBoost (`xgb`)** | 0.99 ± 0.01 | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 |

### Next visit (test: 117 visits, 9 positive; base rate 7%)

| Model | Features | CV PR AUC | Test PR AUC | Test precision | Test recall |
|---|---|---|---|---|---|
| Baseline: follicle size only | — | 0.33 | 0.35 | 0.32 | 0.89 |
| **Logistic regression (`forecast`)** | visit | 0.52 ± 0.01 | 0.49 | 0.38 | 0.89 |
| Logistic regression | visit + trend | 0.50 ± 0.02 | 0.50 | 0.40 | 0.89 |
| Random forest | visit + trend | 0.52 ± 0.02 | 0.75 | 0.39 | 1.00 |
| XGBoost | visit + trend | 0.50 ± 0.05 | 0.70 | 0.60 | 0.67 |

Trend features are the mean follicle growth per day since the first visit, the projected next-visit size, the mean estradiol log-growth per day, the visit number and the largest follicle count so far. They use only the current and earlier visits; a unit test checks that adding later visits never changes them. They did not improve cross-validated PR AUC, so the visit-only model is served.

### How to read these numbers

- **The test sets are small.** With 9 positive visits, one error moves recall by 11 points, and test PR AUC can differ a lot from CV: the forecast random forest scored 0.75 on test but 0.52 in CV. The CV figures are the better estimate.
- **The current-visit task is close to a rule.** "Average follicle size > 17 mm and follicle count ≥ 8" misclassifies only 4 of 729 visits. The meaningful comparison is with the baseline, not an absolute score.
- **The next-visit task has a ceiling.** Among visits with 14–17 mm follicles, only 20–30% are followed by a trigger the next day, so even a perfect model of this data would raise false alarms.

## Limitations and risks

- One small, probably synthetic dataset with no external validation. Real clinical data would bring site, protocol and measurement-device differences that are not represented here.
- The current-visit models score each visit on its own. Trend features were tested for forecasting and did not help on this data. Short, noisy synthetic series may hide a benefit that real data would show.
- Forecast scores are not calibrated: the model was trained with balanced class weights, so a score of 0.9 does not mean a 90% chance.
- Inputs outside generous physiological ranges are rejected, but in-range values unlike the training data are still scored without warning.
- The threshold reflects an assumed cost trade-off (F2). A real deployment would set it with clinicians.

## Monitoring

The service exports prediction counts by outcome, validation errors, latency and a histogram of predicted probabilities (`/metrics`). A shift in the probability distribution or in the trigger rate is the first drift signal to watch in the Grafana dashboard.

## Reproducibility

`dvc repro` rebuilds the data and models from the raw file. `dvc.lock` pins the inputs, parameters and outputs. Each model artifact records its training timestamp, training-data hash, hyperparameters, test metrics and library versions. Exact package versions are in `constraints.txt`.
