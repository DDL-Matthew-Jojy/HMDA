# HMDA v2 modelling pipeline

A leakage-free rebuild of the modelling layer: cleaned data, a tuned logistic
baseline, an Optuna-tuned LightGBM challenger, SHAP and coefficient
explanations, a much wider demographic audit, and the Domino plumbing
(Dataset -> Job -> Experiment -> Registered Model -> Model API) around it.

The v1 dashboard, its saved models and its API contracts are untouched. This
lives in `pipeline/` and writes only to new run directories.

```bash
python -m pipeline.train --tracking required --register       # full run
python -m pipeline.train --trials 10 --timeout 300            # quick local run
python jobs/build_hmda_dataset.py                             # publish the Dataset
python jobs/preflight_check.py --mode all                     # pre-training gate
```

---

## 1. Target

The v1 label was `approved` = action 1 or 2, giving a 91% positive class, where
AUC-PR is near-meaningless and "recall" describes the majority class. v2 predicts

> `denied = 1` when `action_taken == 3`, else `0` — prevalence ~8.7%.

ROC-AUC is unchanged by the flip. AUC-PR and recall now describe denials, which
is what a fair-lending review actually asks about. Approval-framed rates are
reported alongside everywhere.

## 2. Cleaning and leakage removal

`pipeline/cleaning.py`. `pipeline/config.LEAKY_COLUMNS` is the policy; it is
enforced by `assert_no_leakage()`, which runs on every frame that reaches an
estimator, on the scoring path, and as a standalone Job gate.

| Removed | Why |
|---|---|
| `denial_reason_1..4` | populated only for denied applications — code 10 ("not applicable") *is* the label. Present in the raw cohort; 22,420 of 25,000 2025 rows carry it. |
| `interest_rate`, `rate_spread` | priced only once a loan is approved |
| `total_loan_costs`, `total_points_and_fees`, `origination_charges`, `discount_points`, `lender_credits` | disclosed on originated loans only |
| `purchaser_type`, `hoepa_status`, `initially_payable_to_institution`, `submission_of_application` | post-decision reporting |
| `aus_1..5` | the automated underwriting result is the decision upstream of `action_taken` |
| `action_taken`, `approved`, `denied` | the label itself |

Also excluded, for different reasons:

* **Protected attributes** — `derived_race`, `derived_ethnicity`, `derived_sex`,
  `applicant_age` and the raw `applicant_*` codes are held out of the feature
  matrix and retained for the audit.
* **Identifiers** — `lei` (lender), `census_tract`, `county_code`. Tract-level
  geography is a direct race proxy. `state_code` is kept as a feature and
  flagged in the proxy probe below.
* **Cohort constants** — `loan_purpose`, `lien_status`, `occupancy_type`,
  `construction_method` are 1 for every row by construction.

Cleaning beyond removal, all of it counted in `cleaning_manifest.json`:

* HMDA sentinels (`Exempt`, `NA`, `8888`, `9999`, `1111`, empty) become missing
  rather than silently becoming one-hot categories, which is what v1 did.
* `debt_to_income_ratio` arrives as a mix of exact integers (36–49) and bands
  (`<20%`, `20%-<30%`, …). It is split into `dti_pct` (numeric, band midpoint
  where banded) **and** `dti_band` (the regulatory bucketing, with exact values
  folded into their band), instead of 21 unordered string labels.
* Physically impossible values are rejected per-field against `VALID_RANGES`.
* Exact duplicate rows and rows with no usable `loan_amount` are dropped.
* Engineered ratios: `loan_to_income`, `loan_to_property_value`.
* Missingness is modelled, not hidden: `income_missing`, `ltv_missing`,
  `property_value_missing`, `loan_term_missing`, `dti_missing`,
  `income_nonpositive`, and `reporter_claimed_exempt` (an institution-level
  reporting choice, not a borrower trait).

19 features: 8 numeric, 7 indicators, 4 categorical.

## 3. Split

Temporal, no overlap: **train 2021–2023** (74,999) · **validation 2024** (25,000)
· **holdout 2025** (25,000). The holdout is scored once, with the hyper-parameters,
calibration and threshold already frozen.

## 4. Models

**Baseline — logistic regression.** Median imputation, standardisation, one-hot
with explicit reference levels, L2, `class_weight='balanced'`. The ridge strength
`C` is itself selected on validation AUC-PR, so the baseline is tuned rather than
a straw man.

**Challenger — LightGBM.** Native categorical handling (frozen level set, so the
integer codes mean the same thing in every split), tuned by Optuna.

**Calibration.** Both models are re-weighted towards the rare class, which makes
their raw probabilities overstate denial risk by roughly 2.7x. A Platt sigmoid
fitted on validation corrects the scale. It is strictly monotone, so ROC-AUC and
AUC-PR are bit-identical; Brier score, log loss and the per-group calibration
ratios become interpretable. The operating threshold is chosen *after*
calibration. Disable with `--no-calibrate`.

## 5. Stopping rules

Three independent mechanisms, all configurable:

| Rule | Mechanism | Flag |
|---|---|---|
| Per-trial early stopping | `lgb.early_stopping(150)` on validation `average_precision`; `n_estimators=3000` is a ceiling, `best_iteration_` is the real model size | `--early-stopping-rounds` |
| Mid-trial pruning | `optuna.MedianPruner`; each trial reports running validation AUC-PR every 25 boosting rounds and is killed once it falls behind the median | — |
| Study-level stopping | wall-clock timeout plus a patience callback that ends the study after N non-improving trials | `--timeout`, `--patience` |

`--sampler random` swaps TPE for random search over the same space, so the two
strategies are directly comparable.

## 6. Comparison

`reports/model_comparison.{json,csv}`:

* ROC-AUC, AUC-PR (with the prevalence baseline and the lift over it), denial
  recall / precision / F1, FPR, balanced accuracy, accuracy, Brier, log loss.
* 95% percentile-bootstrap intervals per model.
* A **paired** bootstrap of the ROC-AUC and AUC-PR *difference* — resampling the
  same rows for both models — so the gap can be read against sampling noise
  instead of eyeballing two point estimates.
* Thinned ROC and PR curves.

Thresholds are selected on validation, per model, by the same rule
(`--threshold-rule denial_f1|balanced_accuracy`, optional `--min-denial-recall`
floor). Validation is also the tuning, early-stopping and calibration set, so
validation numbers are optimistic; the recorded caveat says so.

## 7. Explanations

**LightGBM — SHAP** (`reports/shap_lightgbm.json`, `plots/`): TreeSHAP over the
holdout. Global mean |SHAP| ranking with each feature's share of total
attribution, beeswarm and bar plots, dependence plots for the top three features,
and — the part that matters here — **mean SHAP per feature within each protected
group**, with the max-minus-min spread. The model never sees race or sex; this
asks whether the features it *does* see carry systematically different weight
across groups.

**Baseline — coefficients** (`reports/logistic_coefficients.{json,csv}`): log-odds,
odds ratio, standard error, Wald z, p-value and a 95% odds-ratio interval for
every term, with reference levels listed. Standard errors come from the inverse
of the same penalised, class-weighted Hessian sklearn optimised; they ignore
shrinkage from the L2 penalty and are indicative, not formal inference.

## 8. Demographic breakdown

`pipeline/fairness.py`. v1 reported approval rate and denial recall for
`derived_race`. v2 widens it four ways:

**More axes** — race, ethnicity, sex and applicant age (age is protected under
ECOA and was previously ignored entirely).

**Intersections** — race × sex, race × ethnicity, age × race, at a 150-record
support floor. Disparities are usually larger at an intersection than on either
axis alone, and a single-axis table cannot show that.

**Error-side measures, not just selection rates.** Per group: actual and
predicted denial rate, mean score, denial recall / precision / F1, FPR, FNR,
balanced accuracy, per-group ROC-AUC and AUC-PR, calibration (mean predicted vs
observed, and the ratio), treatment equality (FP/FN), and the confusion matrix.
Against the reference group (largest group with available label and sufficient
support): **adverse impact ratio** with a four-fifths flag, statistical parity
difference, **equal opportunity difference**, FPR difference, **equalised odds**
max difference, predictive parity difference, calibration-ratio difference,
ROC-AUC difference, and a two-proportion z-test p-value. Adverse impact ratios
carry a 300-resample bootstrap interval, with a flag for intervals entirely
below 0.8.

**A proxy probe.** Excluding demographics prevents *direct* use, not *proxy* use.
A one-vs-rest logistic probe is trained on the exact feature matrix the model
consumes and scored on the holdout. An AUC near 0.5 means the features carry
little information about group membership; well above 0.5 means the attribute is
partially recoverable, so a demographics-free model can still encode it.

Groups below 100 records or 30 denials are flagged and excluded from gap
summaries rather than dropped silently. Zero-denominator rates stay `null`, never
0. Everything is unadjusted and descriptive — not a legal finding, no
multiple-comparison correction, no controls for credit characteristics absent
from public HMDA data.

Both models get the full audit, so the bias cost of the accuracy gain is visible.

## 9. Run outputs

```
<output-root>/<timestamp>-<id>/
  run.json                          status, provenance, versions, hashes of every artifact
  data/{train,validation,holdout}.parquet
  models/lightgbm_denial_pipeline.joblib    cast + booster + calibrator, one object
  models/logistic_regression.joblib
  models/model_card.json
  reports/model_comparison.{json,csv}
  reports/shap_lightgbm.json, shap_importance.csv
  reports/logistic_coefficients.{json,csv}
  reports/fairness.json, fairness_summary.csv, fairness_<axis>.csv
  plots/shap_{beeswarm,importance,dependence_*}.png
```

The serialized LightGBM pipeline is reloaded and must reproduce its own holdout
scores exactly before the run is marked succeeded.

## 10. Domino integration

| Surface | How |
|---|---|
| **Datasets** | `jobs/build_hmda_dataset.py` writes `raw/` (every column, so the removal is auditable) and `clean/` (the modelling splits) into the mounted project Dataset. From an execution without the mount, `scripts/domino_ops.py push-dataset` uploads the same tree via the SDK. |
| **Jobs** | `python -m pipeline.train --tracking required --register` for training; `python jobs/preflight_check.py` as the gate. `scripts/domino_ops.py run-job` starts either. |
| **Experiments** | Managed MLflow, experiment `HMDA Denial Model v2 - <project> - <user>`, one parent run with a nested run per model. Params, metrics, every report, every plot and `run.json` are logged. `pipeline/tracking.py` accepts whatever loopback port Domino injects (v1 hard-coded 8768 and breaks on deployments that use 8763) but still refuses a local `mlruns` fallback. |
| **Registered Models** | `--register` logs the fitted pipeline with a signature and input example and creates a version of `hmda-denial-lightgbm`, tagged with holdout ROC-AUC, AUC-PR, denial recall, threshold and model SHA-256. |
| **Model API** | `model.py:predict`. Publish via `scripts/domino_ops.py publish-endpoint` or **Publish -> Model APIs**. |

### Model API contract

```json
{"data": {"loan_amount": 355000, "income": 95,
          "combined_loan_to_value_ratio": 96.5, "property_value": 370000,
          "loan_term": 360, "debt_to_income_ratio": "43",
          "loan_type": "1", "total_units": "1", "state_code": "GA"}}
```

Batch: `{"data": {"applications": [ {...} ]}}`, max 1000. The response carries
`denial_probability`, `approval_probability`, `flagged_as_denial_risk` at the
frozen threshold, and the three features that moved this score most — computed
from LightGBM's native `pred_contrib`, so no SHAP dependency at inference time.

Requests are cleaned through the *same* `pipeline.cleaning` code path as training.
Unknown fields are rejected, and leaky or protected fields are rejected with an
explicit message rather than ignored.

This scores historical research records for monitoring. It is not underwriting
and must not decide a real application.

## 11. Limits

* 25,000 rows per year is a sample, not national volume; equal annual sampling is
  not an application-volume estimate.
* 2025 was explored in the original notebook, so the temporal holdout is not a
  fully untouched validation set. A genuinely new claim needs a new cohort.
* Public HMDA has no credit score, no borrower identifier and no guarantee that a
  field was available at application time.
* `state_code` is a model feature and is partially recoverable from geography-
  correlated demographics; the proxy probe quantifies this rather than resolving it.
