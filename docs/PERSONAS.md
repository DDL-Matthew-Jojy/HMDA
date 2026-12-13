# Who this is for, and what each audience should open

Four audiences look at this project and ask different questions. This maps each
question to the thing in the repo or in Domino that answers it, and says plainly
what is still missing. Nothing here is aspirational: where a control does not
exist it is marked **not built**.

Every number quoted below comes from the 2025 holdout of the latest training run
(Job 13), scored once with hyper-parameters, calibration and threshold already
frozen. Derived figures are labelled as derived.

| Persona | Primary doc | Primary Domino surface |
|---|---|---|
| Business / lending leadership | this file, `docs/METRICS.md` | the dashboard App |
| Data scientists / ML engineers | `docs/V2_PIPELINE.md`, `docs/SCALE.md` | Jobs, Experiments |
| Risk & compliance | `docs/FAIR_LENDING.md`, `docs/GOVERNANCE.md` | Model Registry, Job artifacts |
| IT security / platform | `docs/SECURITY.md` | Model API, Datasets, Environments |

---

## 1. Business / lending leadership

### The headline, without the AUC

Of the 25,000 applications in the 2025 holdout, **8.716% were denied**. Reviewing
the file at random, a reviewer hits a denial roughly once every twelve
applications. The model reorders the file: the applications it flags were
actually denied **63.20%** of the time (denial precision), and the flagged set
contains **42.96%** of every denial in the year (denial recall).

That precision is **7.25x the base rate** (0.6320 / 0.08716). The
practical reading is: a reviewer working the flagged queue spends most of their
time on applications that really did end in denial, instead of most of their time
on applications that were always going to be approved.

The cost side is the other half of the sentence. Recall of 0.4296 means the queue
**misses more denials than it catches**. This is a prioritisation tool, not a
census. The full capacity arithmetic — how many files a flagged queue contains at
each threshold, and what you gain or give up by moving it — is in
`docs/METRICS.md`, including the threshold table that shows the trade directly.

### What answers each question

| Question | What answers it | Where to open it |
|---|---|---|
| Does this find the applications worth reviewing? | Denial precision 0.6320 vs 8.716% prevalence; AUC-PR 0.5278 against a 0.087 prevalence baseline | Dashboard App, Model performance panel; `reports/model_comparison.json` from Job 13 |
| How much reviewer time does it cost? | Threshold table and capacity framing at the frozen threshold of 0.26 | `docs/METRICS.md`; `reports/model_comparison.csv` |
| Is this better than the simple version? | LightGBM ROC-AUC 0.7973 / AUC-PR 0.5278 vs tuned logistic 0.7593 / 0.4319, and a **paired** bootstrap of the AUC-PR difference that excludes zero | `docs/METRICS.md`; the two nested runs under the parent in Experiments |
| What is the risk of acting on it? | The decision-support boundary at the end of this file; the fairness findings, in particular that the model under-predicts denial risk for the groups with the highest observed denial rates | `docs/FAIR_LENDING.md`; the Fairness panel in the App |
| Can I show someone? | Read-only dashboard App plus the analyst agent, which answers from the committed reports and cites them | the Domino App for this project |

### What leadership still needs that we have not built

- **A dollar or hour figure.** The capacity arithmetic is in applications, not in
  reviewer FTE or cost per review. Converting it needs a real reviewer throughput
  rate from the business. **Not built.**
- **A portfolio-level trend.** The model scores a fixed 25,000-row annual sample.
  There is no scheduled monthly scoring run and no trend of flag rate over time.
  **Not built.**
- **Any claim about national volume.** 25,000 rows per year is a sample. Equal
  annual sampling is not an application-volume estimate, and nothing in this
  project should be presented as a market figure.

---

## 2. Data scientists / ML engineers

### What answers each question

| Question | What answers it | Where to open it |
|---|---|---|
| Is it reproducible? | `python -m pipeline.train --tracking required --register` is the whole run. Every run writes `run.json` with provenance, versions and a SHA-256 of every artifact, plus `artifact_sha256` for the tree. The serialized LightGBM pipeline is reloaded and must reproduce its own holdout scores exactly before the run is marked succeeded. | `pipeline/train.py`; `run.json` in the run directory; Job 13 artifacts |
| How do I retrain? | Rebuild the Dataset with `jobs/build_hmda_dataset.py` (Job 11), run the preflight gate (`jobs/preflight_check.py --mode all`, Job 8), then the training Job. `scripts/domino_ops.py run-job` starts either from outside. | `jobs/`, `scripts/domino_ops.py` |
| How do I know the features are honest? | `pipeline/config.LEAKY_COLUMNS` is the policy and `assert_no_leakage()` is the enforcement. It runs on every frame that reaches an estimator, on the scoring path in `pipeline/serving.py` and `model.py`, and as a standalone Job gate. `denial_reason_1` was a near-perfect leak and is on the list. | `pipeline/config.py`, `pipeline/cleaning.py`; `docs/V2_PIPELINE.md` §2 |
| How do I know the evaluation is honest? | Temporal split with no overlap: train 2021–2023 (74,999), validation 2024 (25,000), holdout 2025 (25,000). Tuning, early stopping, calibration and threshold selection all happen on validation; holdout is scored once. | `pipeline/cleaning.py:split()`; `docs/V2_PIPELINE.md` §3 |
| How was it tuned, and when does it stop? | Optuna with three independent stopping rules: per-trial `lgb.early_stopping(150)` on validation average precision, mid-trial `MedianPruner` reporting every 25 boosting rounds, and study-level wall-clock timeout plus non-improving-trial patience. `--sampler random` swaps TPE for random search over the same space. | `pipeline/tuning.py`; `docs/V2_PIPELINE.md` §5 |
| Where do I see the runs? | Experiment `HMDA Denial Model v2 - HMDA-Loan-Analysis - matthew_jojy`: one parent run, one nested run per model, with params, metrics, every report, every plot and `run.json` logged. | Experiments |
| What stops a bad run reaching the registry? | The preflight gate's four checks — schema, leakage, class balance, drift. Job 9 is the deliberate leakage failure, kept so the failure path is rehearsed rather than discovered. | `jobs/preflight_check.py`; `docs/FAILED_JOBS.md` |
| Does it hold up under load / bigger data? | Cohort sizing, hardware tier, memory behaviour of SHAP over the holdout, and what changes at national volume | `docs/SCALE.md` |
| Is any of this tested? | 31 tests covering cleaning, leakage enforcement, metrics, fairness and serving | `tests/test_pipeline_v2.py` |

### Calibration is the part people skip

Both models are class-weighted, which makes raw probabilities overstate denial
risk by roughly 2.7x. A Platt sigmoid fitted on the 2024 validation split
corrects the scale. It is strictly monotone, so ROC-AUC and AUC-PR are
bit-identical before and after — what changes is Brier (0.0556 for LightGBM),
log loss, and every per-group calibration ratio in the fairness report. The
operating threshold is selected *after* calibration. If you disable calibration
with `--no-calibrate`, the fairness calibration numbers stop meaning anything.

### What ML engineering still needs that we have not built

- **Code pinned to a commit at execution time.** The Git credential is read-only,
  so Jobs load the source from a bridge copy in the Dataset (`code/`, written by
  `scripts/domino_ops.py push-code`) rather than from a pinned Git SHA. The run
  records a SHA but does not prove the executing code equals it. **Not built.**
- **Scheduled retraining.** Every Job in this project was started by hand. There
  is no cron trigger and no retraining-on-drift automation. **Not built.**
- **Drift monitoring in production.** The PSI check exists as a preflight gate on
  the training cohort; nothing watches the Model API's live input distribution.
  **Not built.**

---

## 3. Risk & compliance

This is the section the review called thin, so it is the longest. The short
version: the model risk here is **not** that the model discriminates by using
race — it cannot, by construction. The model risk is that it is **miscalibrated
in the direction that matters**, and that its demographics-free features still
carry substantial information about protected class.

### The ECOA / Regulation B position, stated explicitly

Race, ethnicity, sex, age and their proxies are **excluded from the model by
law**, not as a modelling preference. Under the Equal Credit Opportunity Act and
Regulation B (12 CFR 1002), a creditor may not use a prohibited basis in any
aspect of a credit transaction. `pipeline/config.PROTECTED_COLUMNS` —
`derived_race`, `derived_ethnicity`, `derived_sex`, `applicant_age`, and the raw
`applicant_*` codes — are held out of the feature matrix and **retained solely
for monitoring and fair-lending testing**. `census_tract` and `county_code` are
also excluded because tract-level geography is a direct race proxy; `lei` is
excluded as a lender identifier.

Two consequences follow, and both are load-bearing:

1. **No "fairness through awareness".** Techniques that put a protected class
   into the model, or that apply a per-group threshold or per-group score
   adjustment, are not available here. They would place a prohibited basis into
   the decision path. Any remediation must act on features, data or the review
   process — not on the protected attribute.
2. **Exclusion prevents direct use, not proxy use.** Which is why the proxy probe
   below exists and is reported rather than suppressed.

### What answers each question

| Question | What answers it | Where to open it |
|---|---|---|
| What is the model risk? | Model card with intended use and limits; the comparison report with bootstrap intervals and a paired bootstrap of the model-vs-baseline difference; the known limits in `docs/V2_PIPELINE.md` §11 | `models/model_card.json`; `reports/model_comparison.json`; `docs/GOVERNANCE.md` |
| What fairness evidence exists? | The full audit in `pipeline/fairness.py`: race, ethnicity, sex and age, plus race x sex, race x ethnicity and age x race intersections at a 150-record support floor | `reports/fairness.json`, `fairness_summary.csv`, `fairness_<axis>.csv`; `docs/FAIR_LENDING.md` |
| Which metrics, specifically? | Per group: actual and predicted denial rate, mean score, denial recall / precision / F1, FPR, FNR, balanced accuracy, per-group ROC-AUC and AUC-PR, calibration (mean predicted vs observed and the ratio), treatment equality, confusion matrix. Against the reference group: **adverse impact ratio** with four-fifths flag and a 300-resample bootstrap interval, statistical parity difference, **equal opportunity difference**, FPR difference, **equalised odds** max difference, predictive parity difference, calibration-ratio difference, ROC-AUC difference, two-proportion z-test p-value. | `pipeline/fairness.py`; the metric glossary embedded in that module |
| Does it trip the four-fifths rule? | No. Adverse impact ratios against the White reference group: 0.95 (Black or African American), 0.95 (American Indian or Alaska Native), 0.99 (Asian), 1.00 (Joint). | `reports/fairness.json`; `docs/FAIR_LENDING.md` |
| So is it clean? | **No — and this is the finding that matters.** Group calibration ratios are White 1.13, Black or African American 0.85, American Indian or Alaska Native 0.63. The model **under-predicts denial risk for the groups with the highest observed denial rates** (historical denial rates: White 7.37%, Black or African American 16.02%, American Indian or Alaska Native 19.65%, Asian 8.74%, Joint 8.01%). A selection-rate test alone would have passed this model. | `docs/FAIR_LENDING.md` |
| Does excluding demographics actually work? | Partially. A one-vs-rest logistic probe trained on the exact feature matrix the model consumes recovers "Black or African American" at **0.772 ROC-AUC**, "Hispanic or Latino" at **0.767**, and age ">74" at **0.754** on the holdout. The features carry real information about protected class. `state_code` is a model feature and is flagged for exactly this reason. | `pipeline/fairness.py:proxy_probe()`; `reports/fairness.json` |
| Who approved it, and against what? | The promotion gate, its criteria, the named approver role, and the SR 11-7 and NIST AI RMF control mapping | `docs/GOVERNANCE.md` |
| What happens when it drifts? | The re-approval triggers and the monitoring plan | `docs/GOVERNANCE.md` |
| What evidence survives the run? | Job artifacts under `/mnt/artifacts`, the MLflow run with every report and plot, the registry version tagged with holdout ROC-AUC, AUC-PR, denial recall, threshold and model SHA-256 | Jobs 8, 9, 11, 13; Experiments; Model Registry `hmda-denial-lightgbm` v1–v4 |

### The promotion gate, in compliance terms

A model version reaching the Model API has passed, in order: the preflight gate
(schema, leakage, class balance, drift — machine-enforced, Job exits non-zero on
failure); a training run whose serialized artifact must reproduce its own holdout
scores before the run is marked succeeded (machine-enforced); registration with
metric tags and a model SHA-256 (machine-recorded); and a human decision to point
the Model API at a specific registry version. `docs/GOVERNANCE.md` defines the
criteria, the recorded approval object and the named role for that last step; `docs/ARCHITECTURE.md` shows which
gates are machine-enforced and which require a person.

The honest reading of the leakage gate is in `docs/FAILED_JOBS.md`: if the
leakage gate trips, **any model trained through that path must be retrained and
its registered version archived.** That remediation is written into the gate's
own failure output, not only into a doc.

### Standards mapping

SR 11-7 (model development / validation / governance) and NIST AI RMF (Govern,
Map, Measure, Manage) are mapped control-by-control in `docs/GOVERNANCE.md`. The
short version of where this project sits: development and validation evidence is
strong and reproducible; **independent** validation — a second party re-running
the evidence — has not happened, and ongoing monitoring is a plan rather than a
running system.

### What compliance still needs that we have not built

- **A Part 11 / 21 CFR style electronic signature, or its banking equivalent.**
  The approval record is a registry alias, tags and a JSON artifact (`pipeline/approval.py`). It is not a signed,
  identity-bound record. **Not built.** (See `docs/LIFE_SCIENCES.md` for why this
  matters more in a pharma context.)
- **Independent validation.** No second party has re-run the evidence. **Not built.**
- **Live monitoring with alerting.** Drift and fairness are computed at training
  time, not continuously. **Not built.**
- **Controls for credit characteristics absent from public HMDA.** There is no
  credit score in this data. Every disparity reported is unadjusted and
  descriptive, with no multiple-comparison correction. It is not a legal finding.

---

## 4. IT security / platform

Also called out as thin. Full detail is in `docs/SECURITY.md`; this is the map.

### What answers each question

| Question | What answers it | Where to open it |
|---|---|---|
| What leaves the perimeter? | Training, scoring, the Dataset and the App all execute inside Domino. The **only** egress is LLM inference for the analyst agent, and only when a provider is configured. | `backend/llm_provider.py`, `backend/analyst_agent.py`; `docs/SECURITY.md` |
| Which LLM modes exist? | Three states resolved server-side in `provider_status()`: `local` (no LLM call at all — constrained topic selection over committed reports), `gateway` (Domino AI Gateway, centrally keyed and logged), and `openai` (direct to OpenAI with `OPENAI_API_KEY` as a runtime secret — **this is the mode where inference leaves Domino**). | `backend/llm_provider.py`; `docs/OPENAI_ANALYST.md` |
| What does the agent send? | Aggregate evidence from the committed reports, inside a bounded tool loop with a step ceiling. Individual-record and action requests are refused *before* anything reaches a provider. The tools are read-only. | `backend/analyst.py`, `backend/analyst_agent.py`; `docs/AGENT_TESTS.md` |
| Who can reach the model? | The Model API `hmda-denial-lightgbm` (id `6b177804974c7f6cdf69e37a`, serving registry v4, Running) is private and requires a Domino access token. It is not a public endpoint. | Publish -> Model APIs; `scripts/domino_ops.py endpoint-status` |
| What can the model be made to do? | `pipeline/serving.py` and `model.py` clean every request through the *same* `pipeline.cleaning` path as training. Unknown fields are rejected. Leaky and protected fields are rejected with an explicit message rather than silently ignored. Batch is capped at 1000 records. | `pipeline/serving.py`, `model.py`; `docs/V2_PIPELINE.md` §10 |
| Who can write data? | `jobs/build_hmda_dataset.py` is the only thing that needs the Dataset read-**write**; training, preflight, the App and the Model API need read-only. Attaching the Dataset read-only to a training Job is the correct default and a read-write attach is the exception. | `docs/SECURITY.md`; `docs/FAILED_JOBS.md` (the `PermissionError` row) |
| What is logged? | See the audit chain below. | Jobs, Experiments, Model Registry, Model API logs |
| Do tests leak credentials? | `tests/conftest.py` strips `HMDA_LLM_PROVIDER`, `OPENAI_API_KEY`, `HMDA_OPENAI_MODEL` and the gateway variables so the suite can never inherit a real key or call a live provider. | `tests/conftest.py` |

### The audit chain

One link per hop, each recorded by a different Domino surface:

```
Job id  ->  Git SHA  ->  environment revision  ->  Dataset snapshot
        ->  MLflow run id  ->  registry version  ->  model SHA-256
        ->  Model API request id
```

Given a prediction, the request id identifies the Model API deployment, which
names the registry version, whose tags carry `hmda.model_sha256` and the holdout
metrics, which the MLflow run reproduces, which names the Job, Git SHA,
environment revision and Dataset state it ran against. `docs/SECURITY.md` has the
per-hop detail.

### The residual risk, stated plainly

**The Git credential for this project is read-only.** Domino Jobs cannot read
unpushed Git code, so the Jobs here load their source from a bridge copy of the
repo inside the Dataset (`code/`, written by `scripts/domino_ops.py push-code`).

> **RESOLVED — 10 Dec 2026.** `Contents: Read and write` was granted on the project's
> GitHub credential. Branch `hmda-v2-pipeline` is pushed at `ea70313d`. Domino Job
> **#20** (preflight) and Job **#21** (full training run) executed from that pinned
> commit, not from the Dataset bridge, and registered model version **6** now carries
> `mlflow.source.git.commit = ea70313d` matching its own `run.json` `git.commit_sha`
> on a clean tree — where version 4 carried `29b9e7e7…` against a `null` commit_sha.
> Governance bundle `5b152599` attached all 8 evidence items with none skipped.
> The finding is retained here because the audit trail should show what was wrong and
> when it was closed, not just the current state.


The chain above therefore has a weak link: the recorded Git SHA describes a local
commit, while the bytes that actually executed came from a Dataset path that is
mutable by anyone with read-write access to the Dataset. **The executing code is
not pinned to a commit.** Nothing detects a divergence between the two.

The fix is a writable Git remote and Jobs configured to run from a pinned commit.
Until then this is a real, open finding — not a formality. It is also the single
largest validation gap for any regulated deployment of this pattern (see
`docs/LIFE_SCIENCES.md`).

### What security still needs that we have not built

- **Code execution pinned to a commit** (above). **Not built.**
- **Per-caller authorisation on the Model API.** Access is token-based at the
  endpoint level; there is no per-caller scoping or rate limiting. **Not built.**
- **Egress allow-listing for the OpenAI mode.** The direct-provider mode is a
  configuration choice, not a network-enforced one. **Not built.**
- **Retention policy on Job artifacts and run directories.** Nothing expires. **Not built.**

---

## The decision-support boundary

This applies to every persona and every surface. Quote it as written.

**The model is a prioritisation tool over historical records. It is not a
decision system.**

### It may be used for

| Use | Why this is in scope |
|---|---|
| Retrospective portfolio monitoring | Scores applications whose outcome is already recorded. Nothing the model outputs changes what happened to an applicant. |
| Queue prioritisation for human review | The output orders a work list. A human reads the file and reaches the conclusion. The model's errors cost review time, not credit access. |
| Fair-lending testing and analysis | The fairness report, the proxy probe and the group-calibration findings are the product. The model exists partly to be audited. |

### It must never be used for

| Prohibited use | Why, in regulatory terms |
|---|---|
| Approving or denying a credit application | ECOA / Reg B (12 CFR 1002) governs any aspect of a credit transaction. A score built from HMDA public data — with no credit score, no borrower identifier, and no guarantee a field was even available at application time — is not an underwriting basis, and 42.96% denial recall is not a decision-grade error rate. |
| Pricing, terms, or any credit-related offer | Same prohibited-basis analysis. The proxy probe shows the features partially recover protected class (0.772 / 0.767 / 0.754 ROC-AUC); a demographics-free model is not therefore a bias-free model, and pricing on it would put a partially-recoverable prohibited basis into the price. |
| Generating adverse-action reasons | Reg B (12 CFR 1002.9) requires a statement of the **specific, principal** reasons for the action actually taken. The model's feature contributions explain a *score*, not a *decision*, and the decision was not made by the model. Using them as adverse-action reasons would produce a notice that is not accurate. |
| Anything applicant-facing | No applicant should see, be told about, or be affected by this score. An explanation of a monitoring score has no standing and would be misread as a decision rationale. |
| Pre-screening or steering applicants before a decision | This converts a retrospective monitor into a prospective gate — exactly the thing the boundary exists to prevent — and would do so with a model that under-predicts denial risk for the groups with the highest observed denial rates (calibration ratios 0.85 and 0.63). |

### Why the boundary is a design property, not a disclaimer

It is enforced where it can be and documented where it cannot:

- **Leakage removal makes it unsuitable for underwriting anyway.** The fields an
  underwriter would actually use — the AUS result, pricing, the denial reason —
  are removed by policy, because they encode the decision.
- **The scoring path rejects protected and leaky fields** rather than ignoring
  them, so a caller cannot quietly turn it into something else
  (`pipeline/serving.py`, `model.py`).
- **The Model API is private and token-authenticated**, so there is no path from
  an applicant-facing system to this endpoint by accident.
- **The model card and the registered-model description both carry the intended
  use**, so the boundary travels with the artifact rather than living only here.

What is **not** enforced: nothing prevents an authorised internal caller from
using a score for a purpose on the prohibited list. That control is contractual
and procedural, and it is defined in `docs/GOVERNANCE.md`.
