# Governance: how a model gets from a Job to a Model API

The first review of this project said the approval step was "a human looks at the
fairness report". That is not a control. It leaves no record of what was checked,
against what threshold, by whom, or when — and nothing stops the person who
trained the model from being the person who signs it off.

This document describes what replaced it: a promotion gate whose output *is* the
audit record, a named approval attached to the registered model version itself,
and a Domino governance bundle that collects the evidence under a policy.

Everything here is implemented in `pipeline/approval.py` and driven by
`scripts/governance.py`. Nothing in this document is aspirational; where a
control is missing or weak, it says so (see "Residual gaps" and
`docs/SECURITY.md`).

---

## 1. The control flow

```
  preflight gate            jobs/preflight_check.py          MACHINE   blocking
        |                   schema, leakage, class balance, drift
        v
  training Job              Domino Job, pinned environment   MACHINE   recorded
        |                   python -m pipeline.train
        v
  Experiment run            MLflow parent + nested runs      MACHINE   recorded
        |                   run.json, fairness.json, SHAP, model card
        v
  registered version        hmda-denial-lightgbm vN          MACHINE   recorded
        |                   alias @candidate
        v
  promotion gate            scripts/governance.py check      MACHINE   blocking
        |                   8 criteria, each with observed value + threshold
        v
  named human approval      scripts/governance.py approve    PERSON    blocking
        |                   approver != trainer; written rationale
        |                   -> version tags + approval JSON + alias @approved
        v
  bundle evidence           scripts/governance.py bundle     PERSON    recorded
        |                   Domino Governance policy stages and attachments
        v
  deployed Model API        scripts/domino_ops.py            PERSON    blocking
                            publish-endpoint, alias @production
```

### Machine-enforced vs. human

| Step | Enforced by | Blocking? | What it proves |
|---|---|---|---|
| Preflight gate | `jobs/preflight_check.py`, exits non-zero | Yes — the Job fails | Schema intact, no leaky column in the feature frame, denial rate inside bounds, no numeric feature drifted past PSI 0.25 |
| Training Job | Domino Job runner | Yes — a failed Job produces no version | The run happened in a recorded environment revision and hardware tier |
| Experiment run | `pipeline/tracking.py` | Yes — `--tracking required` refuses a local `mlruns` fallback | Metrics, artifacts and hashes exist and are addressable |
| Registered version | MLflow Model Registry | No | The scored artifact is immutable and SHA-256 addressable |
| **Promotion gate** | `pipeline/approval.PromotionGate` | **Yes — `approve` raises `PromotionRefused`** | Six machine-checkable criteria, each with its observed value and threshold |
| **Named approval** | `pipeline/approval.approve` | **Yes — a person must be named and must not be the trainer** | Accountability: who signed, when, and why |
| Bundle evidence | Domino Governance API | Policy-dependent (`enforceSequentialOrder`) | The evidence is filed against a policy, with stage approvals |
| Deployment | Domino Model API | Yes — publishing is a deliberate act | Which registry version is actually serving traffic |

Two steps require a person and cannot be automated away: the **named approval**
and the **deployment**. Everything above them is machine-enforced and fails
closed.

---

## 2. The promotion gate

```
python scripts/governance.py check --version 4
python scripts/governance.py approve --version 4 --approver <name> --reason "..."
```

`check` is read-only and writes nothing, so it is safe against production at any
time. `approve` runs the identical gate and refuses to write unless every
criterion passes.

The gate reads the **run's own artifacts** — `run.json` and
`reports/fairness.json`, downloaded from the MLflow run behind the registered
version — rather than any value typed into a form.

| Criterion | Source | Default threshold |
|---|---|---|
| `holdout_auc_pr` | `run.json` → `results.lightgbm_tuned.holdout.auc_pr` | ≥ 0.45 |
| `holdout_denial_recall` | `run.json` → `results.lightgbm_tuned.holdout.denial_recall` | ≥ 0.35 |
| `leakage_policy` | `run.json` → `features`, re-checked against `LEAKY_COLUMNS` and `PROTECTED_COLUMNS` | no feature in either set |
| `fairness_axes_present` | `fairness.json` → `axes` | all four of race, ethnicity, sex, age band |
| `disparate_impact_ratio` | `fairness.json` → `axes[*].comparisons[*]` | ≥ 0.80 for every eligible group (four-fifths rule, 29 CFR 1607.4(D)) |
| `group_calibration_ratio` | `fairness.json` → `axes[*].groups[*].calibration_ratio` | inside [0.80, 1.25] for every group meeting the support thresholds |
| `named_human_approver` | supplied on the command line | non-empty, and not the identity that created the version |
| `approval_reason_recorded` | supplied on the command line | non-empty written rationale |

Design decisions worth knowing:

- **Every criterion is evaluated even after the first failure.** A gate that
  short-circuits produces a record that cannot be compared across versions, and
  a reviewer needs the whole picture in one pass.
- **Each criterion records pass/fail, the observed value, and the threshold.**
  A record that only lists failures is not evidence that the passing checks were
  performed.
- **The leakage verdict is re-derived, not trusted.** `pipeline/train.py`
  already calls `assert_no_leakage`; the gate checks the recorded feature list
  against the policy independently, because the failure mode it exists to catch
  is that call being removed.
- **An incomplete fairness report fails the dependent criteria** rather than
  passing them vacuously.
- **Small groups are excluded from calibration**, using the same support
  thresholds the fairness module applies (n ≥ 100 and ≥ 30 denials). A
  calibration ratio on thirty denials is noise, not a finding.

### Known current result

Against registry version 4 the gate **fails one criterion**:
`group_calibration_ratio`. The model's calibration ratio for
`derived_race/American Indian or Alaska Native` is 0.649 — it under-predicts
denial risk for the group with the highest observed denial rate (19.65%). This
is the finding already documented in the fairness report, and it is exactly the
kind of thing the gate exists to stop from reaching production silently. It is
not a bug in the gate.

Resolving it is a modelling decision, not a documentation one. The options are
to recalibrate per group within what Regulation B permits (which it largely does
not, for protected classes), to widen the band with a written rationale recorded
in the approval, or to decline promotion. **None of these is chosen here** — the
approval is the user's decision.

### Promotion state

Promotion is carried by **registry aliases**, not `current_stage`. MLflow 3.x
deprecates `transition_model_version_stage`; the Domino-hosted tracking server
still answers that route (it rejects an invalid stage rather than 404ing the
path), but aliases are the supported mechanism. `scripts/governance.py status`
prints what the deployment actually supports.

| Alias | Meaning | Set by |
|---|---|---|
| `@candidate` | registered, not yet gated | training |
| `@approved` | gate passed, named human signed off | `governance.py approve` |
| `@production` | serving a Model API | deployment |
| `@archived` | superseded; retained, never deleted | `governance.py archive` |

### Where the decision is recorded

Three places, deliberately — never a ticket in another system:

1. **Model-version tags** (`governance.approved_by`, `governance.approved_at`,
   `governance.approval_reason`, `governance.created_by`,
   `governance.self_approval_override`, `governance.gate_decision`,
   `governance.gate_digest`, `governance.gate_thresholds`,
   `governance.gate_criteria`, `governance.alias`) — searchable from the
   registry.
2. **A JSON artifact** `governance/approval_v<N>.json` on the originating MLflow
   run — the full criteria list, thresholds, model SHA-256 and source metadata.
3. **The alias**, which is what a deployment resolves.

### Separation of duties

`approve` refuses if the named approver equals the identity that created the
version (the `mlflow.domino.user` tag, which Domino sets from
`DOMINO_STARTING_USERNAME`). Comparison ignores case and surrounding whitespace.

The `--allow-self-approval` override exists because a one-person project would
otherwise be unable to promote anything at all. Using it is **not** silent: it
sets `governance.self_approval_override=true` on the version and records
`self_approval_override: true` in the approval artifact, so a later reviewer sees
immediately that no independent party signed off.

---

## 3. SR 11-7 and NIST AI RMF

### SR 11-7 (Federal Reserve / OCC supervisory guidance on model risk management)

SR 11-7 splits model risk management into three activities. Our artifacts land
against them as follows.

**Model development, implementation and use**

| SR 11-7 expectation | Where it lives |
|---|---|
| Documented purpose and design | `docs/V2_PIPELINE.md`; `models/model_card.json` (`intended_use`, `out_of_scope_use`) |
| Data quality and suitability | `jobs/preflight_check.py`; `cleaning_manifest.json`; `run.json` → `cleaning`, `split_files` with per-file SHA-256 |
| Sound theory and variable selection | `pipeline/config.py` feature contract; `reports/shap_lightgbm.json`; `reports/logistic_coefficients.json` |
| Testing before use | `tests/test_pipeline_v2.py`, `tests/test_approval.py`; the preflight gate |
| Rigorous assessment of limitations | model card `limitations`; `fairness.json` → `limitations`; the proxy probe |

**Model validation (independent challenge)**

| SR 11-7 expectation | Where it lives |
|---|---|
| Evaluation of conceptual soundness | Leakage policy in `pipeline/config.py` and its re-check in the gate; `denial_reason_1` was a near-perfect leak and is blocked by name |
| Ongoing monitoring and benchmarking | Logistic-regression baseline in `run.json` → `results.logistic_regression`; DeLong and paired-bootstrap comparison in `reports/model_comparison.json` |
| Outcomes analysis | Holdout on an untouched 2025 cohort; `reports/fairness.json` across four axes plus intersections and error-side measures |
| Independence from development | **The separation-of-duties rule in the promotion gate.** This is the control that makes validation independent rather than nominal |

**Governance, policy and controls**

| SR 11-7 expectation | Where it lives |
|---|---|
| Policies and procedures | This document; the Domino governance policy a bundle is created under |
| Roles and responsibilities | Section 6 below |
| Inventory of models | The Model Registry (`hmda-denial-lightgbm`, versions 1–4) plus Domino Governance bundles |
| Documentation and audit trail | Version tags, approval artifact, bundle attachments, Domino Job/run provenance (`docs/SECURITY.md` §3) |

A caveat SR 11-7 itself would insist on: independent validation here means a
second named person running the gate and reading the evidence. It is **not** a
separate validation team with its own replication of the model. For a Tier 1
model a supervisor would expect the latter.

### NIST AI RMF 1.0

| Function | Where it lands |
|---|---|
| **Govern** | This document; the promotion gate as policy-as-code; separation of duties; `docs/SECURITY.md` access model; the archive rule |
| **Map** | Model card `intended_use` / `out_of_scope_use`; the hard constraint that this is retrospective portfolio monitoring, never underwriting; the ECOA/Regulation B constraint that protected attributes and their proxies are never model inputs |
| **Measure** | `run.json` metrics with bootstrap CIs; `reports/fairness.json` (disparate impact, equal opportunity, equalised odds, predictive parity, per-group AUC and calibration); the proxy probe; `reports/shap_lightgbm.json` |
| **Manage** | The gate's blocking thresholds; the preflight gate; change management (§5); the deliberate failed-Job runbook in `docs/FAILED_JOBS.md`; findings filed against the bundle |

The proxy probe deserves a specific note under Measure: a logistic probe on the
model's own features recovers "Black or African American" at 0.772 ROC-AUC. A
model with no demographic inputs can still carry demographic information through
its features. The probe measures that channel; it does not close it.

---

## 4. Evidence inventory

Every item is produced by code in this repo and is reproducible from it.

| Artifact | Where it lives | What it proves |
|---|---|---|
| `run.json` | MLflow run root | The whole run: git commit and dirty flag, Domino project/run ids, package versions, split definition and per-file SHA-256, the leakage policy applied, the feature list, every metric, and the registered version it produced |
| `models/model_card.json` | MLflow run, `models/` | Intended use, out-of-scope use, features, excluded leaky fields, limitations |
| `reports/fairness.json` | MLflow run, `reports/` | Four axes plus intersections: disparate impact with bootstrap CIs, equal opportunity, equalised odds, predictive parity, treatment equality, per-group AUC and calibration, the proxy probe, and stated support thresholds |
| `reports/fairness_*.csv`, `fairness_summary.csv` | MLflow run, `reports/` | The same, readable without a JSON parser |
| `reports/shap_lightgbm.json` + `plots/shap_*.png` | MLflow run | Which features drive the score, globally and by dependence — the explainability evidence |
| `reports/logistic_coefficients.json` | MLflow run, `reports/` | The interpretable baseline's coefficients, for conceptual-soundness challenge |
| `reports/model_comparison.json` | MLflow run, `reports/` | Champion vs. baseline, with a paired bootstrap interval on the AUC-PR difference |
| Preflight report | Job artifacts, `/mnt/artifacts/hmda-preflight/` | That schema, leakage, class balance and drift were checked *before* training, and what happened when one failed (`docs/FAILED_JOBS.md`) |
| **Approval record** | `governance/approval_v<N>.json` on the run, mirrored into version tags | The gate decision: every criterion with its observed value and threshold, the approver, the timestamp, the rationale, and whether a self-approval override was used |
| Governance bundle | Domino Governance, `/api/governance/v1/bundles/<id>` | The above, filed against a policy with stages, approvals and findings |

`scripts/governance.py bundle --version N` attaches the registered model version
plus the repository evidence files to a bundle. The run artifacts travel with the
**ModelVersion** attachment; the governance API accepts only `ModelVersion` and
`Report` attachment types, and a `Report` is a `(branch, commit, filename)`
pointer the platform resolves server-side — which is why unpushed files cannot be
attached (see §7).

---

## 5. Change management

### What forces re-approval

Any of the following invalidates an existing approval. The gate must be rerun
and a person must sign again; the new version gets `@approved` and the old one is
archived.

| Change | Why it invalidates |
|---|---|
| **New or removed features** | The leakage policy, SHAP evidence and the proxy probe were all computed against a specific feature list. `run.json` → `features` differing from the approved version is sufficient grounds |
| **New training years** or a changed split | Every metric and every fairness measure is conditional on the cohort. `run.json` → `split`, `split_files[*].sha256` |
| **Threshold change** | The operating threshold determines recall, precision, disparate impact and every error-side fairness measure. A threshold move is a new decision rule, not a tweak |
| **Gate threshold change** | Lowering a floor changes what "approved" means. The thresholds in force are recorded in `governance.gate_thresholds`; a different set means the old approval does not cover the new standard |
| **Environment change** | A different `DOMINO_ENVIRONMENT_REVISION_ID` can change library versions and therefore numerics. Recorded on the version as `mlflow.domino.environment_revision_id` |
| **Data refresh** | New HMDA filings change prevalence and group composition. The input SHA-256 set in `run.json` → `cleaning.input_sha256` is the test |
| **Code change in `pipeline/`** | The `mlflow.source.git.commit` tag differs, or the dirty flag is set |

Routine re-validation on a schedule — not just on change — is expected for a
model in use. That cadence is a policy decision and is set on the governance
bundle's policy, not in this repo.

### The archive rule for a superseded version

A superseded version is **archived, never deleted**:

```
python scripts/governance.py archive --version 3 \
    --reason "superseded by the pyfunc scorer" --superseded-by 4
```

This sets `governance.archived=true`, `governance.archived_at`,
`governance.archive_reason` and `governance.superseded_by` on the version and
moves it to alias `@archived`. The model binary, its run, its artifacts and its
approval record all remain addressable. The reason is the reconstruction
requirement in `docs/SECURITY.md` §3: a request scored last quarter was scored by
*some* version, and that version must still be inspectable after it stops
serving traffic. Deleting a superseded model destroys the ability to answer "what
scored this?".

The corresponding bundle moves to the policy's decommission stage rather than
being removed.

---

## 6. Roles and separation of duties

| Role | Can | Granted by |
|---|---|---|
| **Trainer / developer** | Run Jobs, write to the Dataset, create Experiment runs, register model versions (`@candidate`) | Domino project collaborator with Contributor or higher |
| **Approver / validator** | Run `check`, run `approve`, file findings on the bundle, approve a policy stage | Membership of the policy's approver organisation; must be a different person from the trainer |
| **Deployer** | Publish and promote a Model API version | Project Owner, or a collaborator with model-publish rights |
| **Reader** | Read Experiments, the registry, bundles and the Model API responses | Project collaborator (Results Consumer and above); Model API consumers need an access token |

**The rule: the trainer cannot be the approver.** It is enforced in code, not by
convention — `pipeline/approval.PromotionGate._approver` compares the supplied
approver against `mlflow.domino.user` on the version and refuses on a match. The
only way past it is `--allow-self-approval`, which is recorded on the version and
in the approval artifact.

Deployment is intentionally a third act. A person who can both approve and deploy
can move an unapproved version into production by skipping the gate; keeping the
Model API publish as a separate, separately-permissioned step means the deployed
version can always be checked against `@approved`.

---

## 7. Residual gaps

Stated plainly, because a governance document that lists only its strengths is
not evidence of anything.

1. **Jobs do not currently pin to a Git commit.** The Git credential provisioned
   to this workspace is read-only, so code reaches Jobs via the project Dataset
   (`scripts/domino_ops.py push-code`) rather than a pushed commit. `run.json` →
   `git.commit_sha` is therefore `null` for the current runs. This is a genuine
   provenance weakness; the fix is to grant `Contents: Read and write` on the
   repository so Jobs run a pinned SHA. Full detail in `docs/SECURITY.md` §5.1.
2. **Bundle `Report` attachments cannot reference unpushed files** for the same
   reason. `governance.py bundle` detects this and reports which evidence files
   it could not attach instead of creating dangling pointers.
3. **Validation is a second reader, not a second build.** See §3.
4. **No automated re-validation schedule** is configured in this repo.
5. **Production monitoring is not wired to the gate.** Drift and performance
   decay on live traffic would not currently revoke an approval automatically.


> **RESOLVED — 10 Dec 2026.** `Contents: Read and write` was granted on the project's
> GitHub credential. Branch `hmda-v2-pipeline` is pushed at `ea70313d`. Domino Job
> **#20** (preflight) and Job **#21** (full training run) executed from that pinned
> commit, not from the Dataset bridge, and registered model version **6** now carries
> `mlflow.source.git.commit = ea70313d` matching its own `run.json` `git.commit_sha`
> on a clean tree — where version 4 carried `29b9e7e7…` against a `null` commit_sha.
> Governance bundle `5b152599` attached all 8 evidence items with none skipped.
> The finding is retained here because the audit trail should show what was wrong and
> when it was closed, not just the current state.
