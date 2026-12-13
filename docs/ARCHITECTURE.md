# Architecture

Three views of the same system: how the Domino surfaces fit together, how a row
of HMDA data becomes a scored prediction and a fairness finding, and which gates
are enforced by machine versus by a person.

Diagrams are Mermaid, so they render on GitHub and in Domino's Markdown viewer.
Every box corresponds to something that exists; where a control is absent it is
called out in prose under the diagram rather than drawn as if it were there.

---

## 1. System

```mermaid
flowchart TD
    subgraph DOM["Domino project HMDA-Loan-Analysis"]
        direction TB
        CODE["Dataset code/<br/>bridge copy of the repo"]
        RAW["Dataset raw/<br/>5 years of HMDA Parquet, every column kept"]
        CLEAN["Dataset clean/<br/>train, validation, holdout, cleaning_manifest.json"]
        J11["Job 11 build_hmda_dataset.py<br/>the only read-write Dataset job"]
        J8["Job 8 preflight_check.py<br/>schema, leakage, class balance, drift"]
        J13["Job 13 pipeline.train with register"]
        EXP["Experiments<br/>parent run plus one nested run per model"]
        REG["Model Registry<br/>hmda-denial-lightgbm v1 to v4"]
        API["Model API<br/>private, token auth, serving v4"]
        APP["Domino App<br/>FastAPI and React, read-only"]
        AGENT["Analyst agent<br/>bounded tool loop, read-only tools"]
    end
    subgraph EXT["Outside the Domino perimeter"]
        LLM["LLM provider<br/>OpenAI direct, or Domino AI Gateway"]
    end
    RAW --> J11 --> CLEAN
    CLEAN --> J8
    J8 -->|"exit 0 only"| J13
    CODE -.->|"source loaded at run time"| J13
    J13 --> EXP --> REG
    REG -->|"a person points the endpoint at a version"| API
    CLEAN --> APP
    EXP --> APP
    APP --> AGENT
    AGENT -->|"aggregate report evidence only"| LLM
    LLM -->|"tool selection"| AGENT
```

**Take away:** everything except LLM inference happens inside the Domino project.
The only arrow crossing the perimeter is the analyst agent's call to a provider,
it carries aggregate evidence from committed reports rather than records, and it
is off entirely when `HMDA_LLM_PROVIDER=local`.

Two details the diagram deliberately shows:

- **`Dataset code/` feeds the training Job with a dotted line.** That is the
  read-only-Git workaround (`scripts/domino_ops.py push-code`). The executing code
  comes from a mutable Dataset path, not a pinned commit. It is drawn dotted
  because it is the weakest link in the audit chain — see `docs/SECURITY.md`.
- **The Model API is downstream of a human, not of the training Job.** Training
  creates a registry version; it does not deploy one.

| Surface | What runs there | Write access |
|---|---|---|
| Dataset `raw/`, `clean/`, `code/` | data and the bridge copy of the source | read-write for Job 11 and `push-code`; read-only for everything else |
| Jobs | `build_hmda_dataset.py`, `preflight_check.py`, `pipeline.train` | artifacts to `/mnt/artifacts` |
| Experiments | managed MLflow, `HMDA Denial Model v2 - HMDA-Loan-Analysis - matthew_jojy` | run-scoped |
| Model Registry | `hmda-denial-lightgbm` v1–v4 (v4 is the pyfunc scorer) | created by `--register` |
| Model API | `hmda-denial-lightgbm`, id `6b177804974c7f6cdf69e37a`, Running on v4 | none |
| App | read-only dashboard plus analyst agent | none |

---

## 2. Data lineage

```mermaid
flowchart LR
    R["Raw HMDA Parquet<br/>every column retained for audit"]
    L["Leakage filter<br/>LEAKY_COLUMNS and assert_no_leakage"]
    P["Protected attributes<br/>derived_race, derived_ethnicity, derived_sex, applicant_age"]
    BLOCK{{"ECOA and Regulation B<br/>prohibited basis"}}
    F["Cleaned feature frame<br/>19 features: 8 numeric, 7 indicators, 4 categorical"]
    S["Temporal split<br/>train 2021-2023, validation 2024, holdout 2025"]
    M["LightGBM plus Platt calibration<br/>tuned and calibrated on validation"]
    H["Scored 2025 holdout<br/>frozen threshold 0.26, scored once"]
    MON["Monitoring store<br/>group labels, never rejoined to features"]
    A["Fairness audit<br/>group metrics, AIR, calibration, proxy probe"]
    R --> L --> F --> S --> M --> H --> A
    R -->|"separated before features are built"| P
    P --> BLOCK
    BLOCK --x F
    P --> MON
    MON -->|"group labels for the audit only"| A
```

**Take away:** protected attributes leave the pipeline at the first branch and
rejoin only at the audit. The crossed arrow is the point of the diagram — there
is no path from `derived_race` into the feature frame, the model, or the score.

The leakage filter removes two different kinds of column for two different
reasons, and the distinction matters when anyone proposes adding a feature:

| Removed | Reason | Reversible by a modelling decision? |
|---|---|---|
| `denial_reason_1..4`, `interest_rate`, `rate_spread`, loan-cost fields, `purchaser_type`, `hoepa_status`, `aus_1..5` | they are downstream of the decision; `denial_reason_1` was a near-perfect leak | No. They are not available at the time the prediction would be useful. |
| `derived_race`, `derived_ethnicity`, `derived_sex`, `applicant_age`, `census_tract`, `county_code` | prohibited basis and direct geographic proxy under ECOA / Reg B | No. This is a legal constraint, not a tuning choice. |
| `lei` | lender identifier | Not without a separate justification. |
| `loan_purpose`, `lien_status`, `occupancy_type`, `construction_method` | constant across the cohort by construction | Yes, if the cohort definition changes. |

Exclusion is not the end of the story. The proxy probe runs on the **exact
feature matrix the model consumes** and recovers "Black or African American" at
0.772 ROC-AUC, "Hispanic or Latino" at 0.767 and age ">74" at 0.754. The crossed
arrow prevents direct use; it does not make the features demographically inert.
`docs/FAIR_LENDING.md` carries that finding in full.

---

## 3. Governance and control flow

```mermaid
flowchart TD
    START["Training run requested"]
    subgraph MACH["Machine-enforced: the Job exits non-zero and nothing proceeds"]
        G1["Preflight gate<br/>schema, leakage, class balance, drift"]
        G2["Leakage guard on every frame<br/>assert_no_leakage"]
        G3["Reload and reproduce<br/>serialized model must match its own holdout scores"]
        G4["Registration tags<br/>ROC-AUC, AUC-PR, denial recall, threshold, model SHA-256"]
        G5["Scoring-path rejection<br/>unknown, leaky and protected fields refused"]
    end
    subgraph HUM["Requires a named human"]
        H1["Read the fairness report<br/>AIR, group calibration, proxy probe"]
        H2["Approve the registry version"]
        H3["Point the Model API at that version"]
        H4["Re-approve after a trigger<br/>drift, cohort change, leakage incident"]
    end
    STOP["No model, no registry version, no Dataset write"]
    SERVE["Model API serving v4"]
    START --> G1
    G1 -->|"fail, exit 1, as in Job 9"| STOP
    G1 -->|"pass, as in Job 8"| G2 --> G3 --> G4
    G4 --> H1 --> H2 --> H3 --> G5
    G5 --> SERVE --> H4 --> START
```

**Take away:** everything that can be decided by a rule is decided by a rule and
fails loudly; everything that requires judgement — reading the fairness evidence,
approving a version, deploying it — is a person, and the diagram does not pretend
otherwise.

| Gate | Enforced by | Evidence it leaves | Failure behaviour |
|---|---|---|---|
| Preflight (schema, leakage, class balance, drift) | `jobs/preflight_check.py` | JSON report in `/mnt/artifacts/hmda-preflight/`, listing the gates that passed | exit 1, Domino marks the Job **Failed**, no partial model (Job 9) |
| Leakage guard | `pipeline/config.assert_no_leakage()` | raised exception with the offending column and its reason | training aborts; the registered version from any affected path must be archived |
| Reload and reproduce | `pipeline/train.py` | `run.json` with `status` and per-artifact SHA-256 | run marked failed before registration |
| Registration tags | `pipeline/tracking.register_lightgbm()` | registry version tags including `hmda.model_sha256` | — |
| Scoring-path rejection | `pipeline/serving.py`, `model.py` | explicit error naming the rejected field | request refused, not silently ignored |
| Fairness review, approval, deployment | a person | registry alias, tags and a JSON approval artifact | — |
| Re-approval triggers | a person, on the conditions in `docs/GOVERNANCE.md` | — | — |

Two honest notes on the human half:

- The approval record today is **registry alias plus tags plus a JSON artifact** (`pipeline/approval.py`). It is not
  an identity-bound signature, and nothing technically prevents deploying a
  version whose fairness report was never opened. The criteria and the named role
  are defined in `docs/GOVERNANCE.md`; the enforcement is procedural.
- Re-approval triggers depend on monitoring that is **not built**. Drift is
  checked at training time by the preflight gate, not continuously against the
  Model API's live input distribution.

---

## 4. The audit chain

```
Job id  ->  Git SHA  ->  environment revision  ->  Dataset snapshot
        ->  MLflow run id  ->  registry version  ->  model SHA-256
        ->  Model API request id
```

Read right to left to answer "where did this prediction come from"; left to right
to answer "what did this Job produce". Each hop is recorded by a different Domino
surface, so no single component can rewrite the chain on its own.

The chain has one broken link, and it is the `Git SHA -> Dataset snapshot` hop:
because the Git credential is read-only, Jobs load their source from `code/` in
the Dataset rather than from a pinned commit. The SHA is recorded; it is not
proven to be what executed. `docs/SECURITY.md` has the detail and
`docs/LIFE_SCIENCES.md` explains why this is the single largest obstacle to using
this pattern in a validated environment.

> **RESOLVED — 10 Dec 2026.** The credential now has `Contents: Read and write`. Jobs #20 and #21 ran from branch `hmda-v2-pipeline` at commit `ea70313d`, so the dotted edge below is no longer the live path — it is retained to show what the unpinned-source weakness looked like.

---

## 5. What is not in these diagrams

| Absent | Status |
|---|---|
| Scheduled retraining or any cron trigger | **not built** — every Job here was started by hand |
| Live drift and fairness monitoring against the Model API | **not built** |
| Per-caller authorisation or rate limiting on the Model API | **not built** |
| An automated promotion decision | deliberately absent; promotion is a human gate by design |
| Any applicant-facing path | deliberately absent; see the decision-support boundary in `docs/PERSONAS.md` |
