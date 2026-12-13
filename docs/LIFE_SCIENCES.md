# Transferring this pattern to life sciences

The HMDA work is a mortgage fair-lending project. The question a pharma or
biotech buyer actually asks is: *does any of this apply to us?* The answer is
yes, but not because mortgages resemble medicine. It applies because both are
instances of the same thing — **a statistical model that prioritises work for a
human reviewer inside a regulated decision process, where the model is itself
subject to audit.**

This document makes that claim precisely, maps it element by element, is explicit
about 21 CFR Part 11, and says plainly where the transfer breaks down.

---

## 1. The structural claim

Strip the domain out of this project and what remains is:

1. A **population of records** that someone must review, with more records than
   review capacity.
2. An **adverse outcome** that is rare, consequential, and recorded after the
   fact.
3. A **regulator** who constrains what may enter the decision and what evidence
   must exist about it.
4. A **protected or scrutinised subgroup structure** where aggregate performance
   is not sufficient evidence of acceptable performance.
5. A **boundary** between the model's output and the decision itself, which a
   human occupies.

Change the domain and items 1–5 keep their shape. The regulator changes from the
CFPB and ECOA to the FDA and EMA. The adverse outcome changes from denial to a
primary endpoint event or a serious adverse reaction. The protected attribute
changes from race under Reg B to subgroup representativeness under a Diversity
Action Plan. **The control structure does not change:** leakage policy expressed
as code and asserted at every boundary, a prospective holdout, calibration before
thresholding, a threshold chosen against reviewer capacity, per-subgroup metrics
with explicit support floors, a machine-enforced preflight gate, an immutable run
manifest, a versioned registry, and a human promotion decision.

The two domains differ sharply in **one** structural respect, and it is worth
stating early because it is the thing most analogies get wrong:

> Under ECOA / Reg B, protected attributes are **forbidden** as model inputs.
> In clinical research, age, sex and sometimes race or ancestry are **legitimate
> and occasionally required** covariates, and subgroup analysis is an expectation
> rather than a defence.

So the *exclusion* does not transfer; the *audit* does. In the life-sciences
version, protected attributes often flow into the model **and** into the
monitoring branch. The machinery that measures per-subgroup calibration, error
rates and support floors is unchanged. What changes is which branch of the
lineage diagram in `docs/ARCHITECTURE.md` the attribute takes.

---

## 2. Element-by-element mapping

| This project | Life-sciences equivalent | Note |
|---|---|---|
| HMDA Loan/Application Register (public LAR) | Clinical trial data (EDC / SDTM), EHR, claims, registry and other real-world data (RWD) | Life-sciences sources are rarely public and almost never free of patient identifiers |
| `denied = 1` when `action_taken == 3`, prevalence 8.716% | Primary endpoint event, eligibility status, or an adjudicated safety signal — also rare, also adjudicated after the fact | Rare-event framing and AUC-PR over ROC-AUC carry across unchanged |
| ECOA + Regulation B (12 CFR 1002) | 21 CFR Part 11, GxP (GCP / GLP / GMP), ICH E6(R3), EU GMP Annex 11, 21 CFR Part 312 / 314 | The regulator constrains the record and the process, not only the output |
| Fair-lending monitoring: AIR, equal opportunity, group calibration | Subgroup efficacy and safety analysis; trial representativeness against disease epidemiology | FDA's **draft guidance on Diversity Action Plans (June 2024)**, required by FDORA 2022, makes enrolment representativeness an explicit sponsor obligation |
| Four-fifths rule as a screening test | No single numeric threshold; pre-specified subgroup analyses with multiplicity handling | Our finding that AIR passed while calibration failed is the general lesson: one metric is not an audit |
| Leakage guard (`LEAKY_COLUMNS`, `assert_no_leakage`) | Excluding post-baseline and outcome-adjacent covariates from a prognostic model: post-randomisation labs, treatment assignment, care-intensity proxies, death date, discharge coding | `denial_reason_1` is the exact analogue of a diagnosis code entered *because* the outcome occurred |
| Temporal split, holdout scored once | Prospective validation in a cohort not used for development; ideally a separate site or time period | "Scored once with everything frozen" is the same discipline as locking the analysis before unblinding |
| Threshold frozen on validation, not holdout | Pre-specification of the analysis under **ICH E9** (and estimands under E9(R1)) | Choosing an operating point after seeing the outcome data is the same error in both domains |
| SR 11-7 model risk management | Computerised system validation (IQ / OQ / PQ), GAMP 5 second edition, FDA's Computer Software Assurance guidance (final, September 2024) | SR 11-7's three lines — development, independent validation, governance — map directly onto GAMP's specify / verify / govern |
| NIST AI RMF (Govern, Map, Measure, Manage) | FDA's draft guidance on AI to support regulatory decision-making for drugs and biologics (January 2025); its risk-based credibility framework | Both are frameworks rather than binding checklists; both demand that the context of use be stated before the evidence |
| Promotion gate (registry version -> Model API) | Change control and release authorisation; for AI-enabled device software, a **Predetermined Change Control Plan** (FDA final guidance, December 2024) | The PCCP is the closest regulatory object to "here is how this model is allowed to be retrained without a new submission" |
| Preflight Job that fails loudly (`docs/FAILED_JOBS.md`) | Operational system checks and sequencing controls under 21 CFR 11.10(f) | Same idea: the system refuses to proceed and records why |
| `run.json` with SHA-256 per artifact | Data integrity under ALCOA+: attributable, legible, contemporaneous, original, accurate, complete, consistent, enduring, available | Hashing gives *accurate* and *complete*; it does not give *attributable* |
| Registry alias, tags and a JSON approval artifact | Electronic signature under 21 CFR 11.50 and 11.70 | **This is the single clearest gap.** See §3 |
| Decision-support boundary (`docs/PERSONAS.md`) | "Context of use" and the clinical-decision-support exclusions under section 3060 of the 21st Century Cures Act | In both domains the boundary is what keeps the tool out of a stricter regulatory category |

---

## 3. 21 CFR Part 11, clause by clause

Part 11 governs electronic records and electronic signatures where a predicate
rule requires the record. FDA's 2003 scope-and-application guidance narrowed
enforcement, but the obligations below are what a sponsor's quality unit will
actually ask about.

Status is honest: **Satisfied** means the mechanism exists and produces evidence;
**Partial** means something real exists but would not survive an audit as-is;
**Not built** means there is nothing.

| Clause | What it demands | What we have | Status |
|---|---|---|---|
| **11.10(a)** validation | Systems validated to ensure accuracy, reliability, consistent intended performance, and the ability to discern invalid or altered records | Deterministic four-gate preflight (`jobs/preflight_check.py`), 31 tests in `tests/test_pipeline_v2.py`, reload-and-reproduce check before a run is marked succeeded, pinned pip requirements logged with the model, pinned Domino environment revision | **Partial** — no validation protocol, no IQ/OQ/PQ, no requirements-to-test traceability matrix, no platform qualification |
| **11.10(b)** accurate and complete copies | Records retrievable in human-readable and electronic form | `run.json`, `reports/*.json` and `*.csv`, plots, model card; all logged to MLflow and downloadable from Job **Artifacts** | **Satisfied** in substance |
| **11.10(c)** record protection and retention | Records protected and accurately retrievable throughout the retention period | Nothing expires, but equally nothing is formally retained: no retention schedule, no archival, and the Dataset is mutable | **Partial** |
| **11.10(d)** limited access | Access limited to authorised individuals | Domino project roles; Model API is private and token-authenticated (id `6b177804974c7f6cdf69e37a`) | **Partial** — no per-caller scoping on the endpoint |
| **11.10(e)** audit trail | Secure, computer-generated, time-stamped audit trail recording operator entries and actions that create, modify or delete records; must not obscure previous values; retained as long as the record | Job ids, MLflow run ids, registry version history, model SHA-256 — all computer-generated and time-stamped (see the audit chain in `docs/ARCHITECTURE.md`) | **Partial** — the chain is strong at the Job/run/registry level and absent at the Dataset level; a write to `code/` or `clean/` leaves no record of who or what |
| **11.10(f)** operational system checks | Enforce permitted sequencing of steps and events | The preflight gate must pass for the training Job to be meaningful, and it exits non-zero when it fails | **Partial** — sequencing is procedural; nothing prevents running training without preflight |
| **11.10(g)** authority checks | Only authorised individuals may use the system, sign records, or alter records | Domino roles for Jobs and the registry | **Partial** — promotion authority is documented, not enforced |
| **11.10(h)** device checks | Validity of the data source | The Model API rejects unknown, leaky and protected fields explicitly (`pipeline/serving.py`, `model.py`) | **Satisfied** for the scoring path |
| **11.10(i)** training | Documented education, training and experience for developers and users | — | **Not built** |
| **11.10(j)** accountability policy | Written policy holding individuals accountable for actions under their electronic signature | — | **Not built** (there are no electronic signatures) |
| **11.10(k)** documentation controls | Revision and change control of system documentation | `docs/` is in Git | **Partial** — the Git remote credential is read-only, so document versions are local commits |
| **11.50** signature manifestations | Signed records must show the printed name of the signer, the date and time, and **the meaning of the signature** (review, approval, responsibility, authorship) | A registry alias, tags and a JSON approval artifact. No signer identity, no bound timestamp of signing, no meaning statement | **Not built** |
| **11.70** signature/record linking | Signatures must be linked to their records so they cannot be excised, copied or transferred | Tags are mutable metadata on a registry version | **Not built** |
| **11.100 / 11.200 / 11.300** e-signature controls | Signature unique to one individual, identity verified, two distinct identification components, password aging and loss management | — | **Not built** |

**The honest summary.** The *record* side of Part 11 is in reasonable shape: the
evidence is computer-generated, time-stamped, hashed and retrievable. The
*signature* side does not exist at all. Saying "the approver tagged the registry
version" is not an electronic signature and should never be presented as one. A
Part 11 deployment needs an e-signature service, with a meaning-of-signature
statement, bound to the registry version. That is a build, not a document.

---

## 4. Validation: what CSV and CSA mean for an ML pipeline

**Computerised System Validation (CSV)** is documented evidence that a system
does what it is specified to do, maintained across its lifecycle: installation
qualification (the right software is installed in the right environment),
operational qualification (it behaves as specified across its operating range),
and performance qualification (it performs as intended in the live process).

**Computer Software Assurance (CSA)** — FDA's final guidance of September 2024,
scoped to production and quality-system software — reframes the effort as
risk-based: concentrate scripted testing where failure reaches the patient or
product quality, and allow lighter, unscripted assurance elsewhere. GAMP 5 second
edition carries the same critical-thinking posture and adds explicit treatment of
AI/ML systems.

An ML pipeline splits cleanly along that line, and this project happens to be
built that way:

| Component | Nature | Qualification shape | What we already have |
|---|---|---|---|
| Cleaning and feature construction | Deterministic | OQ: same input, same output, every time | `pipeline/cleaning.py` with `cleaning_manifest.json`; unit tests |
| Leakage policy | Deterministic assertion | OQ: a negative test that must fail | `assert_no_leakage()` on every frame; Job 9 is a standing negative-test execution |
| Preflight gate | Deterministic, pass/fail | OQ: an automated, evidence-producing check | four gates, non-zero exit, JSON report in Job artifacts |
| Environment | Configuration item | IQ: pinned and reproducible | Domino environment revision; `pip_requirements` pinned into the logged model |
| Model fit | Stochastic | **Not** OQ — PQ against pre-specified acceptance criteria | holdout metrics frozen and tagged on the registry version |
| Serialized model artifact | Configuration item | IQ/PQ: the installed artifact reproduces its specification | reload-and-reproduce check; `hmda.model_sha256` tag |
| Retraining | Lifecycle | Change control, or a predetermined change control plan | human promotion gate; re-approval triggers in `docs/GOVERNANCE.md` |

This is why the **deterministic preflight gate** matters more than it looks. It
is the piece of an ML pipeline that can be qualified in the ordinary way: fixed
inputs, fixed thresholds, binary outcome, computer-generated evidence, and a
recorded failure execution to prove the control actually fires. Most of the
difficulty in validating ML comes from trying to validate the stochastic part
with tools designed for the deterministic part. Separating them, as the table
above does, is most of the work.

### The read-only Git credential is a real validation gap

> **RESOLVED — 10 Dec 2026.** `Contents: Read and write` was granted on the project's
> GitHub credential. Branch `hmda-v2-pipeline` is pushed at `ea70313d`. Domino Job
> **#20** (preflight) and Job **#21** (full training run) executed from that pinned
> commit, not from the Dataset bridge, and registered model version **6** now carries
> `mlflow.source.git.commit = ea70313d` matching its own `run.json` `git.commit_sha`
> on a clean tree — where version 4 carried `29b9e7e7…` against a `null` commit_sha.
> Governance bundle `5b152599` attached all 8 evidence items with none skipped.
> The finding is retained here because the audit trail should show what was wrong and
> when it was closed, not just the current state.


Validation rests on configuration management: the system that was validated must
be uniquely identified, and you must be able to show that the system that ran is
that system.

In this project it is not. The Git credential is read-only, so Domino Jobs cannot
read unpushed code and instead load their source from a bridge copy in the
Dataset (`code/`, written by `scripts/domino_ops.py push-code`). The run records
a Git SHA, but the bytes that executed came from a mutable Dataset path that any
holder of read-write Dataset access can change, with no audit trail at that
level.

So the statement "version 4 of `hmda-denial-lightgbm` was produced by commit
`<sha>`" is **an assertion, not evidence**. Under 11.10(a) and (e) that is a
finding. It cannot be closed with documentation, a SOP, or a signature — the fix
is a writable Git remote plus Jobs configured to execute from a pinned commit, so
the executing configuration item is identified by the platform rather than
claimed by the pipeline. Any GxP use of this pattern should treat that as a
prerequisite rather than a backlog item.

---

## 5. Worked use case A — prognostic enrichment for trial eligibility screening

**The problem.** A sponsor screening for a trial with a time-to-event primary
endpoint has far more potentially eligible patients in an EHR or registry than
site coordinators can chart-review. Enrolling patients at low risk of the
endpoint dilutes the event rate and inflates the required sample size. FDA's
enrichment guidance (final, March 2019) describes **prognostic enrichment**:
preferentially enrolling patients more likely to experience the endpoint.

**The model.** Baseline covariates available at screening -> probability of the
primary endpoint event within the trial observation window -> a ranked work queue
for coordinators. The coordinator reads the chart and applies the protocol
criteria. The model never determines eligibility.

**The metric analogues.**

| Here | There |
|---|---|
| Denial recall 0.4296 | **Screening sensitivity** — the fraction of patients who would have met the enrichment criterion that the worked queue actually surfaces. Under-selection is the harm, exactly as under-caught denials are here. |
| Denial precision 0.6320 vs 8.716% prevalence | **Pre-screen yield** — fraction of charts reviewed that turn out enrichment-positive, against the background prevalence. Same lift framing as `docs/METRICS.md`. |
| Threshold 0.26 chosen against reviewer capacity | Threshold chosen against **coordinator capacity per site**, and it should differ by site because capacity does. |
| Fairness audit (AIR, group calibration) | **Subgroup representativeness and subgroup calibration** — does the ranking systematically under-surface groups relative to disease epidemiology, which is the question a Diversity Action Plan forces the sponsor to answer; and is the risk estimate calibrated *within* each subgroup. Our finding — selection-rate parity passing while calibration failed badly (0.85 and 0.63) — is precisely the failure mode that a representativeness count alone would miss. |
| Proxy probe | Same probe, different purpose: how much does the covariate set encode site, payer, or care-access, which are structural rather than biological. |

**What changes in the pipeline.**

- **Protected attributes move branches.** Age and sex are usually legitimate
  prognostic covariates; race may be, with justification. They are model inputs
  *and* monitoring strata. The lineage diagram's crossed arrow becomes a fork.
- **The leakage list is rewritten, not removed.** Post-baseline labs, treatment
  assignment, outcome-adjacent diagnosis and procedure codes, care-intensity
  proxies, death date, discharge coding. The mechanism —
  `LEAKY_COLUMNS` + an assertion at every boundary — is identical.
- **The holdout becomes genuinely prospective**, ideally at held-out sites, since
  site is a dominant confounder in EHR data.
- **Risk tier rises.** This model touches a prospective decision — who gets
  contacted — so it needs IRB/EC consideration, privacy review, and a documented
  context of use. It is no longer purely retrospective monitoring.

**What stays identical.** The leakage policy as code with an assertion at every
boundary; the preflight gate and its failure behaviour; calibration before
thresholding; per-subgroup metrics with explicit support floors and no silent
dropping of small groups; the immutable run manifest with per-artifact SHA-256;
the versioned registry with metric tags; the human promotion gate; and the
decision-support boundary — the model orders a queue and a person decides.

---

## 6. Worked use case B — safety-signal triage of post-market adverse-event reports

**The problem.** A pharmacovigilance group receives individual case safety
reports (ICSRs, E2B(R3)) from spontaneous reporting, literature, and programmes,
in volumes that exceed medical review capacity. Serious and unexpected reactions
carry a 15-day expedited reporting clock (21 CFR 314.80 in the US; EU GVP Module
VI, with signal management under Module IX). Reviewers must work the queue in the
right order.

**The model.** ICSR fields plus narrative text -> priority score for medical
review -> ordered queue. Every case still enters the safety database, every
regulatory clock still runs, and the medical reviewer still assigns seriousness,
expectedness and causality.

**The metric analogues.**

| Here | There |
|---|---|
| Review-capacity queue | **PV case triage** against the expedited reporting clock — the capacity constraint is a legal deadline, not a budget |
| Denial recall | **Sensitivity for cases later adjudicated as signals or seriousness upgrades.** Recall dominates: a missed signal is patient harm and a reporting failure, a false alarm is reviewer minutes |
| Group calibration by race | **Calibration by stratum**: paediatric, geriatric, pregnancy, region, reporter type. Under-prioritising a stratum is the direct analogue of under-predicting denial risk for the groups with the highest observed denial rates |
| Drift gate (PSI > 0.25) | Reporting-rate drift from product lifecycle, label changes, media attention and litigation-driven surges — far more volatile than mortgage data |

**What changes in the pipeline.**

- **Free-text narratives** mean NLP, and if an LLM is used, the narrative is
  attacker-influenced text entering a model. The provider boundary drawn in
  `docs/ARCHITECTURE.md` and the agent constraints in `docs/AGENT_TESTS.md`
  become load-bearing controls rather than good hygiene.
- **Far worse class imbalance** than 8.7%, plus duplicate detection and
  multilingual input.
- **The label is adjudicated and lagging**, so the temporal holdout is harder to
  construct honestly and the evaluation window must be pre-specified.

**What stays identical.** The queue framing and the explicit statement of what
the model may not do; calibration before thresholding; threshold set against
capacity with the trade-off tabulated; per-stratum metrics with support floors; a
machine-enforced preflight gate that refuses to proceed on a malformed cohort;
the audit chain; and the human promotion gate.

**What the model must never do**, stated in the same form as the lending
boundary: auto-close a case, assign seriousness, expectedness or causality,
suppress or de-duplicate a report out of the queue, or alter a regulatory clock.
It orders work. It does not do work.

---

## 7. What does not transfer

Stated plainly, because overstating the transfer is the fastest way to lose a
regulated buyer.

| Difference | Why it is materially heavier than HMDA |
|---|---|
| **GxP validation burden** | A GxP system needs a validation plan, user and functional requirements, a traceability matrix, executed IQ/OQ/PQ protocols with reviewed evidence, deviation handling, periodic review and a retirement plan. This project has tests and gates. Those are inputs to validation, not validation. |
| **Named, legally accountable sign-off** | In GMP, a Qualified Person certifies batch release under EU Annex 16 and carries personal legal responsibility; across GxP the pattern is the same — an identified individual signs and owns the consequence. Our approval is a registry alias and a JSON artifact. There is no verified signer identity, no meaning of signature, and no binding of signature to record. |
| **Data provenance from source documents** | GCP requires traceability from the analysis back to source documents at the site, with ALCOA+ integrity throughout. We hash files. Hashing proves a file did not change; it proves nothing about where the data came from or who recorded it. |
| **Patient privacy and consent** | HIPAA in the US and GDPR Article 9 special-category processing in the EU, plus informed consent and its scope limits. HMDA LAR is public and has no borrower identifier; nothing in this project needed a de-identification review, a data processing agreement, a DPIA, or a consent check. All of those are mandatory in the clinical case and change the architecture — residency, minimisation, access logging at record level. |
| **The LLM boundary becomes a privacy boundary** | Here, the analyst agent sends aggregate evidence over public data to an LLM provider. With clinical narratives, that same arrow in the system diagram crosses a patient-data boundary and typically requires a BAA, in-region processing, or an in-perimeter model. The `local` and Domino AI Gateway modes exist precisely so this is a configuration decision rather than a rebuild — but it becomes a decision someone must formally make and document. |
| **Platform qualification** | A Domino deployment used for GxP workloads needs its own qualification — infrastructure qualification, documented change control over environments and platform upgrades, and a supplier assessment. **None of that has been done here.** This project runs on an ordinary Domino deployment and makes no qualification claim. |
| **Regulatory submission context** | If model output supports a regulatory submission, the credibility of the model becomes part of the filing and must be justified for its context of use. Nothing in this project has been written to submission standard. |

### The one-line version

The *control structure* transfers almost completely and is the genuinely reusable
asset. The *evidence standard* does not: Part 11 signatures, CSV protocols,
source-document traceability, privacy controls and platform qualification are all
additional builds. Anyone presenting this pattern to a life-sciences audience
should lead with the first sentence and never omit the second.
