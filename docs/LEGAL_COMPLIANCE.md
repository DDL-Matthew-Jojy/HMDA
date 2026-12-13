# What the code enforces: ECOA and Regulation B as a gate

`docs/FAIR_LENDING.md` states the law this project is built to respect and reports
what the 2025 audit measured. This document covers the other half: the rules that
are **executed**. Everything below corresponds to a check in `pipeline/legal.py`
that can fail a run, or to a search in `pipeline/lda_search.py` that produces a
number rather than an assurance. Where the two documents overlap, this one links
rather than restates.

This is engineering and model-risk documentation, not legal advice. A compliance
or legal function owns the conclusions. A passing gate is evidence that the
machine-checkable conditions held; it is not a determination of compliance.

```bash
python -m pipeline.lda_search --data-dir /mnt/data/HMDA-Loan-Analysis/raw \
    --model-card models/hmda_denial_model_card.json --output /mnt/artifacts/lda
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_legal.py
```

The gate is pure and offline: it reads a run's own artifacts plus the trained
scorer, and returns a pass/fail per criterion with the observed value, the
threshold and the citation. The result object serialises to the compliance
record — there is no separate document to keep in step with it.

---

## 1. The standard, and the columns it attaches to

ECOA, 15 U.S.C. §1691(a), implemented by Regulation B, 12 CFR part 1002. The
prohibited bases are enumerated at **12 CFR 1002.2(z)**. `legal.PROHIBITED_BASES`
is that list, and every entry names the columns in *this* dataset that carry the
basis, so the gate can check a feature list against the statute rather than
against a hand-maintained deny-list:

| Basis (1002.2(z)) | Columns here | Measurable axis | Note |
|---|---|---|---|
| Race | `derived_race`, `applicant_race_1`…`_5`, `co_applicant_race_1`, `*_observed` | `derived_race` | |
| Color | — | — | HMDA collects race and ethnicity, not color |
| Religion | — | — | Not collected under Regulation C |
| National origin | `derived_ethnicity`, `applicant_ethnicity_1`…`_5`, `co_applicant_ethnicity_1` | `derived_ethnicity` | HMDA ethnicity is narrower than the statutory basis |
| Sex | `derived_sex`, `applicant_sex`, `co_applicant_sex`, `*_observed` | `derived_sex` | |
| Marital status | — | — | `derived_sex == "Joint"` discloses a co-applicant, a partial signal; that column is blocked on two grounds |
| Age | `applicant_age`, `co_applicant_age`, `applicant_age_above_62` | `applicant_age` | Carve-out at 1002.6(b)(2) declined — §4 |
| Receipt of public assistance income | — | — | HMDA reports total `income` without source |
| Exercise of a CCPA right | — | — | Not collected |

Four bases plus the CCPA basis are **blocked but unmeasurable** on this cohort.
The gate says so explicitly rather than reporting a silent pass: an axis nobody
can measure is a gap in the evidence, not a clean result.

The attributes that *are* present exist because a different statute put them
there — Regulation C, 12 CFR 1003.4(a)(10), and Reg B's own 12 CFR 1002.13
require their collection for fair-lending monitoring. That is the only use they
have here, and §5 explains why no other use is available.

---

## 2. The six checks

Each row is a `Criterion` with the same shape `pipeline/approval.py` uses for
promotion, so the compliance record and the promotion record are comparable
artefacts.

| Check | Asserts | Threshold | Citation | 2025 holdout |
|---|---|---|---|---|
| `prohibited_basis_not_a_feature` | no 1002.2(z) basis among the model inputs | none permitted | 1002.6(b)(9) | **PASS** (19 inputs) |
| `proxy_exposure_documented` | per-basis probe AUC reported; every retained feature carries a written business justification | probe AUC ≥ 0.65 is an exposure | 1002.6(a) effects test | **PASS**, with four bases exposed |
| `disparate_impact_amplification` | the model does not widen a gap already in the record | ratio ≤ 1.25 on material (≥ 1pp) increments | 1002.6(a) effects test | **FAIL** — age |
| `disparate_treatment_scoring_path` | identical feature rows score identically whatever demographic value is supplied | exact equality | 1002.6(b)(9) | **PASS** (16/16 variants refused) |
| `no_group_conditional_artifact` | no per-group threshold or illegal remedy written into any run artifact | none permitted | 1002.6(b)(9) | **PASS** (4 artifacts scanned) |
| `illegal_remedies_refused` | the refusal surface exists and every named remedy raises | 5 remedies documented | 1002.6(b)(9), 1002.6(b)(2) | **PASS** |

### 2.1 No prohibited basis is a model input

Re-derived from the run's recorded feature list, never read from a logged
boolean. `cleaning.feature_frame()` already excludes these columns and
`approval.PromotionGate` already checks `PROTECTED_COLUMNS`; this check exists
for the run where one of those was changed. It matches the bare column name
behind a `ColumnTransformer` prefix and the documented column families, so
`categorical__applicant_race_7` fails even though no such column is enumerated
anywhere.

### 2.2 Proxy exposure, and what documentation can and cannot do

Reuses `fairness.proxy_probe()` — a one-vs-rest logistic probe on exactly the
features the model consumes — and collapses it to the most recoverable group per
prohibited basis. On the 2025 holdout:

| Basis | Most recoverable group | Probe ROC-AUC |
|---|---|---:|
| Race | Black or African American | 0.772 |
| National origin | Hispanic or Latino | 0.767 |
| Age | > 74 | 0.754 |
| Sex | Female | 0.669 |

Proxy exposure is not itself unlawful. *Undocumented* proxy exposure is
indefensible, because the business-necessity limb of the effects test asks what
each retained feature is for. So the check passes only when every model input has
a written justification on record (`legal.FEATURE_JUSTIFICATIONS`, §6) — and it
states in its own detail text that a justification being *written* is not the
same as its being *evidenced*. See §7.

### 2.3 Disparate-impact amplification — the check that currently fails

Reuses `pipeline/bias_decomposition.py`, which separates the gap already present
in the HMDA record from the gap this model produces. Inheriting a gap and adding
one are different legal objects: the first is a property of the market the
institution lends into, the second is an artefact the institution built.

On the four prohibited-basis axes, the only material widening is on **age**:

| Axis | Group | Data gap | Model gap | Ratio | Verdict |
|---|---|---:|---:|---:|---|
| Age | > 74 | +1.51 pp | +4.73 pp | **3.12** | widened |
| Age | 65–74 | +1.95 pp | +3.23 pp | **1.66** | widened |

Race, ethnicity and sex all attenuate (see FAIR_LENDING §4.2) — which is not a
defence, because half of a reproduced historical gap is still carried forward.

Two guards keep this from being arithmetic rather than a finding. The increment
must be material (|model gap| − |data gap| ≥ 1 percentage point), because a 10×
ratio on a 0.02pp data gap means nothing; and the direction is two-sided, so a
gap that favours the reference group counts when the model makes it bigger. A
gap the model invents where the data has none also fails.

Both tolerances are **policy choices, not legal standards**. 1.25 is not in any
regulation. Changing either changes what the record means, which is why they live
in `LegalThresholds` and are emitted with every criterion.

### 2.4 No group-conditional scoring path

The claim "the scorer never sees the attribute" is a claim about code; this
verifies it as a claim about behaviour. It scores real feature rows, then rescores
them with each demographic column attached — as reported, and pinned to each of
several constant values — and requires one of two outcomes: the scorer **refuses**
the column, or it accepts it and returns bit-identical scores. Anything in between
is a group-conditional scoring path and a disparate-treatment finding.

On the registered pipeline all 16 variants were refused outright, which is the
stronger result. Note the limit: this exercises the scorer it is handed. A
group-conditional step *downstream* of the scorer would not be caught here —
§2.5 is the check that looks for one having been written down.

### 2.5 No per-group threshold anywhere in the run artifacts

A per-group threshold does not have to be implemented in a function to exist.
Once it is written into an artifact, something downstream can apply it. The scan
walks every run JSON for a key that names both a threshold and a demographic
attribute, a threshold mapping whose keys are protected-group labels, or any of
the named illegal remedies in its applied form. Keys shaped like measurements
(`*_gap`, `*_ratio`, `*_difference`) are exempt, because the fairness report
legitimately *measures* equalised odds and measuring is not applying.

### 2.6 The refusal surface

`legal.ILLEGAL_REMEDIES` documents five remedies that are unlawful on this use
case, each with its citation, why it is illegal **here** rather than merely
disfavoured, and what is permissible instead. The module exports functions with
exactly the names a developer would reach for — `per_group_threshold`,
`reweight_by_protected_class`, `post_process_by_protected_class`,
`add_protected_attribute_to_features`, `use_age_under_the_carve_out` — and every
one of them does nothing but raise `IllegalRemedyError` with the citation. The
sixth criterion asserts that this is still true.

---

## 3. Burden shifting, and where our evidence sits in it

ECOA's effects test is recognised in the Official Staff Commentary to 12 CFR
1002.6(a). The FHA analogue states the structure explicitly at 24 CFR 100.500(c),
and *Texas Dept. of Housing & Community Affairs v. Inclusive Communities Project*
(2015) upheld disparate-impact liability while requiring a robust causal
connection between the specific practice and the disparity. The three steps, and
what this repository contributes to each:

**Step 1 — the challenger shows a disproportionate adverse effect.** Our
evidence: `fairness.build_report` (selection rates, four-fifths screen,
error-side measures, per-group calibration) and `bias_decomposition.decompose`
(the model's gap against the record's). *Our position:* every disparate impact
ratio passes the four-fifths screen (0.906–0.994), so the usual first-pass screen
does not make this case. The amplification finding on age does, and it is
specific to a practice we control — the model — which is the causality
*Inclusive Communities* asks for. Calibration ratios of 0.63–1.13 are a defect in
our artefact independent of either.

**Step 2 — the respondent shows the practice serves a substantial, legitimate,
non-discriminatory interest.** Our evidence: `FEATURE_JUSTIFICATIONS` (§6), the
SHAP attribution report, the model comparison. *Our position is weak and we say
so.* The justifications are written; none can be **evidenced** from this data.
Public HMDA has no credit score, no assets, no reserves, no employment history
and no application-time LTV, so we cannot show that a retained feature carries
risk information that a less discriminatory feature set would lose. The honest
form of our step-2 argument is "this feature is predictive here and the channel
we assert is plausible", which is not the same as business necessity.

**Step 3 — the challenger shows a less discriminatory alternative serving the
same interest.** Our evidence: `pipeline/lda_search.py`, §5. This is the step
nothing in the codebase previously addressed, and it is the step that decides the
case once step 1 is met: **if an LDA exists, the step-2 showing does not save the
practice.** Running the search ourselves is not altruism; a defence that has
never tested its own alternatives is not a defence.

Disparate *treatment* sits outside this structure entirely — it is not curable by
justification. Our evidence there is §2.1, §2.4 and §2.5 (the model cannot act on
an attribute it never receives, and no scoring path is group-conditional), plus
the comparator-style conditional analysis in `bias_decomposition`, which
identifies where to pull files and is not itself a finding. FAIR_LENDING §2 has
the metric-by-metric mapping.

---

## 4. Why fairness-through-awareness is illegal here, not merely disfavoured

The fairness literature's standard toolkit — per-group thresholds, demographic
reweighting, post-processing to equalise odds, randomised group-conditional
adjustment — all work by consulting the protected attribute. **12 CFR
1002.6(b)(9)** forecloses that:

> Except as otherwise permitted or required by law, a creditor shall not
> consider race, color, religion, national origin, or sex … in any aspect of a
> credit transaction.

Three points that are easy to get wrong:

1. **Direction is irrelevant.** The prohibition is on consideration, not on harm.
   A threshold that is *lower* for a protected class is still a different rule
   applied because of class membership. In the Title VII analogue, *Ricci v.
   DeStefano*, 557 U.S. 557 (2009), race-conscious action taken specifically to
   avoid disparate-impact liability was itself disparate treatment absent a strong
   basis in evidence. Mitigating one branch by committing the other is not a
   trade we are permitted to make.
2. **Timing is irrelevant.** Moving the consideration after the model does not
   move it outside the credit transaction. The applicant still receives a
   different number because of their class.
3. **Training time is not exempt.** Reg B has no exception for consultation that
   happens before inference. Weights derived from a protected attribute make the
   resulting score a function of group membership even though the attribute is
   absent at scoring time.

**The narrow exceptions, stated so this document does not overclaim.** 12 CFR
1002.8 permits *special purpose credit programs*, under which a creditor may
consider a prohibited basis within a program meeting the regulation's
requirements. 12 CFR 1002.6(b)(2) permits age in an empirically derived,
demonstrably and statistically sound credit scoring system, subject to conditions
including that age is not a negative factor for applicants 62 or older. Neither
applies to us: this is not an SPCP, and **we decline the age carve-out as a
policy choice**, recorded as one in `ILLEGAL_REMEDIES`. For this project age is
simply prohibited, which is why the amplification finding in §2.3 is a failure
rather than a design parameter.

The permissible lever set is therefore small, and it is exactly what §5 searches:
change the model, never the applicant's group.

---

## 5. The less discriminatory alternative search

`pipeline/lda_search.py` holds the learner, the early-stopping rule, the Platt
calibration and the hyperparameters fixed, and varies one lever at a time, so a
change in disparity is attributable to the lever rather than to a different point
in hyperparameter space. Every lever is a change to the model; none touches a
protected attribute.

| Lever | Candidates | Why it could reduce disparity |
|---|---|---|
| Feature removal | `drop_state_code`, `drop_engineered_ratios`, `drop_state_and_ratios` | removes the information the proxy runs on; `state_code` is 13.1% of \|SHAP\| and the canonical redlining proxy (FAIR_LENDING §6) |
| Feature coarsening | `coarsen_geography_to_region` | keeps regional foreclosure/insurance/programme channels, discards 54 levels of geographic resolution |
| Capacity constraint | `capacity_shallow`, `capacity_regularised` | a proxy interaction must be carved out of several splits; a model that cannot build deep interactions cannot build those either |
| Monotonicity | `monotone_risk_direction` | signs leverage, debt burden and income in the directions a credit policy would sign, removing the non-monotone local pockets used to fit subpopulations |
| Combined | `region_plus_capacity`, `region_capacity_monotone` | the cheapest levers together |

### 5.1 The frontier

2025 holdout, 25,000 applications, incumbent hyperparameters from
`models/hmda_denial_model_card.json`, each candidate Platt-calibrated on 2024
with its own `denial_f1` threshold. The incumbent row is a refit of the
registered configuration and reproduces it exactly (AUC-PR 0.5278, ROC-AUC
0.7973, denial recall 0.4296).

| Candidate | Lever | Features | AUC-PR | Δ AUC-PR | ROC-AUC | Denial recall | Age amp. ratio | Worst DI ratio | Worst calib. ratio | Max proxy AUC | Frontier | LDA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|
| `incumbent` | — | 19 | 0.5278 | — | 0.7973 | 0.4296 | **3.124** | 0.9403 | 0.628 | 0.768 | ✓ | — |
| `drop_state_code` | feature removal | 18 | 0.5243 | −0.0035 | 0.7937 | 0.4098 | **2.928** | 0.9538 | 0.649 | 0.744 | ✓ | **yes** |
| `coarsen_geography_to_region` | coarsening | 19 | 0.5266 | −0.0012 | 0.7948 | 0.4332 | **2.957** | 0.9471 | 0.660 | 0.748 | ✓ | **yes** |
| `drop_engineered_ratios` | feature removal | 17 | 0.5168 | −0.0110 | 0.7931 | 0.4195 | 3.466 | 0.9269 | 0.658 | 0.768 | | no |
| `drop_state_and_ratios` | feature removal | 16 | 0.5148 | −0.0130 | 0.7896 | 0.4144 | **2.663** | 0.9442 | 0.658 | 0.738 | ✓ | no |
| `capacity_shallow` | capacity | 19 | 0.5196 | −0.0082 | 0.7979 | 0.4369 | 3.351 | 0.9381 | 0.626 | 0.768 | | no |
| `capacity_regularised` | capacity | 19 | 0.5182 | −0.0096 | 0.7944 | 0.4351 | 3.710 | 0.9366 | 0.626 | 0.768 | | no |
| `monotone_risk_direction` | monotonicity | 19 | 0.5163 | −0.0115 | 0.7938 | 0.4332 | 3.500 | 0.9414 | 0.637 | 0.768 | | no |
| `region_plus_capacity` | combined | 19 | 0.5187 | −0.0092 | 0.7947 | 0.4199 | 3.071 | 0.9514 | 0.656 | 0.748 | | no |
| `region_capacity_monotone` | combined | 19 | 0.5074 | −0.0204 | 0.7912 | 0.4107 | 3.489 | 0.9448 | 0.645 | 0.748 | | no |

`drop_state_and_ratios` has the lowest amplification in the search (2.663) but
costs 0.0130 AUC-PR, just outside the 0.01 comparability band — it is on the
Pareto frontier and is not classified as an LDA. Proxy AUCs here are computed on
a 30,000-row training subsample for budget, so the incumbent reads 0.768 against
the 0.772 in §2.2; the comparison across rows is like-for-like.

### 5.2 What the search found

**An LDA exists.** Two candidates are comparable on performance and strictly
better on every disparity measure reported. The generated verdict names
`drop_state_code` as the strongest because it has the lower amplification ratio;
`coarsen_geography_to_region` is the cheaper of the two:

- **`coarsen_geography_to_region`** — gives up 0.0012 AUC-PR (0.2% relative) and
  *gains* denial recall, while cutting the age amplification ratio from 3.124 to
  2.957, raising the worst disparate impact ratio from 0.940 to 0.947, and
  dropping the worst proxy AUC from 0.768 to 0.748.
- **`drop_state_code`** — gives up 0.0035 AUC-PR and 0.020 denial recall for the
  largest disparity improvement of the two (3.124 → 2.928, worst DI 0.954,
  proxy 0.744).

Under the effects test, the existence of either defeats a business-necessity
defence for keeping `state_code` at full resolution. The obligation in
FAIR_LENDING §6 — "test the LDA explicitly … if the disparity drop is large and
the accuracy loss small, the business justification for keeping it has weakened
and the documentation must say so" — is now discharged, and this is the
documentation saying so. **The accuracy cost of coarsening geography to region is
0.2% of AUC-PR.**

**And it does not cure the failure.** This is the more important half of the
result and it must not be buried. The best amplification ratio anywhere in the
search is 2.663, and the two LDAs sit at 2.93–2.96 — all far above the 1.25
tolerance in §2.3. `pipeline.legal` would still FAIL every candidate on
`disparate_impact_amplification`. Three findings follow:

1. **The age amplification does not live in geography.** Removing the strongest
   proxy feature entirely moves the ratio by 0.20. Whatever is driving the model
   to widen the >74 denial gap is distributed across the rest of the feature set,
   or is a property of how the target interacts with the age composition of the
   cohort.
2. **Capacity and monotonicity constraints made it worse, not better.** Shallow
   trees 3.35, strong regularisation 3.71, monotone 3.50, against an incumbent
   of 3.12. The hypothesis that disparity is carved out by deep proxy
   interactions is not supported here — a less flexible model fits the majority
   age bands and lets the sparse >74 band drift further. A constraint that
   sounds conservative is not automatically fairer, which is the argument for
   measuring rather than assuming.
3. **Nothing in the search touches the calibration defect.** The worst group
   calibration ratio stays at 0.63–0.66 across every candidate. FAIR_LENDING §4.4
   is right that this needs better specification, and the lever set here cannot
   supply it.

The honest summary is: an LDA exists and should be adopted on its own merits, but
adopting it does not make this model compliant on the flagged axis. The next step
is outside this lever set — respecification against the age-band outcome, or a
decision that the model is not fit for the monitoring use on that axis.

Note that adopting `coarsen_geography_to_region` adds a `region` feature, which
has no entry in `FEATURE_JUSTIFICATIONS`; the gate will fail
`proxy_exposure_documented` until one is written. That is the intended behaviour
— a new feature needs a justification before it ships.

**What counts as an LDA** is a policy choice stated in `LdaCriteria` rather than
buried in a comparison: comparable on performance (holdout AUC-PR within 0.01 and
denial recall within 0.02 of the incumbent), materially better on the flagged
axis (age amplification ratio lower by at least 0.10), and **not materially worse
on any other reported measure** — an alternative that cures age by making race
disparity worse is not an LDA. The verdict string is computed from the table.

---

## 6. What a business-necessity justification would have to say

`legal.FEATURE_JUSTIFICATIONS` records, per model input, what the feature
measures, why it is a legitimate underwriting factor, and its proxy risk. The
gate reads it; this is the human-readable form of the three features whose
justification is weakest.

| Feature | Asserted interest | Proxy risk | What a sufficient justification would need |
|---|---|---|---|
| `state_code` | state-level lender mix, judicial vs non-judicial foreclosure regime, property-tax and insurance cost, state housing-finance programmes | **high** | evidence that the predictive contribution survives controlling for the applicant-level risk the state is standing in for, and that region (or no geography) loses accuracy that matters operationally. §5 is that test. |
| `income_thousands`, `property_value` | capacity to repay; collateral value | **high** | acknowledgement that both are shaped by the history fair-lending law exists to address, so conditioning on them can absorb cognisable disparity — a justification that treats them as neutral controls is wrong on its own terms |
| `loan_type` | programme characteristics (conventional / FHA / VA / RHS) differ in underwriting | **high** | evidence that the channel is genuinely product-level rather than the composition of who uses each programme |

For the remaining sixteen inputs the asserted interest is a product
characteristic (`loan_term_months`, `total_units`), a reported capacity measure
(`dti_pct`, `dti_band`, `ltv`, `loan_amount`), a recombination of inputs already
present (`loan_to_income`, `loan_to_property_value`) or a reporting-completeness
indicator (`*_missing`, `income_nonpositive`, `reporter_claimed_exempt`). Those
are easier to defend and, as §5 shows, the engineered ratios are also cheap to
give up.

**Every entry is marked `evidenced_from_available_data: false`, and that is not a
formality.** A business-necessity defence has to show the interest is substantial
and legitimate and that the practice actually serves it. Public HMDA contains no
credit score, no assets or reserves, no employment history and no
application-time LTV, so the risk a feature is standing in for is largely
unobservable to us. **No business-necessity claim in this repository can be fully
evidenced from this data alone.** Anything stronger would require the
institution's own underwriting file.

---

## 7. Limits

- A pass means the machine-checkable conditions held on this run and this cohort.
  It is not a legal opinion and it does not establish compliance.
- Five of the nine 1002.2(z) bases are not collected in HMDA. They are blocked
  and unmeasurable; a proxy for one of them could exist and this gate would not
  see it.
- The thresholds (0.65 probe AUC, 1.25 amplification ratio, 1pp materiality, the
  LDA comparability band) are policy choices with no regulatory basis. They are
  emitted with every criterion so a reviewer can disagree with a number rather
  than with a verdict.
- The LDA search covers a bounded lever set at fixed hyperparameters on one
  cohort. Absence of an alternative in the table is evidence that one was looked
  for, not proof that none exists.
- The cohort is a sampled, filtered slice of public HMDA (purchase, first-lien,
  principal-residence, site-built). Nothing here is a statement about a real
  lender, and nothing here is fit for the uses FAIR_LENDING §7 rules out —
  underwriting, pricing, adverse-action reasons (12 CFR 1002.9), or anything
  applicant-facing.
