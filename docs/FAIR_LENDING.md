# Fair lending: what the law requires, what we measured, and what it means

This is engineering and model-risk documentation, not legal advice. It records
the rules the HMDA v2 pipeline is built to respect, the metrics it computes, and
the numbers it actually produced on the 2025 holdout. A compliance or legal
function owns the conclusions.

Everything below is reproducible from this repository:

```bash
python -m pipeline.train --tracking required        # writes reports/fairness.json
python -m pytest -q tests/test_fairness_v2.py       # the metric arithmetic
```

Code: `pipeline/fairness.py` (named metrics, glossary, proxy probe),
`pipeline/bias_decomposition.py` (data bias vs model bias, confounder
adjustment, residual disparity), `pipeline/config.py` (`PROTECTED_COLUMNS`, the
exclusion that makes all of this necessary).

---

## 1. The rule: protected attributes are monitoring data, never model inputs

**ECOA.** The Equal Credit Opportunity Act, 15 U.S.C. §1691 et seq., makes it
unlawful for a creditor to discriminate against an applicant on the basis of
race, color, religion, national origin, sex, marital status, age (provided the
applicant has capacity to contract), receipt of public assistance income, or the
good-faith exercise of a right under the Consumer Credit Protection Act.

**Regulation B.** ECOA is implemented by Regulation B, 12 CFR part 1002. The
operative provision for a model builder is **12 CFR 1002.6(b)(9)**:

> Except as otherwise permitted or required by law, a creditor shall not
> consider race, color, religion, national origin, or sex (or an applicant's or
> other person's decision not to provide the information) in any aspect of a
> credit transaction.

Stated plainly: **using race, ethnicity, national origin, religion or sex as an
input to a mortgage underwriting model is illegal in the United States.** It is
not a matter of tuning, documentation, or offsetting benefit. "Any aspect of a
credit transaction" includes the score that informs the decision, the pricing,
and the terms. This is why `pipeline/config.py` lists `derived_race`,
`derived_ethnicity`, `derived_sex` and `applicant_age` in `PROTECTED_COLUMNS`,
why `pipeline/cleaning.feature_frame()` never returns them, and why
`clean_records()` on the scoring path rejects a request that tries to supply
them.

Age is the one attribute with a narrow carve-out, and we do not use it.
12 CFR 1002.6(b)(2) permits a creditor to consider an applicant's age in an
*empirically derived, demonstrably and statistically sound* credit scoring
system, provided age is not assigned a negative factor for applicants aged 62 or
older, and permits consideration of age as a pertinent element of
creditworthiness in a judgmental system. That carve-out is real, but it is
conditional, auditable and litigated. This model does not take it: `applicant_age`
is excluded from the feature set exactly like race and sex.

**So why is the data here at all?** Because a different statute requires it.
The Home Mortgage Disclosure Act, 12 U.S.C. §2801 et seq., implemented by
Regulation C, 12 CFR part 1003, requires covered institutions to collect and
report applicant ethnicity, race, sex and age (12 CFR 1003.4(a)(10)). Regulation
B's own 12 CFR 1002.13 requires that collection for dwelling-secured
applications. The attributes exist in the record **for fair-lending monitoring,
examination and enforcement** — so that a regulator, and the institution itself,
can test outcomes after the fact. That is the only use they have in this
project.

The split is therefore structural, not stylistic:

| Use | Allowed? | Where it happens here |
|---|---|---|
| Protected attribute as a model feature | **No** — 1002.6(b)(9) | blocked in `config.PROTECTED_COLUMNS`, enforced by `feature_frame()` and `clean_records()` |
| Protected attribute in pricing or terms | **No** | the model produces no price |
| Protected attribute to "correct" a score (fairness through awareness) | **No** — it is still consideration | not implemented, and must not be |
| Protected attribute to measure outcomes after the fact | **Yes** — this is what HMDA is for | `pipeline/fairness.py`, `pipeline/bias_decomposition.py` |

A consequence worth stating out loud: because the model may not see the
attribute, every bias-mitigation technique that requires the attribute at
inference time (group-specific thresholds, demographic reweighting at scoring
time, post-processing to equalise odds by group) is off the table for a US
underwriting use case. The available levers are feature selection, less
discriminatory alternative search, and monitoring — all of which operate on the
model, not on the applicant's group.

---

## 2. Disparate treatment vs disparate impact, and which metric speaks to which

The Interagency Fair Lending Examination Procedures distinguish three kinds of
lending discrimination. Our metrics do not address them equally.

**Overt discrimination** — an explicit policy or statement that treats a
protected class differently. Nothing in a metric table detects this; it is found
by reading policies, scripts and correspondence. The relevant control here is
the leakage/exclusion policy itself: the model cannot act on an attribute it
never receives.

**Disparate treatment** — similarly situated applicants treated differently
because of a protected characteristic. This is about *comparators*: two files
alike on the legitimate underwriting factors, different outcomes. Our
contribution is the conditional analysis in `pipeline/bias_decomposition.py` —
the within-stratum denial-rate gap and the residual-disparity regression are
comparator-style evidence, on the observable factors only. They identify where
to pull files; they are not themselves a finding, because the strata are coarse
and the file is not.

**Disparate impact** — a facially neutral policy or practice that falls more
harshly on a protected class and is not justified by business necessity. ECOA's
effects test is recognised in the Official Staff Commentary to Regulation B at
1002.6(a). For the Fair Housing Act, *Texas Dept. of Housing & Community Affairs
v. Inclusive Communities Project* (2015) upheld disparate-impact liability while
requiring a robust causal connection between the specific practice and the
disparity. This is the branch most of our metrics speak to.

| Metric (name as emitted) | Speaks to | Why |
|---|---|---|
| `disparate_impact_ratio`, `approval_rate_gap`, `denial_rate_gap` | disparate impact | selection-rate screens; they say nothing about whether comparators were treated alike |
| `historical_disparate_impact_ratio`, `historical_denial_rate_gap` | neither (yet) | these describe the *market's* decisions, not ours — see §4 |
| within-stratum gap, `standardised_gap`, `regression_adjusted` | disparate treatment (weakly) | comparator-style, on observable factors only |
| `residual_disparity` coefficients | model quality, then both | systematic error by group after controlling for observable risk |
| `true_positive_rate_gap`, `false_positive_rate_gap`, `precision_gap` | model quality / impact | error-side; unlike selection rates these condition on the actual outcome, so differing base rates do not drive them |
| `calibration_ratio` | model quality | whether the score means the same thing in every group |
| `probe_roc_auc` | proxy exposure | whether the features carry the attribute — see §5 |

`pipeline.fairness.FAIRNESS_METRIC_GLOSSARY` carries the formal definition, the
regulatory or academic concept, the reading, and the failure threshold for every
metric the report emits, and `tests/test_fairness_v2.py` fails if the report
emits a metric the glossary does not document.

---

## 3. The four-fifths rule, and what it is not

The four-fifths (80%) rule comes from the EEOC's **Uniform Guidelines on
Employee Selection Procedures, 29 CFR 1607.4(D)**: a selection rate for any
race, sex or ethnic group that is less than four-fifths of the rate for the
group with the highest rate "will generally be regarded by the Federal
enforcement agencies as evidence of adverse impact".

Three caveats, all of which 1607.4(D) itself supports:

1. **It is an employment guideline**, adopted into lending analysis by analogy.
   It is not an ECOA standard, and no court treats it as the legal test for
   lending discrimination.
2. **It is a screening heuristic, not a test.** The same paragraph notes that
   smaller differences may still constitute adverse impact where they are
   statistically significant and practically significant, and that greater
   differences may not where the numbers are small. Significance and materiality
   are separate questions and we report both the ratio and a two-proportion
   p-value.
3. **Passing is not a clean bill of health.** A ratio of 0.95 can coexist with a
   large absolute gap, with badly miscalibrated scores, and with error rates that
   differ sharply by group. Ours does — see §4 and §6.

`FOUR_FIFTHS = 0.80` is a single named constant in `pipeline/fairness.py`;
`four_fifths_flag` and `groups_failing_four_fifths` derive from it.

---

## 4. What our numbers actually showed

2025 holdout, 25,000 applications, observed denial prevalence 8.716%. LightGBM
challenger, Platt-calibrated on 2024, operating threshold 0.26, holdout ROC-AUC
0.7973. Reference group for race is White (largest group with an available label
and sufficient support, 16,800 rows).

### 4.1 Selection rates: the four-fifths screen passes everywhere

| Group | n | Model disparate impact ratio | Historical (data) DI ratio | Observed denial rate |
|---|---:|---:|---:|---:|
| White (reference) | 16,800 | — | — | 7.37% |
| Black or African American | 2,072 | 0.951 | 0.907 | 16.02% |
| American Indian or Alaska Native | 173 | 0.940 | 0.867 | 19.65% |
| Asian | 1,773 | 0.991 | 0.985 | 8.74% |
| Joint | 712 | 0.994 | 0.993 | 8.01% |

No group on any axis or intersection trips 0.80. The lowest ratio anywhere in
the report is 0.906, on the age × race intersection. Per §3, that is where the
analysis starts, not where it stops.

### 4.2 Data bias vs model bias: the model narrows the historical gap

`pipeline.bias_decomposition.decompose()` separates the gap already in the HMDA
record from the gap our model produces. Denial-rate gaps against White, in
percentage points:

| Group | Data gap | Model gap | Amplification | Ratio | Effect |
|---|---:|---:|---:|---:|---|
| American Indian or Alaska Native | +12.28 | +5.65 | −6.63 | 0.46 | attenuates |
| Black or African American | +8.65 | +4.61 | −4.05 | 0.53 | attenuates |
| Asian | +1.37 | +0.81 | −0.56 | 0.59 | attenuates |
| Joint | +0.64 | +0.57 | −0.07 | 0.89 | attenuates |

On race, ethnicity and sex the model reproduces roughly half of the historical
gap and amplifies none of it. On age it does not: for applicants over 74 the
data gap against 25–34 is +1.51 points while the model gap is +4.73 points
(ratio **3.12**), and for 65–74 the ratio is **1.66**. Age is the one axis where
this model adds disparity rather than inheriting it, and it is also the axis with
the largest true-positive-rate gap in the report (0.126).

Attenuation is not a defence. A model that reproduces half of a historical gap
still carries half of it forward, and the historical gap is the one the
institution is on the hook for reproducing.

### 4.3 How much of the race gap survives conditioning on legitimate factors

Legitimate underwriting factors we can observe: `dti_band` (as reported to
HMDA), an LTV band on fixed 80/90/95/100 edges, and a cohort-wide income
quintile. Black or African American vs White, raw data gap **+8.65 points**:

| Adjustment | Adjusted gap | Share of the raw gap remaining |
|---|---:|---:|
| DTI band only | +6.13 pts | 71% |
| LTV band only | +7.18 pts | 83% |
| Income quintile only | +7.00 pts | 81% |
| All three, direct standardisation | +4.51 pts | 52% (47% reference-stratum coverage) |
| All three, full-sample regression | +4.75 pts (SE 0.0075, p = 2.4e−10) | 55% |

**Roughly half of the raw Black–White denial gap in this cohort survives
adjustment for debt-to-income, loan-to-value and income.** The two adjustment
methods — non-parametric direct standardisation, which drops thin strata, and a
linear probability model, which uses every row but imposes additivity — agree to
within three points of share, which is the main reason to believe the number.

Other axes, full-sample regression-adjusted:

- American Indian or Alaska Native: +12.28 → **+8.83 pts** (72% remaining, p = 0.0012)
- Hispanic or Latino vs Not Hispanic or Latino: +5.86 → **+3.55 pts** (61% remaining, p = 2.3e−10)
- Female vs Joint: +3.14 → **+0.99 pts** (32% remaining, p = 0.03)
- Asian: +1.37 → **+2.14 pts** (156% — conditioning *widens* this gap, because Asian applicants in this cohort are concentrated in strata with lower denial rates)

Income and socioeconomic position are doing real work here: a third to a half of
the raw gap is attributable to differences in observable debt burden, leverage
and income between groups. That is the confounder story, and it cuts both ways.
Income is not a neutral control — it is itself shaped by the history that
fair-lending law exists to address, so conditioning on it can absorb disparity
that a court would consider cognisable. We report the unadjusted gap, each
single-factor adjustment and the joint adjustment side by side rather than
picking one.

### 4.4 The most important finding: the model under-predicts denial risk for the highest-denial groups

Group calibration ratio = mean predicted denial probability ÷ observed denial
rate. 1.0 is calibrated.

| Group | Observed denial rate | Mean predicted probability | Calibration ratio |
|---|---:|---:|---:|
| White | 7.37% | 0.0835 | **1.13** |
| Joint | 8.01% | 0.0906 | 1.13 |
| Asian | 8.74% | 0.0880 | 1.01 |
| Black or African American | 16.02% | 0.1372 | **0.86** |
| American Indian or Alaska Native | 19.65% | 0.1234 | **0.63** |

The model is *over*-predicting denial risk for the group with the lowest denial
rate and *under*-predicting it for the two groups with the highest. The
residual-disparity regression confirms this is not a stratum-mix artefact —
regressing (actual denial − predicted probability) on group membership while
holding DTI band, LTV band and income quintile fixed:

| Group | Adjusted coefficient | SE | p |
|---|---:|---:|---:|
| American Indian or Alaska Native | **+0.0837** | 0.0262 | 0.0014 |
| Black or African American | **+0.0344** | 0.0070 | 9.8e−07 |
| Hispanic or Latino | **+0.0211** | 0.0053 | 6.1e−05 |
| Asian | +0.0095 | 0.0055 | 0.086 (n.s.) |
| Joint | +0.0020 | 0.0081 | 0.81 (n.s.) |

A positive coefficient means actual denials exceed what the model predicted,
after accounting for observable risk. Note what happened to the *selection-rate*
story once the same controls are applied: the model-side adjusted denial-rate gap
for Black vs White falls to +0.91 points (p = 0.070, not significant). The model
is not flagging this group disproportionately once DTI, LTV and income are held
fixed — it is *failing to predict* their outcomes as well.

**Why this is the headline rather than the disparate impact ratios.** Three
reasons:

1. It is the only finding here that is unambiguously a defect in *our* artefact
   rather than a property of the market. Every selection-rate gap in §4.1 is
   smaller than the gap already in the data; the calibration failure is ours.
2. It is the finding the four-fifths screen cannot see. All ratios pass at 0.94+
   while the score means something materially different depending on the
   applicant's group — 0.63 vs 1.13 is close to a factor of two.
3. It is the direction that hides harm. A monitoring model that under-states
   denial risk for the groups most affected by denial will under-flag exactly the
   portfolio segments a fair-lending review most needs surfaced. Under-prediction
   is not a favour to the group; it is a blind spot in the control.

**Operationally** this means: (a) a single global threshold does not have a
single meaning across groups, so any volume or capacity planning built on this
score will mis-size the review queue for Black, AIAN and Hispanic segments;
(b) score bands must not be read as risk tiers across groups without recalibration;
(c) the model is not fit for any use that treats the probability as a calibrated
quantity per applicant; and (d) the remediation to pursue is better
specification — features that capture the risk the model is currently missing,
within the exclusion policy — not group-specific thresholds, which 1002.6(b)(9)
forecloses. Until that is fixed, per-group calibration must be a standing
monitoring metric with an alert, not a line in an annual report.

---

## 5. Proxy discrimination: excluding demographics does not make the model blind

`pipeline.fairness.proxy_probe()` trains a one-vs-rest logistic probe on exactly
the 19 features the denial model consumes, and scores it on the 2025 holdout.
Results:

| Attribute recovered from the model's own features | Probe ROC-AUC |
|---|---:|
| Black or African American | **0.772** |
| Hispanic or Latino | **0.767** |
| Age > 74 | **0.754** |

0.5 would mean the features carry no information about the attribute. 0.772 means
a trivial model built on our feature set alone identifies Black applicants far
better than chance. The denial model is therefore **demographics-excluded but not
demographics-blind**: the information is present, and a flexible learner such as
LightGBM can use it without ever being told what it is. Excluding the column
satisfies 1002.6(b)(9); it does not dispose of the effects test, and an examiner
should not be told otherwise.

What a lender should actually do about it — none of these is "put the attribute
back in":

1. **Monitor continuously**, not at launch. Re-run the proxy probe and the
   fairness report on every retrain and on a scheduled production cadence, and
   alert on movement, not just on level.
2. **Search for less discriminatory alternatives (LDAs).** This is the
   established expectation under the effects test: where a comparably predictive
   alternative with smaller disparate impact exists, the original practice is
   hard to defend. Concretely: drop or coarsen the highest-proxy-loading
   features, retrain, and compare the AUC-PR loss against the change in the
   gaps. Document the frontier, including the alternatives you rejected and why.
3. **Document a business justification for every feature**, individually. The
   feature contract in `pipeline/config.py` is where that documentation belongs:
   what the feature measures, why it is a legitimate underwriting factor, and
   what its proxy exposure is.
4. **Keep the audit trail.** Model version, feature set, data hashes, thresholds
   and fairness report are versioned together in the run directory and logged to
   MLflow, so a given disparity number can always be tied back to the exact
   artefact that produced it.

---

## 6. `state_code`: geography is a known redlining proxy

`state_code` is one of the four categorical features, and it is not a minor one:
it is the **third most important feature by mean |SHAP|, carrying 13.1% of total
attribution** (behind `dti_band` at 16.7% and `dti_pct` at 15.8%).

The trade-off, stated honestly:

- **Why it is in the model.** Denial rates genuinely vary by state through
  channels that have nothing to do with the applicant: state-level lender mix,
  judicial vs non-judicial foreclosure regimes, property-tax and insurance costs,
  state housing-finance programmes, and local market conditions. Removing it
  costs real predictive accuracy on a model whose purpose is retrospective
  portfolio monitoring.
- **Why it is dangerous.** Geography is the canonical redlining proxy, and
  residential segregation means any geographic feature carries racial
  information. Our own proxy probe — run on a feature set that includes
  `state_code` — recovers Black or African American at 0.772 AUC. State is the
  coarsest geography available and therefore the least dangerous one, which is
  exactly why `census_tract` and `county_code` are in
  `config.IDENTIFIER_COLUMNS` and excluded: tract-level geography is close
  enough to the individual to function as a direct substitute for race.

The resulting obligation is not satisfied by having made the trade-off. It is:

1. Report `state_code`'s attribution share in every model run, and treat a
   material increase as a trigger for review.
2. Test the LDA explicitly — retrain without `state_code`, or with it coarsened
   to region, and record the accuracy/disparity trade. If the disparity drop is
   large and the accuracy loss small, the business justification for keeping it
   has weakened and the documentation must say so.
3. Never refine the geography. Any change that moves this feature toward tract,
   ZIP or county is a fair-lending change, not a feature-engineering change, and
   needs compliance sign-off before it is trained.
4. Run the fairness report stratified by state when portfolio composition shifts,
   so a national-level pass cannot mask a state-level failure.

---

## 7. What this classifier is, and is not

**It is decision support for retrospective portfolio monitoring.** It scores
applications that have already been decided, so that a human reviewer can
prioritise which files, segments and periods to examine. Its outputs are an
input to analysis.

**It is not, and must not become:**

- **An automated approve/deny system.** It never issues a decision. There is no
  threshold in this repository that constitutes an underwriting rule, and the
  0.26 operating point exists to size a review queue, not to deny anyone.
- **A source of adverse action reasons.** Under ECOA and 12 CFR 1002.9, a
  creditor taking adverse action must give the specific principal reasons for it;
  CFPB Circular 2022-03 confirms that this obligation applies in full when the
  decision rests on a complex algorithm, and that an inability to explain a model
  is not a defence. SHAP attributions in `pipeline/explain.py` are global and
  cohort-level model diagnostics. They are **not** adverse-action reasons, and
  must never be converted into notice language.
- **An underwriting service.** The Model API exists so the pipeline can be
  exercised end to end and monitored. It is not a pricing, eligibility or
  pre-qualification endpoint, and the scoring path deliberately rejects any
  request carrying a protected attribute.
- **A measurement of discrimination.** Every output of
  `pipeline/bias_decomposition.py` ships with `DOES_NOT_PROVE` attached, because
  public HMDA has no credit score, no assets or reserves, no employment history
  and no application-time LTV. The legitimate factors we can condition on are a
  strict subset of what an underwriter saw. Unobserved confounding is therefore
  **not** ruled out, and a gap that survives adjustment is a reason to pull files,
  not a finding.

Finally, note the population: the cohort is a sampled, filtered slice of public
HMDA (purchase, first-lien, principal-residence, site-built), not a nationally
representative sample and not any single institution's book. Nothing in this
document is a statement about a real lender.
