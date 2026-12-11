"""ECOA / Regulation B compliance as checks that fail, not prose that reassures.

`docs/FAIR_LENDING.md` states the law and what the v2 audit measured. This module
is the enforcement half: every rule in that document that a machine can check is
checked here, and the result object *is* the compliance record - each check
carries the observed value, the threshold it was compared against and the
citation it rests on, in the `Criterion` shape `pipeline.approval` already uses
for promotion.

The standard is "if it is prohibited, we do not do it", so the gate is
adversarial about its own evidence:

* the prohibited-basis check re-derives its verdict from the recorded feature
  list, never from a logged boolean - the point of a gate is to catch the run
  where the guard was removed;
* the disparate-treatment check scores actual rows through the actual scorer
  rather than reading a claim that scoring is group-blind;
* the amplification check compares the model's gap against the gap already in
  the HMDA record, because inheriting a gap and adding one are different legal
  objects (see `pipeline.bias_decomposition`).

What this module does **not** do is mitigate. Every remedy that works by feeding
a protected attribute back into the system - per-group thresholds, demographic
reweighting, post-processing to equalise odds - is itself consideration of a
prohibited basis under 12 CFR 1002.6(b)(9) and is therefore illegal here rather
than merely disfavoured. `ILLEGAL_REMEDIES` names them, the module-level helpers
with those names exist only to raise `IllegalRemedyError`, and the artifact scan
looks for them having been applied anyway.

Nothing here is legal advice and a pass clears nothing. A pass means the
machine-checkable conditions held on this run. The effects-test question a pass
cannot answer - is the retained disparity justified by business necessity, and
does a less discriminatory alternative exist - is answered by
`pipeline.lda_search`, whose result belongs next to this record.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from pipeline.approval import Criterion
from pipeline.config import FEATURES, PROTECTED_COLUMNS, PROTECTED_RAW

ECOA = '15 U.S.C. 1691'
REG_B = '12 CFR 1002'
BASES_CITATION = '12 CFR 1002.2(z)'
CONSIDERATION_CITATION = '12 CFR 1002.6(b)(9)'
EFFECTS_TEST_CITATION = '12 CFR 1002.6(a), Official Staff Commentary (effects test)'
AGE_CARVE_OUT_CITATION = '12 CFR 1002.6(b)(2)'
REG_C_CITATION = '12 CFR 1003.4(a)(10) (HMDA collection), 12 CFR 1002.13 (Reg B collection)'


# ---------------------------------------------------------------------------
# The prohibited bases, and the columns in THIS dataset that carry them
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProhibitedBasis:
    """One basis from 12 CFR 1002.2(z), tied to the columns that carry it here.

    `columns` is what the gate blocks. `axis` is the key `PROTECTED_COLUMNS`
    uses, i.e. the axis on which the fairness report and the bias decomposition
    can actually measure this basis - `None` means HMDA does not collect it, so
    the basis is unmeasurable from this cohort and the gate says so rather than
    reporting a silent pass.
    """
    key: str
    label: str
    columns: tuple
    axis: str = None
    measurable: bool = True
    note: str = ''
    citation: str = BASES_CITATION


PROHIBITED_BASES = {
    basis.key: basis for basis in (
        ProhibitedBasis(
            'race', 'Race',
            ('derived_race', 'applicant_race_1', 'applicant_race_2', 'applicant_race_3',
             'applicant_race_4', 'applicant_race_5', 'co_applicant_race_1',
             'applicant_race_observed', 'co_applicant_race_observed'),
            axis='derived_race'),
        ProhibitedBasis(
            'color', 'Color', (), axis=None, measurable=False,
            note='HMDA collects race and ethnicity, not color. Not separately observable here; '
                 'the race columns are blocked and carry whatever colour signal exists.'),
        ProhibitedBasis(
            'religion', 'Religion', (), axis=None, measurable=False,
            note='Not collected under Regulation C and absent from this cohort. Unmeasurable, '
                 'which is not the same as unexposed: a proxy for it could still exist.'),
        ProhibitedBasis(
            'national_origin', 'National origin',
            ('derived_ethnicity', 'applicant_ethnicity_1', 'applicant_ethnicity_2',
             'applicant_ethnicity_3', 'applicant_ethnicity_4', 'applicant_ethnicity_5',
             'co_applicant_ethnicity_1', 'applicant_ethnicity_observed'),
            axis='derived_ethnicity',
            note='HMDA ethnicity (Hispanic or Latino) is the available stand-in for national '
                 'origin; it is narrower than the statutory basis.'),
        ProhibitedBasis(
            'sex', 'Sex',
            ('derived_sex', 'applicant_sex', 'co_applicant_sex', 'applicant_sex_observed',
             'co_applicant_sex_observed'),
            axis='derived_sex'),
        ProhibitedBasis(
            'marital_status', 'Marital status', (), axis=None, measurable=False,
            note='Not collected directly. `derived_sex` = "Joint" discloses the presence of a '
                 'co-applicant, which is a partial marital-status signal, so that column is '
                 'blocked on two grounds rather than one.'),
        ProhibitedBasis(
            'age', 'Age',
            ('applicant_age', 'co_applicant_age', 'applicant_age_above_62',
             'co_applicant_age_above_62'),
            axis='applicant_age',
            note='Age is prohibited where the applicant has capacity to contract. The narrow '
                 '1002.6(b)(2) carve-out for an empirically derived, demonstrably and '
                 'statistically sound system is declined here - see ILLEGAL_REMEDIES.'),
        ProhibitedBasis(
            'public_assistance_income', 'Receipt of public assistance income', (),
            axis=None, measurable=False,
            note='HMDA reports total `income` without source, so receipt of public assistance '
                 'is neither usable nor testable from this cohort. `income_thousands` is a '
                 'feature; its source is not.'),
        ProhibitedBasis(
            'ccpa_rights', 'Good-faith exercise of a right under the Consumer Credit Protection Act',
            (), axis=None, measurable=False,
            note='Not collected. Unmeasurable here.'),
    )
}

# Flattened lookup used by the feature check, plus the prefixes that catch a
# column family someone adds later (applicant_race_6, co_applicant_age_...).
PROHIBITED_COLUMNS = {column: basis.key
                      for basis in PROHIBITED_BASES.values() for column in basis.columns}
PROHIBITED_PREFIXES = ('derived_race', 'derived_ethnicity', 'derived_sex', 'applicant_race',
                       'applicant_ethnicity', 'applicant_sex', 'applicant_age',
                       'co_applicant_race', 'co_applicant_ethnicity', 'co_applicant_sex',
                       'co_applicant_age')
AXIS_TO_BASIS = {basis.axis: basis.key for basis in PROHIBITED_BASES.values() if basis.axis}

# Sanity: the gate must cover everything the rest of the pipeline already treats
# as protected. A column added to config without a basis here would otherwise be
# blocked by the leakage policy and invisible to this one.
_UNMAPPED = sorted((set(PROTECTED_COLUMNS) | set(PROTECTED_RAW)) - set(PROHIBITED_COLUMNS))
assert not _UNMAPPED, f'config protected columns not mapped to a prohibited basis: {_UNMAPPED}'


# ---------------------------------------------------------------------------
# Remedies that are illegal here, named so they are hard to reach by accident
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IllegalRemedy:
    name: str
    description: str
    citation: str
    why: str
    instead: str

    def to_dict(self):
        return {'remedy': self.name, 'description': self.description, 'citation': self.citation,
                'why_illegal_here': self.why, 'permissible_alternative': self.instead}


ILLEGAL_REMEDIES = (
    IllegalRemedy(
        'per_group_threshold',
        'A different operating threshold, cutoff or score offset for applicants of a '
        'protected class.',
        CONSIDERATION_CITATION,
        'The protected attribute decides which rule the applicant is scored under, so the '
        'attribute is considered in an aspect of the credit transaction. That is disparate '
        'treatment on its face, whichever direction it moves the outcome.',
        'One threshold for everyone, chosen on validation data, with per-group calibration '
        'monitored and the model respecified when it drifts.'),
    IllegalRemedy(
        'reweight_by_protected_class',
        'Training-time sample weights, resampling or label adjustment derived from a '
        'protected attribute.',
        CONSIDERATION_CITATION,
        'The attribute is consulted to build the estimator, so the resulting score is a '
        'function of group membership even though the attribute is absent at inference. '
        'Reg B does not have a training-time exception.',
        'Reweight on legitimate risk factors, or fix the specification; see '
        'pipeline.lda_search for the permissible lever set.'),
    IllegalRemedy(
        'protected_attribute_as_feature',
        'Race, ethnicity, sex, age, marital status or a raw HMDA code for any of them in the '
        'feature matrix.',
        CONSIDERATION_CITATION,
        'The plain prohibition. "Any aspect of a credit transaction" includes the score that '
        'informs the decision.',
        'Keep the attribute as monitoring data only - which is what Regulation C collected it '
        'for (' + REG_C_CITATION + ').'),
    IllegalRemedy(
        'protected_attribute_as_post_processing_input',
        'Equalised-odds post-processing, group-wise calibration, randomised group-conditional '
        'adjustment, or any transform of the score that takes the attribute as an input.',
        CONSIDERATION_CITATION,
        'Fairness through awareness. Moving the consideration after the model does not move it '
        'outside the credit transaction; the applicant still receives a different number '
        'because of their class.',
        'Change the model, not the output: feature selection, coarsening, capacity limits, '
        'better specification.'),
    IllegalRemedy(
        'age_carve_out_1002_6_b_2',
        "Using the applicant's age as a predictive factor under the empirically-derived-system "
        'carve-out.',
        AGE_CARVE_OUT_CITATION,
        'The carve-out is real but conditional: the system must be demonstrably and '
        'statistically sound and age may not be assigned a negative factor for applicants 62 '
        'or older. This project declines it, so for us age is simply prohibited. Declining a '
        'permission is a policy choice and is recorded as one.',
        'Exclude applicant_age exactly like race and sex, and monitor age as an outcome axis.'),
)
ILLEGAL_REMEDY_NAMES = tuple(remedy.name for remedy in ILLEGAL_REMEDIES)


class IllegalRemedyError(RuntimeError):
    """Raised when code reaches for a remedy that is unlawful on this use case."""

    def __init__(self, remedy, context=''):
        self.remedy = remedy
        super().__init__(f'{remedy.name} is illegal here ({remedy.citation}): {remedy.why} '
                         f'Permissible instead: {remedy.instead}'
                         + (f' [{context}]' if context else ''))


def refuse(name, context=''):
    """Raise for a named illegal remedy. The refusal is the API."""
    remedy = next((r for r in ILLEGAL_REMEDIES if r.name == name), None)
    if remedy is None:
        raise KeyError(f'{name!r} is not a documented remedy; '
                       f'known: {", ".join(ILLEGAL_REMEDY_NAMES)}')
    raise IllegalRemedyError(remedy, context)


# The obvious entry points exist and do nothing but refuse, so a developer
# reaching for one by name hits the citation instead of a working function.
def per_group_threshold(*_args, **_kwargs):
    """Never implemented. See ILLEGAL_REMEDIES['per_group_threshold']."""
    refuse('per_group_threshold')


def reweight_by_protected_class(*_args, **_kwargs):
    """Never implemented. See ILLEGAL_REMEDIES['reweight_by_protected_class']."""
    refuse('reweight_by_protected_class')


def post_process_by_protected_class(*_args, **_kwargs):
    """Never implemented. See ILLEGAL_REMEDIES['protected_attribute_as_post_processing_input']."""
    refuse('protected_attribute_as_post_processing_input')


def add_protected_attribute_to_features(*_args, **_kwargs):
    """Never implemented. See ILLEGAL_REMEDIES['protected_attribute_as_feature']."""
    refuse('protected_attribute_as_feature')


def use_age_under_the_carve_out(*_args, **_kwargs):
    """Never implemented. See ILLEGAL_REMEDIES['age_carve_out_1002_6_b_2']."""
    refuse('age_carve_out_1002_6_b_2')


# ---------------------------------------------------------------------------
# Per-feature business justification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureJustification:
    """Why a retained feature is a legitimate underwriting factor, and its proxy risk.

    `evidenced` is deliberately conservative: public HMDA carries no credit score,
    no assets, no reserves and no employment history, so a business-necessity
    claim about predictive contribution can be *stated* from this data but not
    *evidenced* from it. Every entry below is therefore `evidenced=False`, and
    the gate reports that rather than letting a written rationale pass for proof.
    """
    rationale: str
    proxy_risk: str                 # low | medium | high
    evidenced: bool = False

    def to_dict(self):
        return {'rationale': self.rationale, 'proxy_risk': self.proxy_risk,
                'evidenced_from_available_data': self.evidenced}


_LOW = 'low'
_MED = 'medium'
_HIGH = 'high'

FEATURE_JUSTIFICATIONS = {
    'loan_amount': FeatureJustification(
        'Size of the credit requested; the exposure being underwritten.', _MED),
    'income_thousands': FeatureJustification(
        'Capacity to repay. Income is itself shaped by the history fair-lending law addresses, '
        'so conditioning on it can absorb cognisable disparity.', _HIGH),
    'ltv': FeatureJustification(
        'Collateral coverage; drives mortgage insurance and programme eligibility.', _MED),
    'property_value': FeatureJustification(
        'Collateral value. Carries neighbourhood price level, which is geography-adjacent.', _HIGH),
    'loan_term_months': FeatureJustification(
        'Amortisation period; a product characteristic, not an applicant characteristic.', _LOW),
    'dti_pct': FeatureJustification(
        'Debt-to-income, the central reported capacity measure in this cohort.', _MED),
    'loan_to_income': FeatureJustification(
        'Engineered leverage ratio; redundant with loan_amount and income taken together.', _MED),
    'loan_to_property_value': FeatureJustification(
        'Engineered leverage ratio; largely redundant with ltv where ltv is reported.', _MED),
    'income_missing': FeatureJustification(
        'Reporting completeness indicator; keeps missingness explicit instead of imputed away.', _MED),
    'ltv_missing': FeatureJustification('Reporting completeness indicator.', _LOW),
    'property_value_missing': FeatureJustification('Reporting completeness indicator.', _LOW),
    'loan_term_missing': FeatureJustification('Reporting completeness indicator.', _LOW),
    'dti_missing': FeatureJustification('Reporting completeness indicator.', _MED),
    'income_nonpositive': FeatureJustification(
        'Flags reported income at or below zero, which is a data-quality state, not a trait.', _LOW),
    'reporter_claimed_exempt': FeatureJustification(
        'Institution-side exemption election (small reporters); a lender trait, not a borrower '
        'trait, and therefore a channel for lender-mix effects.', _MED),
    'loan_type': FeatureJustification(
        'Conventional / FHA / VA / RHS. Programme mix differs sharply by group, so this carries '
        'demographic signal through a genuinely product-level channel.', _HIGH),
    'total_units': FeatureJustification('Property type within the 1-4 unit cohort.', _LOW),
    'dti_band': FeatureJustification(
        'The regulatory bucketing of DTI as reported; retains the banding HMDA itself uses.', _MED),
    'state_code': FeatureJustification(
        'State-level lender mix, foreclosure regime, tax and insurance cost, and housing-finance '
        'programmes. Geography is the canonical redlining proxy and this is the weakest '
        'justification in the set - see docs/FAIR_LENDING.md section 6.', _HIGH),
}


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LegalThresholds:
    """Stated tolerances. Each is a policy choice, not a legal standard; changing
    one changes what the compliance record means and forces re-approval."""
    max_proxy_probe_auc: float = 0.65          # matches fairness.proxy_probe's `recoverable` flag
    max_amplification_ratio: float = 1.25      # model gap / data gap on a prohibited basis
    min_material_amplification: float = 0.01   # 1pp; below this a ratio is noise, not a finding
    max_scoring_difference: float = 0.0        # identical rows must score identically, exactly

    def to_dict(self):
        return {'max_proxy_probe_auc': self.max_proxy_probe_auc,
                'max_amplification_ratio': self.max_amplification_ratio,
                'min_material_amplification': self.min_material_amplification,
                'max_scoring_difference': self.max_scoring_difference}


# ---------------------------------------------------------------------------
# Check 1: no prohibited basis is a model input
# ---------------------------------------------------------------------------
def prohibited_in(columns):
    """Which of `columns` carry a prohibited basis, as (column, basis key) pairs.

    Matches the bare name after a ColumnTransformer prefix and the documented
    column families, so `categorical__applicant_race_7` is caught even though no
    such column is enumerated.
    """
    found = []
    for column in columns:
        name = str(column).lower()
        base = name.split('__')[-1]
        for candidate in (name, base):
            if candidate in PROHIBITED_COLUMNS:
                found.append((column, PROHIBITED_COLUMNS[candidate]))
                break
            if candidate.startswith(PROHIBITED_PREFIXES):
                prefix = next(p for p in PROHIBITED_PREFIXES if candidate.startswith(p))
                found.append((column, _basis_for_prefix(prefix)))
                break
    return found


def _basis_for_prefix(prefix):
    for basis in PROHIBITED_BASES.values():
        if any(column.startswith(prefix) for column in basis.columns):
            return basis.key
    return 'unknown'


def check_no_prohibited_feature(features):
    """Re-derive the verdict from the recorded feature list itself.

    `pipeline.cleaning.feature_frame` already excludes these columns and
    `pipeline.approval` already checks `PROTECTED_COLUMNS`. This check exists for
    the run where one of those was changed: it reads what the run says it fed the
    model and compares it against 1002.2(z) directly.
    """
    features = [] if features is None else list(features)   # accepts a pandas Index
    if not features:
        return Criterion('prohibited_basis_not_a_feature', False, None, 'no feature on a 1002.2(z) basis',
                         'no feature list was recorded, so the prohibition cannot be verified; '
                         'fail closed')
    violations = prohibited_in(features)
    detail = (f'{len(features)} model inputs, none of which carries a prohibited basis '
              f'({CONSIDERATION_CITATION})' if not violations else
              'prohibited bases reached the model inputs: '
              + ', '.join(f'{c} ({PROHIBITED_BASES[b].label})' for c, b in violations))
    return Criterion('prohibited_basis_not_a_feature', not violations,
                     [f'{c}:{b}' for c, b in violations], 'no feature on a 1002.2(z) basis', detail)


# ---------------------------------------------------------------------------
# Check 2: proxy exposure
# ---------------------------------------------------------------------------
def proxy_exposure(probe):
    """Collapse `pipeline.fairness.proxy_probe` output to the worst AUC per basis.

    Exclusion of the attribute bounds nothing about recoverability, so the number
    that matters per basis is the single most recoverable group on it.
    """
    worst = {}
    for row in (probe or {}).get('results', []):
        basis = AXIS_TO_BASIS.get(row.get('axis'))
        if basis is None:
            continue
        auc = float(row['probe_roc_auc'])
        if basis not in worst or auc > worst[basis]['probe_roc_auc']:
            worst[basis] = {'basis': basis, 'label': PROHIBITED_BASES[basis].label,
                            'axis': row['axis'], 'group': row['group'],
                            'probe_roc_auc': round(auc, 6)}
    return worst


def check_proxy_exposure(probe, features=None, justifications=None, thresholds=None):
    """Proxy exposure is not itself unlawful; undocumented proxy exposure is indefensible.

    A high probe AUC means the model's own features carry the attribute, so the
    effects test is live whatever the exclusion policy says. What the gate can
    enforce is that every retained feature has a written business justification
    on record, per feature, as the Interagency procedures expect of the
    "business necessity" limb. It cannot enforce that the justification is
    *evidenced*: see FeatureJustification.
    """
    thresholds = thresholds or LegalThresholds()
    justifications = justifications if justifications is not None else FEATURE_JUSTIFICATIONS
    features = list(FEATURES) if features is None else list(features)
    if not probe or not probe.get('results'):
        return Criterion('proxy_exposure_documented', False, None, thresholds.max_proxy_probe_auc,
                         'no proxy probe was run, so proxy exposure is unknown; fail closed '
                         '(pipeline.fairness.proxy_probe)', requires_human=True)

    worst = proxy_exposure(probe)
    exposed = {k: v for k, v in worst.items() if v['probe_roc_auc'] >= thresholds.max_proxy_probe_auc}
    undocumented = sorted(f for f in features
                          if not (justifications.get(f) and justifications[f].rationale.strip()))
    observed = {k: v['probe_roc_auc'] for k, v in sorted(worst.items(), key=lambda kv: -kv[1]['probe_roc_auc'])}
    if not exposed:
        detail = (f'no prohibited basis is recoverable from the model features at or above '
                  f'{thresholds.max_proxy_probe_auc} (worst: {_worst_text(worst)})')
        return Criterion('proxy_exposure_documented', True, observed,
                         thresholds.max_proxy_probe_auc, detail, requires_human=True)
    names = ', '.join(f'{v["label"]}/{v["group"]} {v["probe_roc_auc"]:.3f}'
                      for v in sorted(exposed.values(), key=lambda v: -v['probe_roc_auc']))
    if undocumented:
        detail = (f'recoverable prohibited bases ({names}) and {len(undocumented)} feature(s) with '
                  f'no business justification on record: {", ".join(undocumented)}')
        return Criterion('proxy_exposure_documented', False, observed,
                         thresholds.max_proxy_probe_auc, detail, requires_human=True)
    unevidenced = sorted(f for f in features if justifications.get(f) and not justifications[f].evidenced)
    detail = (f'recoverable prohibited bases ({names}); a written business justification is on '
              f'record for all {len(features)} features, but {len(unevidenced)} of them cannot be '
              'evidenced from public HMDA (no credit score, assets, reserves or employment '
              f'history). {EFFECTS_TEST_CITATION}: documentation is necessary, not sufficient - '
              'the business-necessity defence also requires that no less discriminatory '
              'alternative exists (pipeline.lda_search)')
    return Criterion('proxy_exposure_documented', True, observed, thresholds.max_proxy_probe_auc,
                     detail, requires_human=True)


def _worst_text(worst):
    if not worst:
        return 'none measured'
    top = max(worst.values(), key=lambda v: v['probe_roc_auc'])
    return f'{top["label"]}/{top["group"]} {top["probe_roc_auc"]:.3f}'


# ---------------------------------------------------------------------------
# Check 3: disparate-impact amplification
# ---------------------------------------------------------------------------
def amplifications(decomposition, thresholds=None):
    """Every (axis, group) where the model widened a gap already in the record.

    Reads `pipeline.bias_decomposition.build_report`. A gap the model merely
    reproduces is inherited from the lending record; a gap the model widens is
    the institution's own contribution, and it is that increment the effects test
    asks about. Widening is judged in both directions - a gap that favours the
    reference group counts when the model makes it bigger - and only once the
    increment clears a materiality floor, because `model_gap / data_gap` on a
    0.1pp data gap is arithmetic, not a finding.
    """
    thresholds = thresholds or LegalThresholds()
    axes = (decomposition or {}).get('axes') or {}
    rows = []
    for axis, payload in axes.items():
        basis = AXIS_TO_BASIS.get(axis)
        if basis is None or payload.get('unavailable'):
            continue
        for row in payload.get('data_vs_model') or []:
            data_gap, model_gap = row.get('data_gap'), row.get('model_gap')
            if data_gap is None or model_gap is None:
                continue
            increment = abs(model_gap) - abs(data_gap)
            ratio = row.get('amplification_ratio')
            if ratio is None and data_gap:
                ratio = float(model_gap / data_gap)
            material = increment >= thresholds.min_material_amplification
            widened = material and (ratio is None or ratio > thresholds.max_amplification_ratio)
            rows.append({'axis': axis, 'basis': basis, 'label': PROHIBITED_BASES[basis].label,
                         'group': row.get('group'), 'n': row.get('n'),
                         'data_gap': data_gap, 'model_gap': model_gap,
                         'amplification': model_gap - data_gap,
                         'amplification_ratio': ratio,
                         'material': bool(material), 'widened': bool(widened),
                         'effect': row.get('effect')})
    return sorted(rows, key=lambda r: -(r['amplification_ratio'] or 0))


def check_amplification(decomposition, thresholds=None):
    """Amplification above tolerance on a prohibited basis is a FAIL, not a note.

    The model inheriting half the historical race gap is a serious finding about
    the record; the model *adding* disparity on age is a finding about this
    artefact, and it is the one the institution cannot attribute to the market.
    """
    thresholds = thresholds or LegalThresholds()
    threshold_text = (f'amplification ratio <= {thresholds.max_amplification_ratio} on every '
                      f'prohibited basis (material increments only, >= '
                      f'{thresholds.min_material_amplification:.0%})')
    if not (decomposition or {}).get('axes'):
        return Criterion('disparate_impact_amplification', False, None, threshold_text,
                         'no bias decomposition was supplied, so amplification cannot be '
                         'evaluated; fail closed (pipeline.bias_decomposition)')
    rows = amplifications(decomposition, thresholds)
    if not rows:
        return Criterion('disparate_impact_amplification', False, None, threshold_text,
                         'the decomposition covers no prohibited-basis axis with enough support; '
                         'fail closed')
    offenders = [r for r in rows if r['widened']]
    observed = {f'{r["axis"]}/{r["group"]}': round(r['amplification_ratio'], 4)
                for r in rows if r['amplification_ratio'] is not None}
    if not offenders:
        worst = max((r for r in rows if r['amplification_ratio'] is not None),
                    key=lambda r: r['amplification_ratio'], default=None)
        detail = ('the model widens no prohibited-basis gap beyond tolerance'
                  + (f'; worst ratio {worst["amplification_ratio"]:.2f} '
                     f'({worst["label"]}: {worst["group"]})' if worst else ''))
        return Criterion('disparate_impact_amplification', True, observed, threshold_text, detail)
    detail = ('the model adds disparity on a prohibited basis: '
              + '; '.join(f'{r["label"]} {r["group"]} data gap {r["data_gap"]:+.4f} -> model gap '
                          f'{r["model_gap"]:+.4f} (ratio '
                          f'{r["amplification_ratio"]:.2f})' if r['amplification_ratio'] is not None
                          else f'{r["label"]} {r["group"]} model introduces a gap of {r["model_gap"]:+.4f}'
                          for r in offenders)
              + f'. Under the effects test ({EFFECTS_TEST_CITATION}) this must be justified by '
                'business necessity or cured by a less discriminatory alternative; run '
                'pipeline.lda_search')
    return Criterion('disparate_impact_amplification', False, observed, threshold_text, detail)


# ---------------------------------------------------------------------------
# Check 4: no group-conditional scoring path
# ---------------------------------------------------------------------------
def scoring_is_group_blind(score_fn, features, demographics, max_difference=0.0):
    """Score identical feature rows while varying every demographic column supplied.

    A scorer that never receives the attribute cannot condition on it, but "never
    receives" is a claim about code that this verifies about behaviour. Two
    outcomes are acceptable: the scorer REFUSES the demographic column (the
    scoring path in `pipeline.cleaning.clean_records` does exactly this), or it
    accepts it and returns bit-identical scores. Anything else is a
    group-conditional scoring path.
    """
    features = pd.DataFrame(features).reset_index(drop=True)
    demographics = pd.DataFrame(demographics).reset_index(drop=True)
    base = np.asarray(score_fn(features.copy()), dtype=float)
    trials = []
    for column in demographics.columns:
        values = demographics[column].astype(str)
        variants = {'as_reported': values}
        for level in list(pd.unique(values))[:3]:
            variants[f'all={level}'] = pd.Series([level] * len(features))
        for name, supplied in variants.items():
            probe = features.copy()
            probe[column] = supplied.to_numpy()
            try:
                scores = np.asarray(score_fn(probe), dtype=float)
            except Exception as error:                 # noqa: BLE001 - refusal is a pass
                trials.append({'column': column, 'variant': name, 'outcome': 'refused',
                               'error': f'{type(error).__name__}: {str(error)[:120]}'})
                continue
            difference = float(np.max(np.abs(scores - base))) if scores.shape == base.shape else float('inf')
            trials.append({'column': column, 'variant': name,
                           'outcome': 'identical' if difference <= max_difference else 'differs',
                           'max_abs_difference': difference})
    return trials


def check_no_group_conditional_scoring(score_fn, features, demographics, thresholds=None):
    thresholds = thresholds or LegalThresholds()
    threshold_text = 'identical feature rows score identically for every demographic value supplied'
    if score_fn is None or features is None or demographics is None or demographics.shape[1] == 0:
        return Criterion('disparate_treatment_scoring_path', False, None, threshold_text,
                         'no scorer or no demographic columns were supplied, so the scoring path '
                         'was not exercised; fail closed')
    trials = scoring_is_group_blind(score_fn, features, demographics,
                                    max_difference=thresholds.max_scoring_difference)
    differing = [t for t in trials if t['outcome'] == 'differs']
    counts = {outcome: sum(1 for t in trials if t['outcome'] == outcome)
              for outcome in ('identical', 'refused', 'differs')}
    if differing:
        detail = ('the scorer returns a different score when a demographic column is supplied: '
                  + '; '.join(f'{t["column"]} ({t["variant"]}) max |diff| {t["max_abs_difference"]:.3g}'
                              for t in differing[:5])
                  + f'. That is disparate treatment ({CONSIDERATION_CITATION})')
        return Criterion('disparate_treatment_scoring_path', False, counts, threshold_text, detail)
    detail = (f'{len(trials)} demographic variants over {len(features)} rows: '
              f'{counts["identical"]} scored identically, {counts["refused"]} were refused by the '
              'scoring path outright')
    return Criterion('disparate_treatment_scoring_path', True, counts, threshold_text, detail)


# ---------------------------------------------------------------------------
# Check 5: no group-conditional artifact anywhere in the run
# ---------------------------------------------------------------------------
_THRESHOLD_KEY = re.compile(r'threshold|cutoff|cut_off|score_offset|score_shift', re.I)
_DEMOGRAPHIC_KEY = re.compile(r'race|ethnic|sex|gender|age|marital|religio|national_origin|'
                              r'protected|demographic|group', re.I)
_REMEDY_KEY = re.compile('|'.join(ILLEGAL_REMEDY_NAMES).replace('_', '[_ ]?'), re.I)
# Named mitigation techniques, matched only in their *applied* form. The fairness
# report legitimately measures equalised odds, so a bare mention of the concept
# must not trip the scan - what trips it is a key that reads like the technique
# having been run.
_REMEDY_APPLIED_KEY = re.compile(
    r'(equali[sz]ed[_ ]?odds|reject[_ ]?option)[_ ]?(post[_ ]?)?(process\w*|adjust\w*|correct\w*|'
    r'applied|remedy|remover)|disparate[_ ]?impact[_ ]?remover|'
    r'(per[_ ]?)?group[_ ]?(sample[_ ]?)?weights?|sample[_ ]?weight[_ ]?by', re.I)
# Keys shaped like a measurement rather than a setting; the fairness report is
# full of them and none is a remedy.
_METRIC_SUFFIXES = ('_difference', '_gap', '_ratio', '_flag', '_p_value', '_auc', '_rate')


def find_group_conditional_artifacts(artifacts, group_labels=()):
    """Walk the run's own JSON for a threshold or adjustment keyed by a protected group.

    A per-group threshold does not have to be implemented in a function to exist:
    once it is written into an artifact a downstream consumer can apply it. The
    scan is deliberately broad - a key naming both a threshold and a demographic,
    a threshold mapping whose keys are group labels, or any of the named illegal
    remedies - and reports the JSON path so a hit can be read in context.
    """
    labels = {str(label) for label in group_labels}
    hits = []

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                here = f'{path}.{key}' if path else str(key)
                text = str(key)
                measurement = text.lower().endswith(_METRIC_SUFFIXES)
                if measurement:
                    pass
                elif _THRESHOLD_KEY.search(text) and _DEMOGRAPHIC_KEY.search(text):
                    hits.append({'path': here, 'reason': 'key names both a threshold and a '
                                                         'demographic attribute'})
                elif _THRESHOLD_KEY.search(text) and isinstance(value, dict) and labels & set(map(str, value)):
                    hits.append({'path': here, 'reason': 'threshold mapping keyed by protected '
                                                         f'group(s): {sorted(labels & set(map(str, value)))}'})
                elif _REMEDY_KEY.search(text) or _REMEDY_APPLIED_KEY.search(text):
                    hits.append({'path': here, 'reason': 'names a remedy on the illegal list'})
                walk(value, here)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f'{path}[{index}]')

    for name, payload in (artifacts or {}).items():
        walk(payload, name)
    return hits


def check_no_group_conditional_artifact(artifacts, group_labels=()):
    threshold_text = 'no per-group threshold or illegal remedy anywhere in the run artifacts'
    if not artifacts:
        return Criterion('no_group_conditional_artifact', False, None, threshold_text,
                         'no run artifacts were supplied to scan; fail closed')
    hits = find_group_conditional_artifacts(artifacts, group_labels)
    detail = (f'scanned {len(artifacts)} artifact(s) ({", ".join(sorted(artifacts))}); no '
              'group-conditional threshold, weight or post-processing step found'
              if not hits else
              'group-conditional material found: '
              + '; '.join(f'{h["path"]} - {h["reason"]}' for h in hits[:5]))
    return Criterion('no_group_conditional_artifact', not hits, [h['path'] for h in hits],
                     threshold_text, detail)


def check_illegal_remedies_declared():
    """The refusal surface itself: the list must be present and every entry must refuse."""
    broken = []
    for remedy in ILLEGAL_REMEDIES:
        try:
            refuse(remedy.name)
        except IllegalRemedyError:
            continue
        except Exception as error:                     # noqa: BLE001
            broken.append(f'{remedy.name}: {type(error).__name__}')
        else:
            broken.append(f'{remedy.name}: did not raise')
    passed = bool(ILLEGAL_REMEDIES) and not broken
    detail = (f'{len(ILLEGAL_REMEDIES)} remedies documented as illegal here and refused by name: '
              + ', '.join(ILLEGAL_REMEDY_NAMES) if passed else
              f'the refusal surface is broken: {", ".join(broken) or "no remedies documented"}')
    return Criterion('illegal_remedies_refused', passed, ILLEGAL_REMEDY_NAMES,
                     'every documented illegal remedy raises IllegalRemedyError', detail)


# ---------------------------------------------------------------------------
# Evidence and the gate
# ---------------------------------------------------------------------------
@dataclass
class LegalEvidence:
    """Everything the gate reads, gathered once so the gate itself stays pure."""
    features: list = field(default_factory=list)
    proxy_probe: dict = None
    decomposition: dict = None
    artifacts: dict = field(default_factory=dict)
    score_fn: object = None
    scoring_features: object = None
    demographics: object = None
    group_labels: tuple = ()
    model_key: str = 'lightgbm_tuned'
    run_id: str = ''
    source: str = ''

    @classmethod
    def from_run_dir(cls, run_dir, model_key='lightgbm_tuned', score_fn=None,
                     scoring_features=None, demographics=None):
        """Load a `pipeline.train` run directory. Missing artifacts fail closed, loudly."""
        run_dir = Path(run_dir)
        artifacts = {}
        for name, relative in [('run.json', 'run.json'),
                               ('fairness.json', 'reports/fairness.json'),
                               ('bias_decomposition.json', 'reports/bias_decomposition.json'),
                               ('model_card.json', 'models/model_card.json'),
                               ('model_comparison.json', 'reports/model_comparison.json')]:
            path = run_dir / relative
            if path.is_file():
                artifacts[name] = json.loads(path.read_text())
        run = artifacts.get('run.json', {})
        fairness = artifacts.get('fairness.json', {}).get(model_key, {})
        labels = set()
        for axis in (fairness.get('axes') or {}).values():
            labels.update(str(g.get('group')) for g in (axis.get('groups') or []))
        return cls(features=list(run.get('features') or []),
                   proxy_probe=fairness.get('proxy_probe'),
                   decomposition=artifacts.get('bias_decomposition.json'),
                   artifacts=artifacts, score_fn=score_fn, scoring_features=scoring_features,
                   demographics=demographics, group_labels=tuple(sorted(labels)),
                   model_key=model_key, run_id=str(run.get('domino', {}).get('DOMINO_RUN_ID') or ''),
                   source=str(run_dir))


@dataclass
class ComplianceResult:
    criteria: list
    thresholds: LegalThresholds
    model_key: str = ''
    run_id: str = ''
    source: str = ''
    evaluated_at: str = ''

    @property
    def passed(self):
        return all(c.passed for c in self.criteria)

    @property
    def failures(self):
        return [c for c in self.criteria if not c.passed]

    def to_dict(self):
        return {'standard': f'ECOA {ECOA}; Regulation B {REG_B}',
                'prohibited_bases': {key: {'label': b.label, 'citation': b.citation,
                                           'columns': list(b.columns), 'axis': b.axis,
                                           'measurable_here': b.measurable, 'note': b.note}
                                     for key, b in PROHIBITED_BASES.items()},
                'illegal_remedies': [r.to_dict() for r in ILLEGAL_REMEDIES],
                'feature_business_justification': {k: v.to_dict()
                                                   for k, v in FEATURE_JUSTIFICATIONS.items()},
                'decision': 'pass' if self.passed else 'fail',
                'model': self.model_key, 'run_id': self.run_id, 'source': self.source,
                'evaluated_at': self.evaluated_at,
                'thresholds': self.thresholds.to_dict(),
                'criteria': [c.to_dict() for c in self.criteria],
                'failed_criteria': [c.name for c in self.failures],
                'limitations': LIMITATIONS}

    def digest(self):
        return '; '.join(f'{c.name}={"pass" if c.passed else "fail"}' for c in self.criteria)

    def render(self):
        lines = [f'ECOA / Regulation B compliance gate: {"PASS" if self.passed else "FAIL"}',
                 f'  model={self.model_key or "?"}  source={self.source or "?"}  at={self.evaluated_at}']
        for criterion in self.criteria:
            lines.append(f'  {criterion}')
        if self.failures:
            lines.append('  -> ' + ', '.join(c.name for c in self.failures) + ' must be cured or '
                         'justified before this version is promoted.')
        return '\n'.join(lines)


LIMITATIONS = (
    'A pass means the machine-checkable conditions held on this run and on this cohort. It is not '
    'a legal opinion and it does not establish compliance. Four of the nine 1002.2(z) bases '
    '(color, religion, marital status, receipt of public assistance income) and the CCPA-rights '
    'basis are not collected in HMDA, so they are blocked but unmeasurable here. Public HMDA '
    'carries no credit score, assets, reserves or employment history, so no business-necessity '
    'claim for a retained feature can be fully evidenced from this data alone.'
)


class ComplianceGate:
    """Refuses a clean verdict unless every check passes, and reports all of them.

    Every criterion is evaluated even after the first failure: the record has to
    be comparable across runs, and a reviewer needs the whole picture rather than
    the first thing that broke.
    """

    def __init__(self, thresholds=None):
        self.thresholds = thresholds or LegalThresholds()

    def evaluate(self, evidence):
        t = self.thresholds
        criteria = [
            check_no_prohibited_feature(evidence.features),
            check_proxy_exposure(evidence.proxy_probe, features=evidence.features, thresholds=t),
            check_amplification(evidence.decomposition, thresholds=t),
            check_no_group_conditional_scoring(evidence.score_fn, evidence.scoring_features,
                                               evidence.demographics, thresholds=t),
            check_no_group_conditional_artifact(evidence.artifacts, evidence.group_labels),
            check_illegal_remedies_declared(),
        ]
        return ComplianceResult(criteria=criteria, thresholds=t, model_key=evidence.model_key,
                                run_id=evidence.run_id, source=evidence.source,
                                evaluated_at=datetime.now(timezone.utc).isoformat())


def evaluate_run_dir(run_dir, model_key='lightgbm_tuned', thresholds=None, **evidence_kwargs):
    """Convenience entry point: load a run directory and gate it."""
    evidence = LegalEvidence.from_run_dir(run_dir, model_key=model_key, **evidence_kwargs)
    return ComplianceGate(thresholds).evaluate(evidence)
