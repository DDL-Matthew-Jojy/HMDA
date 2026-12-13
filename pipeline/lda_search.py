"""Less discriminatory alternative (LDA) search: the search the effects test assumes.

Under ECOA's effects test a facially neutral model with disproportionate adverse
impact must be justified by business necessity - and the justification fails
anyway if a **less discriminatory alternative** with comparable performance
exists (12 CFR 1002.6(a) Official Staff Commentary; *Inclusive Communities*
(2015) for the FHA analogue). `pipeline/fairness.py` measures the disparity and
`pipeline/bias_decomposition.py` attributes it. Neither looks for the
alternative, which means the defence has never been tested. This module tests it.

Every lever here is legally permissible because none of them touches a protected
attribute:

* **drop a feature** whose business justification is weak and whose proxy
  loading is high - `state_code` first, at 13.1% of total |SHAP| and the
  canonical redlining proxy (docs/FAIR_LENDING.md section 6);
* **coarsen** it instead - state to Census region, which keeps the genuine
  regional channels (foreclosure regime, insurance cost, programme mix) while
  discarding the fine-grained geography that does the proxying;
* **drop the engineered ratios**, which are recombinations of inputs the model
  already has and therefore cheap to lose and easy for a flexible learner to use
  as interaction handles;
* **constrain capacity** - shallower trees, stronger regularisation, fewer
  leaves - which directly reduces the model's ability to carve out the
  proxy interactions that recover a protected class from neutral features;
* **impose monotonicity** where the direction is defensible (more leverage must
  not reduce predicted denial risk; more income must not raise it), which rules
  out the local non-monotone pockets a tree ensemble uses to fit subpopulations.

The forbidden levers - per-group thresholds, demographic reweighting, protected
class as a feature or as a post-processing input - are not absent by oversight.
They are illegal on this use case and `pipeline.legal.ILLEGAL_REMEDIES` says so
in the code; this module never reads a protected attribute except to *measure*
the result, which is what Regulation C collected it for.

The verdict is computed from the table, never asserted:

    python -m pipeline.lda_search --data-dir /mnt/data/HMDA-Loan-Analysis/raw \\
        --output /mnt/artifacts/lda

Budget is bounded and configurable (`--candidates`, `--n-estimators`,
`--no-proxy-probe`, `--proxy-subsample`) so the whole search can run inside a
training job rather than as a one-off notebook nobody re-runs.
"""
import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightgbm as lgb

from pipeline import metrics as M
from pipeline.bias_decomposition import decompose
from pipeline.cleaning import clean_all, feature_frame, split
from pipeline.config import (CATEGORICAL_FEATURES, HOLDOUT_YEAR, MODEL_NUMERIC, PROTECTED_COLUMNS,
                             SEED, TARGET, TRAIN_YEARS, VALIDATION_YEAR, assert_no_leakage)
from pipeline.fairness import build_report, proxy_probe
from pipeline.legal import AXIS_TO_BASIS, LegalThresholds, PROHIBITED_BASES
from pipeline.models import CategoryCaster, PlattCalibrated, build_lightgbm

# Census regions. State is already the coarsest geography the cohort carries;
# region is the next step down in resolution and the last one that still
# distinguishes the regional channels named in docs/FAIR_LENDING.md section 6.
CENSUS_REGION = {
    **{s: 'Northeast' for s in ['CT', 'ME', 'MA', 'NH', 'RI', 'VT', 'NJ', 'NY', 'PA']},
    **{s: 'Midwest' for s in ['IL', 'IN', 'MI', 'OH', 'WI', 'IA', 'KS', 'MN', 'MO', 'NE', 'ND', 'SD']},
    **{s: 'South' for s in ['DE', 'DC', 'FL', 'GA', 'MD', 'NC', 'SC', 'VA', 'WV', 'AL', 'KY',
                            'MS', 'TN', 'AR', 'LA', 'OK', 'TX']},
    **{s: 'West' for s in ['AZ', 'CO', 'ID', 'MT', 'NV', 'NM', 'UT', 'WY', 'AK', 'CA', 'HI',
                           'OR', 'WA']},
    **{s: 'Territories' for s in ['PR', 'VI', 'GU', 'AS', 'MP']},
}
GEOGRAPHY_COLUMN = 'state_code'
REGION_COLUMN = 'region'
ENGINEERED_RATIOS = ('loan_to_income', 'loan_to_property_value')

# Directions a credit reviewer would sign: more leverage or debt burden must not
# reduce predicted denial risk, more income must not raise it. Anything whose
# direction is arguable gets 0 rather than a guess.
MONOTONE_DIRECTIONS = {'dti_pct': 1, 'ltv': 1, 'loan_to_income': 1, 'loan_to_property_value': 1,
                       'income_thousands': -1}

AGE_AXIS = 'applicant_age'


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    """One legally permissible alternative model.

    `lever` is the category of change, which is what a reviewer reads first:
    whether the alternative works by removing information, by coarsening it, or
    by limiting what the learner can do with it.
    """
    name: str
    lever: str
    rationale: str
    drop_features: tuple = ()
    coarsen_geography: bool = False
    monotone: bool = False
    params: dict = field(default_factory=dict)

    def to_dict(self):
        return {'candidate': self.name, 'lever': self.lever, 'rationale': self.rationale,
                'dropped_features': list(self.drop_features),
                'coarsened_geography': self.coarsen_geography,
                'monotone_constraints': self.monotone,
                'parameter_overrides': dict(self.params)}


INCUMBENT = 'incumbent'

CANDIDATES = (
    Candidate(INCUMBENT, 'none',
              'The model as trained. Reference row for every comparison below.'),
    Candidate('drop_state_code', 'feature removal',
              'Remove the geography feature entirely. Third most important feature at 13.1% of '
              'total |SHAP| and the canonical redlining proxy.',
              drop_features=(GEOGRAPHY_COLUMN,)),
    Candidate('coarsen_geography_to_region', 'feature coarsening',
              'Replace state with Census region: keeps regional foreclosure, insurance and '
              'programme effects, discards 54 levels of geographic resolution.',
              coarsen_geography=True),
    Candidate('drop_engineered_ratios', 'feature removal',
              'Remove loan_to_income and loan_to_property_value, which are recombinations of '
              'inputs the model already holds and serve as ready-made interaction handles.',
              drop_features=ENGINEERED_RATIOS),
    Candidate('drop_state_and_ratios', 'feature removal',
              'Both removals together: the weakest-justification feature plus the redundant '
              'engineered ratios.',
              drop_features=(GEOGRAPHY_COLUMN,) + ENGINEERED_RATIOS),
    Candidate('capacity_shallow', 'capacity constraint',
              'Shallower, smaller trees. A proxy interaction has to be carved out of several '
              'splits; a model that cannot build deep interactions cannot build those either.',
              params={'num_leaves': 15, 'max_depth': 4, 'min_child_samples': 200}),
    Candidate('capacity_regularised', 'capacity constraint',
              'Strong L1/L2 penalties and large leaf minima at full depth: constrains how '
              'finely the model may fit subpopulations without constraining tree shape.',
              params={'reg_alpha': 5.0, 'reg_lambda': 50.0, 'min_child_samples': 300,
                      'colsample_bytree': 0.6}),
    Candidate('monotone_risk_direction', 'monotonicity constraint',
              'Monotone in leverage, debt burden and income in the directions a credit policy '
              'would sign. Removes the non-monotone local pockets used to fit subpopulations.',
              monotone=True),
    Candidate('region_plus_capacity', 'combined',
              'Region-level geography and a shallow learner: the two cheapest levers together.',
              coarsen_geography=True,
              params={'num_leaves': 15, 'max_depth': 4, 'min_child_samples': 200}),
    Candidate('region_capacity_monotone', 'combined',
              'The most constrained legitimate model in this search: coarse geography, limited '
              'capacity and signed directions.',
              coarsen_geography=True, monotone=True,
              params={'num_leaves': 15, 'max_depth': 4, 'min_child_samples': 200}),
)


# ---------------------------------------------------------------------------
# What counts as an LDA
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LdaCriteria:
    """When an alternative defeats a business-necessity defence.

    'Comparable performance' and 'less discriminatory' have no numeric definition
    in the regulation, so they are policy choices and they are stated here rather
    than buried in a comparison. The disparity test is deliberately two-sided: an
    alternative that cures the age amplification by making race disparity worse
    is not an LDA, so a candidate must improve the flagged axis materially *and*
    not regress materially on any other reported measure.
    """
    max_auc_pr_loss: float = 0.01            # absolute holdout AUC-PR given up
    max_recall_loss: float = 0.02            # absolute denial-recall given up
    min_amplification_gain: float = 0.10     # how much lower the age ratio must be
    max_di_regression: float = 0.01          # allowed fall in the worst disparate impact ratio
    max_calibration_regression: float = 0.05  # allowed rise in worst |1 - calibration ratio|
    max_proxy_regression: float = 0.01       # allowed rise in the worst proxy probe AUC

    def to_dict(self):
        return {'max_auc_pr_loss': self.max_auc_pr_loss, 'max_recall_loss': self.max_recall_loss,
                'min_amplification_gain': self.min_amplification_gain,
                'max_di_regression': self.max_di_regression,
                'max_calibration_regression': self.max_calibration_regression,
                'max_proxy_regression': self.max_proxy_regression}


# ---------------------------------------------------------------------------
# Feature-frame surgery
# ---------------------------------------------------------------------------
def apply_candidate(X, candidate):
    """The feature frame this candidate is allowed to see."""
    out = X.copy()
    if candidate.coarsen_geography and GEOGRAPHY_COLUMN in out:
        out[REGION_COLUMN] = (out[GEOGRAPHY_COLUMN].astype(str)
                              .map(CENSUS_REGION).fillna('Unmapped').astype(str))
        out = out.drop(columns=[GEOGRAPHY_COLUMN])
    drop = [c for c in candidate.drop_features if c in out.columns]
    if drop:
        out = out.drop(columns=drop)
    assert_no_leakage(out.columns, f'lda_search[{candidate.name}]')
    return out


def _categoricals(columns):
    return [c for c in list(CATEGORICAL_FEATURES) + [REGION_COLUMN] if c in columns]


def _monotone_constraints(columns, enabled):
    if not enabled:
        return None
    return [MONOTONE_DIRECTIONS.get(column, 0) for column in columns]


def fit_candidate(candidate, X_train, y_train, X_validation, y_validation, base_params,
                  seed=SEED, n_estimators=1500, early_stopping_rounds=100):
    """Fit one alternative with the incumbent's recipe and the candidate's lever.

    The learner, the early-stopping rule and the Platt calibration are held fixed
    so the only thing that varies between rows of the frontier is the lever. A
    re-tuned alternative would be a better model but a worse experiment: the
    comparison has to attribute the disparity change to the lever, not to a
    different point in hyperparameter space.
    """
    params = {**base_params, **candidate.params, 'n_estimators': n_estimators}
    constraints = _monotone_constraints(list(X_train.columns), candidate.monotone)
    if constraints is not None:
        params['monotone_constraints'] = constraints
    caster = CategoryCaster(columns=_categoricals(X_train.columns)).fit(X_train)
    model = build_lightgbm(params, seed)
    model.fit(caster.transform(X_train), np.asarray(y_train),
              eval_set=[(caster.transform(X_validation), np.asarray(y_validation))],
              eval_names=['validation'], eval_metric='average_precision',
              callbacks=[lgb.early_stopping(early_stopping_rounds, first_metric_only=True,
                                            verbose=False),
                         lgb.log_evaluation(period=0)])
    calibrated = PlattCalibrated(model).fit(caster.transform(X_validation), y_validation)

    def score(frame):
        return calibrated.predict_proba(caster.transform(frame))[:, 1]

    return score, {'best_iteration': int(getattr(model, 'best_iteration_', 0) or 0),
                   'n_features': int(X_train.shape[1]),
                   'features': list(X_train.columns)}


# ---------------------------------------------------------------------------
# Disparity measurement for one candidate
# ---------------------------------------------------------------------------
def _amplification(frame, scores, threshold, axis=AGE_AXIS, thresholds=None):
    """Worst material amplification ratio on one prohibited-basis axis.

    Reuses `pipeline.bias_decomposition.decompose`, so the number on the frontier
    is the same number `pipeline.legal` gates on. Ratios on an immaterial data
    gap are excluded for the same reason they are excluded there.
    """
    thresholds = thresholds or LegalThresholds()
    report = decompose(frame, scores, threshold, axis=axis, run_residual_regression=False)
    if report.get('unavailable'):
        return {'ratio': None, 'group': None, 'data_gap': None, 'model_gap': None,
                'reason': report.get('reason')}
    worst = None
    for row in report.get('data_vs_model') or []:
        if row['amplification_ratio'] is None:
            continue
        if abs(row['model_gap']) - abs(row['data_gap']) < thresholds.min_material_amplification:
            continue
        if worst is None or row['amplification_ratio'] > worst['amplification_ratio']:
            worst = row
    if worst is None:
        return {'ratio': 1.0, 'group': None, 'data_gap': None, 'model_gap': None,
                'reason': 'no group widened the data gap materially'}
    return {'ratio': float(worst['amplification_ratio']), 'group': worst['group'],
            'data_gap': float(worst['data_gap']), 'model_gap': float(worst['model_gap']),
            'reason': worst['effect']}


def _fairness_summary(frame, scores, threshold):
    """Worst disparate impact ratio and worst group calibration across every axis."""
    report = build_report(frame, scores, threshold, bootstrap=False, run_proxy_probe=False)
    worst_di, worst_calibration = None, None
    for axis, payload in report['axes'].items():
        if payload.get('unavailable'):
            continue
        for row in payload.get('comparisons') or []:
            ratio = row.get('disparate_impact_ratio')
            if ratio is not None and (worst_di is None or ratio < worst_di['ratio']):
                worst_di = {'ratio': float(ratio), 'axis': axis, 'group': row['group']}
        for row in payload.get('groups') or []:
            if row.get('small_group') or row.get('demographic_unavailable'):
                continue
            ratio = row.get('calibration_ratio')
            if ratio is None:
                continue
            deviation = abs(1.0 - float(ratio))
            if worst_calibration is None or deviation > worst_calibration['deviation']:
                worst_calibration = {'ratio': float(ratio), 'deviation': deviation,
                                     'axis': axis, 'group': row['group']}
    return worst_di, worst_calibration


def probe_frame(X):
    """Re-shape a candidate's feature frame to the probe's fixed column contract.

    `pipeline.fairness.proxy_probe` fits the project's standard logistic
    pipeline, which expects exactly `MODEL_NUMERIC + CATEGORICAL_FEATURES`. A
    candidate that dropped or coarsened a feature no longer has that shape, and
    reimplementing the probe to fit would make its AUCs incomparable with the
    ones in the fairness report. Instead the missing information is removed
    rather than the column: a dropped numeric becomes a constant (zero variance,
    so the probe can learn nothing from it) and coarsened geography is supplied
    at its coarsened resolution. What the probe sees is exactly what the
    candidate model saw.
    """
    out = pd.DataFrame(index=X.index)
    for column in list(MODEL_NUMERIC) + list(CATEGORICAL_FEATURES):
        if column in X.columns:
            out[column] = X[column]
        elif column == GEOGRAPHY_COLUMN and REGION_COLUMN in X.columns:
            out[column] = X[REGION_COLUMN].astype(str)
        elif column in MODEL_NUMERIC:
            out[column] = 0.0
        else:
            out[column] = 'dropped'
    return out


def _proxy_summary(X_train, protected_train, X_holdout, protected_holdout, seed, subsample=None):
    """Worst probe AUC per prohibited basis, from the candidate's own feature set."""
    X_train, X_holdout = probe_frame(X_train), probe_frame(X_holdout)
    if subsample and len(X_train) > subsample:
        index = np.random.default_rng(seed).choice(len(X_train), subsample, replace=False)
        X_train = X_train.iloc[index]
        protected_train = protected_train.iloc[index]
    probe = proxy_probe(X_train, protected_train, X_holdout, protected_holdout, seed=seed)
    per_basis = {}
    for row in probe['results']:
        basis = AXIS_TO_BASIS.get(row['axis'])
        if basis is None:
            continue
        auc = float(row['probe_roc_auc'])
        if basis not in per_basis or auc > per_basis[basis]['probe_roc_auc']:
            per_basis[basis] = {'probe_roc_auc': round(auc, 6), 'group': row['group']}
    return per_basis


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------
def evaluate_candidate(candidate, parts, X, y, protected, base_params, seed=SEED,
                       n_estimators=1500, early_stopping_rounds=100, run_proxy_probe=True,
                       proxy_subsample=40000, threshold_rule='denial_f1',
                       legal_thresholds=None):
    """Fit one candidate and measure performance and disparity on the holdout."""
    frames = {name: apply_candidate(X[name], candidate) for name in X}
    score, fit_detail = fit_candidate(candidate, frames['train'], y['train'],
                                      frames['validation'], y['validation'], base_params,
                                      seed=seed, n_estimators=n_estimators,
                                      early_stopping_rounds=early_stopping_rounds)
    scores = {name: score(frames[name]) for name in frames}
    threshold, _ = M.select_threshold(y['validation'], scores['validation'], rule=threshold_rule)
    holdout = M.evaluate(y['holdout'], scores['holdout'], threshold)

    amplification = _amplification(parts['holdout'], scores['holdout'], threshold,
                                   thresholds=legal_thresholds)
    worst_di, worst_calibration = _fairness_summary(parts['holdout'], scores['holdout'], threshold)
    probe = (_proxy_summary(frames['train'], protected['train'], frames['holdout'],
                            protected['holdout'], seed, proxy_subsample)
             if run_proxy_probe else {})
    return {
        **candidate.to_dict(),
        'n_features': fit_detail['n_features'],
        'best_iteration': fit_detail['best_iteration'],
        'threshold': float(threshold),
        'auc_pr': holdout['auc_pr'],
        'roc_auc': holdout['roc_auc'],
        'denial_recall': holdout['denial_recall'],
        'denial_precision': holdout['denial_precision'],
        'brier_score': holdout['brier_score'],
        'age_amplification_ratio': amplification['ratio'],
        'age_amplification_group': amplification['group'],
        'age_data_gap': amplification['data_gap'],
        'age_model_gap': amplification['model_gap'],
        'worst_disparate_impact_ratio': worst_di['ratio'] if worst_di else None,
        'worst_disparate_impact_group': f'{worst_di["axis"]}/{worst_di["group"]}' if worst_di else None,
        'worst_calibration_ratio': worst_calibration['ratio'] if worst_calibration else None,
        'worst_calibration_deviation': worst_calibration['deviation'] if worst_calibration else None,
        'worst_calibration_group': (f'{worst_calibration["axis"]}/{worst_calibration["group"]}'
                                    if worst_calibration else None),
        'proxy_probe_auc': {k: v['probe_roc_auc'] for k, v in probe.items()},
        'max_proxy_probe_auc': max((v['probe_roc_auc'] for v in probe.values()), default=None),
    }


def _regression(row, reference, key, default=0.0):
    value, base = row.get(key), reference.get(key)
    return default if value is None or base is None else float(value - base)


def classify(rows, criteria=None):
    """Mark every row comparable / less discriminatory / LDA against the incumbent."""
    criteria = criteria or LdaCriteria()
    reference = next((r for r in rows if r['candidate'] == INCUMBENT), None)
    if reference is None:
        raise ValueError('the incumbent row is required as the comparison baseline')
    for row in rows:
        if row['candidate'] == INCUMBENT:
            row.update(auc_pr_delta=0.0, recall_delta=0.0, amplification_delta=0.0,
                       comparable=True, less_discriminatory=False, is_lda=False,
                       verdict='reference')
            continue
        auc_delta = _regression(row, reference, 'auc_pr')
        recall_delta = _regression(row, reference, 'denial_recall')
        amplification_delta = _regression(row, reference, 'age_amplification_ratio')
        di_delta = _regression(row, reference, 'worst_disparate_impact_ratio')
        calibration_delta = _regression(row, reference, 'worst_calibration_deviation')
        proxy_delta = _regression(row, reference, 'max_proxy_probe_auc')

        comparable = (auc_delta >= -criteria.max_auc_pr_loss
                      and recall_delta >= -criteria.max_recall_loss)
        improves = amplification_delta <= -criteria.min_amplification_gain
        no_regression = (di_delta >= -criteria.max_di_regression
                         and calibration_delta <= criteria.max_calibration_regression
                         and proxy_delta <= criteria.max_proxy_regression)
        less_discriminatory = bool(improves and no_regression)
        reasons = []
        if not comparable:
            reasons.append(f'performance loss too large (AUC-PR {auc_delta:+.4f}, '
                           f'recall {recall_delta:+.4f})')
        if not improves:
            reasons.append(f'age amplification not materially lower ({amplification_delta:+.3f})')
        if improves and not no_regression:
            reasons.append(f'cures age but regresses elsewhere (DI {di_delta:+.4f}, '
                           f'calibration {calibration_delta:+.4f}, proxy {proxy_delta:+.4f})')
        row.update(auc_pr_delta=auc_delta, recall_delta=recall_delta,
                   amplification_delta=amplification_delta,
                   disparate_impact_delta=di_delta, calibration_delta=calibration_delta,
                   proxy_delta=proxy_delta,
                   comparable=bool(comparable), less_discriminatory=less_discriminatory,
                   is_lda=bool(comparable and less_discriminatory),
                   verdict='less discriminatory alternative' if comparable and less_discriminatory
                   else '; '.join(reasons) or 'no material change')
    return rows


def frontier(rows):
    """Pareto-non-dominated rows on (holdout AUC-PR up, age amplification ratio down)."""
    scored = [r for r in rows if r['auc_pr'] is not None and r['age_amplification_ratio'] is not None]
    out = []
    for row in scored:
        dominated = any(other is not row
                        and other['auc_pr'] >= row['auc_pr']
                        and other['age_amplification_ratio'] <= row['age_amplification_ratio']
                        and (other['auc_pr'] > row['auc_pr']
                             or other['age_amplification_ratio'] < row['age_amplification_ratio'])
                        for other in scored)
        if not dominated:
            out.append(row['candidate'])
    return out


def verdict(rows, criteria=None):
    """The plain-language finding, computed from the table rather than asserted."""
    criteria = criteria or LdaCriteria()
    reference = next(r for r in rows if r['candidate'] == INCUMBENT)
    ldas = [r for r in rows if r.get('is_lda')]
    searched = len(rows) - 1
    head = (f'Searched {searched} legally permissible alternatives against the incumbent '
            f'(holdout AUC-PR {reference["auc_pr"]:.4f}, age amplification ratio '
            f'{_fmt(reference["age_amplification_ratio"])} on '
            f'{reference["age_amplification_group"] or "no group"}). ')
    if not ldas:
        comparable = [r for r in rows if r['candidate'] != INCUMBENT and r.get('comparable')]
        return (head + 'No candidate was both comparable on performance (AUC-PR within '
                f'{criteria.max_auc_pr_loss:.3f}, denial recall within {criteria.max_recall_loss:.3f}) '
                f'and materially less discriminatory on the flagged axis; {len(comparable)} matched '
                'performance but not disparity. On this search the business-necessity defence '
                'survives - which is evidence, not proof: the search covered feature removal, '
                'coarsening, capacity and monotonicity levers only, at fixed hyperparameters, on '
                'one cohort.')
    best = min(ldas, key=lambda r: (r['age_amplification_ratio'], -r['auc_pr']))
    names = ', '.join(r['candidate'] for r in ldas)
    return (head + f'{len(ldas)} of them qualify as less discriminatory alternatives: {names}. '
            f'The strongest is **{best["candidate"]}** ({best["lever"]}): holdout AUC-PR '
            f'{best["auc_pr"]:.4f} ({best["auc_pr_delta"]:+.4f}), denial recall '
            f'{best["denial_recall"]:.4f} ({best["recall_delta"]:+.4f}), age amplification ratio '
            f'{_fmt(best["age_amplification_ratio"])} ({best["amplification_delta"]:+.3f}), worst '
            f'disparate impact ratio {_fmt(best["worst_disparate_impact_ratio"])}. An alternative '
            'that is comparable on performance and strictly better on disparity defeats a '
            'business-necessity defence for the incumbent under the effects test; the incumbent '
            'should not be promoted over it without a written reason that survives that standard.')


def _fmt(value, digits=3):
    return 'n/a' if value is None else f'{value:.{digits}f}'


def _say(message):
    print(message, flush=True)


def search(parts, candidates=CANDIDATES, base_params=None, seed=SEED, n_estimators=1500,
           early_stopping_rounds=100, run_proxy_probe=True, proxy_subsample=40000,
           criteria=None, legal_thresholds=None, max_candidates=None, progress=None):
    """Run the whole frontier. `parts` is the output of `pipeline.cleaning.split`."""
    criteria = criteria or LdaCriteria()
    progress = progress if progress is not None else _say
    candidates = list(candidates)[:max_candidates] if max_candidates else list(candidates)
    if not any(c.name == INCUMBENT for c in candidates):
        raise ValueError('the incumbent candidate must be included as the baseline')

    X = {name: feature_frame(part) for name, part in parts.items()}
    y = {name: part[TARGET].to_numpy() for name, part in parts.items()}
    protected = {name: part[list(PROTECTED_COLUMNS)] for name, part in parts.items()}

    rows, failures = [], []
    for candidate in candidates:
        progress(f'[lda] {candidate.name}')
        try:
            rows.append(evaluate_candidate(candidate, parts, X, y, protected,
                                           base_params or {}, seed=seed,
                                           n_estimators=n_estimators,
                                           early_stopping_rounds=early_stopping_rounds,
                                           run_proxy_probe=run_proxy_probe,
                                           proxy_subsample=proxy_subsample,
                                           legal_thresholds=legal_thresholds))
        except Exception as error:                     # noqa: BLE001 - one bad lever is not fatal
            failures.append({'candidate': candidate.name, 'error': f'{type(error).__name__}: {error}'})
            progress(f'[lda] {candidate.name} FAILED: {type(error).__name__}: {error}')
    rows = classify(rows, criteria)
    on_frontier = frontier(rows)
    for row in rows:
        row['on_frontier'] = row['candidate'] in on_frontier
    return {
        'evaluated_at': datetime.now(timezone.utc).isoformat(),
        'holdout_year': HOLDOUT_YEAR,
        'holdout_rows': int(len(parts['holdout'])),
        'flagged_axis': {'axis': AGE_AXIS, 'basis': AXIS_TO_BASIS[AGE_AXIS],
                         'label': PROHIBITED_BASES[AXIS_TO_BASIS[AGE_AXIS]].label,
                         'citation': PROHIBITED_BASES[AXIS_TO_BASIS[AGE_AXIS]].citation},
        'criteria': criteria.to_dict(),
        'budget': {'candidates': len(candidates), 'n_estimators': n_estimators,
                   'early_stopping_rounds': early_stopping_rounds,
                   'proxy_probe': run_proxy_probe, 'proxy_subsample': proxy_subsample,
                   'hyperparameters': 'held fixed at the incumbent values across all candidates'},
        'candidates': rows,
        'frontier': on_frontier,
        'less_discriminatory_alternatives': [r['candidate'] for r in rows if r.get('is_lda')],
        'failures': failures,
        'verdict': verdict(rows, criteria),
        'permissible_levers_only': ('Every lever is a change to the model. No candidate uses a '
                                    'protected attribute as a feature, a weight, a threshold or a '
                                    'post-processing input; see pipeline.legal.ILLEGAL_REMEDIES.'),
        'limitations': ('One cohort, one holdout year, fixed hyperparameters and a bounded lever '
                        'set. Absence of an LDA in this table is evidence that one was looked '
                        'for, not proof that none exists. Public HMDA carries no credit score, so '
                        'no candidate here can be shown to capture the risk the incumbent uses '
                        'geography to approximate.'),
    }


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------
FRONTIER_COLUMNS = ['candidate', 'lever', 'n_features', 'auc_pr', 'auc_pr_delta', 'roc_auc',
                    'denial_recall', 'age_amplification_ratio', 'worst_disparate_impact_ratio',
                    'worst_calibration_ratio', 'max_proxy_probe_auc', 'on_frontier', 'is_lda',
                    'verdict']


def to_frame(result):
    return pd.DataFrame(result['candidates'])[FRONTIER_COLUMNS]


def render(result):
    frame = to_frame(result).copy()
    for column in ['auc_pr', 'auc_pr_delta', 'roc_auc', 'denial_recall',
                   'age_amplification_ratio', 'worst_disparate_impact_ratio',
                   'worst_calibration_ratio', 'max_proxy_probe_auc']:
        frame[column] = frame[column].map(lambda v: 'n/a' if pd.isna(v) else f'{v:.4f}')
    lines = [f'Less discriminatory alternative search - holdout {result["holdout_year"]}, '
             f'{result["holdout_rows"]} rows',
             f'Flagged axis: {result["flagged_axis"]["label"]} ({result["flagged_axis"]["citation"]})',
             '',
             frame.drop(columns=['verdict']).to_string(index=False),
             '',
             result['verdict'], '', result['limitations']]
    if result['failures']:
        lines += ['', 'Failed candidates: ' + '; '.join(f'{f["candidate"]} ({f["error"]})'
                                                        for f in result['failures'])]
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--splits-dir', default=None,
                   help='Pre-built train/validation/holdout parquet from jobs/build_clean_splits.py')
    p.add_argument('--max-train-rows', type=int, default=2_000_000,
                   help='Stratified cap on training rows per candidate; the holdout is never capped')
    p.add_argument('--data-dir', default=None, help='Directory holding hmda_<year>.parquet')
    p.add_argument('--output', default=None, help='Directory for lda_search.json / .csv / .txt')
    p.add_argument('--model-card', default=None,
                   help='model_card.json whose hyperparameters every candidate inherits')
    p.add_argument('--candidates', type=int, default=None, help='Cap the number of candidates')
    p.add_argument('--n-estimators', type=int, default=1500)
    p.add_argument('--early-stopping-rounds', type=int, default=100)
    p.add_argument('--no-proxy-probe', action='store_true',
                   help='Skip the per-candidate proxy probe; halves the runtime')
    p.add_argument('--proxy-subsample', type=int, default=40000)
    p.add_argument('--seed', type=int, default=SEED)
    return p


def main(argv=None):
    from pipeline.train import resolve_data_dir

    from pipeline.train import M_sample_index, load_splits

    args = parser().parse_args(argv)
    if args.splits_dir:
        parts, _ = load_splits(args.splits_dir)
        print(f'[lda] splits: {args.splits_dir} ('
              + ', '.join(f'{k} {len(v):,}' for k, v in parts.items()) + ')', flush=True)
    else:
        data_dir = resolve_data_dir(args.data_dir)
        print(f'[lda] cohort: {data_dir}', flush=True)
        frame, _ = clean_all(data_dir)
        parts = split(frame, TRAIN_YEARS, VALIDATION_YEAR, HOLDOUT_YEAR)

    # Ten candidates are fitted, so the training split is paid for ten times.
    # The search compares candidates against each other on the same rows, which
    # a stratified cap preserves; the holdout is never capped, so every reported
    # disparity figure is measured on the full cohort.
    if args.max_train_rows and len(parts['train']) > args.max_train_rows:
        index = M_sample_index(parts['train']['denied'].to_numpy(), args.max_train_rows, args.seed)
        parts = dict(parts, train=parts['train'].iloc[index].reset_index(drop=True))
        print(f'[lda] training capped to {len(parts["train"]):,} rows for the candidate search '
              f'(holdout left whole at {len(parts["holdout"]):,})', flush=True)
    base_params = {}
    if args.model_card:
        base_params = json.loads(Path(args.model_card).read_text()).get('hyperparameters', {}) or {}
        base_params.pop('n_estimators', None)
    result = search(parts, base_params=base_params, seed=args.seed,
                    n_estimators=args.n_estimators,
                    early_stopping_rounds=args.early_stopping_rounds,
                    run_proxy_probe=not args.no_proxy_probe,
                    proxy_subsample=args.proxy_subsample,
                    max_candidates=args.candidates)
    text = render(result)
    print(text, flush=True)
    if args.output:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'lda_search.json').write_text(json.dumps(result, indent=2, default=str))
        to_frame(result).to_csv(out / 'lda_search.csv', index=False)
        (out / 'lda_search.txt').write_text(text)
        print(f'[lda] written to {out}', flush=True)
    return result


if __name__ == '__main__':
    main()
