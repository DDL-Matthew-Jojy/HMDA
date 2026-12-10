"""Separate bias in the DATA from bias in the MODEL, and condition on confounders.

`pipeline.fairness` reports raw, unadjusted gaps. A raw gap answers "is the
outcome different across groups?", which is the first question a fair-lending
review asks and the last one it can answer from a rate table. This module adds
the three decompositions that a reviewer actually argues about:

1. **Data bias vs model bias.** The historical denial-rate gap is a property of
   the lending decisions already in the HMDA record. The predicted denial-rate
   gap is a property of our model. They are different objects and conflating
   them is the most common error in a fairness write-up.
2. **Amplification vs attenuation.** Given that the data carries a gap, does the
   model widen it or narrow it? `model_gap - data_gap` and `model_gap /
   data_gap` make that explicit and signed.
3. **Confounder adjustment.** How much of the raw gap survives after
   conditioning on the legitimate underwriting factors we can actually observe
   (debt-to-income band, loan-to-value band, income quintile)? Direct
   standardisation to the reference group's stratum mix, plus a residual
   regression that asks whether the model errs by group *after* those factors.

What none of it proves is stated in `DOES_NOT_PROVE` and repeated on every
output block, because the omission is structural: public HMDA has no credit
score, no assets, no reserves, no employment history and no application-time
LTV. Adjusting for what we can see does not rule out what we cannot, so a
surviving gap is a prompt for a file review, never a finding of discrimination.
"""
import numpy as np
import pandas as pd

from pipeline.config import PROTECTED_COLUMNS
from pipeline.fairness import MIN_DENIALS, MIN_GROUP, _is_unavailable

try:  # statsmodels is in the project environment; the numpy path keeps this importable without it.
    import statsmodels.api as _sm
    from statsmodels import __version__ as _sm_version
    HAS_STATSMODELS = True
except ImportError:  # pragma: no cover - exercised only on a stripped environment
    _sm = None
    _sm_version = None
    HAS_STATSMODELS = False

# Legitimate underwriting factors available in the leakage-free feature set.
# Credit score, assets, reserves and employment history are NOT in public HMDA,
# which is the whole reason the adjustment below is partial.
DEFAULT_FACTORS = ('dti_band', 'ltv_band', 'income_band')

LTV_EDGES = [-np.inf, 80.0, 90.0, 95.0, 100.0, np.inf]
LTV_LABELS = ['LTV <=80', 'LTV 80-90', 'LTV 90-95', 'LTV 95-100', 'LTV >100']
INCOME_QUANTILES = 5

MIN_CELL = 25            # minimum rows per group per stratum before a cell is used
MAX_STRATA_DETAIL = 15   # strata listed per group in the within-stratum table
LOW_COVERAGE = 0.60      # reference-weight coverage below which the standardised gap is fragile

SPARSITY_NOTE = (
    'Direct standardisation on the full cross of the legitimate factors drops strata where either '
    'group has fewer than min_cell rows, so a small group can lose most of its mass and the '
    'standardised gap then describes only the covered strata. `reference_coverage` states how much '
    'of the reference distribution survived; below '
    f'{LOW_COVERAGE:.0%} the estimate is flagged and should not be quoted on its own. '
    '`regression_adjusted` answers the same question on the full sample with a linear probability '
    'model (group dummies + factor dummies, HC1 robust errors), which cannot drop cells but imposes '
    'additivity instead. Quote the two together: agreement is reassuring, divergence means the '
    'adjustment is doing work the data cannot support.'
)

DOES_NOT_PROVE = (
    'This decomposition does NOT establish discrimination, and a gap that survives adjustment is '
    'not evidence of it. Public HMDA carries no credit score, no assets or reserves, no employment '
    'history and no application-time LTV, so the legitimate factors conditioned on here are a '
    'strict subset of what an underwriter saw. Unobserved confounding is therefore not ruled out: '
    'a surviving gap is consistent with residual risk differences we cannot observe, with omitted '
    'variable bias, and with lender-level composition effects, as well as with disparate impact. '
    'The adjustment also runs in the other direction - conditioning on a factor that is itself '
    'shaped by historical discrimination (income, geography) can absorb real disparity and '
    'understate it. Treat every number here as a screen that decides where to look next, not as a '
    'conclusion.'
)

DATA_VS_MODEL_NOTE = (
    'data_* quantities come from action_taken in the HMDA record and describe decisions made by the '
    'reporting institutions, not by this model. model_* quantities come from the classifier at the '
    'stated threshold. A model that merely reproduces the historical gap still inherits it; '
    'amplification is additional disparity the model contributes on top of the record.'
)


# ---------------------------------------------------------------------------
# Stratum construction
# ---------------------------------------------------------------------------
def ltv_band(frame):
    """Regulatory-ish LTV buckets. Fixed edges, because 80/90/95/100 are the
    points at which mortgage insurance and programme eligibility actually change."""
    ltv = pd.to_numeric(frame['ltv'], errors='coerce')
    band = pd.cut(ltv, bins=LTV_EDGES, labels=LTV_LABELS, right=True).astype(object)
    return pd.Series(band, index=frame.index).fillna('LTV Missing').astype(str)


def income_band(frame, quantiles=INCOME_QUANTILES):
    """Income quintiles cut once over the whole cohort, so every group is scored
    against the same edges rather than its own distribution."""
    income = pd.to_numeric(frame['income_thousands'], errors='coerce')
    try:
        band = pd.qcut(income, quantiles, labels=[f'income Q{i + 1}' for i in range(quantiles)],
                       duplicates='drop').astype(object)
    except ValueError:  # too few distinct values to cut
        band = pd.Series(np.nan, index=frame.index, dtype=object)
    return pd.Series(band, index=frame.index).fillna('income Missing').astype(str)


def stratum_frame(frame, factors=DEFAULT_FACTORS):
    """Build the legitimate-factor columns. `dti_band` already exists from cleaning."""
    built = {}
    for factor in factors:
        if factor == 'ltv_band':
            built[factor] = ltv_band(frame)
        elif factor == 'income_band':
            built[factor] = income_band(frame)
        elif factor in frame:
            built[factor] = frame[factor].astype(str)
        else:
            raise ValueError(f'Cannot build stratum factor {factor!r}: not in the frame and not derivable')
    return pd.DataFrame(built, index=frame.index)


def _stratum_key(strata, factors):
    key = strata[list(factors)[0]].astype(str)
    for factor in list(factors)[1:]:
        key = key + ' | ' + strata[factor].astype(str)
    return key


# ---------------------------------------------------------------------------
# Direct standardisation
# ---------------------------------------------------------------------------
def _standardise(stratum, outcome, group_mask, reference_mask, min_cell):
    """Direct standardisation of `outcome` to the REFERENCE group's stratum mix.

    Both groups are re-weighted to the reference distribution over the strata
    where both have at least `min_cell` observations, so the resulting gap is a
    within-stratum comparison rather than a comparison of two different mixes of
    applications. Coverage is reported because dropping thin cells changes which
    population the answer is about.
    """
    data = pd.DataFrame({'stratum': np.asarray(stratum), 'y': np.asarray(outcome, dtype=float)})
    reference = data.loc[np.asarray(reference_mask)]
    group = data.loc[np.asarray(group_mask)]
    if reference.empty or group.empty:
        return None

    reference_cells = reference.groupby('stratum', observed=True)['y'].agg(['size', 'mean'])
    group_cells = group.groupby('stratum', observed=True)['y'].agg(['size', 'mean'])
    common = reference_cells.index.intersection(group_cells.index)
    common = [s for s in common
              if reference_cells.loc[s, 'size'] >= min_cell and group_cells.loc[s, 'size'] >= min_cell]
    raw_gap = float(group['y'].mean() - reference['y'].mean())
    if not common:
        return {'raw_gap': raw_gap, 'standardised_gap': None, 'strata_used': 0,
                'strata_total': int(len(reference_cells.index.union(group_cells.index))),
                'reason': f'no stratum has at least {min_cell} rows in both groups'}

    weights = reference_cells.loc[common, 'size'].astype(float)
    weights = weights / weights.sum()
    standardised_group = float((weights * group_cells.loc[common, 'mean']).sum())
    standardised_reference = float((weights * reference_cells.loc[common, 'mean']).sum())
    standardised_gap = standardised_group - standardised_reference

    covered = data['stratum'].isin(common)
    restricted_group = group.loc[covered.loc[group.index], 'y']
    restricted_reference = reference.loc[covered.loc[reference.index], 'y']

    out = {
        'raw_gap': raw_gap,
        'raw_gap_on_common_strata': float(restricted_group.mean() - restricted_reference.mean()),
        'standardised_group_rate': standardised_group,
        'standardised_reference_rate': standardised_reference,
        'standardised_gap': standardised_gap,
        'strata_used': len(common),
        'strata_total': int(len(reference_cells.index.union(group_cells.index))),
        'reference_coverage': float(reference_cells.loc[common, 'size'].sum() / reference_cells['size'].sum()),
        'group_coverage': float(group_cells.loc[common, 'size'].sum() / group_cells['size'].sum()),
    }
    if raw_gap:
        out['share_of_raw_gap_remaining'] = float(standardised_gap / raw_gap)
        out['share_of_raw_gap_explained_by_factors'] = float(1 - standardised_gap / raw_gap)
    else:
        out['share_of_raw_gap_remaining'] = None
        out['share_of_raw_gap_explained_by_factors'] = None

    detail = pd.DataFrame({
        'stratum': common,
        'weight': weights.to_numpy(),
        'n_reference': reference_cells.loc[common, 'size'].to_numpy(),
        'n_group': group_cells.loc[common, 'size'].to_numpy(),
        'reference_rate': reference_cells.loc[common, 'mean'].to_numpy(),
        'group_rate': group_cells.loc[common, 'mean'].to_numpy(),
    })
    detail['within_stratum_gap'] = detail['group_rate'] - detail['reference_rate']
    detail = detail.sort_values('weight', ascending=False)
    out['within_stratum'] = detail.head(MAX_STRATA_DETAIL).to_dict(orient='records')
    out['within_stratum_truncated'] = bool(len(detail) > MAX_STRATA_DETAIL)
    out['widest_within_stratum_gap'] = float(detail['within_stratum_gap'].abs().max())
    out['low_coverage'] = bool(out['reference_coverage'] < LOW_COVERAGE)
    return out


def regression_adjusted_gaps(labels, outcome, strata, reference_group, groups,
                             factors=DEFAULT_FACTORS):
    """Confounder-adjusted group gaps on the FULL sample, via a linear probability model.

    Direct standardisation is non-parametric but throws away thin strata, which
    for a 2,000-row group against a 3-way factor cross can be most of its mass.
    This fits `outcome ~ group dummies + factor dummies` instead: the group
    coefficient is the adjusted gap in rate units under an additivity
    assumption, it uses every row, and it carries a standard error. Report it
    next to the standardised gap, never instead of it.
    """
    labels = pd.Series(labels).astype(str).reset_index(drop=True)
    strata = strata.reset_index(drop=True)
    outcome = np.asarray(outcome, dtype=float)

    keep = labels.isin(list(groups)).to_numpy()
    if keep.sum() < 50 or labels[keep].nunique() < 2:
        return {'available': False, 'reason': 'not enough eligible groups or rows to fit',
                'does_not_prove': DOES_NOT_PROVE}
    kept_labels = labels[keep].reset_index(drop=True)
    kept_strata = strata.loc[keep].reset_index(drop=True)
    kept_outcome = outcome[keep]

    adjusted, engine = _fit_ols(kept_outcome, _design_matrix(kept_labels, kept_strata,
                                                             reference_group, groups, factors)[0])
    unadjusted, _ = _fit_ols(kept_outcome, _design_matrix(kept_labels, kept_strata,
                                                          reference_group, groups, factors=())[0])
    rows = []
    for group in groups:
        if group == reference_group:
            continue
        term = f'group[{group}]'
        raw_gap = unadjusted[term]['coefficient']
        rows.append({'group': group, 'n': int(kept_labels.eq(group).sum()),
                     'raw_gap': raw_gap,
                     'adjusted_gap': adjusted[term]['coefficient'],
                     'std_error': adjusted[term]['std_error'],
                     'p_value': adjusted[term]['p_value'],
                     'ci95_low': adjusted[term]['ci95_low'],
                     'ci95_high': adjusted[term]['ci95_high'],
                     'share_of_raw_gap_remaining': (float(adjusted[term]['coefficient'] / raw_gap)
                                                    if raw_gap else None)})
    return {'available': True, 'engine': engine, 'controls': list(factors),
            'reference_group': reference_group, 'n': int(keep.sum()),
            'method': ('linear probability model on the full sample; the group coefficient is the '
                       'adjusted gap in rate units, HC1 robust standard errors'),
            'groups': sorted(rows, key=lambda r: -abs(r['adjusted_gap'])),
            'does_not_prove': DOES_NOT_PROVE}


# ---------------------------------------------------------------------------
# Residual disparity regression
# ---------------------------------------------------------------------------
def _design_matrix(labels, strata, reference_group, groups, factors):
    """Intercept + group dummies (reference omitted) + factor dummies (modal level omitted)."""
    columns = {'intercept': np.ones(len(labels))}
    group_terms = []
    for group in groups:
        if group == reference_group:
            continue
        name = f'group[{group}]'
        columns[name] = labels.eq(group).astype(float).to_numpy()
        group_terms.append(name)
    for factor in factors:
        values = strata[factor].astype(str)
        baseline = values.value_counts().idxmax()
        for level in sorted(values.unique()):
            if level == baseline:
                continue
            columns[f'{factor}[{level}]'] = values.eq(level).astype(float).to_numpy()
    return pd.DataFrame(columns), group_terms


def _fit_ols(y, design):
    """Heteroskedasticity-robust OLS. statsmodels where available, numpy otherwise."""
    from scipy.stats import norm

    names = list(design.columns)
    X = design.to_numpy(dtype=float)
    y = np.asarray(y, dtype=float)
    if HAS_STATSMODELS:
        fit = _sm.OLS(y, X).fit(cov_type='HC1')
        coefficients, errors = np.asarray(fit.params), np.asarray(fit.bse)
        engine = f'statsmodels OLS, HC1 robust covariance (statsmodels {_sm_version})'
    else:  # pragma: no cover - fallback path
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        residual = y - X @ beta
        xtx_inverse = np.linalg.pinv(X.T @ X)
        meat = X.T @ (X * (residual ** 2)[:, None])
        n, k = X.shape
        covariance = xtx_inverse @ meat @ xtx_inverse * (n / max(n - k, 1))
        coefficients, errors = beta, np.sqrt(np.diag(covariance))
        engine = 'numpy least squares, HC1 sandwich covariance'

    terms = {}
    for name, coefficient, error in zip(names, coefficients, errors):
        z = float(coefficient / error) if error else None
        terms[name] = {'coefficient': float(coefficient), 'std_error': float(error),
                       'z': z, 'p_value': float(2 * norm.sf(abs(z))) if z is not None else None,
                       'ci95_low': float(coefficient - 1.96 * error) if error else None,
                       'ci95_high': float(coefficient + 1.96 * error) if error else None}
    return terms, engine


def residual_disparity(labels, y_true, score, strata, reference_group, groups,
                       factors=DEFAULT_FACTORS):
    """Regress (y_true - predicted probability) on group membership and the factors.

    The residual is the part of the outcome the model failed to predict. If the
    model were equally well specified for every group, group membership would
    carry no information about it once legitimate risk factors are held fixed.
    A positive coefficient means the model UNDER-predicts denial risk for that
    group - actual denials exceed predicted probability - which is a model
    quality defect, not a concession to the group: under-prediction is exactly
    what hides adverse outcomes from a threshold-based monitor.
    """
    labels = pd.Series(labels).astype(str).reset_index(drop=True)
    strata = strata.reset_index(drop=True)
    y_true = np.asarray(y_true, dtype=float)
    score = np.asarray(score, dtype=float)

    keep = labels.isin(list(groups)).to_numpy()
    if keep.sum() < 50 or labels[keep].nunique() < 2:
        return {'available': False, 'reason': 'not enough eligible groups or rows to fit',
                'does_not_prove': DOES_NOT_PROVE}
    residual = y_true[keep] - score[keep]

    adjusted_design, group_terms = _design_matrix(labels[keep].reset_index(drop=True),
                                                  strata.loc[keep].reset_index(drop=True),
                                                  reference_group, groups, factors)
    unadjusted_design, _ = _design_matrix(labels[keep].reset_index(drop=True),
                                          strata.loc[keep].reset_index(drop=True),
                                          reference_group, groups, factors=())
    adjusted, engine = _fit_ols(residual, adjusted_design)
    unadjusted, _ = _fit_ols(residual, unadjusted_design)

    rows = []
    for term in group_terms:
        group = term[len('group['):-1]
        rows.append({'group': group,
                     'n': int(labels[keep].eq(group).sum()),
                     'unadjusted_coefficient': unadjusted[term]['coefficient'],
                     'unadjusted_std_error': unadjusted[term]['std_error'],
                     'unadjusted_p_value': unadjusted[term]['p_value'],
                     'adjusted_coefficient': adjusted[term]['coefficient'],
                     'adjusted_std_error': adjusted[term]['std_error'],
                     'adjusted_z': adjusted[term]['z'],
                     'adjusted_p_value': adjusted[term]['p_value'],
                     'adjusted_ci95_low': adjusted[term]['ci95_low'],
                     'adjusted_ci95_high': adjusted[term]['ci95_high'],
                     'direction': ('model under-predicts denial risk for this group'
                                   if adjusted[term]['coefficient'] > 0 else
                                   'model over-predicts denial risk for this group')})
    return {
        'available': True,
        'engine': engine,
        'outcome': 'residual = actual denial (0/1) minus predicted denial probability',
        'reference_group': reference_group,
        'controls': list(factors),
        'n': int(keep.sum()),
        'mean_residual': float(residual.mean()),
        'intercept': adjusted['intercept'],
        'groups': sorted(rows, key=lambda r: -abs(r['adjusted_coefficient'])),
        'interpretation': ('coefficient = mean residual of the group minus the reference group, in '
                           'denial-probability units, holding the legitimate factors fixed. Positive '
                           'means the model under-predicts denial risk for that group after '
                           'accounting for observable risk.'),
        'does_not_prove': DOES_NOT_PROVE,
    }


# ---------------------------------------------------------------------------
# Top-level decomposition
# ---------------------------------------------------------------------------
def _eligible_groups(labels, y_true, min_group, min_denials):
    counts = labels.value_counts()
    eligible = []
    for group, n in counts.items():
        if _is_unavailable(group) or n < min_group:
            continue
        if int(y_true[labels.eq(group).to_numpy()].sum()) < min_denials:
            continue
        eligible.append(group)
    return sorted(eligible, key=lambda g: -counts[g])


def decompose(frame, score, threshold, axis='derived_race', reference_group=None,
              factors=DEFAULT_FACTORS, min_group=MIN_GROUP, min_denials=MIN_DENIALS,
              min_cell=MIN_CELL, run_residual_regression=True):
    """Data bias vs model bias vs confounder-adjusted bias for one protected axis."""
    if axis not in frame:
        return {'axis': axis, 'unavailable': True, 'reason': f'{axis} is not in the scored cohort'}

    labels = frame[axis].astype(str).reset_index(drop=True)
    y_true = np.asarray(frame['denied'], dtype=int)
    score = np.asarray(score, dtype=float)
    flagged = (score >= threshold).astype(int)
    strata = stratum_frame(frame, factors).reset_index(drop=True)

    groups = _eligible_groups(labels, y_true, min_group, min_denials)
    if reference_group is None:
        reference_group = groups[0] if groups else None
    if reference_group is None or reference_group not in groups:
        return {'axis': axis, 'unavailable': True,
                'reason': 'no group has enough support to act as a reference',
                'does_not_prove': DOES_NOT_PROVE}

    reference_mask = labels.eq(reference_group).to_numpy()
    reference_data_rate = float(y_true[reference_mask].mean())
    reference_model_rate = float(flagged[reference_mask].mean())

    rows = []
    for group in groups:
        if group == reference_group:
            continue
        mask = labels.eq(group).to_numpy()
        data_rate = float(y_true[mask].mean())
        model_rate = float(flagged[mask].mean())
        data_gap = data_rate - reference_data_rate
        model_gap = model_rate - reference_model_rate
        rows.append({
            'group': group,
            'n': int(mask.sum()),
            'data_denial_rate': data_rate,
            'model_denial_rate': model_rate,
            'reference_data_denial_rate': reference_data_rate,
            'reference_model_denial_rate': reference_model_rate,
            'mean_denial_score': float(score[mask].mean()),
            'data_gap': data_gap,
            'model_gap': model_gap,
            'amplification': model_gap - data_gap,
            'amplification_ratio': float(model_gap / data_gap) if data_gap else None,
            'effect': _amplification_label(data_gap, model_gap),
        })

    report = {
        'axis': axis,
        'axis_label': PROTECTED_COLUMNS.get(axis, axis),
        'threshold': float(threshold),
        'n': int(len(labels)),
        'reference_group': reference_group,
        'reference_rule': 'largest group with an available label and sufficient support, unless overridden',
        'eligible_groups': groups,
        'legitimate_factors': list(factors),
        'min_cell': min_cell,
        'data_vs_model': sorted(rows, key=lambda r: -r['data_gap']),
        'data_vs_model_note': DATA_VS_MODEL_NOTE,
        'does_not_prove': DOES_NOT_PROVE,
    }

    # --- confounder adjustment -------------------------------------------
    conditional = {}
    factor_sets = [(factor, (factor,)) for factor in factors]
    if len(factors) > 1:
        factor_sets.append(('all_factors', tuple(factors)))
    for name, subset in factor_sets:
        key = _stratum_key(strata, subset).to_numpy()
        entry = {'factors': list(subset), 'groups': {}}
        for group in groups:
            if group == reference_group:
                continue
            mask = labels.eq(group).to_numpy()
            data_adjusted = _standardise(key, y_true, mask, reference_mask, min_cell)
            model_adjusted = _standardise(key, flagged, mask, reference_mask, min_cell)
            entry['groups'][group] = {'data': data_adjusted, 'model': model_adjusted}
        entry['n_strata'] = int(pd.Series(key).nunique())
        entry['method'] = ('direct standardisation to the reference group\'s stratum distribution, '
                           f'over strata with at least {min_cell} rows in both groups')
        entry['does_not_prove'] = DOES_NOT_PROVE
        conditional[name] = entry
    report['conditional'] = conditional
    report['sparsity_note'] = SPARSITY_NOTE

    # Full-sample counterpart to the standardised gaps; see SPARSITY_NOTE.
    report['regression_adjusted'] = {
        'data': regression_adjusted_gaps(labels, y_true, strata, reference_group, groups, factors),
        'model': regression_adjusted_gaps(labels, flagged, strata, reference_group, groups, factors),
    }

    if run_residual_regression:
        report['residual_disparity'] = residual_disparity(labels, y_true, score, strata,
                                                          reference_group, groups, factors)
    return report


def _amplification_label(data_gap, model_gap):
    """Signed verdict on what the model did to the gap already in the data."""
    if data_gap == 0:
        return 'no data gap to amplify' if model_gap == 0 else 'model introduces a gap absent from the data'
    if np.sign(model_gap) != np.sign(data_gap):
        return 'model reverses the direction of the data gap'
    if abs(model_gap) > abs(data_gap):
        return 'model amplifies the data gap'
    return 'model attenuates the data gap'


def build_report(frame, score, threshold, axes=None, factors=DEFAULT_FACTORS,
                 min_cell=MIN_CELL, run_residual_regression=True):
    """Decomposition across every protected axis. Integration hook for train.py."""
    axes = list(axes) if axes is not None else list(PROTECTED_COLUMNS)
    return {
        'threshold': float(threshold),
        'cohort_rows': int(len(frame)),
        'cohort_denial_rate': float(np.asarray(frame['denied'], dtype=float).mean()),
        'legitimate_factors': list(factors),
        'factor_note': ('dti_band comes from HMDA as reported; ltv_band uses fixed 80/90/95/100 '
                        'edges because that is where mortgage insurance and programme eligibility '
                        'change; income_band is a cohort-wide quintile cut so every group faces the '
                        'same edges. These are the legitimate underwriting factors we can observe - '
                        'not the ones an underwriter actually saw.'),
        'axes': {axis: decompose(frame, score, threshold, axis=axis, factors=factors,
                                 min_cell=min_cell,
                                 run_residual_regression=run_residual_regression)
                 for axis in axes},
        'does_not_prove': DOES_NOT_PROVE,
        'data_vs_model_note': DATA_VS_MODEL_NOTE,
    }


# ---------------------------------------------------------------------------
# Flattening helpers
# ---------------------------------------------------------------------------
def to_frame(report, axis='derived_race'):
    """Data-vs-model gaps for one axis as a CSV-friendly table."""
    entry = report['axes'].get(axis, {}) if 'axes' in report else report
    return pd.DataFrame(entry.get('data_vs_model', []))


def conditional_frame(report, axis='derived_race', side='data'):
    """Raw vs standardised gaps per group per factor set, one row each."""
    entry = report['axes'].get(axis, {}) if 'axes' in report else report
    rows = []
    for name, block in entry.get('conditional', {}).items():
        for group, sides in block['groups'].items():
            result = sides.get(side)
            if not result:
                continue
            rows.append({'axis': entry.get('axis', axis), 'factor_set': name, 'side': side,
                         'group': group, 'raw_gap': result['raw_gap'],
                         'standardised_gap': result.get('standardised_gap'),
                         'share_of_raw_gap_remaining': result.get('share_of_raw_gap_remaining'),
                         'strata_used': result.get('strata_used'),
                         'reference_coverage': result.get('reference_coverage'),
                         'group_coverage': result.get('group_coverage')})
    return pd.DataFrame(rows)


def regression_frame(report, axis='derived_race', side='data'):
    """Full-sample regression-adjusted gaps for one axis as a table."""
    entry = report['axes'].get(axis, {}) if 'axes' in report else report
    block = entry.get('regression_adjusted', {}).get(side, {})
    if not block.get('available'):
        return pd.DataFrame()
    return pd.DataFrame([{'axis': entry.get('axis', axis), 'side': side, **row}
                         for row in block['groups']])


def residual_frame(report, axis='derived_race'):
    entry = report['axes'].get(axis, {}) if 'axes' in report else report
    residual = entry.get('residual_disparity', {})
    return pd.DataFrame(residual.get('groups', [])) if residual.get('available') else pd.DataFrame()


def headline(report, axis='derived_race'):
    """One sentence a reviewer can paste into the write-up."""
    entry = report['axes'].get(axis, {}) if 'axes' in report else report
    rows = entry.get('data_vs_model') or []
    if not rows:
        return 'No group on this axis has enough support for a decomposition.'
    worst = max(rows, key=lambda r: abs(r['data_gap']))
    standardised = (entry.get('conditional', {}).get('all_factors', {})
                    .get('groups', {}).get(worst['group'], {}).get('data') or {})
    regression = next((r for r in entry.get('regression_adjusted', {}).get('data', {}).get('groups', [])
                       if r['group'] == worst['group']), {})
    parts = []
    remaining = standardised.get('share_of_raw_gap_remaining')
    if remaining is not None:
        flag = ' (low stratum coverage)' if standardised.get('low_coverage') else ''
        parts.append(f'standardisation on {", ".join(entry["legitimate_factors"])} leaves '
                     f'{remaining:.0%} of the raw gap{flag}')
    if regression.get('share_of_raw_gap_remaining') is not None:
        parts.append(f'the full-sample regression-adjusted gap is '
                     f'{regression["adjusted_gap"]:+.4f} ({regression["share_of_raw_gap_remaining"]:.0%} '
                     f'of raw, p={regression["p_value"]:.2g})')
    tail = ('; ' + '; '.join(parts)) if parts else '; no confounder adjustment was possible at this support level'
    return (f"{worst['group']} vs {entry['reference_group']}: data denial-rate gap "
            f"{worst['data_gap']:+.4f}, model gap {worst['model_gap']:+.4f} "
            f"({worst['effect']}){tail}. {DOES_NOT_PROVE.split('.')[0]}.")
