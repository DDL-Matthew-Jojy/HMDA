"""Demographic performance breakdown and bias diagnostics.

v1 reported approval rates and denial recall for `derived_race` only. This module
widens that in four directions, because a single-axis rate table hides most of
what a fair-lending review looks for:

* four axes (race, ethnicity, sex and applicant age) instead of one;
* intersections (race x sex, race x ethnicity, age x race), where disparities are
  usually larger than on either axis alone;
* error-side measures - equal opportunity, equalised odds, predictive parity,
  treatment equality, per-group AUC and per-group calibration - not just
  selection rates;
* a proxy probe that asks how well the model's own features predict the protected
  attribute, which is the mechanism by which a demographics-free model can still
  discriminate.

Everything here is descriptive and unadjusted. It is not a legal finding.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pipeline.config import PROTECTED_COLUMNS, SEED
from pipeline.metrics import at_threshold, threshold_free

AXES = list(PROTECTED_COLUMNS)
INTERSECTIONS = [('derived_race', 'derived_sex'),
                 ('derived_race', 'derived_ethnicity'),
                 ('applicant_age', 'derived_race')]

UNAVAILABLE_LABELS = {'Missing', 'Race Not Available', 'Ethnicity Not Available',
                      'Sex Not Available', 'Age Not Available', 'Free Form Text Only', ''}

MIN_GROUP = 100
MIN_DENIALS = 30
MIN_INTERSECTION = 150

LIMITATIONS = (
    'Unadjusted descriptive statistics on a sampled public cohort. Differences here are not '
    'evidence of discrimination: they do not control for credit characteristics unavailable in '
    'public HMDA data, the sample is not nationally representative, and no multiple-comparison '
    'correction is applied to the reported p-values. Groups below the stated support thresholds '
    'are flagged and excluded from gap summaries rather than silently dropped.'
)


def _is_unavailable(label):
    return str(label) in UNAVAILABLE_LABELS


def _two_proportion_p(count_a, n_a, count_b, n_b):
    """Two-sided z-test for a difference in two independent proportions."""
    if min(n_a, n_b) == 0:
        return None
    pooled = (count_a + count_b) / (n_a + n_b)
    variance = pooled * (1 - pooled) * (1 / n_a + 1 / n_b)
    if variance <= 0:
        return None
    from scipy.stats import norm
    z = (count_a / n_a - count_b / n_b) / np.sqrt(variance)
    return float(2 * norm.sf(abs(z)))


def _group_row(label, y_true, score, threshold):
    point = at_threshold(y_true, score, threshold)
    denials = int(y_true.sum())
    both_classes = 0 < denials < len(y_true)
    free = threshold_free(y_true, score) if both_classes else {}
    predicted_denial_rate = point['predicted_denial_rate']
    (tn, fp), (fn, tp) = point['confusion_matrix']
    return {
        'group': label,
        'n': int(len(y_true)),
        'actual_denials': denials,
        'actual_denial_rate': float(y_true.mean()),
        'actual_approval_rate': float(1 - y_true.mean()),
        'predicted_denial_rate': predicted_denial_rate,
        'predicted_approval_rate': float(1 - predicted_denial_rate),
        'mean_denial_score': float(np.mean(score)),
        'denial_recall': point['denial_recall'],
        'denial_precision': point['denial_precision'],
        'denial_f1': point['denial_f1'],
        'false_positive_rate': point['false_positive_rate'],
        'false_negative_rate': point['false_negative_rate'],
        'balanced_accuracy': point['balanced_accuracy'] if both_classes else None,
        'roc_auc': free.get('roc_auc'),
        'auc_pr': free.get('auc_pr'),
        'calibration_mean_predicted': float(np.mean(score)),
        'calibration_observed': float(y_true.mean()),
        'calibration_ratio': float(np.mean(score) / y_true.mean()) if y_true.mean() > 0 else None,
        'treatment_equality_fp_over_fn': float(fp / fn) if fn else None,
        'confusion_matrix': point['confusion_matrix'],
        'demographic_unavailable': _is_unavailable(label),
        'small_group': len(y_true) < MIN_GROUP or denials < MIN_DENIALS,
    }


def _reference(rows):
    """Largest group with usable support and an available label."""
    eligible = [r for r in rows if not r['small_group'] and not r['demographic_unavailable']]
    return max(eligible, key=lambda r: r['n']) if eligible else None


def _comparisons(rows, reference, counts):
    """Gap and ratio measures for every eligible group against the reference."""
    out = []
    for row in rows:
        if row['group'] == reference['group']:
            continue
        if row['small_group'] or row['demographic_unavailable']:
            continue
        ratio = (row['predicted_approval_rate'] / reference['predicted_approval_rate']
                 if reference['predicted_approval_rate'] else None)
        tpr_gap = _difference(row['denial_recall'], reference['denial_recall'])
        fpr_gap = _difference(row['false_positive_rate'], reference['false_positive_rate'])
        out.append({
            'group': row['group'],
            'n': row['n'],
            'adverse_impact_ratio': ratio,
            'four_fifths_flag': bool(ratio is not None and ratio < 0.8),
            'statistical_parity_difference': _difference(row['predicted_denial_rate'],
                                                         reference['predicted_denial_rate']),
            'historical_denial_rate_difference': _difference(row['actual_denial_rate'],
                                                             reference['actual_denial_rate']),
            'equal_opportunity_difference': tpr_gap,
            'false_positive_rate_difference': fpr_gap,
            'equalised_odds_max_difference': (max(abs(tpr_gap), abs(fpr_gap))
                                              if tpr_gap is not None and fpr_gap is not None else None),
            'predictive_parity_difference': _difference(row['denial_precision'], reference['denial_precision']),
            'calibration_ratio_difference': _difference(row['calibration_ratio'], reference['calibration_ratio']),
            'roc_auc_difference': _difference(row['roc_auc'], reference['roc_auc']),
            'mean_score_difference': _difference(row['mean_denial_score'], reference['mean_denial_score']),
            'predicted_denial_rate_p_value': _two_proportion_p(
                counts[row['group']]['predicted_denials'], row['n'],
                counts[reference['group']]['predicted_denials'], reference['n']),
        })
    return sorted(out, key=lambda r: (r['adverse_impact_ratio'] is None, r['adverse_impact_ratio']))


def _difference(a, b):
    return float(a - b) if a is not None and b is not None else None


def _axis_report(labels, y_true, score, threshold, axis_name, min_group, bootstrap, seed):
    labels = pd.Series(labels).astype(str).reset_index(drop=True)
    y_true = pd.Series(np.asarray(y_true, dtype=int)).reset_index(drop=True)
    score = np.asarray(score, dtype=float)

    rows, counts = [], {}
    for group in sorted(labels.unique()):
        mask = labels.eq(group).to_numpy()
        if mask.sum() == 0:
            continue
        row = _group_row(group, y_true.to_numpy()[mask], score[mask], threshold)
        if mask.sum() < min_group:
            row['small_group'] = True
        rows.append(row)
        counts[group] = {'predicted_denials': int((score[mask] >= threshold).sum())}

    rows.sort(key=lambda r: -r['n'])
    reference = _reference(rows)
    report = {'axis': axis_name, 'groups': rows, 'limitations': LIMITATIONS,
              'support_thresholds': {'min_records': min_group, 'min_denials': MIN_DENIALS},
              'reference_group': reference['group'] if reference else None,
              'reference_rule': 'largest group with available label and sufficient support'}
    if reference is None:
        report['comparisons'] = []
        report['worst_case'] = None
        return report

    comparisons = _comparisons(rows, reference, counts)
    report['comparisons'] = comparisons
    eligible = [r for r in rows if not r['small_group'] and not r['demographic_unavailable']]
    report['worst_case'] = {
        'min_adverse_impact_ratio': min((c['adverse_impact_ratio'] for c in comparisons
                                         if c['adverse_impact_ratio'] is not None), default=None),
        'groups_failing_four_fifths': [c['group'] for c in comparisons if c['four_fifths_flag']],
        'max_equal_opportunity_gap': max((abs(c['equal_opportunity_difference']) for c in comparisons
                                          if c['equal_opportunity_difference'] is not None), default=None),
        'max_equalised_odds_gap': max((c['equalised_odds_max_difference'] for c in comparisons
                                       if c['equalised_odds_max_difference'] is not None), default=None),
        'predicted_denial_rate_spread': (max(r['predicted_denial_rate'] for r in eligible)
                                         - min(r['predicted_denial_rate'] for r in eligible)) if len(eligible) > 1 else None,
        'historical_denial_rate_spread': (max(r['actual_denial_rate'] for r in eligible)
                                          - min(r['actual_denial_rate'] for r in eligible)) if len(eligible) > 1 else None,
        'eligible_groups': len(eligible),
    }
    if bootstrap:
        report['adverse_impact_ratio_ci95'] = _bootstrap_air(labels, score, threshold,
                                                             reference['group'], comparisons, seed)
    return report


def _bootstrap_air(labels, score, threshold, reference_group, comparisons, seed, n_resamples=300):
    """Percentile bootstrap for the adverse impact ratio of each compared group."""
    rng = np.random.default_rng(seed)
    labels = labels.to_numpy()
    flagged = (score >= threshold)
    targets = [c['group'] for c in comparisons]
    draws = {g: [] for g in targets}
    for _ in range(n_resamples):
        index = rng.integers(0, labels.size, labels.size)
        sample_labels, sample_flags = labels[index], flagged[index]
        reference_mask = sample_labels == reference_group
        if reference_mask.sum() == 0:
            continue
        reference_approval = 1 - sample_flags[reference_mask].mean()
        if reference_approval <= 0:
            continue
        for group in targets:
            mask = sample_labels == group
            if mask.sum() == 0:
                continue
            draws[group].append((1 - sample_flags[mask].mean()) / reference_approval)
    out = {}
    for group, values in draws.items():
        if len(values) < 30:
            out[group] = {'lower': None, 'upper': None, 'resamples': len(values)}
            continue
        lower, upper = np.quantile(values, [0.025, 0.975])
        out[group] = {'lower': float(lower), 'upper': float(upper), 'resamples': len(values),
                      'entirely_below_four_fifths': bool(upper < 0.8)}
    out['method'] = f'percentile bootstrap, {n_resamples} resamples, seed {seed}'
    out['reference_group'] = reference_group
    return out


def proxy_probe(X_train, protected_train, X_holdout, protected_holdout, seed=SEED, min_group=500):
    """How well do the model's own features predict each protected group?

    The denial model never sees race, ethnicity, sex or age. That prevents direct
    use, not proxy use. A one-vs-rest logistic probe trained on exactly the
    features the model consumes gives an upper-ish bound on how much of each
    attribute is recoverable from them: an AUC near 0.5 means the features carry
    almost no signal about the group, while a high AUC means proxy discrimination
    is mechanically possible even with demographics removed.
    """
    from pipeline.models import build_logistic_regression

    results = []
    for column in AXES:
        if column not in protected_train or column not in protected_holdout:
            continue
        train_labels = protected_train[column].astype(str)
        holdout_labels = protected_holdout[column].astype(str)
        for group in sorted(set(train_labels.unique()) & set(holdout_labels.unique())):
            if _is_unavailable(group):
                continue
            y_train = train_labels.eq(group).astype(int)
            y_holdout = holdout_labels.eq(group).astype(int)
            if y_train.sum() < min_group or y_holdout.sum() < 50:
                continue
            probe = build_logistic_regression(seed=seed, max_iter=1000)
            probe.fit(X_train, y_train)
            auc = float(roc_auc_score(y_holdout, probe.predict_proba(X_holdout)[:, 1]))
            results.append({'axis': column, 'group': group, 'train_positives': int(y_train.sum()),
                            'holdout_positives': int(y_holdout.sum()), 'probe_roc_auc': auc,
                            'recoverable': bool(auc >= 0.65)})
    return {'method': ('one-vs-rest L2 logistic probe trained on the exact model feature matrix, '
                       'scored on the 2025 holdout'),
            'interpretation': ('0.5 = the features carry no information about group membership; '
                               'values well above 0.5 mean the attribute is partially recoverable '
                               'from the features, so excluding demographics does not by itself '
                               'rule out proxy effects.'),
            'min_train_positives': min_group,
            'results': sorted(results, key=lambda r: -r['probe_roc_auc'])}


def build_report(frame, score, threshold, X_train=None, protected_train=None, X_holdout=None,
                 seed=SEED, bootstrap=True, run_proxy_probe=True):
    """Full fairness report for one scored cohort."""
    y_true = frame['denied'].to_numpy()
    score = np.asarray(score, dtype=float)

    axes = {}
    for column, label in PROTECTED_COLUMNS.items():
        if column not in frame:
            axes[column] = {'axis': label, 'unavailable': True,
                            'reason': f'{column} is not present in the scored cohort'}
            continue
        axes[column] = _axis_report(frame[column], y_true, score, threshold, label,
                                    MIN_GROUP, bootstrap, seed)

    intersections = {}
    for left, right in INTERSECTIONS:
        if left not in frame or right not in frame:
            continue
        labels = frame[left].astype(str) + ' x ' + frame[right].astype(str)
        name = f'{PROTECTED_COLUMNS[left]} x {PROTECTED_COLUMNS[right]}'
        intersections[f'{left}__{right}'] = _axis_report(labels, y_true, score, threshold, name,
                                                         MIN_INTERSECTION, False, seed)

    report = {
        'threshold': float(threshold),
        'cohort_rows': int(len(frame)),
        'cohort_denial_rate': float(y_true.mean()),
        'axes': axes,
        'intersections': intersections,
        'intersection_support_threshold': MIN_INTERSECTION,
        'limitations': LIMITATIONS,
        'measure_definitions': {
            'adverse_impact_ratio': 'predicted approval rate of the group / predicted approval rate of the reference group; below 0.8 trips the four-fifths rule',
            'statistical_parity_difference': 'predicted denial rate of the group minus the reference group',
            'equal_opportunity_difference': 'denial recall (true positive rate on denials) of the group minus the reference group',
            'equalised_odds_max_difference': 'the larger of the absolute TPR and FPR gaps against the reference group',
            'predictive_parity_difference': 'denial precision of the group minus the reference group',
            'treatment_equality_fp_over_fn': 'ratio of false denial flags to missed denials inside the group',
            'calibration_ratio': 'mean predicted denial probability divided by the observed denial rate; 1.0 is calibrated',
            'probe_roc_auc': 'see proxy_probe',
        },
    }
    if run_proxy_probe and X_train is not None and protected_train is not None and X_holdout is not None:
        report['proxy_probe'] = proxy_probe(X_train, protected_train, X_holdout,
                                            frame[list(PROTECTED_COLUMNS)], seed=seed)
    return report


def to_frame(report, axis='derived_race'):
    """Flatten one axis to a CSV-friendly table."""
    entry = report['axes'].get(axis, {})
    rows = entry.get('groups', [])
    return pd.DataFrame([{k: v for k, v in row.items() if k != 'confusion_matrix'} for row in rows])


def summary_table(report):
    """One row per axis/intersection with the headline disparity measures."""
    rows = []
    for scope, entries in [('axis', report['axes']), ('intersection', report['intersections'])]:
        for key, entry in entries.items():
            if entry.get('unavailable') or not entry.get('worst_case'):
                continue
            worst = entry['worst_case']
            rows.append({'scope': scope, 'key': key, 'axis': entry['axis'],
                         'reference_group': entry['reference_group'],
                         'eligible_groups': worst['eligible_groups'],
                         'min_adverse_impact_ratio': worst['min_adverse_impact_ratio'],
                         'groups_failing_four_fifths': ', '.join(worst['groups_failing_four_fifths']) or None,
                         'max_equal_opportunity_gap': worst['max_equal_opportunity_gap'],
                         'max_equalised_odds_gap': worst['max_equalised_odds_gap'],
                         'predicted_denial_rate_spread': worst['predicted_denial_rate_spread'],
                         'historical_denial_rate_spread': worst['historical_denial_rate_spread']})
    return pd.DataFrame(rows)
