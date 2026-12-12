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

FOUR_FIFTHS = 0.80

# ---------------------------------------------------------------------------
# Named metric glossary
# ---------------------------------------------------------------------------
# A reviewer should be able to find the regulator-recognised metric by the name
# the regulator uses. The computation already existed under research names
# (`adverse_impact_ratio`, `statistical_parity_difference`,
# `equal_opportunity_difference`); the canonical names below are emitted
# alongside, and ALIASES records which legacy key each one duplicates so nothing
# downstream breaks. Every key the report emits in a `comparisons` row or a
# group row has an entry here; tests enforce that.
FAIRNESS_METRIC_GLOSSARY = {
    'disparate_impact_ratio': {
        'definition': ('selection rate of the protected group divided by the selection rate of the '
                       'reference group, where "selected" means the favourable outcome - here the '
                       "model's predicted approval (score < threshold)."),
        'corresponds_to': ('Disparate impact / adverse impact ratio, EEOC Uniform Guidelines on '
                           'Employee Selection Procedures (29 CFR 1607.4(D)); in fair lending it is '
                           'the standard first-pass screen for ECOA effects-test exposure.'),
        'how_to_read': ('1.0 means the group is approved at the same rate as the reference group. '
                        'Below 1.0 means a lower approval rate; above 1.0 a higher one.'),
        'failure_threshold': ('< 0.80 trips the four-fifths rule. The rule is a screening heuristic, '
                              'not a legal test: passing it does not establish compliance and failing '
                              'it does not establish liability.'),
        'alias_of': 'adverse_impact_ratio',
        'side': 'model',
    },
    'approval_rate_gap': {
        'definition': ("predicted approval rate of the group minus the predicted approval rate of "
                       'the reference group (percentage points, expressed as a proportion).'),
        'corresponds_to': ('Statistical parity / demographic parity difference, stated on the '
                           'approval side because that is the favourable outcome in lending.'),
        'how_to_read': ('0 is parity. Negative means the group is approved less often than the '
                        'reference group at this threshold.'),
        'failure_threshold': ('No regulatory threshold. Read it next to the disparate impact ratio: '
                              'the ratio can look benign when base rates are high even though the '
                              'absolute gap affects many applicants.'),
        'alias_of': None,
        'side': 'model',
    },
    'denial_rate_gap': {
        'definition': 'predicted denial rate of the group minus that of the reference group.',
        'corresponds_to': 'Statistical parity difference (denial framing); the negation of approval_rate_gap.',
        'how_to_read': '0 is parity; positive means the model flags the group for denial more often.',
        'failure_threshold': 'None defined in regulation.',
        'alias_of': 'statistical_parity_difference',
        'side': 'model',
    },
    'true_positive_rate_gap': {
        'definition': ('denial recall (P(predicted denial | actually denied)) of the group minus '
                       'that of the reference group.'),
        'corresponds_to': ('Equal opportunity difference (Hardt, Price & Srebro 2016). An error-side '
                           'measure: it conditions on the actual outcome, so unlike the disparate '
                           'impact ratio it is not driven by differing base rates.'),
        'how_to_read': ('0 means the model detects true denials equally well in both groups. '
                        'Negative means genuine denials in this group are caught less often, i.e. the '
                        'model is less accurate where it matters for that group.'),
        'failure_threshold': ('No regulatory threshold. Research practice treats |gap| > 0.10 as '
                              'material; we report the raw value rather than a pass/fail.'),
        'alias_of': 'equal_opportunity_difference',
        'side': 'model',
    },
    'false_positive_rate_gap': {
        'definition': ('false positive rate (P(predicted denial | actually approved)) of the group '
                       'minus that of the reference group.'),
        'corresponds_to': 'The second half of equalised odds.',
        'how_to_read': 'Positive means creditworthy applicants in this group are wrongly flagged more often.',
        'failure_threshold': 'None defined in regulation.',
        'alias_of': 'false_positive_rate_difference',
        'side': 'model',
    },
    'equalised_odds_max_difference': {
        'definition': 'the larger of |true_positive_rate_gap| and |false_positive_rate_gap|.',
        'corresponds_to': 'Equalised odds (Hardt et al. 2016).',
        'how_to_read': '0 means both error rates match the reference group. Larger is worse.',
        'failure_threshold': 'None defined in regulation.',
        'alias_of': None,
        'side': 'model',
    },
    'historical_disparate_impact_ratio': {
        'definition': ('observed approval rate of the group in the HMDA record divided by that of '
                       'the reference group - computed from `action_taken`, with no model involved.'),
        'corresponds_to': ('The same adverse impact ratio applied to the lending decisions actually '
                           'made by the reporting institutions. This is DATA bias.'),
        'how_to_read': ('Below 1.0 means the group was historically approved less often. It describes '
                        'the market, not our model.'),
        'failure_threshold': 'Same four-fifths screen, applied to the data rather than the model.',
        'alias_of': None,
        'side': 'data',
    },
    'historical_approval_rate_gap': {
        'definition': 'observed approval rate of the group minus that of the reference group.',
        'corresponds_to': 'Observed (data) approval-rate gap; the baseline that model gaps are compared against.',
        'how_to_read': 'Negative means the group was approved less often in the historical record.',
        'failure_threshold': 'None.',
        'alias_of': None,
        'side': 'data',
    },
    'historical_denial_rate_gap': {
        'definition': 'observed denial rate of the group minus that of the reference group.',
        'corresponds_to': 'Observed (data) denial-rate gap. See pipeline.bias_decomposition for the confounder-adjusted version.',
        'how_to_read': ('Positive means the group was denied more often historically. This is the raw, '
                        'unadjusted gap: it conditions on nothing and is not evidence of discrimination.'),
        'failure_threshold': 'None.',
        'alias_of': 'historical_denial_rate_difference',
        'side': 'data',
    },
    'precision_gap': {
        'definition': 'denial precision (P(actually denied | predicted denial)) of the group minus that of the reference group.',
        'corresponds_to': 'Predictive parity / sufficiency (Chouldechova 2017).',
        'how_to_read': 'Negative means a denial flag for this group is less often correct.',
        'failure_threshold': 'None defined in regulation.',
        'alias_of': 'predictive_parity_difference',
        'side': 'model',
    },
    'calibration_ratio_gap': {
        'definition': 'calibration ratio of the group minus that of the reference group.',
        'corresponds_to': 'Group-wise calibration / test fairness (Cleary 1968).',
        'how_to_read': ('Negative means the model under-states this group\'s denial risk relative to '
                        'the reference group. Under-prediction for a high-denial group is a model '
                        'quality defect, not a favour to that group.'),
        'failure_threshold': 'None defined in regulation.',
        'alias_of': 'calibration_ratio_difference',
        'side': 'model',
    },
    'auc_gap': {
        'definition': 'per-group ROC-AUC minus that of the reference group.',
        'corresponds_to': 'Group-wise discrimination performance; an accuracy-equity measure.',
        'how_to_read': 'Negative means the model ranks risk less well inside this group.',
        'failure_threshold': 'None.',
        'alias_of': 'roc_auc_difference',
        'side': 'model',
    },
    'mean_score_gap': {
        'definition': 'mean predicted denial probability of the group minus that of the reference group.',
        'corresponds_to': 'Threshold-free version of the denial-rate gap.',
        'how_to_read': 'Positive means the model scores the group as riskier on average, independently of the operating point.',
        'failure_threshold': 'None.',
        'alias_of': 'mean_score_difference',
        'side': 'model',
    },
    'four_fifths_flag': {
        'definition': 'True when disparate_impact_ratio < 0.80.',
        'corresponds_to': 'EEOC four-fifths rule, 29 CFR 1607.4(D).',
        'how_to_read': 'A screening flag only. False is not a clean bill of health.',
        'failure_threshold': 'True is the flag.',
        'alias_of': None,
        'side': 'model',
    },
    'predicted_denial_rate_p_value': {
        'definition': 'two-sided two-proportion z-test on predicted denial counts, group vs reference.',
        'corresponds_to': 'Statistical significance of the selection-rate difference; courts and examiners often look for ~2 standard deviations.',
        'how_to_read': ('Small values mean the selection-rate difference is unlikely under sampling '
                        'noise alone. No multiple-comparison correction is applied, and significance '
                        'is not materiality.'),
        'failure_threshold': 'None; reported, not thresholded.',
        'alias_of': None,
        'side': 'model',
    },
    # --- per-group rate metrics ------------------------------------------
    'actual_denial_rate': {
        'definition': 'share of the group denied in the HMDA record.',
        'corresponds_to': 'Observed outcome rate (data side).',
        'how_to_read': 'The historical base rate. Differences across groups are the data bias the model inherits.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'data',
    },
    'actual_approval_rate': {
        'definition': '1 - actual_denial_rate.',
        'corresponds_to': 'Observed selection rate (data side).',
        'how_to_read': 'The numerator/denominator of the historical disparate impact ratio.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'data',
    },
    'predicted_denial_rate': {
        'definition': 'share of the group the model flags at the chosen threshold.',
        'corresponds_to': 'Model selection rate (denial framing).',
        'how_to_read': 'Depends on the threshold; always read with the threshold stated.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'model',
    },
    'predicted_approval_rate': {
        'definition': '1 - predicted_denial_rate.',
        'corresponds_to': 'Model selection rate (favourable outcome); the numerator of the disparate impact ratio.',
        'how_to_read': 'Depends on the threshold.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'model',
    },
    'denial_recall': {
        'definition': 'P(predicted denial | actually denied) inside the group.',
        'corresponds_to': 'True positive rate; the input to true_positive_rate_gap.',
        'how_to_read': 'Higher means genuine denials are caught more often in this group.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'model',
    },
    'denial_precision': {
        'definition': 'P(actually denied | predicted denial) inside the group.',
        'corresponds_to': 'Positive predictive value; the input to precision_gap.',
        'how_to_read': 'Higher means a denial flag is more often right for this group.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'model',
    },
    'false_positive_rate': {
        'definition': 'P(predicted denial | actually approved) inside the group.',
        'corresponds_to': 'Type I error rate; the input to false_positive_rate_gap.',
        'how_to_read': 'Higher means more creditworthy applicants in this group are wrongly flagged.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'model',
    },
    'false_negative_rate': {
        'definition': 'P(predicted approval | actually denied) inside the group.',
        'corresponds_to': 'Type II error rate.',
        'how_to_read': '1 - denial_recall.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'model',
    },
    'calibration_ratio': {
        'definition': 'mean predicted denial probability divided by the observed denial rate inside the group.',
        'corresponds_to': 'Group-wise calibration.',
        'how_to_read': ('1.0 is calibrated. Below 1.0 means the model UNDER-predicts denial risk for '
                        'the group; above 1.0 means it over-predicts.'),
        'failure_threshold': 'None defined in regulation; sustained departure from 1.0 is a model defect.',
        'alias_of': None, 'side': 'model',
    },
    'treatment_equality_fp_over_fn': {
        'definition': 'false denial flags divided by missed denials inside the group.',
        'corresponds_to': 'Treatment equality (Berk et al. 2018).',
        'how_to_read': 'Compare across groups: differing ratios mean the model distributes its two error types differently by group.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'model',
    },
    'roc_auc': {
        'definition': 'per-group ROC-AUC of the denial score.',
        'corresponds_to': 'Group-wise ranking quality; the input to auc_gap.',
        'how_to_read': '0.5 is random. Lower in one group means the score is less informative there.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'model',
    },
    'mean_denial_score': {
        'definition': 'mean predicted denial probability inside the group.',
        'corresponds_to': 'Threshold-free selection pressure; the input to mean_score_gap.',
        'how_to_read': 'Read against actual_denial_rate to see calibration.',
        'failure_threshold': 'None.', 'alias_of': None, 'side': 'model',
    },
    'probe_roc_auc': {
        'definition': "ROC-AUC of a logistic probe predicting group membership from the model's own features.",
        'corresponds_to': 'Proxy discrimination exposure; see proxy_probe().',
        'how_to_read': ('0.5 means the features carry no information about the attribute. Well above '
                        '0.5 means excluding demographics does not make the model demographics-blind.'),
        'failure_threshold': 'No legal threshold; we flag >= 0.65 as recoverable.',
        'alias_of': None, 'side': 'model',
    },
}

# Canonical name -> legacy key it duplicates, for downstream consumers that
# still read the research names.
ALIASES = {name: entry['alias_of'] for name, entry in FAIRNESS_METRIC_GLOSSARY.items()
           if entry.get('alias_of')}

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
    """Gap and ratio measures for every eligible group against the reference.

    Keys are the names a fair-lending reviewer searches for (`disparate_impact_ratio`,
    `approval_rate_gap`, `true_positive_rate_gap`); the original research names are
    emitted as aliases so existing consumers of this report keep working. See
    FAIRNESS_METRIC_GLOSSARY for the definition and reading of every key.
    """
    out = []
    for row in rows:
        if row['group'] == reference['group']:
            continue
        if row['small_group'] or row['demographic_unavailable']:
            continue
        ratio = (row['predicted_approval_rate'] / reference['predicted_approval_rate']
                 if reference['predicted_approval_rate'] else None)
        historical_ratio = (row['actual_approval_rate'] / reference['actual_approval_rate']
                            if reference['actual_approval_rate'] else None)
        tpr_gap = _difference(row['denial_recall'], reference['denial_recall'])
        fpr_gap = _difference(row['false_positive_rate'], reference['false_positive_rate'])
        comparison = {
            'group': row['group'],
            'n': row['n'],
            # --- model side, named as the regulator names them ---------------
            'disparate_impact_ratio': ratio,
            'four_fifths_flag': bool(ratio is not None and ratio < FOUR_FIFTHS),
            'approval_rate_gap': _difference(row['predicted_approval_rate'],
                                             reference['predicted_approval_rate']),
            'denial_rate_gap': _difference(row['predicted_denial_rate'],
                                           reference['predicted_denial_rate']),
            'true_positive_rate_gap': tpr_gap,
            'false_positive_rate_gap': fpr_gap,
            'equalised_odds_max_difference': (max(abs(tpr_gap), abs(fpr_gap))
                                              if tpr_gap is not None and fpr_gap is not None else None),
            'precision_gap': _difference(row['denial_precision'], reference['denial_precision']),
            'calibration_ratio_gap': _difference(row['calibration_ratio'], reference['calibration_ratio']),
            'auc_gap': _difference(row['roc_auc'], reference['roc_auc']),
            'mean_score_gap': _difference(row['mean_denial_score'], reference['mean_denial_score']),
            # --- data side: the same screens applied to the historical record -
            'historical_disparate_impact_ratio': historical_ratio,
            'historical_approval_rate_gap': _difference(row['actual_approval_rate'],
                                                        reference['actual_approval_rate']),
            'historical_denial_rate_gap': _difference(row['actual_denial_rate'],
                                                      reference['actual_denial_rate']),
            'predicted_denial_rate_p_value': _two_proportion_p(
                counts[row['group']]['predicted_denials'], row['n'],
                counts[reference['group']]['predicted_denials'], reference['n']),
        }
        for canonical, legacy in ALIASES.items():
            comparison[legacy] = comparison[canonical]
        out.append(comparison)
    return sorted(out, key=lambda r: (r['disparate_impact_ratio'] is None, r['disparate_impact_ratio']))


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
        'min_disparate_impact_ratio': min((c['disparate_impact_ratio'] for c in comparisons
                                           if c['disparate_impact_ratio'] is not None), default=None),
        'min_historical_disparate_impact_ratio': min((c['historical_disparate_impact_ratio'] for c in comparisons
                                                      if c['historical_disparate_impact_ratio'] is not None), default=None),
        'groups_failing_four_fifths': [c['group'] for c in comparisons if c['four_fifths_flag']],
        'max_approval_rate_gap': max((abs(c['approval_rate_gap']) for c in comparisons
                                      if c['approval_rate_gap'] is not None), default=None),
        'max_true_positive_rate_gap': max((abs(c['true_positive_rate_gap']) for c in comparisons
                                           if c['true_positive_rate_gap'] is not None), default=None),
        'max_equalised_odds_gap': max((c['equalised_odds_max_difference'] for c in comparisons
                                       if c['equalised_odds_max_difference'] is not None), default=None),
        'predicted_denial_rate_spread': (max(r['predicted_denial_rate'] for r in eligible)
                                         - min(r['predicted_denial_rate'] for r in eligible)) if len(eligible) > 1 else None,
        'historical_denial_rate_spread': (max(r['actual_denial_rate'] for r in eligible)
                                          - min(r['actual_denial_rate'] for r in eligible)) if len(eligible) > 1 else None,
        'eligible_groups': len(eligible),
    }
    # Legacy aliases on the worst-case block, same contract as the comparisons.
    report['worst_case']['min_adverse_impact_ratio'] = report['worst_case']['min_disparate_impact_ratio']
    report['worst_case']['max_equal_opportunity_gap'] = report['worst_case']['max_true_positive_rate_gap']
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


def _probe_sample(labels, cap, seed):
    """Indices for a balanced draw: up to cap/2 positives and as many negatives.

    The probe is a diagnostic, and ROC-AUC is rank-based, so balancing the draw
    does not bias it - it makes the estimate *better* for a rare group, which is
    where the probe matters most. Training on every row does bias one thing:
    memory. One-hot `state_code` makes the design dense, so 12.2M training rows
    is 7.8 GB per fit and the probe fits once per group.
    """
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    if cap is None or len(labels) <= cap:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    take_positive = min(len(positives), max(cap // 2, 1))
    take_negative = min(len(negatives), cap - take_positive)
    chosen = np.concatenate([rng.choice(positives, take_positive, replace=False),
                             rng.choice(negatives, take_negative, replace=False)])
    chosen.sort()
    return chosen


def proxy_probe(X_train, protected_train, X_holdout, protected_holdout, seed=SEED,
                min_group=500, max_train_rows=200_000, max_score_rows=500_000):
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
            y_train = train_labels.eq(group).astype(int).to_numpy()
            y_holdout = holdout_labels.eq(group).astype(int).to_numpy()
            if y_train.sum() < min_group or y_holdout.sum() < 50:
                continue
            fit_index = _probe_sample(y_train, max_train_rows, seed)
            score_index = _probe_sample(y_holdout, max_score_rows, seed)
            probe = build_logistic_regression(seed=seed, max_iter=1000)
            probe.fit(X_train.iloc[fit_index], y_train[fit_index])
            scored = probe.predict_proba(X_holdout.iloc[score_index])[:, 1]
            auc = float(roc_auc_score(y_holdout[score_index], scored))
            results.append({'axis': column, 'group': group, 'train_positives': int(y_train.sum()),
                            'holdout_positives': int(y_holdout.sum()), 'probe_roc_auc': auc,
                            'recoverable': bool(auc >= 0.65),
                            'probe_fit_rows': int(len(fit_index)),
                            'probe_scored_rows': int(len(score_index))})
    describe = lambda cap: f'{cap:,}' if cap else 'all'
    return {'sampling': (f'balanced draw of at most {describe(max_train_rows)} rows to fit and '
                         f'{describe(max_score_rows)} to score; ROC-AUC is rank-based so the '
                         'balance does not bias it. Every row is used when a group already fits.'),
            'method': ('one-vs-rest L2 logistic probe trained on the exact model feature matrix, '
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
        'four_fifths_threshold': FOUR_FIFTHS,
        'metric_glossary': FAIRNESS_METRIC_GLOSSARY,
        'metric_aliases': ALIASES,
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
                         'min_disparate_impact_ratio': worst['min_disparate_impact_ratio'],
                         'four_fifths_threshold': FOUR_FIFTHS,
                         'groups_failing_four_fifths': ', '.join(worst['groups_failing_four_fifths']) or None,
                         'max_approval_rate_gap': worst['max_approval_rate_gap'],
                         'max_true_positive_rate_gap': worst['max_true_positive_rate_gap'],
                         'max_equalised_odds_gap': worst['max_equalised_odds_gap'],
                         'min_historical_disparate_impact_ratio': worst['min_historical_disparate_impact_ratio'],
                         'predicted_denial_rate_spread': worst['predicted_denial_rate_spread'],
                         'historical_denial_rate_spread': worst['historical_denial_rate_spread'],
                         # legacy column names, kept so existing readers of
                         # reports/fairness_summary.csv do not break
                         'min_adverse_impact_ratio': worst['min_adverse_impact_ratio'],
                         'max_equal_opportunity_gap': worst['max_equal_opportunity_gap']})
    return pd.DataFrame(rows)


def glossary_frame():
    """FAIRNESS_METRIC_GLOSSARY as a table, for publishing next to the report."""
    return pd.DataFrame([{'metric': name, **entry} for name, entry in FAIRNESS_METRIC_GLOSSARY.items()])
