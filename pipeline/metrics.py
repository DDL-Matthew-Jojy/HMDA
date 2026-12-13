"""Scoring for a rare-positive (denial) classifier.

Headline metrics are ROC-AUC, AUC-PR (average precision) and recall on denials.
Because denials are ~9% of the cohort, AUC-PR is reported against the prevalence
baseline a random ranker would achieve, and threshold-dependent numbers always
state the threshold and the rule that chose it.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, log_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)

THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def threshold_free(y_true, score):
    """Metrics that do not depend on an operating point."""
    y_true, score = np.asarray(y_true, dtype=int), np.asarray(score, dtype=float)
    if y_true.shape != score.shape or not np.isin(y_true, [0, 1]).all():
        raise ValueError('y_true must be binary and aligned with score')
    if not np.isfinite(score).all() or score.min() < 0 or score.max() > 1:
        raise ValueError('score must be finite probabilities in [0, 1]')
    prevalence = float(y_true.mean())
    average_precision = float(average_precision_score(y_true, score))
    return {'roc_auc': float(roc_auc_score(y_true, score)),
            'auc_pr': average_precision,
            'auc_pr_baseline': prevalence,
            'auc_pr_lift': _ratio(average_precision, prevalence),
            'brier_score': float(brier_score_loss(y_true, score)),
            'log_loss': float(log_loss(y_true, score, labels=[0, 1])),
            'denial_prevalence': prevalence,
            'n': int(y_true.size)}


def at_threshold(y_true, score, threshold):
    """Operating-point metrics. Positive class = denial."""
    y_true, score = np.asarray(y_true, dtype=int), np.asarray(score, dtype=float)
    predicted = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {'threshold': float(threshold),
            'denial_recall': _ratio(tp, tp + fn),
            'denial_precision': _ratio(tp, tp + fp),
            'denial_f1': _ratio(2 * tp, 2 * tp + fp + fn),
            'approval_recall': _ratio(tn, tn + fp),
            'false_positive_rate': _ratio(fp, tn + fp),
            'false_negative_rate': _ratio(fn, tp + fn),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, predicted)),
            'accuracy': float(accuracy_score(y_true, predicted)),
            'predicted_denial_rate': float(predicted.mean()),
            'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
            'confusion_matrix_labels': {'rows': ['actual approved', 'actual denied'],
                                        'columns': ['predicted approved', 'predicted denied']}}


def evaluate(y_true, score, threshold):
    return {**threshold_free(y_true, score), **at_threshold(y_true, score, threshold)}


def threshold_table(y_true, score, grid=THRESHOLD_GRID):
    rows = []
    for threshold in grid:
        point = at_threshold(y_true, score, threshold)
        rows.append({k: point[k] for k in ['threshold', 'denial_recall', 'denial_precision',
                                           'denial_f1', 'balanced_accuracy', 'predicted_denial_rate']})
    return rows


def select_threshold(y_true, score, rule='denial_f1', min_denial_recall=None, grid=THRESHOLD_GRID):
    """Pick an operating point on validation data only.

    `rule` maximises denial F1 (default) or balanced accuracy. `min_denial_recall`
    additionally constrains the search, which is how a fair-lending review would
    ask for a recall floor. Ties take the lowest threshold.
    """
    if rule not in {'denial_f1', 'balanced_accuracy'}:
        raise ValueError(f'Unknown threshold rule: {rule}')
    table = threshold_table(y_true, score, grid)
    eligible = [r for r in table if r[rule] is not None]
    if min_denial_recall is not None:
        constrained = [r for r in eligible if (r['denial_recall'] or 0) >= min_denial_recall]
        eligible = constrained or eligible
    if not eligible:
        raise ValueError('No eligible threshold; validation data may be single-class')
    best = max(eligible, key=lambda r: (r[rule], -r['threshold']))
    return float(best['threshold']), {'rule': rule, 'min_denial_recall': min_denial_recall,
                                      'grid': [float(g) for g in (grid[0], grid[-1])],
                                      'step': 0.01, 'tie_break': 'lowest threshold',
                                      'selected': best, 'table': table}


def bootstrap_ci(y_true, score, threshold, n_resamples=400, alpha=0.05, seed=42,
                 keys=('roc_auc', 'auc_pr', 'denial_recall', 'denial_precision')):
    """Percentile bootstrap intervals on the holdout, so model gaps can be read
    against sampling noise rather than compared as point estimates."""
    y_true, score = np.asarray(y_true, dtype=int), np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in keys}
    for _ in range(n_resamples):
        index = rng.integers(0, y_true.size, y_true.size)
        y_sample, score_sample = y_true[index], score[index]
        if y_sample.sum() == 0 or y_sample.sum() == y_sample.size:
            continue
        point = evaluate(y_sample, score_sample, threshold)
        for key in keys:
            if point[key] is not None:
                draws[key].append(point[key])
    out = {}
    for key, values in draws.items():
        if len(values) < 20:
            out[key] = {'lower': None, 'upper': None, 'resamples': len(values)}
            continue
        lower, upper = np.quantile(values, [alpha / 2, 1 - alpha / 2])
        out[key] = {'lower': float(lower), 'upper': float(upper), 'resamples': len(values)}
    out['method'] = f'percentile bootstrap, {n_resamples} resamples, seed {seed}'
    return out


def curves(y_true, score, max_points=300):
    """Down-sampled ROC and PR curves for plotting/reporting."""
    fpr, tpr, _ = roc_curve(y_true, score)
    precision, recall, _ = precision_recall_curve(y_true, score)

    def thin(*arrays):
        n = len(arrays[0])
        index = np.unique(np.linspace(0, n - 1, min(n, max_points)).astype(int))
        return [np.asarray(a)[index].tolist() for a in arrays]

    roc_fpr, roc_tpr = thin(fpr, tpr)
    pr_recall, pr_precision = thin(recall, precision)
    return {'roc': {'fpr': roc_fpr, 'tpr': roc_tpr},
            'pr': {'recall': pr_recall, 'precision': pr_precision}}


def delong_free_comparison(y_true, score_a, score_b, n_resamples=400, seed=42):
    """Paired bootstrap of the metric differences between two models.

    Resamples rows once and scores both models on the same rows, so the interval
    reflects the paired difference rather than two independent intervals.
    """
    y_true = np.asarray(y_true, dtype=int)
    score_a, score_b = np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)
    rng = np.random.default_rng(seed)
    differences = {'roc_auc': [], 'auc_pr': []}
    for _ in range(n_resamples):
        index = rng.integers(0, y_true.size, y_true.size)
        y_sample = y_true[index]
        if y_sample.sum() == 0 or y_sample.sum() == y_sample.size:
            continue
        differences['roc_auc'].append(roc_auc_score(y_sample, score_b[index]) - roc_auc_score(y_sample, score_a[index]))
        differences['auc_pr'].append(average_precision_score(y_sample, score_b[index]) - average_precision_score(y_sample, score_a[index]))
    out = {}
    for key, values in differences.items():
        lower, upper = np.quantile(values, [0.025, 0.975])
        out[key] = {'mean_difference': float(np.mean(values)), 'lower': float(lower), 'upper': float(upper),
                    'excludes_zero': bool(lower > 0 or upper < 0)}
    out['direction'] = 'positive favours the second model (LightGBM)'
    out['method'] = f'paired percentile bootstrap, {n_resamples} resamples, seed {seed}'
    return out
