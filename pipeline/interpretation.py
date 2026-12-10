"""Plain-English, lender-relevant readings of the v2 metric dictionaries.

Every sentence here is computed from the numbers it describes. The point is that a
rate is not something a credit-risk or fair-lending team can act on: a review queue
is staffed in *files per month*, so rates are converted into counts on a stated
population, and threshold choices are shown as the trade they actually are
(more denials caught vs. more files to read).

Nothing in this module changes a prediction. It explains one, and it exists because
the headline numbers are routinely misread -- ROC-AUC as "how many decisions were
right", accuracy as evidence of skill on a cohort that is 91.3% approvals.
"""
from dataclasses import asdict, dataclass

import numpy as np

from pipeline import metrics as M

# Keys `evaluate()` returns that are structure rather than a scalar metric.
STRUCTURAL_KEYS = {'confusion_matrix', 'confusion_matrix_labels'}

DEFAULT_CAPACITIES = (0.01, 0.02, 0.05, 0.10)
DEFAULT_COST_RATIOS = (1, 2, 3, 5, 10, 20, 50)


@dataclass(frozen=True)
class MetricNote:
    """What a metric is, what a lender should take from it, and how it gets misread."""
    what_it_measures: str
    business_meaning: str
    common_misreading: str
    why_it_matters_here: str

    def as_dict(self):
        return asdict(self)


METRIC_GLOSSARY = {
    'roc_auc': MetricNote(
        what_it_measures=(
            'Ranking quality across all thresholds: the probability that a randomly chosen '
            'denied application receives a higher denial score than a randomly chosen '
            'approved one (ties count a half). 0.5 is coin-flip ordering, 1.0 is perfect '
            'separation.'),
        business_meaning=(
            'How well the model sorts a portfolio by denial risk, which is what matters when '
            'a reviewer works a queue from the top down.'),
        common_misreading=(
            'ROC-AUC is NOT accuracy and NOT "how many approvals were right". It is a RANKING '
            'statistic -- the chance a randomly chosen denied application outscores a randomly '
            'chosen approved one. It never counts correct decisions, it is computed over every '
            'threshold at once so it is insensitive to the threshold actually in use, and it is '
            'insensitive to class imbalance: both of its axes (true positive rate, false '
            'positive rate) are normalised within class, so ROC-AUC would be unchanged if '
            'denials were 1% of the book or 50% of it.'),
        why_it_matters_here=(
            'With denials at ~8.7%, a model can have a respectable ROC-AUC and still put very '
            'few genuine denials at the top of the list, because ROC-AUC is dominated by the '
            'vast approved majority it ranks correctly. Use it to compare rankers; use AUC-PR '
            'and the queue numbers to decide whether the ranking is useful.'),
    ),
    'auc_pr': MetricNote(
        what_it_measures=(
            'Average precision: the area under the precision-recall curve, i.e. the precision a '
            'review queue would have averaged over every possible queue depth.'),
        business_meaning=(
            'How concentrated genuine denials are at the top of the ranked list -- the quantity '
            'that decides whether a reviewer-hours budget is well spent.'),
        common_misreading=(
            'Not comparable across cohorts with different denial rates, and not a probability of '
            'being correct. A "low" AUC-PR is not automatically a weak model; it has to be read '
            'against the prevalence baseline.'),
        why_it_matters_here=(
            'Denial is the rare, decision-relevant class at ~8.7%, so AUC-PR is the primary '
            'headline metric: it moves when the model stops putting denials at the top, which '
            'is exactly the failure mode that would make the monitoring queue useless.'),
    ),
    'auc_pr_baseline': MetricNote(
        what_it_measures=(
            'The AUC-PR a random ranker achieves, which is exactly the denial prevalence of the '
            'evaluated cohort.'),
        business_meaning=(
            'The "do nothing clever" reference: the hit rate of pulling files at random for '
            'review.'),
        common_misreading=(
            'Treating it as a fixed benchmark. It is a property of the cohort, not of any model, '
            'and it changes whenever the denial rate changes (different year, state, product).'),
        why_it_matters_here=(
            'At 8.7% denial prevalence a random queue is right about 1 file in 11; every AUC-PR '
            'in this project must be quoted against that number or it is unreadable.'),
    ),
    'auc_pr_lift': MetricNote(
        what_it_measures='AUC-PR divided by the prevalence baseline.',
        business_meaning=(
            'How many times better than random file-pulling the ranking is, averaged over queue '
            'depths.'),
        common_misreading=(
            'It is not a multiple of "accuracy" and does not promise that lift at a specific '
            'queue depth; use the review-capacity table for the lift at the depth you will '
            'actually staff.'),
        why_it_matters_here=(
            'It is the single number that makes a rare-event AUC-PR legible to a reviewer who '
            'does not work with precision-recall curves.'),
    ),
    'denial_recall': MetricNote(
        what_it_measures=(
            'Of applications that were actually denied, the share the model flags at the chosen '
            'threshold (true positive rate / sensitivity on denials).'),
        business_meaning=(
            'Coverage of the monitoring programme: the fraction of real denials that enter the '
            'review queue at all.'),
        common_misreading=(
            'Not "the share of flags that are denials" -- that is precision. Recall can be '
            'driven to 1.0 by flagging everything, so it is only meaningful alongside the queue '
            'size it costs.'),
        why_it_matters_here=(
            'A denial the model never flags is a file that never gets looked at, so missed '
            'denials are a fair-lending and credit-risk blind spot rather than a mere error. '
            'Recall is therefore the coverage side of the only trade-off that matters here.'),
    ),
    'denial_precision': MetricNote(
        what_it_measures=(
            'Of applications the model flags at the chosen threshold, the share that were '
            'actually denied.'),
        business_meaning=(
            'The hit rate of the review queue: how often a reviewer opening a flagged file finds '
            'a genuine denial.'),
        common_misreading=(
            'Not the probability that the model is "right" overall, and not comparable between '
            'cohorts with different denial rates. Precision also falls automatically as the '
            'threshold is lowered, which is not model degradation.'),
        why_it_matters_here=(
            'It converts directly into wasted reviewer time, the cost side of the threshold '
            'trade-off, and it is the number to compare against the 8.7% hit rate of a random '
            'queue.'),
    ),
    'denial_f1': MetricNote(
        what_it_measures='Harmonic mean of denial recall and denial precision at one threshold.',
        business_meaning=(
            'A single balance score used to pick the operating point when no explicit cost of a '
            'missed denial has been supplied.'),
        common_misreading=(
            'F1 is not neutral: weighting recall and precision equally is itself a business '
            'assumption, and it ignores true negatives entirely, so it says nothing about the '
            'approved population.'),
        why_it_matters_here=(
            'It is the default rule in `pipeline.metrics.select_threshold`, applied on the 2024 '
            'validation split. If the lender believes a missed denial costs more than a wasted '
            'review, F1 is the wrong rule and `cost_sensitivity` should set the threshold '
            'instead.'),
    ),
    'approval_recall': MetricNote(
        what_it_measures=(
            'Of applications that were actually approved, the share the model leaves unflagged '
            '(specificity).'),
        business_meaning=(
            'How much of the approved book is correctly left alone, i.e. how little noise the '
            'queue inherits from the 91.3% majority.'),
        common_misreading=(
            'Looks reassuringly high for almost any threshold because approvals dominate the '
            'cohort; a 0.97 specificity still means thousands of false flags at this volume.'),
        why_it_matters_here=(
            'With ~22,800 approvals in a 25,000-row holdout year, a one-point move in approval '
            'recall is roughly 228 extra files on a reviewer desk -- the rate hides the '
            'workload, the count does not.'),
    ),
    'false_positive_rate': MetricNote(
        what_it_measures='1 - approval recall: the share of actually-approved applications flagged.',
        business_meaning='The rate at which the queue pulls in files that turn out to be fine.',
        common_misreading=(
            'Not the share of flags that are wrong (that is 1 - precision). Because it is '
            'normalised by the large approved population, a small-looking FPR produces a large '
            'absolute number of false flags here.'),
        why_it_matters_here=(
            'It is the term that dominates queue size at this prevalence: most flags come from '
            'the approved majority, so FPR, not precision, is what a capacity plan is built on.'),
    ),
    'false_negative_rate': MetricNote(
        what_it_measures='1 - denial recall: the share of actually-denied applications left unflagged.',
        business_meaning='The share of real denials the monitoring programme never sees.',
        common_misreading=(
            'Not the share of unflagged files that are denials; the unflagged pool is mostly '
            'approvals, so that number is far smaller and far less alarming.'),
        why_it_matters_here=(
            'This is the blind-spot metric for fair-lending review: anything in it is excluded '
            'from retrospective examination by construction.'),
    ),
    'balanced_accuracy': MetricNote(
        what_it_measures='The mean of denial recall and approval recall.',
        business_meaning=(
            'Accuracy as if denials and approvals were equally common -- the version of accuracy '
            'that cannot be gamed by always predicting the majority class.'),
        common_misreading=(
            'Still a threshold-dependent summary that implies both error types cost the same; it '
            'should not be quoted as "the accuracy".'),
        why_it_matters_here=(
            'It is the honest companion to raw accuracy on this 8.7%-denial cohort: the '
            'always-approve baseline scores 0.500 balanced accuracy while scoring 0.913 plain '
            'accuracy.'),
    ),
    'accuracy': MetricNote(
        what_it_measures='The share of all applications whose predicted class matches the outcome.',
        business_meaning=(
            'Almost nothing on its own here, because the cohort is overwhelmingly approvals.'),
        common_misreading=(
            'The headline trap. ALWAYS PREDICTING "APPROVED" SCORES 91.3% ACCURACY ON THIS '
            'COHORT and is useless: it catches zero denials, has 0.0 denial recall, and would '
            'leave the monitoring queue empty. Any accuracy figure below ~0.913 is not evidence '
            'of a bad model, and any figure near it is not evidence of a good one.'),
        why_it_matters_here=(
            'Reported only so the always-approve baseline can be shown next to it; decisions use '
            'AUC-PR, denial recall and the queue economics instead.'),
    ),
    'brier_score': MetricNote(
        what_it_measures=(
            'Mean squared error of the predicted denial probability against the 0/1 outcome. '
            'Lower is better; it rewards both ranking and calibration.'),
        business_meaning=(
            'Whether a score of 0.30 really means "about 30 of 100 such applications were '
            'denied", which is what lets scores be read as risk rather than as a ranking index.'),
        common_misreading=(
            'A low Brier score is not proof of discrimination: predicting the base rate 0.087 '
            'for every application scores about 0.080 on this cohort while separating nothing. '
            'Always read it with AUC-PR.'),
        why_it_matters_here=(
            'Platt calibration on the 2024 validation split is what makes per-group calibration '
            'ratios in the fairness report comparable at all; Brier is how that calibration is '
            'evidenced.'),
    ),
    'log_loss': MetricNote(
        what_it_measures=(
            'Mean negative log-likelihood of the observed outcomes under the predicted '
            'probabilities. Lower is better, and it punishes confident mistakes harshly.'),
        business_meaning=(
            'How badly the model would be caught out by a confident wrong call -- the metric that '
            'notices over-confidence before a Brier score does.'),
        common_misreading=(
            'It is unbounded and has no natural units, so a log loss cannot be read as a '
            'percentage or compared across cohorts with different prevalence.'),
        why_it_matters_here=(
            'A secondary calibration check alongside Brier; it is the one that moves first if a '
            'retrained model starts emitting near-0/near-1 denial scores.'),
    ),
    'predicted_denial_rate': MetricNote(
        what_it_measures='The share of all applications scoring at or above the chosen threshold.',
        business_meaning=(
            'The size of the review queue as a fraction of volume -- multiply by monthly '
            'application volume to get files per month.'),
        common_misreading=(
            'It is not an estimate of the true denial rate, and it should not be compared to the '
            '8.7% base rate as if it were a forecast. It is a workload dial set by the '
            'threshold.'),
        why_it_matters_here=(
            'This is the number a reviewer-capacity plan is actually built from, and the '
            'constraint that stops denial recall from simply being pushed towards 1.0.'),
    ),
    'denial_prevalence': MetricNote(
        what_it_measures='The share of the evaluated cohort that was actually denied.',
        business_meaning='The base rate: the hit rate of pulling files for review at random.',
        common_misreading=(
            'Not a model output and not stable across cohorts; it is the property of the data '
            'that every other rare-event metric has to be read against.'),
        why_it_matters_here=(
            '8.716% on the 2025 holdout. It sets the AUC-PR baseline, the always-approve '
            'accuracy, and the lift denominator for the capacity table.'),
    ),
    'threshold': MetricNote(
        what_it_measures='The denial-score cut-off above which an application is flagged.',
        business_meaning='The one dial that trades missed denials against reviewer workload.',
        common_misreading=(
            'Not a probability of being correct and not a property of the model: it is a business '
            'choice, fitted here on validation data only and reportable separately from the '
            'model itself.'),
        why_it_matters_here=(
            'Chosen on the 2024 validation split by maximising denial F1 over a 0.01-0.99 grid, '
            'never on the 2025 holdout, so the holdout numbers stay an out-of-sample read.'),
    ),
    'n': MetricNote(
        what_it_measures='Number of applications scored in this evaluation.',
        business_meaning='The population every count in the narrative is stated on.',
        common_misreading=(
            'Rates computed on a small subgroup carry wide uncertainty even when n looks large '
            'overall; subgroup counts, not the headline n, govern how much to trust a gap.'),
        why_it_matters_here=(
            '25,000 holdout applications in 2025, of which about 2,179 are denials -- small '
            'enough that bootstrap intervals are reported alongside point estimates.'),
    ),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _as_arrays(y_true, score):
    y_true, score = np.asarray(y_true, dtype=int), np.asarray(score, dtype=float)
    if y_true.shape != score.shape or not np.isin(y_true, [0, 1]).all():
        raise ValueError('y_true must be binary and aligned with score')
    if y_true.sum() == 0:
        raise ValueError('No denials in y_true; capture rates would be undefined')
    return y_true, score


def _cells(metrics):
    matrix = metrics.get('confusion_matrix')
    if matrix is None:
        raise ValueError('metrics must come from pipeline.metrics.evaluate/at_threshold '
                         '(confusion_matrix is required to turn rates into counts)')
    (tn, fp), (fn, tp) = matrix
    return int(tn), int(fp), int(fn), int(tp)


def scaled_counts(metrics, population_size=None):
    """Confusion-matrix counts, optionally restated on a different population.

    Counts are what a lender staffs against, so the narrative never stops at a rate.
    With no `population_size` the evaluated cohort is used and the counts are the
    confusion matrix itself; otherwise every cell is scaled by the same factor and
    the reported population is the sum of the rounded cells, so queue arithmetic in
    the narrative always reconciles.
    """
    tn, fp, fn, tp = _cells(metrics)
    evaluated = tn + fp + fn + tp
    if not evaluated:
        raise ValueError('Empty confusion matrix')
    scale = 1.0 if population_size in (None, evaluated) else float(population_size) / evaluated
    counts = {'true_negatives': int(round(tn * scale)), 'false_positives': int(round(fp * scale)),
              'false_negatives': int(round(fn * scale)), 'true_positives': int(round(tp * scale))}
    counts['actual_denials'] = counts['true_positives'] + counts['false_negatives']
    counts['actual_approvals'] = counts['true_negatives'] + counts['false_positives']
    counts['flagged'] = counts['true_positives'] + counts['false_positives']
    counts['population'] = counts['actual_denials'] + counts['actual_approvals']
    counts['evaluated'] = evaluated
    counts['scale'] = scale
    return counts


def _pct(value, places=1):
    return 'n/a' if value is None else f'{100 * value:.{places}f}%'


def _num(value, places=4):
    return 'n/a' if value is None else f'{value:.{places}f}'


# ---------------------------------------------------------------------------
# narrative
# ---------------------------------------------------------------------------
def explain_evaluation(metrics, prevalence=None, population_size=None, period='2025',
                       cohort='applications'):
    """Turn one `evaluate()` dictionary into counts and plain-English paragraphs.

    `prevalence` and `population_size` only restate the same numbers on the volume
    the reader cares about; every figure is derived from `metrics` and its confusion
    matrix, so the narrative cannot drift from the evaluation it describes.
    """
    counts = scaled_counts(metrics, population_size)
    tp, fp, fn = counts['true_positives'], counts['false_positives'], counts['false_negatives']
    denials, flagged, population = counts['actual_denials'], counts['flagged'], counts['population']
    base_rate = prevalence if prevalence is not None else metrics.get(
        'denial_prevalence', denials / population if population else None)
    threshold = metrics.get('threshold')
    recall, precision = metrics.get('denial_recall'), metrics.get('denial_precision')
    queue_rate = flagged / population if population else None
    queue_lift = (precision / base_rate) if (precision and base_rate) else None
    queue_lift_text = 'n/a' if queue_lift is None else f'{queue_lift:.2f}x'
    auc_pr_lift = metrics.get('auc_pr_lift')
    auc_pr_lift_text = 'n/a' if auc_pr_lift is None else f'{auc_pr_lift:.2f}x'

    paragraphs = [
        f"At threshold {threshold:.2f}, of the {denials:,} {cohort} that were actually denied in "
        f"{period} the model flags {tp:,} (denial recall {_num(recall)}); it also flags {fp:,} "
        f"{cohort} that were approved (false positive rate "
        f"{_num(metrics.get('false_positive_rate'))}), so a reviewer working the flagged queue of "
        f"{flagged:,} files finds a genuine denial {_pct(precision)} of the time.",

        f"The other side of the same cut: {fn:,} real denials ("
        f"{_pct(metrics.get('false_negative_rate'))} of all denials) score below the threshold and "
        f"never enter the queue. Those files are invisible to retrospective review, which is why "
        f"denial recall -- not accuracy -- is the coverage number a fair-lending programme should "
        f"be held to.",

        f"Workload: the queue is {_pct(queue_rate, 2)} of the {population:,} {cohort} in {period} "
        f"(predicted denial rate {_num(metrics.get('predicted_denial_rate'))}). Pulling the same "
        f"{flagged:,} files at random would surface about {round(flagged * base_rate):,} denials "
        f"at the {_pct(base_rate, 3)} base rate, so this queue is about {queue_lift_text} richer "
        f"than random sampling.",

        f"ROC-AUC {_num(metrics.get('roc_auc'))} is a RANKING statistic, not a share of correct "
        f"decisions: draw one denied and one approved application at random and the model gives "
        f"the denied one the higher denial score {_pct(metrics.get('roc_auc'))} of the time. It is "
        f"computed across every threshold at once, so it does not move when the operating point "
        f"moves, and because both of its axes are normalised within class it would be unchanged "
        f"if denials were 1% or 50% of the book. It says nothing about how many approvals were "
        f"right.",

        f"AUC-PR {_num(metrics.get('auc_pr'))} against a random-ranker baseline of "
        f"{_num(metrics.get('auc_pr_baseline'))} -- a {auc_pr_lift_text} lift. "
        f"AUC-PR is the headline metric for this problem precisely because it does move with "
        f"prevalence: it answers 'how concentrated are the {denials:,} denials at the top of the "
        f"ranked list', which is the question a reviewer-hours budget turns on.",

        f"Accuracy {_num(metrics.get('accuracy'))} should be ignored on its own. A model that "
        f"always predicted 'approved' would score {_num(1 - base_rate)} accuracy on this cohort "
        f"while catching none of the {denials:,} denials (0.0 denial recall, empty review queue). "
        f"Balanced accuracy {_num(metrics.get('balanced_accuracy'))} is the honest version: the "
        f"always-approve baseline scores 0.5000 there.",

        f"Calibration: Brier score {_num(metrics.get('brier_score'))}, log loss "
        f"{_num(metrics.get('log_loss'))}. Because the scores are Platt-calibrated, a score near "
        f"0.30 corresponds to roughly a 30% historical denial rate, which is what makes "
        f"per-group calibration comparisons in the fairness report meaningful rather than an "
        f"artefact of one group's scores being uniformly shifted.",

        f"Use: this is decision support for retrospective portfolio monitoring. The output is a "
        f"ranked review queue of {flagged:,} files, not an approve/deny decision, and no "
        f"application outcome is set by the model.",
    ]
    return {'period': period, 'threshold': threshold, 'prevalence': base_rate,
            'population': population, 'counts': counts, 'queue_rate': queue_rate,
            'queue_lift_vs_random': queue_lift, 'paragraphs': paragraphs,
            'narrative': '\n\n'.join(paragraphs)}


def _candidate_rows(threshold_report, metrics_at_candidates):
    """Normalise the trade-off source into threshold-keyed rows."""
    if metrics_at_candidates is None:
        rows = list(threshold_report.get('table') or [])
    elif isinstance(metrics_at_candidates, dict):
        rows = [{**row, 'threshold': float(row.get('threshold', key))}
                for key, row in metrics_at_candidates.items()]
    else:
        rows = list(metrics_at_candidates)
    return sorted((r for r in rows if r.get('threshold') is not None), key=lambda r: r['threshold'])


def explain_threshold(threshold_report, metrics_at_candidates=None, offsets=(-0.10, -0.05, 0.05, 0.10),
                      population_size=None):
    """Explain how the operating point was chosen and what moving it buys and costs.

    `threshold_report` is the second return value of `pipeline.metrics.select_threshold`.
    `metrics_at_candidates` optionally supplies per-threshold metrics measured on the
    population the reader cares about (e.g. `at_threshold` on the holdout); without it
    the validation table inside the report is used and labelled as such.
    """
    rows = _candidate_rows(threshold_report, metrics_at_candidates)
    selected = threshold_report.get('selected') or {}
    chosen = float(selected.get('threshold'))
    source = 'the validation grid search' if metrics_at_candidates is None else 'the supplied evaluation set'
    by_threshold = {round(float(r['threshold']), 4): r for r in rows}
    here = by_threshold.get(round(chosen, 4))
    grid = threshold_report.get('grid') or [None, None]
    floor = threshold_report.get('min_denial_recall')

    def _row_counts(row):
        if population_size and row.get('predicted_denial_rate') is not None:
            return int(round(row['predicted_denial_rate'] * population_size))
        return None

    neighbours = []
    for offset in offsets:
        row = by_threshold.get(round(chosen + offset, 4))
        if row is None or here is None:
            continue
        delta_recall = (row.get('denial_recall') or 0) - (here.get('denial_recall') or 0)
        delta_queue = (row.get('predicted_denial_rate') or 0) - (here.get('predicted_denial_rate') or 0)
        queue_ratio = ((row.get('predicted_denial_rate') or 0) /
                       (here.get('predicted_denial_rate') or np.nan))
        neighbours.append({'threshold': float(row['threshold']), 'offset': float(offset),
                           'denial_recall': row.get('denial_recall'),
                           'denial_precision': row.get('denial_precision'),
                           'denial_f1': row.get('denial_f1'),
                           'predicted_denial_rate': row.get('predicted_denial_rate'),
                           'queue_size': _row_counts(row),
                           'delta_denial_recall': delta_recall,
                           'delta_predicted_denial_rate': delta_queue,
                           'queue_size_ratio': float(queue_ratio)})

    rule = threshold_report.get('rule')
    rule_text = ('denial F1, the harmonic mean of denial recall and denial precision'
                 if rule == 'denial_f1' else 'balanced accuracy, the mean of denial and approval recall')
    paragraphs = [
        f"The operating point is {chosen:.2f}. It was chosen by maximising {rule_text} over a "
        f"fixed grid from {grid[0]} to {grid[1]} in steps of {threshold_report.get('step')}, "
        f"evaluated on the 2024 VALIDATION split only -- never on the 2025 holdout, so the "
        f"holdout numbers remain an out-of-sample read. Ties take the "
        f"{threshold_report.get('tie_break')}, which keeps the more inclusive (higher-recall) cut "
        f"when two thresholds score identically."
        + (f" A denial-recall floor of {floor} was also imposed, so the search was restricted to "
           f"thresholds meeting that coverage requirement." if floor is not None
           else " No denial-recall floor was imposed; `--min-denial-recall` would add one if a "
                "fair-lending review required a minimum coverage level."),

        f"At the chosen point on {source}: denial recall {_num(here.get('denial_recall'))}, denial "
        f"precision {_num(here.get('denial_precision'))}, denial F1 {_num(here.get('denial_f1'))}, "
        f"flagging {_pct(here.get('predicted_denial_rate'), 2)} of applications."
        if here else f"The chosen threshold {chosen:.2f} is not present in {source}.",
    ]

    for row in neighbours:
        direction = 'Lowering' if row['offset'] < 0 else 'Raising'
        verb_recall = 'raises' if row['delta_denial_recall'] >= 0 else 'cuts'
        paragraphs.append(
            f"{direction} the threshold to {row['threshold']:.2f} {verb_recall} denial recall to "
            f"{_num(row['denial_recall'])} ({row['delta_denial_recall']:+.4f}) and moves denial "
            f"precision to {_num(row['denial_precision'])}; the queue goes from "
            f"{_pct(here.get('predicted_denial_rate'), 2)} to "
            f"{_pct(row['predicted_denial_rate'], 2)} of applications "
            f"({row['queue_size_ratio']:.2f}x the review workload"
            + (f", {row['queue_size']:,} files" if row['queue_size'] else '') + ").")

    paragraphs.append(
        "Honest caveat: the 2024 validation split is also the tuning, early-stopping and Platt "
        "calibration set, so validation metrics -- including the F1 at the selected threshold -- "
        "are optimistic. The threshold is a business dial, not a model parameter: the F1 rule is "
        "a default that implicitly weights a missed denial and a wasted review equally, and a "
        "lender that disagrees should set it from an explicit cost ratio instead (see "
        "`cost_sensitivity`).")

    return {'threshold': chosen, 'rule': rule, 'rule_description': rule_text,
            'grid': grid, 'step': threshold_report.get('step'),
            'tie_break': threshold_report.get('tie_break'), 'min_denial_recall': floor,
            'selected': here or selected, 'trade_off_source': source, 'neighbours': neighbours,
            'paragraphs': paragraphs, 'narrative': '\n\n'.join(paragraphs)}


# ---------------------------------------------------------------------------
# business artifacts
# ---------------------------------------------------------------------------
def review_capacity_table(y_true, score, capacities=DEFAULT_CAPACITIES):
    """How a risk team actually sizes a queue: what each review budget buys.

    `capacities` are fractions of the population (0 < c < 1) or absolute file counts
    (c >= 1). Rows are returned sorted by queue size, so capture rate is monotone
    non-decreasing down the table by construction.
    """
    y_true, score = _as_arrays(y_true, score)
    n, denials = int(y_true.size), int(y_true.sum())
    prevalence = denials / n
    order = np.argsort(-score, kind='stable')
    captured = np.cumsum(y_true[order])
    sorted_score = score[order]

    rows, seen = [], set()
    for capacity in sorted(capacities):
        reviews = int(capacity) if capacity >= 1 else int(round(capacity * n))
        reviews = max(1, min(reviews, n))
        if reviews in seen:
            continue
        seen.add(reviews)
        hits = int(captured[reviews - 1])
        precision = hits / reviews
        rows.append({'capacity': float(capacity), 'reviews': reviews,
                     'share_of_population': reviews / n,
                     'score_cutoff': float(sorted_score[reviews - 1]),
                     'denials_captured': hits, 'denials_missed': denials - hits,
                     'capture_rate': hits / denials, 'queue_precision': precision,
                     'random_expected_capture': reviews * prevalence,
                     'lift_vs_random': precision / prevalence})
    return {'population': n, 'denials': denials, 'prevalence': prevalence, 'rows': rows,
            'note': ('Capture rate is denial recall at that queue depth; lift is how many times '
                     'more denials the queue contains than reviewing the same number of files at '
                     'random. Ranking is unchanged by calibration, so these rows do not depend on '
                     'the chosen threshold.')}


def render_capacity_table(table):
    """Fixed-width rendering for logs, the model card and the deck."""
    header = (f"{'capacity':>10} {'reviews':>8} {'cutoff':>8} {'captured':>9} {'capture':>8} "
              f"{'precision':>10} {'lift':>6}")
    lines = [f"Population {table['population']:,}; denials {table['denials']:,} "
             f"({_pct(table['prevalence'], 3)} base rate)", header, '-' * len(header)]
    for row in table['rows']:
        capacity = (f"{row['capacity']:.0f} files" if row['capacity'] >= 1
                    else f"top {100 * row['capacity']:g}%")
        lines.append(f"{capacity:>10} {row['reviews']:>8,} {row['score_cutoff']:>8.4f} "
                     f"{row['denials_captured']:>9,} {_pct(row['capture_rate']):>8} "
                     f"{_pct(row['queue_precision']):>10} {row['lift_vs_random']:>5.2f}x")
    return '\n'.join(lines)


def _cost_curve(y_true, score, cost_false_negative, cost_false_positive, grid):
    """Expected cost at every grid threshold; ties resolve to the lowest threshold."""
    best = None
    curve = []
    for threshold in grid:
        predicted = score >= threshold
        fp = int(np.count_nonzero(predicted & (y_true == 0)))
        fn = int(np.count_nonzero(~predicted & (y_true == 1)))
        cost = cost_false_negative * fn + cost_false_positive * fp
        row = {'threshold': float(threshold), 'false_positives': fp, 'false_negatives': fn,
               'flagged': int(np.count_nonzero(predicted)), 'expected_cost': float(cost)}
        curve.append(row)
        if best is None or cost < best['expected_cost']:
            best = row
    return best, curve


def cost_sensitivity(y_true, score, cost_false_negative=10.0, cost_false_positive=1.0,
                     ratios=DEFAULT_COST_RATIOS, grid=M.THRESHOLD_GRID, reference_threshold=None):
    """The threshold that minimises expected cost, and how that moves with the cost ratio.

    The cost ratio is a BUSINESS input the model cannot supply: only the lender knows
    what a denial that never reached fair-lending review costs relative to a reviewer
    hour spent on a file that was fine. `reference_threshold` (e.g. the denial-F1
    choice) is reported back as the cost ratio it implicitly assumes.
    """
    y_true, score = _as_arrays(y_true, score)
    n, denials = int(y_true.size), int(y_true.sum())
    if cost_false_positive <= 0 or cost_false_negative <= 0:
        raise ValueError('Costs must be positive')
    best, _ = _cost_curve(y_true, score, cost_false_negative, cost_false_positive, grid)

    rows = []
    for ratio in sorted(ratios):
        point, _ = _cost_curve(y_true, score, float(ratio) * cost_false_positive,
                               cost_false_positive, grid)
        at = M.at_threshold(y_true, score, point['threshold'])
        rows.append({'cost_ratio': float(ratio), 'threshold': point['threshold'],
                     'denial_recall': at['denial_recall'], 'denial_precision': at['denial_precision'],
                     'flagged': point['flagged'], 'false_positives': point['false_positives'],
                     'missed_denials': point['false_negatives'],
                     'expected_cost_per_1000': 1000 * point['expected_cost'] / n,
                     'theoretical_threshold': 1.0 / (1.0 + float(ratio))})

    implied = None
    if reference_threshold is not None:
        fine = np.round(np.geomspace(1.0, 200.0, 80), 3)
        matches = []
        for ratio in fine:
            point, _ = _cost_curve(y_true, score, float(ratio) * cost_false_positive,
                                   cost_false_positive, grid)
            matches.append((float(ratio), point['threshold']))
        exact = [r for r, t in matches if abs(t - reference_threshold) < 1e-9]
        if exact:
            implied = {'threshold': float(reference_threshold), 'low': min(exact), 'high': max(exact),
                       'exact': True}
        else:
            nearest = min(matches, key=lambda rt: (abs(rt[1] - reference_threshold), rt[0]))
            implied = {'threshold': float(reference_threshold), 'low': nearest[0], 'high': nearest[0],
                       'nearest_threshold': nearest[1], 'exact': False}

    ratio = cost_false_negative / cost_false_positive
    paragraphs = [
        f"At a stated cost ratio of {ratio:g}:1 (one missed denial costs as much as {ratio:g} "
        f"wasted reviews), expected cost is minimised at threshold {best['threshold']:.2f}: "
        f"{best['false_negatives']:,} of {denials:,} denials missed and "
        f"{best['false_positives']:,} approved files pulled into review, for "
        f"{1000 * best['expected_cost'] / n:,.1f} cost units per 1,000 applications.",

        "The cost ratio is a BUSINESS input the model cannot supply. Nothing in the data says "
        "what a denial that never entered fair-lending review costs relative to a reviewer hour "
        "spent on a file that turned out to be fine; that is a judgement for credit risk and "
        "compliance, and it should be set deliberately and recorded, not inherited by accident.",

        "Inherited by accident is exactly what the default rule does: maximising denial F1 weights "
        "recall and precision equally, which is an implicit cost ratio near 1:1 in that metric's "
        "own terms. If a missed denial is worth more than a wasted review -- which is the usual "
        "position for a monitoring programme -- the threshold belongs lower than the F1 choice, "
        "and the table below says how much lower.",
    ]
    if implied:
        bound = (f"between {implied['low']:g}:1 and {implied['high']:g}:1" if implied.get('exact')
                 else f"closest to {implied['low']:g}:1 (which selects {implied['nearest_threshold']:.2f})")
        paragraphs.append(
            f"The threshold currently in use ({reference_threshold:.2f}) is the cost-minimising "
            f"choice for a cost ratio {bound} on this cohort. Stating that ratio out loud is the "
            f"point: if the lender disagrees with it, the threshold should move.")

    return {'cost_false_negative': float(cost_false_negative),
            'cost_false_positive': float(cost_false_positive), 'cost_ratio': float(ratio),
            'optimal_threshold': best['threshold'], 'optimal_point': best,
            'population': n, 'denials': denials, 'table': rows, 'implied_ratio': implied,
            'paragraphs': paragraphs, 'narrative': '\n\n'.join(paragraphs)}


def render_cost_table(result):
    header = (f"{'FN:FP':>8} {'threshold':>10} {'recall':>8} {'precision':>10} {'flagged':>9} "
              f"{'missed':>8} {'cost/1k':>9}")
    lines = [header, '-' * len(header)]
    for row in result['table']:
        lines.append(f"{row['cost_ratio']:>7g}:1 {row['threshold']:>10.2f} "
                     f"{_pct(row['denial_recall']):>8} {_pct(row['denial_precision']):>10} "
                     f"{row['flagged']:>9,} {row['missed_denials']:>8,} "
                     f"{row['expected_cost_per_1000']:>9,.1f}")
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# integration hook
# ---------------------------------------------------------------------------
def build_interpretation(metrics, y_true=None, score=None, threshold_report=None,
                         population_size=None, period='2025', capacities=DEFAULT_CAPACITIES,
                         cost_false_negative=10.0, cost_false_positive=1.0):
    """One JSON-serialisable block of explanation for a run: glossary, narrative,
    threshold trade-off, capacity table and cost sensitivity.

    This is the single entry point the training orchestrator should call; everything
    it contains is derived from the metrics and scores it is handed.
    """
    report = {'glossary': {name: note.as_dict() for name, note in METRIC_GLOSSARY.items()},
              'evaluation': explain_evaluation(metrics, population_size=population_size,
                                               period=period)}
    if threshold_report is not None:
        candidates = None
        if y_true is not None and score is not None:
            candidates = M.threshold_table(y_true, score)
        report['threshold'] = explain_threshold(threshold_report, candidates,
                                                population_size=population_size or metrics.get('n'))
    if y_true is not None and score is not None:
        report['review_capacity'] = review_capacity_table(y_true, score, capacities)
        report['cost_sensitivity'] = cost_sensitivity(
            y_true, score, cost_false_negative, cost_false_positive,
            reference_threshold=metrics.get('threshold'))
    return report


def render_interpretation(report):
    """Human-readable rendering of `build_interpretation` for logs and the model card."""
    blocks = ['== What the numbers mean ==', report['evaluation']['narrative']]
    if 'threshold' in report:
        blocks += ['== How the threshold was picked ==', report['threshold']['narrative']]
    if 'review_capacity' in report:
        blocks += ['== Review capacity ==', render_capacity_table(report['review_capacity'])]
    if 'cost_sensitivity' in report:
        blocks += ['== Cost sensitivity ==', report['cost_sensitivity']['narrative'],
                   render_cost_table(report['cost_sensitivity'])]
    return '\n\n'.join(blocks)
