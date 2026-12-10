"""Tests for the metric-interpretation layer: counts, queue economics, cost trade-offs.

Synthetic fixtures only. The contract under test is that every statement is computed
from the metrics it describes -- so the counts in the narrative must reconcile with the
confusion matrix, and the business tables must behave the way a risk team expects
(capture rate grows with capacity, lift beats random, cheap misses push the threshold up).
"""
import json

import numpy as np
import pytest

from pipeline import interpretation as I
from pipeline import metrics as M


def scored(n=4000, seed=3, signal=0.35, prevalence=0.09):
    """Informative but imperfect denial scores at roughly the project's prevalence."""
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, prevalence, n)
    return y, np.clip(0.08 + signal * y + rng.normal(0, 0.15, n), 0, 1)


def random_scores(n=20000, seed=5, prevalence=0.09):
    rng = np.random.default_rng(seed)
    return rng.binomial(1, prevalence, n), rng.random(n)


# --- glossary --------------------------------------------------------------
def test_glossary_covers_every_metric_evaluate_returns():
    y, score = scored()
    keys = set(M.evaluate(y, score, 0.26)) - I.STRUCTURAL_KEYS
    assert keys <= set(I.METRIC_GLOSSARY), sorted(keys - set(I.METRIC_GLOSSARY))


@pytest.mark.parametrize('name,note', sorted(I.METRIC_GLOSSARY.items()))
def test_every_glossary_entry_is_populated(name, note):
    entry = note.as_dict()
    assert set(entry) == {'what_it_measures', 'business_meaning', 'common_misreading',
                          'why_it_matters_here'}
    assert all(len(text) > 40 for text in entry.values())


def test_roc_auc_glossary_warns_against_reading_it_as_accuracy():
    note = I.METRIC_GLOSSARY['roc_auc'].common_misreading.lower()
    assert 'not accuracy' in note and 'ranking' in note
    assert 'randomly chosen denied' in note
    assert 'threshold' in note and 'imbalance' in note


def test_accuracy_glossary_names_the_always_approve_baseline():
    note = I.METRIC_GLOSSARY['accuracy'].common_misreading
    assert '91.3%' in note and 'useless' in note.lower()
    assert '0.0 denial recall' in note


# --- narrative -------------------------------------------------------------
def test_narrative_counts_reconcile_with_the_confusion_matrix():
    y, score = scored()
    result = M.evaluate(y, score, 0.26)
    (tn, fp), (fn, tp) = result['confusion_matrix']
    explained = I.explain_evaluation(result, period='2025')
    counts = explained['counts']
    assert (counts['true_negatives'], counts['false_positives'],
            counts['false_negatives'], counts['true_positives']) == (tn, fp, fn, tp)
    assert counts['actual_denials'] == tp + fn
    assert counts['flagged'] == tp + fp
    assert counts['population'] == len(y)
    # the sentences quote those same counts
    assert f'{tp + fn:,} applications that were actually denied in 2025' in explained['narrative']
    assert f'the model flags {tp:,}' in explained['narrative']
    assert f'flagged queue of {tp + fp:,} files' in explained['narrative']
    assert f'{fn:,} real denials' in explained['narrative']


def test_narrative_restates_counts_on_a_stated_population():
    y, score = scored()
    result = M.evaluate(y, score, 0.26)
    base = I.explain_evaluation(result)['counts']
    scaled = I.explain_evaluation(result, population_size=4 * len(y))['counts']
    assert scaled['population'] == pytest.approx(4 * base['population'], abs=4)
    assert scaled['true_positives'] == pytest.approx(4 * base['true_positives'], abs=2)
    # queue arithmetic still closes after rounding
    assert scaled['flagged'] == scaled['true_positives'] + scaled['false_positives']
    assert scaled['population'] == scaled['actual_denials'] + scaled['actual_approvals']


def test_narrative_states_the_ranking_reading_of_roc_auc():
    y, score = scored()
    narrative = I.explain_evaluation(M.evaluate(y, score, 0.26))['narrative']
    assert 'RANKING statistic, not a share of correct decisions' in narrative
    assert 'the denied one the higher denial score' in narrative


def test_narrative_computes_the_always_approve_accuracy_from_prevalence():
    y, score = scored()
    result = M.evaluate(y, score, 0.26)
    narrative = I.explain_evaluation(result)['narrative']
    assert f"would score {1 - result['denial_prevalence']:.4f} accuracy" in narrative
    assert 'always predicted' in narrative


def test_narrative_queue_lift_matches_precision_over_prevalence():
    y, score = scored()
    result = M.evaluate(y, score, 0.26)
    explained = I.explain_evaluation(result)
    assert explained['queue_lift_vs_random'] == pytest.approx(
        result['denial_precision'] / result['denial_prevalence'])


def test_explain_evaluation_requires_a_confusion_matrix():
    with pytest.raises(ValueError, match='confusion_matrix'):
        I.explain_evaluation({'roc_auc': 0.8, 'threshold': 0.26})


# --- threshold -------------------------------------------------------------
def test_threshold_explanation_states_rule_grid_tie_break_and_trade_offs():
    y, score = scored()
    threshold, report = M.select_threshold(y, score)
    explained = I.explain_threshold(report, M.threshold_table(y, score), population_size=len(y))
    assert explained['threshold'] == threshold
    assert 'VALIDATION split only' in explained['narrative']
    assert 'lowest threshold' in explained['narrative']
    assert 'from 0.01 to 0.99 in steps of 0.01' in explained['narrative']
    assert explained['neighbours'], 'nearby thresholds should be shown'
    lower = [n for n in explained['neighbours'] if n['offset'] < 0]
    higher = [n for n in explained['neighbours'] if n['offset'] > 0]
    # a lower cut always buys recall and costs workload; a higher cut does the reverse
    assert all(n['delta_denial_recall'] >= 0 and n['queue_size_ratio'] >= 1 for n in lower)
    assert all(n['delta_denial_recall'] <= 0 and n['queue_size_ratio'] <= 1 for n in higher)
    assert all(n['queue_size'] > 0 for n in explained['neighbours'])


def test_threshold_explanation_admits_the_validation_optimism():
    y, score = scored()
    _, report = M.select_threshold(y, score)
    narrative = I.explain_threshold(report)['narrative']
    assert 'early-stopping' in narrative and 'optimistic' in narrative


def test_threshold_explanation_reports_a_recall_floor_when_one_was_used():
    y, score = scored()
    _, report = M.select_threshold(y, score, min_denial_recall=0.8)
    explained = I.explain_threshold(report)
    assert explained['min_denial_recall'] == 0.8
    assert 'denial-recall floor of 0.8' in explained['narrative']


# --- review capacity -------------------------------------------------------
def test_capture_rate_is_monotone_non_decreasing_in_capacity():
    y, score = scored(n=6000, seed=9)
    table = I.review_capacity_table(y, score, capacities=(0.10, 0.01, 0.05, 0.02, 0.25))
    reviews = [row['reviews'] for row in table['rows']]
    captures = [row['capture_rate'] for row in table['rows']]
    assert reviews == sorted(reviews)
    assert all(b >= a for a, b in zip(captures, captures[1:]))
    assert all(0 <= c <= 1 for c in captures)


def test_capacity_rows_reconcile_captured_missed_and_precision():
    y, score = scored(n=6000, seed=9)
    table = I.review_capacity_table(y, score)
    for row in table['rows']:
        assert row['denials_captured'] + row['denials_missed'] == table['denials']
        assert row['queue_precision'] == pytest.approx(row['denials_captured'] / row['reviews'])
        assert row['capture_rate'] == pytest.approx(row['denials_captured'] / table['denials'])
        assert row['lift_vs_random'] == pytest.approx(row['queue_precision'] / table['prevalence'])


def test_lift_beats_random_for_an_informative_score():
    y, score = scored(n=8000, seed=12)
    table = I.review_capacity_table(y, score)
    assert all(row['lift_vs_random'] > 1.5 for row in table['rows'])


def test_lift_is_about_one_for_a_random_score():
    y, score = random_scores()
    table = I.review_capacity_table(y, score, capacities=(0.05, 0.10, 0.25))
    for row in table['rows']:
        assert 0.75 < row['lift_vs_random'] < 1.25
        assert row['capture_rate'] == pytest.approx(row['share_of_population'], abs=0.03)


def test_capacity_accepts_absolute_file_counts():
    y, score = scored(n=2000, seed=4)
    table = I.review_capacity_table(y, score, capacities=(100, 250, 10_000))
    assert [row['reviews'] for row in table['rows']] == [100, 250, 2000]   # clipped to population


def test_capacity_rejects_a_cohort_with_no_denials():
    with pytest.raises(ValueError, match='No denials'):
        I.review_capacity_table(np.zeros(50, dtype=int), np.linspace(0, 1, 50))


# --- cost sensitivity ------------------------------------------------------
def test_cost_optimal_threshold_falls_as_a_missed_denial_gets_more_expensive():
    y, score = scored(n=6000, seed=15)
    thresholds = [I.cost_sensitivity(y, score, cost_false_negative=c, cost_false_positive=1.0,
                                     ratios=(1, 5))['optimal_threshold']
                  for c in (1, 2, 5, 10, 25, 50)]
    assert all(b <= a for a, b in zip(thresholds, thresholds[1:])), thresholds
    assert thresholds[-1] < thresholds[0], 'a costly miss must widen the queue'


def test_cost_table_recall_rises_and_missed_denials_fall_with_the_ratio():
    y, score = scored(n=6000, seed=15)
    rows = I.cost_sensitivity(y, score)['table']
    assert [r['cost_ratio'] for r in rows] == sorted(r['cost_ratio'] for r in rows)
    assert all(b['threshold'] <= a['threshold'] for a, b in zip(rows, rows[1:]))
    assert all(b['denial_recall'] >= a['denial_recall'] for a, b in zip(rows, rows[1:]))
    assert all(b['missed_denials'] <= a['missed_denials'] for a, b in zip(rows, rows[1:]))


def test_cost_sensitivity_names_the_cost_ratio_as_a_business_input():
    y, score = scored(n=4000, seed=16)
    result = I.cost_sensitivity(y, score, reference_threshold=0.26)
    assert 'BUSINESS input the model cannot supply' in result['narrative']
    assert 'denial F1' in result['narrative']
    assert result['implied_ratio']['threshold'] == 0.26
    assert result['implied_ratio']['low'] >= 1


def test_cost_optimal_point_really_minimises_the_stated_cost():
    y, score = scored(n=3000, seed=17)
    result = I.cost_sensitivity(y, score, cost_false_negative=8.0, cost_false_positive=1.0)
    best = result['optimal_point']['expected_cost']
    for threshold in np.round(np.arange(0.05, 0.95, 0.05), 2):
        point = M.at_threshold(y, score, threshold)
        (_, fp), (fn, _) = point['confusion_matrix']
        assert 8.0 * fn + fp >= best - 1e-9


def test_cost_sensitivity_rejects_non_positive_costs():
    y, score = scored(n=500, seed=18)
    with pytest.raises(ValueError, match='positive'):
        I.cost_sensitivity(y, score, cost_false_negative=0)


# --- integration hook ------------------------------------------------------
def test_build_interpretation_assembles_every_section_and_serialises():
    y, score = scored(n=3000, seed=21)
    threshold, report = M.select_threshold(y, score)
    result = M.evaluate(y, score, threshold)
    block = I.build_interpretation(result, y, score, report, period='2025')
    assert set(block) == {'glossary', 'evaluation', 'threshold', 'review_capacity',
                          'cost_sensitivity'}
    assert set(block['glossary']) == set(I.METRIC_GLOSSARY)
    json.dumps(block)                               # must be safe to log as a run artifact
    rendered = I.render_interpretation(block)
    assert 'What the numbers mean' in rendered and 'Review capacity' in rendered
    assert 'decision support for retrospective portfolio monitoring' in rendered
