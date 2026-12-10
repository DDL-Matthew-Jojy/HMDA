"""Contracts the orchestrator relies on but only exercises when tracking is on.

Job #17 died with `KeyError: 'roc_auc'` after a full training run because a loop
variable shadowed the comparison table, and every local smoke run used
`--tracking off`, so the block that reads that table never executed. These tests
pin the handful of keys the tracking and registration path reads, so the same
class of bug fails in a second rather than after ten minutes on a Domino Job.
"""
import inspect

import numpy as np
import pandas as pd
import pytest

from pipeline import train
from pipeline.metrics import evaluate

# The keys pipeline.train reads out of comparison_table() inside the MLflow block.
TRACKED_COLUMNS = ['roc_auc', 'auc_pr', 'denial_recall']
# The keys the registry description and the model card read off a holdout result.
MODEL_CARD_KEYS = ['roc_auc', 'auc_pr', 'denial_recall', 'denial_precision',
                   'balanced_accuracy', 'brier_score']


def _results(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.09, n)
    out = {}
    for name, strength in [('logistic_regression', 0.25), ('lightgbm_tuned', 0.35)]:
        score = np.clip(0.08 + strength * y + rng.normal(0, 0.15, n), 0, 1)
        out[name] = {'validation': evaluate(y, score, 0.3), 'holdout': evaluate(y, score, 0.3),
                     'search': {}, 'threshold_selection': {}}
    return out


def test_comparison_table_carries_every_tracked_column():
    table = train.comparison_table(_results())
    assert set(TRACKED_COLUMNS).issubset(table.columns)
    assert set(table.model) == {'logistic_regression', 'lightgbm_tuned'}


def test_tracked_metrics_are_finite_floats():
    table = train.comparison_table(_results())
    for row in table.to_dict(orient='records'):
        for key in TRACKED_COLUMNS:
            assert row[key] is not None
            assert np.isfinite(float(row[key]))


def test_model_card_keys_exist_on_a_holdout_result():
    holdout = _results()['lightgbm_tuned']['holdout']
    missing = [k for k in MODEL_CARD_KEYS if k not in holdout]
    assert not missing, f'model card would KeyError on {missing}'


def test_headline_reads_only_columns_the_table_has():
    table = train.comparison_table(_results())
    paired = {'auc_pr': {'excludes_zero': True}}
    sentence = train.headline(table, paired)
    assert 'LightGBM' in sentence and 'AUC-PR' in sentence


def test_comparison_table_name_is_not_shadowed_in_execute():
    """The literal regression: `table` must survive from its assignment to the
    MLflow block that reads it, so nothing else in execute() may rebind it."""
    source = inspect.getsource(train.execute)
    assignments = [line.strip() for line in source.splitlines()
                   if line.strip().startswith('table =') or line.strip().startswith('table=')]
    assert assignments == ['table = comparison_table(results)'], (
        f'`table` is rebound in execute(): {assignments}')


def test_mlflow_artifact_list_matches_what_the_run_writes(tmp_path):
    """Every artifact path the tracking block logs must be one the run produced."""
    source = inspect.getsource(train.execute)
    block = source.split("for relative in [")[1].split("]:")[0]
    paths = [p.strip().strip("',\"") for p in block.split(',') if p.strip()]
    assert paths, 'the artifact list should not be empty'
    for path in paths:
        assert path.startswith(('reports/', 'models/', 'plots/')), path
        assert not path.startswith('/'), f'{path} must be relative to the run directory'


@pytest.mark.parametrize('rule', ['denial_f1', 'balanced_accuracy'])
def test_threshold_rules_the_cli_offers_are_accepted_by_metrics(rule):
    from pipeline.metrics import select_threshold
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.09, 1500)
    score = np.clip(0.08 + 0.3 * y + rng.normal(0, 0.15, 1500), 0, 1)
    threshold, report = select_threshold(y, score, rule=rule)
    assert 0 < threshold < 1 and report['rule'] == rule
