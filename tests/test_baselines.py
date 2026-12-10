"""Tests for the regularised linear baseline family and its selection report.

Fixtures are small synthetic frames that satisfy the feature contract; the real
cohort is never touched here.
"""
import math

import numpy as np
import pandas as pd
import pytest

from pipeline import baselines as B
from pipeline.config import (CATEGORICAL_FEATURES, FEATURES, INDICATOR_FEATURES, MODEL_NUMERIC,
                             NUMERIC_FEATURES)
from pipeline.models import build_logistic_regression


def feature_fixture(n=600, seed=0):
    """A frame with exactly FEATURES and a label driven by two of them plus noise."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    frame = pd.DataFrame({name: rng.normal(size=n) for name in NUMERIC_FEATURES})
    frame['ltv'] = 60 + 15 * signal                      # the one informative numeric
    for name in INDICATOR_FEATURES:
        frame[name] = rng.integers(0, 2, n)
    frame['loan_type'] = rng.choice(['1', '2', '3'], n)
    frame['total_units'] = rng.choice(['1', '2'], n)
    frame['dti_band'] = rng.choice(['<20%', '30%-<36%', '36%-<50%', '>60%'], n)
    frame['state_code'] = rng.choice(['GA', 'CO', 'TX', 'NY'], n)
    logit = -1.8 + 1.1 * signal + 0.8 * frame['loan_type'].eq('2')
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return frame[FEATURES], y


@pytest.fixture(scope='module')
def splits():
    X_train, y_train = feature_fixture(n=800, seed=1)
    X_validation, y_validation = feature_fixture(n=400, seed=2)
    X_holdout, y_holdout = feature_fixture(n=400, seed=3)
    return (X_train, y_train), (X_validation, y_validation), (X_holdout, y_holdout)


@pytest.fixture(scope='module')
def tuned(splits):
    (X_train, y_train), (X_validation, y_validation), _ = splits
    return B.tune_linear_models(X_train, y_train, X_validation, y_validation,
                                n_trials=4, timeout=60, search_subsample=None)


# --- the family spec -------------------------------------------------------
def test_candidates_cover_the_whole_regularised_family():
    penalties = {c.penalty for c in B.LINEAR_CANDIDATES}
    assert penalties == {None, 'l1', 'l2', 'elasticnet'}
    elastic = [c for c in B.LINEAR_CANDIDATES if c.penalty == 'elasticnet'][0]
    assert elastic.solver == 'saga' and elastic.l1_ratio_bounds is not None
    assert [c for c in B.LINEAR_CANDIDATES if c.penalty == 'l1'][0].solver in {'saga', 'liblinear'}
    assert all(c.spec(1.0, 0.5)['class_weight'] == 'balanced' for c in B.LINEAR_CANDIDATES)


@pytest.mark.parametrize('penalty,solver,l1_ratio', [('l2', 'lbfgs', None), ('l1', 'liblinear', None),
                                                     ('elasticnet', 'saga', 0.5), (None, 'lbfgs', None)])
def test_every_penalty_shares_the_baseline_preprocessing_contract(penalty, solver, l1_ratio):
    reference = build_logistic_regression().named_steps['preprocess']
    candidate = B.build_penalised_logistic(penalty=penalty, C=0.5, solver=solver,
                                           l1_ratio=l1_ratio).named_steps['preprocess']
    assert [(name, columns) for name, _, columns in candidate.transformers] == \
           [(name, columns) for name, _, columns in reference.transformers]
    assert candidate.transformers[0][2] == MODEL_NUMERIC
    assert candidate.transformers[1][2] == CATEGORICAL_FEATURES
    encoder = candidate.named_transformers_['categorical'] if hasattr(candidate, 'named_transformers_') \
        else candidate.transformers[1][1]
    assert encoder.drop == 'first' and encoder.min_frequency == 50


def test_seed_and_class_weight_come_from_config():
    classifier = B.build_penalised_logistic(penalty='l1', solver='liblinear').named_steps['classifier']
    assert classifier.class_weight == 'balanced'
    assert classifier.random_state == B.SEED


# --- sparsity: the point of L1 --------------------------------------------
def test_l1_is_sparser_than_l2_at_comparable_C(splits):
    (X_train, y_train), _, _ = splits
    l1 = B.build_penalised_logistic(penalty='l1', C=0.02, solver='liblinear').fit(X_train, y_train)
    l2 = B.build_penalised_logistic(penalty='l2', C=0.02, solver='lbfgs').fit(X_train, y_train)
    sparse, dense = B.coefficient_summary(l1), B.coefficient_summary(l2)
    assert sparse['n_coefficients'] == dense['n_coefficients']
    assert sparse['n_nonzero_coefficients'] < dense['n_nonzero_coefficients']
    assert dense['sparsity'] == 0.0            # ridge shrinks but never drops a term
    assert 0.0 < sparse['sparsity'] <= 1.0


# --- the search ------------------------------------------------------------
def test_elastic_net_l1_ratio_is_actually_searched(splits):
    (X_train, y_train), (X_validation, y_validation), _ = splits
    elastic = [c for c in B.LINEAR_CANDIDATES if c.penalty == 'elasticnet']
    _, best_spec, report = B.tune_linear_models(X_train, y_train, X_validation, y_validation,
                                                candidates=elastic, n_trials=5, timeout=60,
                                                search_subsample=None)
    trials = report['families']['elastic_net']['search_trials']
    assert len({round(t['l1_ratio'], 6) for t in trials}) > 1
    assert len({round(t['C'], 6) for t in trials}) > 1
    low, high = B.L1_RATIO_BOUNDS
    assert low <= best_spec['l1_ratio'] <= high
    assert B.C_BOUNDS[0] <= best_spec['C'] <= B.C_BOUNDS[1]


def test_report_records_every_family_and_every_required_number(tuned):
    _, _, report = tuned
    assert set(report['families']) == {c.name for c in B.LINEAR_CANDIDATES}
    for name, family in report['families'].items():
        for key in ('validation_auc_pr', 'validation_roc_auc', 'n_nonzero_coefficients',
                    'n_coefficients', 'fit_seconds', 'penalty', 'solver', 'converged'):
            assert key in family, f'{name} is missing {key}'
        assert math.isfinite(family['validation_auc_pr'])
        assert family['fit_seconds'] >= 0
        assert family['n_train_rows'] == report['n_train_rows']     # refit on the full split
    assert report['best_family'] in report['families']
    assert report['families'][report['best_family']]['validation_auc_pr'] == \
        max(f['validation_auc_pr'] for f in report['families'].values())


def test_unregularised_reference_is_fitted_but_not_searched(tuned):
    _, _, report = tuned
    reference = report['families']['unregularised']
    assert reference['penalty'] is None and reference['C'] is None
    assert reference['search'] is None and reference['search_trials'] == []


def test_best_estimator_is_fitted_and_matches_the_best_spec(tuned):
    estimator, best_spec, report = tuned
    classifier = estimator.named_steps['classifier']
    assert classifier.penalty == best_spec['penalty']
    assert hasattr(classifier, 'coef_')
    if best_spec['penalty'] is not None:
        assert classifier.C == pytest.approx(best_spec['C'])


def test_the_refit_gets_a_larger_iteration_cap_than_the_search(splits):
    (X_train, y_train), (X_validation, y_validation), _ = splits
    elastic = [c for c in B.LINEAR_CANDIDATES if c.penalty == 'elasticnet'][0]
    assert elastic.final_max_iter > elastic.max_iter == B.SOLVER_MAX_ITER['saga']
    _, _, report = B.tune_linear_models(X_train, y_train, X_validation, y_validation,
                                        candidates=[elastic], n_trials=2, timeout=60,
                                        search_subsample=None)
    family = report['families']['elastic_net']
    assert family['search_max_iter'] == elastic.max_iter
    assert family['max_iter'] == elastic.final_max_iter
    assert all(t['max_iter'] == elastic.max_iter for t in family['search_trials'])


def test_search_subsample_never_touches_validation(splits):
    (X_train, y_train), (X_validation, y_validation), _ = splits
    _, _, report = B.tune_linear_models(X_train, y_train, X_validation, y_validation,
                                        candidates=[B.LINEAR_CANDIDATES[1]], n_trials=2,
                                        timeout=60, search_subsample=300)
    assert 'search only' in report['subsampling']
    assert report['n_validation_rows'] == len(X_validation)
    assert report['families']['l2']['n_train_rows'] == len(X_train)   # refit is on everything
    assert all(t['n_train_rows'] == 300 for t in report['families']['l2']['search_trials'])


# --- the justification -----------------------------------------------------
def test_selection_report_covers_every_family_plus_the_lightgbm_slot(tuned, splits):
    _, _, report = tuned
    _, _, holdout = splits
    selection = B.selection_report(report, holdout=holdout,
                                   lightgbm={'name': 'lightgbm_tuned',
                                             'validation': {'auc_pr': 0.9, 'roc_auc': 0.95},
                                             'holdout': {'auc_pr': 0.9, 'roc_auc': 0.95}})
    families = {row['family'] for row in selection['rows']}
    assert families == {c.name for c in B.LINEAR_CANDIDATES} | {'lightgbm_tuned'}
    for row in selection['rows']:
        if row['family'] != 'lightgbm_tuned':
            assert row['holdout_auc_pr'] is not None and row['holdout_roc_auc'] is not None
            assert row['n_nonzero_coefficients'] <= row['n_coefficients']
    assert selection['winner'] == 'lightgbm_tuned'
    assert 'ECOA' in selection['interpretability_note']
    assert 'adverse-action' in selection['interpretability_note']
    frame = B.selection_frame(selection)
    assert len(frame) == len(selection['rows'])
    assert frame.iloc[0]['family'] == 'lightgbm_tuned'              # sorted by holdout AUC-PR
    assert selection['rows'][0]['family'] in B.markdown_table(selection)


def test_verdict_is_computed_from_the_numbers_not_asserted(tuned, splits):
    _, _, report = tuned
    _, _, holdout = splits
    linear_wins = B.selection_report(report, holdout=holdout,
                                     lightgbm={'holdout': {'auc_pr': 0.01, 'roc_auc': 0.5},
                                               'validation': {'auc_pr': 0.01, 'roc_auc': 0.5}})
    tree_wins = B.selection_report(report, holdout=holdout,
                                   lightgbm={'holdout': {'auc_pr': 0.99, 'roc_auc': 0.99},
                                             'validation': {'auc_pr': 0.99, 'roc_auc': 0.99}})
    assert linear_wins['winner'] != tree_wins['winner']
    assert linear_wins['verdict'] != tree_wins['verdict']
    assert 'no accuracy argument' in linear_wins['verdict']
    assert 'has to justify giving up direct coefficient' in tree_wins['verdict']
    assert linear_wins['winner'] in linear_wins['verdict']


def test_selection_report_falls_back_to_validation_without_a_holdout(tuned):
    _, _, report = tuned
    selection = B.selection_report(report)
    assert selection['criterion'].startswith('validation')
    assert all(row['holdout_auc_pr'] is None for row in selection['rows'])
    assert 'validation split' in selection['verdict']


def test_caveats_surface_non_convergence_and_subsampling(tuned):
    _, _, report = tuned
    selection = B.selection_report(report)
    unconverged = [name for name, f in report['families'].items() if not f['converged']]
    assert bool(unconverged) == any('without converging' in note for note in selection['caveats'])


# --- MLflow payloads -------------------------------------------------------
def _assert_flat(params, metrics):
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in params.items())
    assert all(isinstance(k, str) for k in metrics)
    assert all(isinstance(v, float) and math.isfinite(v) for v in metrics.values())
    assert not any(isinstance(v, (dict, list, tuple)) for v in {**params, **metrics}.values())


def test_mlflow_payload_from_a_tuning_report_is_flat_and_finite(tuned):
    _, _, report = tuned
    params, metrics = B.mlflow_payload(report)
    _assert_flat(params, metrics)
    for name in report['families']:
        assert f'linear.{name}.validation_auc_pr' in metrics
        assert f'linear.{name}.n_nonzero_coefficients' in metrics
        assert f'linear.{name}.penalty' in params or name == 'unregularised'
    assert params['linear.best_family'] == report['best_family']


def test_mlflow_payload_from_a_selection_report_is_flat_and_finite(tuned, splits):
    _, _, report = tuned
    _, _, holdout = splits
    selection = B.selection_report(report, holdout=holdout)
    params, metrics = B.mlflow_payload(selection, prefix='selection')
    _assert_flat(params, metrics)
    assert params['selection.winner'] == selection['winner']
    assert any(k.endswith('.holdout_auc_pr') for k in metrics)


def test_child_run_payloads_are_one_per_family(tuned):
    _, _, report = tuned
    payloads = B.child_run_payloads(report)
    assert {p['run_name'] for p in payloads} == {f'linear_{n}' for n in report['families']}
    for payload in payloads:
        _assert_flat(payload['params'], payload['metrics'])
        assert payload['tags']['hmda.model_family'] in report['families']
        assert payload['metrics']['linear.validation_auc_pr'] is not None


def test_json_report_drops_the_fitted_estimators(tuned):
    _, _, report = tuned
    import json
    assert 'estimators' in report
    assert 'estimators' not in B.json_report(report)
    json.dumps(B.json_report(report))        # must not raise
