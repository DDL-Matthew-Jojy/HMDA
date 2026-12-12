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


# --- pre-built splits and the bootstrap cap -------------------------------
def _write_splits(tmp_path, years=((2021, 2022, 2023), (2024,), (2025,)), rows=200):
    """Minimal cleaned splits on disk, in the shape build_clean_splits writes."""
    import pandas as pd
    rng = np.random.default_rng(0)
    for name, group in zip(('train', 'validation', 'holdout'), years):
        frame = pd.DataFrame({
            'denied': rng.integers(0, 2, rows),
            'source_year': rng.choice(group, rows),
            'loan_amount': rng.normal(3e5, 1e5, rows),
        })
        frame.to_parquet(tmp_path / f'{name}.parquet', index=False)
    return tmp_path


def test_load_splits_reads_and_validates_years(tmp_path):
    parts, manifest = train.load_splits(_write_splits(tmp_path))
    assert set(parts) == {'train', 'validation', 'holdout'}
    assert manifest['splits']['holdout']['years'] == [2025]
    assert manifest['splits']['train']['rows'] == 200
    assert manifest['splits']['train']['sha256']


def test_load_splits_rejects_a_year_in_the_wrong_partition(tmp_path):
    _write_splits(tmp_path, years=((2021, 2022, 2023), (2024,), (2024,)))
    with pytest.raises(ValueError, match='holdout split holds years'):
        train.load_splits(tmp_path)


def test_load_splits_names_the_build_command_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match='build_clean_splits'):
        train.load_splits(tmp_path)


def test_load_splits_rejects_a_single_class_split(tmp_path):
    import pandas as pd
    _write_splits(tmp_path)
    pd.DataFrame({'denied': [0] * 50, 'source_year': [2025] * 50,
                  'loan_amount': [1.0] * 50}).to_parquet(tmp_path / 'holdout.parquet', index=False)
    with pytest.raises(ValueError, match='empty or single-class'):
        train.load_splits(tmp_path)


def test_bootstrap_cap_returns_everything_when_it_already_fits():
    y = np.array([0, 1, 0, 1, 1])
    assert np.array_equal(train.M_sample_index(y, 1000, 42), np.arange(5))
    assert np.array_equal(train.M_sample_index(y, None, 42), np.arange(5))


def test_bootstrap_cap_preserves_the_denial_rate():
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.09, 200_000)
    index = train.M_sample_index(y, 20_000, 42)
    assert len(index) <= 20_200
    assert abs(y[index].mean() - y.mean()) < 0.005
    assert len(np.unique(index)) == len(index)          # no row drawn twice


def test_bootstrap_cap_is_deterministic():
    rng = np.random.default_rng(4)
    y = rng.binomial(1, 0.09, 50_000)
    assert np.array_equal(train.M_sample_index(y, 5_000, 7), train.M_sample_index(y, 5_000, 7))


def test_read_split_frame_avoids_object_columns(tmp_path):
    """Low-cardinality strings must arrive as Categorical, not Python objects.

    Reading them as objects is what produced 85 million string instances and an
    OOM kill on a Large tier; this is the regression guard.
    """
    import pandas as pd
    rows = 500
    pd.DataFrame({
        'denied': np.random.default_rng(0).integers(0, 2, rows),
        'source_year': [2025] * rows,
        'state_code': ['GA', 'CO', 'TX'] * (rows // 3) + ['GA'] * (rows % 3),
        'derived_race': ['White'] * rows,
        'income_missing': [0] * rows,
        'loan_amount': np.arange(rows, dtype=float),
    }).to_parquet(tmp_path / 'holdout.parquet', index=False)

    frame = train.read_split_frame(tmp_path / 'holdout.parquet')
    assert not [c for c in frame.columns if frame[c].dtype == object], 'object columns remain'
    assert str(frame.state_code.dtype) == 'category'
    assert str(frame.derived_race.dtype) == 'category'
    assert frame.denied.dtype == np.int8
    assert frame.source_year.dtype == np.int16
    assert frame.income_missing.dtype == np.int8
    assert frame.loan_amount.dtype == np.float64          # values must not be narrowed
    assert len(frame) == rows


def test_read_split_frame_preserves_values(tmp_path):
    import pandas as pd
    original = pd.DataFrame({'denied': [0, 1, 1], 'source_year': [2025] * 3,
                             'state_code': ['GA', 'TX', 'GA'],
                             'loan_amount': [1.5, 2.25, 3.125]})
    original.to_parquet(tmp_path / 'holdout.parquet', index=False)
    frame = train.read_split_frame(tmp_path / 'holdout.parquet')
    assert list(frame.state_code.astype(str)) == ['GA', 'TX', 'GA']
    assert list(frame.loan_amount) == [1.5, 2.25, 3.125]
    assert list(frame.denied) == [0, 1, 1]


def test_blocked_hessian_matches_single_shot():
    """Blocking the coefficient Hessian must not change the standard errors.

    The single-shot path built three full-size dense copies and died at 17.4 GB
    on the 12.2M-row cohort; blocking is the fix, so it has to be exact.
    """
    from pipeline.explain import logistic_coefficients
    from pipeline.models import build_logistic_regression
    import pandas as pd
    from pipeline.config import CATEGORICAL_FEATURES, MODEL_NUMERIC

    rng = np.random.default_rng(0)
    rows = 3000
    frame = pd.DataFrame({c: rng.normal(size=rows) for c in MODEL_NUMERIC})
    for c in CATEGORICAL_FEATURES:
        frame[c] = rng.choice(['a', 'b', 'c'], rows)
    y = rng.binomial(1, 0.2, rows)
    model = build_logistic_regression(max_iter=200).fit(frame, y)

    one = logistic_coefficients(model, frame, y, block_rows=10 ** 9)
    many = logistic_coefficients(model, frame, y, block_rows=251)
    a = np.array([t['std_error'] if t['std_error'] is not None else np.nan for t in one['terms']])
    b = np.array([t['std_error'] if t['std_error'] is not None else np.nan for t in many['terms']])
    assert np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True)
    assert [t['term'] for t in one['terms']] == [t['term'] for t in many['terms']]
