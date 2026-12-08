"""Tests for the v2 pipeline: leakage policy, cleaning, metrics, fairness, scoring."""
import numpy as np
import pandas as pd
import pytest

from pipeline import metrics as M
from pipeline.cleaning import DTI_BANDS, clean, clean_records, split
from pipeline.config import FEATURES, LEAKY_COLUMNS, PROTECTED_COLUMNS, assert_no_leakage
from pipeline.fairness import build_report
from pipeline.models import PlattCalibrated


def raw_rows(n=400, seed=0):
    """Synthetic frame with the raw HMDA column names. Fixtures only, never data."""
    rng = np.random.default_rng(seed)
    action = rng.choice([1, 2, 3], n, p=[0.85, 0.03, 0.12])
    return pd.DataFrame({
        'action_taken': action,
        'loan_amount': rng.integers(50_000, 900_000, n).astype(str),
        'income': rng.integers(20, 400, n).astype(str),
        'combined_loan_to_value_ratio': rng.choice(['80', '96.5', 'Exempt', None, '900'], n),
        'property_value': rng.integers(80_000, 1_200_000, n).astype(str),
        'loan_term': rng.choice(['360', '180', 'Exempt', None], n),
        'debt_to_income_ratio': rng.choice(['43', '<20%', '30%-<36%', '>60%', 'Exempt', None], n),
        'loan_type': rng.choice(['1', '2', '3', '4'], n),
        'total_units': rng.choice(['1', '2'], n),
        'state_code': rng.choice(['GA', 'CO', 'TX'], n),
        'derived_race': rng.choice(['White', 'Black or African American', 'Asian', 'Race Not Available'], n),
        'derived_ethnicity': rng.choice(['Hispanic or Latino', 'Not Hispanic or Latino'], n),
        'derived_sex': rng.choice(['Male', 'Female', 'Joint'], n),
        'applicant_age': rng.choice(['25-34', '35-44', '65-74', '8888'], n),
        'denial_reason_1': np.where(action == 3, '1', '10'),
        'interest_rate': rng.normal(6.5, 1, n).round(3).astype(str),
        'lei': 'X' * 20,
    })


# --- leakage policy --------------------------------------------------------
@pytest.mark.parametrize('column', ['denial_reason_1', 'denial_reason_3', 'interest_rate',
                                    'rate_spread', 'action_taken', 'aus_2', 'purchaser_type'])
def test_leakage_guard_rejects_blocked_columns(column):
    with pytest.raises(ValueError, match='Leakage guard'):
        assert_no_leakage(FEATURES + [column], 'test')


def test_leakage_guard_sees_through_column_transformer_prefixes():
    with pytest.raises(ValueError, match='Leakage guard'):
        assert_no_leakage(['numeric__loan_amount', 'categorical__denial_reason_1'], 'test')


def test_leakage_guard_passes_the_real_feature_list():
    assert assert_no_leakage(FEATURES, 'test')


def test_denial_reason_and_interest_rate_are_policy_blocked():
    assert 'denial_reason_1' in LEAKY_COLUMNS
    assert 'interest_rate' in LEAKY_COLUMNS


def test_cleaned_frame_excludes_leaky_and_protected_columns_from_features():
    cleaned, _ = clean(raw_rows(), year=2025)
    assert set(FEATURES).isdisjoint(LEAKY_COLUMNS)
    assert set(FEATURES).isdisjoint(PROTECTED_COLUMNS)
    # protected attributes are retained for the audit, just not as features
    assert set(PROTECTED_COLUMNS).issubset(cleaned.columns)


# --- cleaning --------------------------------------------------------------
def test_sentinels_become_missing_not_categories():
    cleaned, report = clean(raw_rows(), year=2025)
    assert cleaned['ltv'].isna().sum() > 0
    assert cleaned['ltv_missing'].isin([0, 1]).all()
    assert cleaned['reporter_claimed_exempt'].sum() > 0
    assert report['out_of_range']['ltv'] > 0        # the 900% LTV is rejected


def test_dti_is_split_into_numeric_and_band():
    cleaned, _ = clean(raw_rows(), year=2025)
    assert set(cleaned['dti_band'].dropna().astype(str)) <= set(DTI_BANDS) | {'Missing'}
    exact = cleaned.loc[cleaned['dti_band'].astype(str) == '36%-<50%', 'dti_pct'].dropna()
    assert ((exact >= 36) & (exact < 50)).all()


def test_target_is_denial():
    cleaned, _ = clean(raw_rows(), year=2025)
    assert cleaned['denied'].eq(cleaned['action_taken'].eq(3).astype(int)).all()


def test_split_is_temporal_and_disjoint():
    frames = []
    for year in [2021, 2022, 2023, 2024, 2025]:
        part, _ = clean(raw_rows(seed=year), year=year)
        frames.append(part)
    parts = split(pd.concat(frames, ignore_index=True), [2021, 2022, 2023], 2024, 2025)
    assert parts['validation'].source_year.eq(2024).all()
    assert parts['holdout'].source_year.eq(2025).all()
    assert set(parts['train'].source_year) == {2021, 2022, 2023}


# --- scoring path ----------------------------------------------------------
def test_clean_records_matches_the_training_feature_contract():
    frame, _ = clean_records({'loan_amount': 355000, 'income': 95,
                              'combined_loan_to_value_ratio': 96.5, 'property_value': 370000,
                              'loan_term': 360, 'debt_to_income_ratio': '43',
                              'loan_type': '1', 'total_units': '1', 'state_code': 'GA'})
    assert list(frame.columns) == FEATURES
    assert len(frame) == 1


@pytest.mark.parametrize('field', ['denial_reason_1', 'interest_rate', 'derived_race', 'lei'])
def test_clean_records_rejects_blocked_and_unknown_fields(field):
    with pytest.raises(ValueError):
        clean_records({'loan_amount': 355000, field: 'x'})


def test_clean_records_rejects_empty_payloads():
    with pytest.raises(ValueError):
        clean_records([])


# --- metrics ---------------------------------------------------------------
def scored(n=2000, seed=3):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.09, n)
    return y, np.clip(0.08 + 0.35 * y + rng.normal(0, 0.15, n), 0, 1)


def test_auc_pr_is_reported_against_prevalence():
    y, score = scored()
    result = M.threshold_free(y, score)
    assert result['auc_pr_baseline'] == pytest.approx(y.mean())
    assert result['auc_pr_lift'] == pytest.approx(result['auc_pr'] / y.mean())


def test_confusion_matrix_orientation_and_denial_recall():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.9, 0.9, 0.1])
    point = M.at_threshold(y, score, 0.5)
    assert point['confusion_matrix'] == [[1, 1], [1, 1]]
    assert point['denial_recall'] == pytest.approx(0.5)
    assert point['approval_recall'] == pytest.approx(0.5)


def test_threshold_selection_honours_a_recall_floor():
    y, score = scored()
    _, unconstrained = M.select_threshold(y, score)
    threshold, info = M.select_threshold(y, score, min_denial_recall=0.9)
    assert info['selected']['denial_recall'] >= 0.9
    assert threshold <= unconstrained['selected']['threshold']


def test_metrics_reject_scores_outside_zero_one():
    with pytest.raises(ValueError):
        M.threshold_free([0, 1], np.array([0.5, 1.5]))


def test_paired_bootstrap_direction_favours_the_better_model():
    y, good = scored()
    rng = np.random.default_rng(7)
    noise = np.clip(rng.random(len(y)), 0, 1)
    result = M.delong_free_comparison(y, noise, good, n_resamples=60)
    assert result['roc_auc']['mean_difference'] > 0
    assert result['auc_pr']['excludes_zero']


# --- calibration -----------------------------------------------------------
class _ConstantRanker:
    def __init__(self, score):
        self.score = np.asarray(score)

    def predict_proba(self, X):
        return np.column_stack([1 - self.score, self.score])


def test_platt_calibration_preserves_ranking_metrics():
    y, score = scored(n=3000, seed=11)
    calibrator = PlattCalibrated(_ConstantRanker(score)).fit(np.zeros((len(y), 1)), y)
    calibrated = calibrator.predict_proba(np.zeros((len(y), 1)))[:, 1]
    before, after = M.threshold_free(y, score), M.threshold_free(y, calibrated)
    assert after['roc_auc'] == pytest.approx(before['roc_auc'], abs=1e-9)
    assert after['auc_pr'] == pytest.approx(before['auc_pr'], abs=1e-9)
    assert after['brier_score'] <= before['brier_score'] + 1e-9


# --- fairness --------------------------------------------------------------
def fairness_fixture():
    cleaned, _ = clean(raw_rows(n=3000, seed=5), year=2025)
    rng = np.random.default_rng(1)
    # Deliberately biased scores: one group is pushed towards denial.
    bump = cleaned['derived_race'].eq('Black or African American').to_numpy() * 0.25
    score = np.clip(0.08 + 0.3 * cleaned['denied'].to_numpy() + bump + rng.normal(0, 0.05, len(cleaned)), 0, 1)
    return cleaned, score


def test_fairness_report_covers_every_axis_and_intersection():
    cleaned, score = fairness_fixture()
    report = build_report(cleaned, score, 0.3, bootstrap=False, run_proxy_probe=False)
    assert set(report['axes']) == set(PROTECTED_COLUMNS)
    assert report['intersections']
    for entry in report['axes'].values():
        assert entry['reference_group'] is not None


def test_fairness_detects_an_injected_selection_disparity():
    cleaned, score = fairness_fixture()
    report = build_report(cleaned, score, 0.3, bootstrap=False, run_proxy_probe=False)
    race = report['axes']['derived_race']
    target = [c for c in race['comparisons'] if c['group'] == 'Black or African American']
    assert target, 'the biased group should be eligible for comparison'
    assert target[0]['adverse_impact_ratio'] < 1.0
    assert target[0]['statistical_parity_difference'] > 0
    assert race['worst_case']['min_adverse_impact_ratio'] <= target[0]['adverse_impact_ratio']


def test_small_groups_are_flagged_and_excluded_from_gaps():
    cleaned, score = fairness_fixture()
    cleaned.loc[cleaned.index[:5], 'derived_race'] = 'Tiny Group'
    report = build_report(cleaned, score, 0.3, bootstrap=False, run_proxy_probe=False)
    race = report['axes']['derived_race']
    tiny = [g for g in race['groups'] if g['group'] == 'Tiny Group'][0]
    assert tiny['small_group'] is True
    assert 'Tiny Group' not in [c['group'] for c in race['comparisons']]


def test_undefined_rates_stay_null():
    cleaned, score = fairness_fixture()
    cleaned['denied'] = 0                      # no denials anywhere
    report = build_report(cleaned, score, 0.3, bootstrap=False, run_proxy_probe=False)
    for group in report['axes']['derived_sex']['groups']:
        assert group['denial_recall'] is None
        assert group['roc_auc'] is None
