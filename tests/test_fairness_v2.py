"""Named fairness metrics and the data-vs-model bias decomposition.

Synthetic fixtures only - every frame here is constructed in-test, never loaded,
so the arithmetic being asserted is arithmetic the test itself injected.
"""
import numpy as np
import pandas as pd
import pytest

from pipeline import bias_decomposition as BD
from pipeline import fairness as F


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def cohort(race, denied, score, ethnicity=None, sex=None, age=None,
           dti_band=None, ltv=None, income=None):
    """A minimal frame with the columns fairness/bias_decomposition consume."""
    n = len(race)
    return pd.DataFrame({
        'denied': np.asarray(denied, dtype=int),
        'derived_race': list(race),
        'derived_ethnicity': list(ethnicity) if ethnicity is not None else ['Not Hispanic or Latino'] * n,
        'derived_sex': list(sex) if sex is not None else ['Male'] * n,
        'applicant_age': list(age) if age is not None else ['35-44'] * n,
        'dti_band': list(dti_band) if dti_band is not None else ['36%-<50%'] * n,
        'ltv': np.asarray(ltv, dtype=float) if ltv is not None else np.full(n, 85.0),
        'income_thousands': np.asarray(income, dtype=float) if income is not None else np.full(n, 100.0),
    }), np.asarray(score, dtype=float)


def _repeat_pattern(n, positives):
    """Exactly `positives` ones out of `n`, deterministically placed."""
    out = np.zeros(n, dtype=int)
    out[:positives] = 1
    return out


def selection_fixture():
    """Reference group approved 90% of the time, group B 70%, by construction.

    Scores are 0.9 for a flagged row and 0.1 otherwise, so at threshold 0.5 the
    predicted denial counts are exactly the ones placed here.
    """
    race, denied, score = [], [], []
    for group, n, flagged, denials in [('White', 1000, 100, 120), ('Black or African American', 500, 150, 100)]:
        predicted = _repeat_pattern(n, flagged)
        # Put the actual denials at the other end so TPR/FPR are well defined and
        # both classes are present in every group.
        actual = np.zeros(n, dtype=int)
        actual[-denials:] = 1
        race += [group] * n
        denied += list(actual)
        score += list(np.where(predicted == 1, 0.9, 0.1))
    return cohort(race, denied, score)


def confounded_fixture(reference_low_share=0.8, group_low_share=0.2, n=2000):
    """A denial gap caused entirely by the stratum mix, not by the group.

    Denial rates are 5% inside the low-DTI band and 40% inside the high-DTI band
    for BOTH groups. The reference group is mostly low-DTI and the comparison
    group mostly high-DTI, so the raw gap is large while every within-stratum
    gap is exactly zero.
    """
    rates = {'<20%': 0.05, '>60%': 0.40}
    race, denied, bands = [], [], []
    for group, low_share in [('White', reference_low_share), ('Black or African American', group_low_share)]:
        for band, count in [('<20%', int(n * low_share)), ('>60%', n - int(n * low_share))]:
            race += [group] * count
            bands += [band] * count
            denied += list(_repeat_pattern(count, int(round(count * rates[band]))))
    denied = np.asarray(denied)
    # Score = the band's true rate, so the model is perfectly calibrated and the
    # model-side gap is confounded in exactly the same way as the data side.
    score = np.array([rates[b] for b in bands])
    frame, _ = cohort(race, denied, score, dti_band=bands)
    return frame, score


# ---------------------------------------------------------------------------
# A. Named metrics
# ---------------------------------------------------------------------------
def test_named_metrics_are_emitted_and_equal_their_legacy_aliases():
    frame, score = selection_fixture()
    report = F.build_report(frame, score, 0.5, bootstrap=False, run_proxy_probe=False)
    comparisons = report['axes']['derived_race']['comparisons']
    assert comparisons, 'the fixture must produce at least one eligible comparison'
    for row in comparisons:
        for named in ['disparate_impact_ratio', 'approval_rate_gap', 'denial_rate_gap',
                      'true_positive_rate_gap', 'false_positive_rate_gap',
                      'historical_disparate_impact_ratio', 'historical_denial_rate_gap']:
            assert named in row, f'{named} must be emitted under its regulator-facing name'
        for canonical, legacy in F.ALIASES.items():
            assert row[canonical] == row[legacy], f'{canonical} and {legacy} must stay in sync'


def test_disparate_impact_ratio_arithmetic_and_four_fifths_flag():
    frame, score = selection_fixture()
    report = F.build_report(frame, score, 0.5, bootstrap=False, run_proxy_probe=False)
    race = report['axes']['derived_race']
    assert race['reference_group'] == 'White'
    row = [c for c in race['comparisons'] if c['group'] == 'Black or African American'][0]

    # 150/500 flagged -> 0.70 approved; 100/1000 flagged -> 0.90 approved.
    assert row['disparate_impact_ratio'] == pytest.approx(0.70 / 0.90)
    assert row['approval_rate_gap'] == pytest.approx(0.70 - 0.90)
    assert row['denial_rate_gap'] == pytest.approx(0.30 - 0.10)
    assert row['four_fifths_flag'] is True
    assert F.FOUR_FIFTHS == 0.80
    assert race['worst_case']['min_disparate_impact_ratio'] == pytest.approx(0.70 / 0.90)
    assert 'Black or African American' in race['worst_case']['groups_failing_four_fifths']


def test_historical_ratio_is_computed_from_outcomes_not_predictions():
    frame, score = selection_fixture()
    report = F.build_report(frame, score, 0.5, bootstrap=False, run_proxy_probe=False)
    row = [c for c in report['axes']['derived_race']['comparisons']
           if c['group'] == 'Black or African American'][0]
    # 100/500 denied vs 120/1000 denied in the record.
    assert row['historical_denial_rate_gap'] == pytest.approx(0.20 - 0.12)
    assert row['historical_disparate_impact_ratio'] == pytest.approx(0.80 / 0.88)


def test_true_positive_rate_gap_is_the_equal_opportunity_difference():
    frame, score = selection_fixture()
    report = F.build_report(frame, score, 0.5, bootstrap=False, run_proxy_probe=False)
    for row in report['axes']['derived_race']['comparisons']:
        assert row['true_positive_rate_gap'] == row['equal_opportunity_difference']
    worst = report['axes']['derived_race']['worst_case']
    assert worst['max_true_positive_rate_gap'] == worst['max_equal_opportunity_gap']


def test_summary_table_surfaces_the_named_metrics():
    frame, score = selection_fixture()
    report = F.build_report(frame, score, 0.5, bootstrap=False, run_proxy_probe=False)
    table = F.summary_table(report)
    for column in ['min_disparate_impact_ratio', 'max_approval_rate_gap',
                   'max_true_positive_rate_gap', 'four_fifths_threshold',
                   'min_historical_disparate_impact_ratio']:
        assert column in table.columns
    # legacy columns survive for existing readers of fairness_summary.csv
    for column in ['min_adverse_impact_ratio', 'max_equal_opportunity_gap']:
        assert column in table.columns
    race = table[table['key'] == 'derived_race'].iloc[0]
    assert race['min_disparate_impact_ratio'] == race['min_adverse_impact_ratio']


def test_glossary_covers_every_metric_the_report_emits():
    frame, score = selection_fixture()
    report = F.build_report(frame, score, 0.5, bootstrap=False, run_proxy_probe=False)
    glossary = report['metric_glossary']
    legacy = set(F.ALIASES.values())

    emitted = set()
    for row in report['axes']['derived_race']['comparisons']:
        emitted |= set(row)
    for key in emitted - {'group', 'n'}:
        assert key in glossary or key in legacy, f'{key} is reported but not documented'

    headline_group_metrics = {'actual_denial_rate', 'actual_approval_rate', 'predicted_denial_rate',
                              'predicted_approval_rate', 'denial_recall', 'denial_precision',
                              'false_positive_rate', 'false_negative_rate', 'calibration_ratio',
                              'roc_auc', 'mean_denial_score', 'treatment_equality_fp_over_fn'}
    group_keys = set(report['axes']['derived_race']['groups'][0])
    assert headline_group_metrics <= group_keys
    assert headline_group_metrics <= set(glossary)


def test_every_glossary_entry_states_definition_concept_reading_and_threshold():
    for name, entry in F.FAIRNESS_METRIC_GLOSSARY.items():
        for field in ['definition', 'corresponds_to', 'how_to_read', 'failure_threshold', 'side']:
            assert entry.get(field), f'{name} is missing {field}'
        assert entry['side'] in {'data', 'model'}
    four_fifths = F.FAIRNESS_METRIC_GLOSSARY['disparate_impact_ratio']
    assert '0.80' in four_fifths['failure_threshold']
    assert '1607.4' in four_fifths['corresponds_to']
    assert not F.glossary_frame().empty


# ---------------------------------------------------------------------------
# B. Data bias vs model bias
# ---------------------------------------------------------------------------
def amplification_fixture(reference_flagged, group_flagged, n=1000):
    """Data denial rates fixed at 10% / 20%; the model's flag rates are injected."""
    race, denied, score = [], [], []
    for group, flagged, rate in [('White', reference_flagged, 0.10),
                                 ('Black or African American', group_flagged, 0.20)]:
        race += [group] * n
        denied += list(_repeat_pattern(n, int(n * rate)))
        score += list(np.where(_repeat_pattern(n, int(n * flagged)) == 1, 0.9, 0.1))
    return cohort(race, denied, score)


def test_amplification_is_positive_when_the_model_widens_the_data_gap():
    frame, score = amplification_fixture(reference_flagged=0.10, group_flagged=0.40)
    result = BD.decompose(frame, score, 0.5, axis='derived_race')
    row = [r for r in result['data_vs_model'] if r['group'] == 'Black or African American'][0]
    assert row['data_gap'] == pytest.approx(0.10)
    assert row['model_gap'] == pytest.approx(0.30)
    assert row['amplification'] == pytest.approx(0.20)
    assert row['amplification_ratio'] == pytest.approx(3.0)
    assert row['effect'] == 'model amplifies the data gap'


def test_attenuation_is_negative_when_the_model_narrows_the_data_gap():
    frame, score = amplification_fixture(reference_flagged=0.10, group_flagged=0.15)
    row = [r for r in BD.decompose(frame, score, 0.5, axis='derived_race')['data_vs_model']
           if r['group'] == 'Black or African American'][0]
    assert row['amplification'] == pytest.approx(-0.05)
    assert 0 < row['amplification_ratio'] < 1
    assert row['effect'] == 'model attenuates the data gap'


def test_data_and_model_gaps_are_reported_as_separate_quantities():
    frame, score = amplification_fixture(reference_flagged=0.10, group_flagged=0.40)
    result = BD.decompose(frame, score, 0.5, axis='derived_race')
    row = result['data_vs_model'][0]
    assert row['data_denial_rate'] != row['model_denial_rate']
    assert 'action_taken' in result['data_vs_model_note']
    assert result['does_not_prove'] == BD.DOES_NOT_PROVE


# ---------------------------------------------------------------------------
# C. Confounder adjustment
# ---------------------------------------------------------------------------
def test_standardisation_removes_a_gap_that_is_entirely_a_confounder():
    frame, score = confounded_fixture()
    result = BD.decompose(frame, score, 0.5, axis='derived_race',
                          factors=('dti_band',), run_residual_regression=False)
    adjusted = result['conditional']['dti_band']['groups']['Black or African American']['data']
    assert adjusted['raw_gap'] > 0.15, 'the fixture must start with a large raw gap'
    assert adjusted['standardised_gap'] == pytest.approx(0.0, abs=1e-9)
    assert adjusted['share_of_raw_gap_remaining'] == pytest.approx(0.0, abs=1e-9)
    assert adjusted['share_of_raw_gap_explained_by_factors'] == pytest.approx(1.0, abs=1e-9)
    assert adjusted['strata_used'] == 2
    for stratum in adjusted['within_stratum']:
        assert stratum['within_stratum_gap'] == pytest.approx(0.0, abs=1e-9)


def test_regression_adjustment_agrees_with_standardisation_on_the_same_fixture():
    frame, score = confounded_fixture()
    result = BD.decompose(frame, score, 0.5, axis='derived_race',
                          factors=('dti_band',), run_residual_regression=False)
    row = [r for r in result['regression_adjusted']['data']['groups']
           if r['group'] == 'Black or African American'][0]
    assert row['raw_gap'] > 0.15
    assert row['adjusted_gap'] == pytest.approx(0.0, abs=1e-6)
    assert row['p_value'] > 0.5


def test_standardisation_keeps_a_gap_that_is_not_explained_by_the_factors():
    """Same stratum mix in both groups, but the group is denied more inside every band."""
    rates = {'White': {'<20%': 0.05, '>60%': 0.40},
             'Black or African American': {'<20%': 0.15, '>60%': 0.50}}
    race, denied, bands = [], [], []
    for group, by_band in rates.items():
        for band in ['<20%', '>60%']:
            race += [group] * 1000
            bands += [band] * 1000
            denied += list(_repeat_pattern(1000, int(1000 * by_band[band])))
    score = np.array([rates[g][b] for g, b in zip(race, bands)])
    frame, _ = cohort(race, denied, score, dti_band=bands)
    adjusted = BD.decompose(frame, score, 0.5, axis='derived_race', factors=('dti_band',),
                            run_residual_regression=False
                            )['conditional']['dti_band']['groups']['Black or African American']['data']
    assert adjusted['standardised_gap'] == pytest.approx(0.10, abs=1e-9)
    assert adjusted['share_of_raw_gap_remaining'] == pytest.approx(1.0, abs=1e-9)


def test_thin_strata_are_dropped_and_coverage_is_reported():
    frame, score = confounded_fixture()
    tiny = frame.iloc[:5].copy()
    tiny['dti_band'] = '50%-60%'
    frame = pd.concat([frame, tiny], ignore_index=True)
    score = np.concatenate([score, score[:5]])
    adjusted = BD.decompose(frame, score, 0.5, axis='derived_race', factors=('dti_band',),
                            run_residual_regression=False
                            )['conditional']['dti_band']['groups']['Black or African American']['data']
    assert adjusted['strata_used'] == 2 < adjusted['strata_total']
    assert 0 < adjusted['reference_coverage'] <= 1
    assert 'low_coverage' in adjusted


def test_derived_bands_cover_every_row():
    frame, _ = confounded_fixture()
    frame = frame.assign(ltv=[np.nan] * len(frame))
    strata = BD.stratum_frame(frame, BD.DEFAULT_FACTORS)
    assert list(strata.columns) == list(BD.DEFAULT_FACTORS)
    assert strata.notna().all().all()
    assert (strata['ltv_band'] == 'LTV Missing').all()
    assert strata['income_band'].nunique() >= 1


# ---------------------------------------------------------------------------
# D. Residual disparity
# ---------------------------------------------------------------------------
def test_residual_regression_detects_systematic_under_prediction_by_group():
    """The model is right for the reference group and under-predicts for the other."""
    rates = {'<20%': 0.10, '>60%': 0.40}
    race, denied, bands, score = [], [], [], []
    for group, shortfall in [('White', 0.0), ('Black or African American', 0.05)]:
        for band in ['<20%', '>60%']:
            race += [group] * 1500
            bands += [band] * 1500
            denied += list(_repeat_pattern(1500, int(1500 * rates[band])))
            score += [max(rates[band] - shortfall, 0.01)] * 1500
    frame, score = cohort(race, denied, score, dti_band=bands)
    result = BD.decompose(frame, score, 0.5, axis='derived_race', factors=('dti_band',))
    residual = result['residual_disparity']
    assert residual['available'] is True
    row = [r for r in residual['groups'] if r['group'] == 'Black or African American'][0]
    assert row['adjusted_coefficient'] == pytest.approx(0.05, abs=0.005)
    assert row['adjusted_p_value'] < 0.001
    assert row['direction'].startswith('model under-predicts')
    assert residual['does_not_prove'] == BD.DOES_NOT_PROVE


def test_residual_regression_finds_nothing_when_the_model_is_unbiased_by_group():
    frame, score = confounded_fixture()
    residual = BD.decompose(frame, score, 0.5, axis='derived_race',
                            factors=('dti_band',))['residual_disparity']
    row = [r for r in residual['groups'] if r['group'] == 'Black or African American'][0]
    assert abs(row['adjusted_coefficient']) < 0.01
    assert row['adjusted_p_value'] > 0.05


# ---------------------------------------------------------------------------
# E. Report shape and caveats
# ---------------------------------------------------------------------------
def test_build_report_covers_every_axis_and_carries_the_caveat_everywhere():
    frame, score = amplification_fixture(reference_flagged=0.10, group_flagged=0.40)
    report = BD.build_report(frame, score, 0.5)
    assert set(report['axes']) == {'derived_race', 'derived_ethnicity', 'derived_sex', 'applicant_age'}
    assert report['does_not_prove'] == BD.DOES_NOT_PROVE
    race = report['axes']['derived_race']
    assert race['does_not_prove'] == BD.DOES_NOT_PROVE
    for block in race['conditional'].values():
        assert block['does_not_prove'] == BD.DOES_NOT_PROVE
    assert race['regression_adjusted']['data']['does_not_prove'] == BD.DOES_NOT_PROVE
    assert race['residual_disparity']['does_not_prove'] == BD.DOES_NOT_PROVE
    # an axis with only one eligible group yields a reference and no comparisons,
    # rather than an exception or a silently missing key
    sex = report['axes']['derived_sex']
    assert sex['reference_group'] == 'Male'
    assert sex['data_vs_model'] == []
    assert BD.headline(report, 'derived_sex').startswith('No group')


def test_caveat_names_the_missing_credit_data():
    for phrase in ['credit score', 'not ruled out', 'does NOT establish discrimination']:
        assert phrase in BD.DOES_NOT_PROVE


def test_flattening_helpers_produce_tables():
    frame, score = amplification_fixture(reference_flagged=0.10, group_flagged=0.40)
    report = BD.build_report(frame, score, 0.5)
    assert not BD.to_frame(report, 'derived_race').empty
    assert not BD.conditional_frame(report, 'derived_race', 'data').empty
    assert not BD.regression_frame(report, 'derived_race', 'model').empty
    assert not BD.residual_frame(report, 'derived_race').empty
    assert 'data denial-rate gap' in BD.headline(report, 'derived_race')


def test_missing_axis_degrades_without_raising():
    frame, score = amplification_fixture(reference_flagged=0.10, group_flagged=0.40)
    result = BD.decompose(frame.drop(columns=['applicant_age']), score, 0.5, axis='applicant_age')
    assert result['unavailable'] is True
