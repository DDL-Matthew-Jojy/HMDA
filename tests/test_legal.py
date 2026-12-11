"""Tests for the ECOA / Regulation B gate and the less-discriminatory-alternative search.

Synthetic fixtures only - no HMDA row reaches these tests. The point of each case
is that the gate FAILS when it should: a gate nobody has watched fail is not a
control.
"""
import numpy as np
import pandas as pd
import pytest

from pipeline import lda_search as L
from pipeline import legal
from pipeline.config import FEATURES, PROTECTED_COLUMNS, PROTECTED_RAW
from test_pipeline_v2 import raw_rows


# --- prohibited bases ------------------------------------------------------
def test_every_protected_column_maps_to_a_prohibited_basis():
    for column in list(PROTECTED_COLUMNS) + list(PROTECTED_RAW):
        assert column in legal.PROHIBITED_COLUMNS


def test_the_nine_statutory_bases_are_all_listed():
    assert set(legal.PROHIBITED_BASES) == {
        'race', 'color', 'religion', 'national_origin', 'sex', 'marital_status', 'age',
        'public_assistance_income', 'ccpa_rights'}
    for basis in legal.PROHIBITED_BASES.values():
        assert basis.citation.startswith('12 CFR 1002.2(z)')
        # A basis HMDA does not collect must say so rather than report a silent pass.
        assert basis.measurable or basis.note


def test_the_real_feature_list_passes_the_prohibited_basis_check():
    criterion = legal.check_no_prohibited_feature(FEATURES)
    assert criterion.passed
    assert criterion.observed == []


@pytest.mark.parametrize('column', ['derived_race', 'applicant_age', 'applicant_sex',
                                    'applicant_ethnicity_1', 'co_applicant_age',
                                    'categorical__applicant_race_7'])
def test_a_prohibited_basis_in_the_feature_list_fails_the_gate(column):
    criterion = legal.check_no_prohibited_feature(list(FEATURES) + [column])
    assert not criterion.passed
    assert any(column in str(entry) for entry in criterion.observed)


def test_an_empty_feature_list_fails_closed():
    assert not legal.check_no_prohibited_feature([]).passed


def test_the_checks_accept_a_pandas_index():
    """Callers hand this a DataFrame's `.columns`; truthiness on an Index raises."""
    columns = pd.DataFrame(columns=list(FEATURES)).columns
    assert legal.check_no_prohibited_feature(columns).passed
    assert legal.check_proxy_exposure(probe_fixture(), features=columns).passed


# --- proxy exposure --------------------------------------------------------
def probe_fixture(auc=0.78):
    return {'results': [{'axis': 'derived_race', 'group': 'Black or African American',
                         'probe_roc_auc': auc, 'recoverable': auc >= 0.65},
                        {'axis': 'applicant_age', 'group': '>74', 'probe_roc_auc': 0.60,
                         'recoverable': False}]}


def test_proxy_exposure_is_reported_per_basis_and_needs_a_justification_per_feature():
    passing = legal.check_proxy_exposure(probe_fixture(), features=FEATURES)
    assert passing.passed and passing.requires_human
    assert passing.observed['race'] == pytest.approx(0.78)

    stripped = {k: v for k, v in legal.FEATURE_JUSTIFICATIONS.items() if k != 'state_code'}
    failing = legal.check_proxy_exposure(probe_fixture(), features=FEATURES,
                                         justifications=stripped)
    assert not failing.passed
    assert 'state_code' in failing.detail


def test_a_missing_proxy_probe_fails_closed():
    assert not legal.check_proxy_exposure(None, features=FEATURES).passed


# --- amplification ---------------------------------------------------------
def decomposition_fixture(data_gap, model_gap, axis='applicant_age', group='>74'):
    ratio = model_gap / data_gap if data_gap else None
    return {'axes': {axis: {'axis': axis, 'data_vs_model': [
        {'group': group, 'n': 900, 'data_gap': data_gap, 'model_gap': model_gap,
         'amplification': model_gap - data_gap, 'amplification_ratio': ratio,
         'effect': 'model amplifies the data gap'}]}}}


def test_amplification_above_tolerance_on_a_prohibited_basis_fails():
    criterion = legal.check_amplification(decomposition_fixture(0.0151, 0.0473))
    assert not criterion.passed
    assert criterion.observed['applicant_age/>74'] == pytest.approx(3.132, abs=1e-3)
    assert 'business necessity' in criterion.detail


def test_a_reproduced_or_attenuated_gap_passes():
    assert legal.check_amplification(decomposition_fixture(0.0865, 0.0461)).passed


def test_an_immaterial_gap_is_not_a_finding():
    """A 10x ratio on a 0.02pp data gap is arithmetic, not disparity."""
    criterion = legal.check_amplification(decomposition_fixture(0.0002, 0.0020))
    assert criterion.passed
    rows = legal.amplifications(decomposition_fixture(0.0002, 0.0020))
    assert rows[0]['material'] is False


def test_a_gap_the_model_invents_is_caught_even_with_no_data_gap():
    criterion = legal.check_amplification(decomposition_fixture(0.0, 0.05))
    assert not criterion.passed


def test_a_non_prohibited_axis_is_ignored_and_fails_closed():
    assert not legal.check_amplification(decomposition_fixture(0.01, 0.09, axis='loan_type')).passed


def test_a_missing_decomposition_fails_closed():
    assert not legal.check_amplification({}).passed


# --- disparate treatment ---------------------------------------------------
def scoring_fixture(n=200, seed=4):
    rng = np.random.default_rng(seed)
    features = pd.DataFrame({'loan_amount': rng.integers(50_000, 900_000, n).astype(float),
                             'dti_pct': rng.uniform(10, 60, n)})
    demographics = pd.DataFrame({'derived_race': rng.choice(['White', 'Asian'], n),
                                 'applicant_age': rng.choice(['25-34', '>74'], n)})
    return features, demographics


def blind_scorer(frame):
    """Reads only the two legitimate columns, whatever else it is handed."""
    return (frame['dti_pct'].to_numpy() / 100.0).clip(0, 1)


def group_conditional_scorer(frame):
    """Exactly the remedy 1002.6(b)(9) forbids: a score offset by protected class."""
    base = blind_scorer(frame)
    if 'applicant_age' in frame:
        base = base + 0.05 * frame['applicant_age'].astype(str).eq('>74').to_numpy()
    return np.clip(base, 0, 1)


def test_the_disparate_treatment_check_catches_a_group_conditional_scorer():
    features, demographics = scoring_fixture()
    criterion = legal.check_no_group_conditional_scoring(group_conditional_scorer, features,
                                                         demographics)
    assert not criterion.passed
    assert 'applicant_age' in criterion.detail
    assert criterion.observed['differs'] > 0


def test_a_group_blind_scorer_passes():
    features, demographics = scoring_fixture()
    criterion = legal.check_no_group_conditional_scoring(blind_scorer, features, demographics)
    assert criterion.passed
    assert criterion.observed['differs'] == 0


def test_a_scorer_that_refuses_the_demographic_column_also_passes():
    """Refusing the column is the stronger behaviour, not a failure to answer."""
    features, demographics = scoring_fixture()
    expected = list(features.columns)

    def strict(frame):
        if list(frame.columns) != expected:
            raise ValueError(f'unexpected columns: {sorted(set(frame.columns) - set(expected))}')
        return blind_scorer(frame)

    criterion = legal.check_no_group_conditional_scoring(strict, features, demographics)
    assert criterion.passed
    assert criterion.observed['refused'] > 0


def test_a_scoring_path_that_was_never_exercised_fails_closed():
    features, _ = scoring_fixture()
    assert not legal.check_no_group_conditional_scoring(None, features, None).passed


# --- per-group thresholds in the artifacts ---------------------------------
GROUPS = ('White', 'Black or African American', 'Asian', '>74')


def test_a_per_group_threshold_in_the_artifacts_is_found():
    artifacts = {'run.json': {'scoring': {'thresholds': {'White': 0.26,
                                                         'Black or African American': 0.31}}}}
    hits = legal.find_group_conditional_artifacts(artifacts, GROUPS)
    assert hits and 'run.json.scoring.thresholds' == hits[0]['path']
    assert not legal.check_no_group_conditional_artifact(artifacts, GROUPS).passed


@pytest.mark.parametrize('key', ['age_threshold', 'equalized_odds_postprocess',
                                 'per_group_threshold', 'group_sample_weights'])
def test_remedy_shaped_keys_are_flagged_by_name(key):
    assert legal.find_group_conditional_artifacts({'run.json': {key: 1}}, GROUPS)


def test_an_ordinary_fairness_report_is_not_flagged():
    """The report legitimately *measures* equalised odds; measuring is not applying."""
    artifacts = {'fairness.json': {
        'threshold': 0.26, 'four_fifths_threshold': 0.8,
        'support_thresholds': {'min_records': 100, 'min_denials': 30},
        'axes': {'derived_race': {'groups': [{'group': 'White', 'calibration_ratio': 1.13}],
                                  'comparisons': [{'group': 'Asian',
                                                   'equalised_odds_max_difference': 0.04,
                                                   'disparate_impact_ratio': 0.99}]}}}}
    assert legal.find_group_conditional_artifacts(artifacts, GROUPS) == []
    assert legal.check_no_group_conditional_artifact(artifacts, GROUPS).passed


def test_no_artifacts_fails_closed():
    assert not legal.check_no_group_conditional_artifact({}, GROUPS).passed


# --- the refusal surface ---------------------------------------------------
def test_the_illegal_remedy_list_is_non_empty_and_cites_the_rule():
    assert len(legal.ILLEGAL_REMEDIES) >= 5
    for remedy in legal.ILLEGAL_REMEDIES:
        assert remedy.citation.startswith('12 CFR 1002')
        assert remedy.why and remedy.instead
    assert 'age_carve_out_1002_6_b_2' in legal.ILLEGAL_REMEDY_NAMES


@pytest.mark.parametrize('helper', [legal.per_group_threshold,
                                    legal.reweight_by_protected_class,
                                    legal.post_process_by_protected_class,
                                    legal.add_protected_attribute_to_features,
                                    legal.use_age_under_the_carve_out])
def test_the_helpers_refuse_to_apply_an_illegal_remedy(helper):
    with pytest.raises(legal.IllegalRemedyError) as raised:
        helper(object(), threshold=0.3)
    assert '12 CFR 1002' in str(raised.value)


def test_refusing_an_unknown_remedy_is_an_error_not_a_silent_pass():
    with pytest.raises(KeyError):
        legal.refuse('recalibrate_by_race')


def test_the_refusal_surface_is_itself_a_criterion():
    assert legal.check_illegal_remedies_declared().passed


# --- the gate as a whole ---------------------------------------------------
def evidence_fixture(features=None, data_gap=0.0865, model_gap=0.0461, score_fn=blind_scorer):
    scoring_features, demographics = scoring_fixture()
    return legal.LegalEvidence(
        features=list(features if features is not None else FEATURES),
        proxy_probe=probe_fixture(),
        decomposition=decomposition_fixture(data_gap, model_gap),
        artifacts={'run.json': {'features': list(FEATURES), 'threshold': 0.26}},
        score_fn=score_fn, scoring_features=scoring_features, demographics=demographics,
        group_labels=GROUPS, model_key='lightgbm_tuned')


def test_a_clean_run_passes_every_criterion():
    result = legal.ComplianceGate().evaluate(evidence_fixture())
    assert result.passed, result.render()
    assert len(result.criteria) == 6


def test_the_gate_reports_every_criterion_even_after_a_failure():
    result = legal.ComplianceGate().evaluate(
        evidence_fixture(features=list(FEATURES) + ['derived_race'],
                         data_gap=0.0151, model_gap=0.0473,
                         score_fn=group_conditional_scorer))
    assert not result.passed
    assert len(result.criteria) == 6
    assert {'prohibited_basis_not_a_feature', 'disparate_impact_amplification',
            'disparate_treatment_scoring_path'} <= {c.name for c in result.failures}


def test_the_record_carries_observed_threshold_and_citation_for_each_check():
    record = legal.ComplianceGate().evaluate(evidence_fixture()).to_dict()
    assert record['decision'] == 'pass'
    assert record['prohibited_bases'] and record['illegal_remedies']
    assert record['feature_business_justification']['state_code']['proxy_risk'] == 'high'
    for criterion in record['criteria']:
        assert set(criterion) >= {'criterion', 'passed', 'observed', 'threshold', 'detail'}


def test_no_business_justification_claims_to_be_evidenced_from_this_data():
    """Public HMDA has no credit score; a rationale is not evidence."""
    assert all(not j.evidenced for j in legal.FEATURE_JUSTIFICATIONS.values())
    assert set(legal.FEATURE_JUSTIFICATIONS) == set(FEATURES)


# --- LDA search: feature surgery ------------------------------------------
def cleaned_fixture(n=400, seed=2, year=2025):
    from pipeline.cleaning import clean
    cleaned, _ = clean(raw_rows(n=n, seed=seed), year=year)
    return cleaned


def test_coarsening_geography_replaces_state_with_region():
    from pipeline.cleaning import feature_frame
    X = feature_frame(cleaned_fixture())
    candidate = next(c for c in L.CANDIDATES if c.name == 'coarsen_geography_to_region')
    out = L.apply_candidate(X, candidate)
    assert 'state_code' not in out.columns and 'region' in out.columns
    assert set(out['region']) <= {'Northeast', 'Midwest', 'South', 'West', 'Territories',
                                  'Unmapped'}


def test_dropping_features_removes_exactly_those_features():
    from pipeline.cleaning import feature_frame
    X = feature_frame(cleaned_fixture())
    candidate = next(c for c in L.CANDIDATES if c.name == 'drop_state_and_ratios')
    out = L.apply_candidate(X, candidate)
    assert set(X.columns) - set(out.columns) == {'state_code', 'loan_to_income',
                                                 'loan_to_property_value'}


def test_monotone_constraints_are_signed_in_the_direction_a_credit_policy_would_sign():
    columns = ['dti_pct', 'income_thousands', 'state_code', 'loan_term_months']
    assert L._monotone_constraints(columns, True) == [1, -1, 0, 0]
    assert L._monotone_constraints(columns, False) is None


def test_no_candidate_uses_a_protected_attribute():
    """The levers are legal by construction; this is the test that keeps them so."""
    from pipeline.cleaning import feature_frame
    X = feature_frame(cleaned_fixture())
    for candidate in L.CANDIDATES:
        columns = L.apply_candidate(X, candidate).columns
        assert legal.prohibited_in(columns) == []


# --- LDA search: the frontier ---------------------------------------------
def row(name, auc_pr, amplification, recall=0.43, di=0.906, calibration_deviation=0.37,
        proxy=0.772, lever='feature removal'):
    return {'candidate': name, 'lever': lever, 'rationale': '', 'auc_pr': auc_pr,
            'roc_auc': 0.79, 'denial_recall': recall, 'n_features': 19,
            'age_amplification_ratio': amplification, 'age_amplification_group': '>74',
            'worst_disparate_impact_ratio': di,
            'worst_calibration_deviation': calibration_deviation,
            'worst_calibration_ratio': 1 - calibration_deviation,
            'max_proxy_probe_auc': proxy}


def test_the_frontier_identifies_an_injected_strictly_better_alternative():
    rows = L.classify([row(L.INCUMBENT, 0.5278, 3.12),
                       row('injected_lda', 0.5240, 1.40),
                       row('too_costly', 0.4600, 1.10),
                       row('no_improvement', 0.5300, 3.05)])
    verdicts = {r['candidate']: r for r in rows}
    assert verdicts['injected_lda']['is_lda']
    assert not verdicts['too_costly']['is_lda']          # cures disparity, loses 0.068 AUC-PR
    assert not verdicts['no_improvement']['is_lda']      # matches performance, cures nothing
    assert 'injected_lda' in L.frontier(rows)
    assert 'injected_lda' in L.verdict(rows)
    assert 'defeats a business-necessity defence' in L.verdict(rows)


def test_an_alternative_that_trades_one_basis_for_another_is_not_an_lda():
    rows = L.classify([row(L.INCUMBENT, 0.5278, 3.12),
                       row('cures_age_breaks_race', 0.5260, 1.20, di=0.78)])
    cured = rows[1]
    assert cured['less_discriminatory'] is False
    assert 'regresses elsewhere' in cured['verdict']


def test_the_verdict_is_computed_not_asserted_when_no_alternative_qualifies():
    rows = L.classify([row(L.INCUMBENT, 0.5278, 3.12), row('weak', 0.4000, 1.00)])
    text = L.verdict(rows)
    assert 'No candidate' in text and 'evidence, not proof' in text
    assert not [r for r in rows if r.get('is_lda')]


def test_the_frontier_drops_dominated_candidates():
    rows = L.classify([row(L.INCUMBENT, 0.5278, 3.12),
                       row('dominated', 0.5000, 3.50),
                       row('better', 0.5300, 1.50)])
    assert L.frontier(rows) == ['better']


def test_classify_requires_the_incumbent_as_the_baseline():
    with pytest.raises(ValueError):
        L.classify([row('something_else', 0.5, 1.0)])


def test_the_search_result_renders_a_table_a_reviewer_can_read():
    rows = L.classify([row(L.INCUMBENT, 0.5278, 3.12), row('injected_lda', 0.5240, 1.40)])
    for entry in rows:
        entry['on_frontier'] = entry['candidate'] in L.frontier(rows)
    result = {'holdout_year': 2025, 'holdout_rows': 25000, 'candidates': rows, 'failures': [],
              'flagged_axis': {'label': 'Age', 'citation': legal.BASES_CITATION},
              'verdict': L.verdict(rows), 'limitations': 'stated'}
    text = L.render(result)
    assert 'injected_lda' in text and 'Age' in text
    assert list(L.to_frame(result).columns) == L.FRONTIER_COLUMNS
