"""API contract for the four pages."""
import csv
import json

import pytest
from fastapi.testclient import TestClient

from backend import classifier_demo
from backend.main import create_app
from backend.reports_v2 import Reports

FAIRNESS_COLUMNS = ['group', 'n', 'actual_denials', 'actual_denial_rate', 'actual_approval_rate',
                    'predicted_denial_rate', 'predicted_approval_rate', 'mean_denial_score',
                    'denial_recall', 'denial_precision', 'denial_f1', 'false_positive_rate',
                    'false_negative_rate', 'balanced_accuracy', 'roc_auc', 'auc_pr',
                    'calibration_mean_predicted', 'calibration_observed', 'calibration_ratio',
                    'treatment_equality_fp_over_fn', 'demographic_unavailable', 'small_group']


@pytest.fixture
def reports(tmp_path):
    def write(name, payload):
        (tmp_path / name).write_text(json.dumps(payload))

    write('model_comparison.json', {
        'holdout_year': 2025, 'headline': 'LightGBM leads.', 'target_note': 'denied = action 3',
        'training_rows': {'lightgbm_tuned': 12201973, 'logistic_regression': 250000},
        'table': [{'model': 'logistic_regression', 'roc_auc': 0.76, 'auc_pr': 0.44, 'threshold': 0.24},
                  {'model': 'lightgbm_tuned', 'roc_auc': 0.82, 'auc_pr': 0.56, 'threshold': 0.28}]})
    write('model_card.json', {'name': 'hmda-denial-lightgbm', 'features': ['dti_pct', 'ltv'],
                              'excluded_leaky_fields': {'denial_reason_1': 'post-decision'},
                              'excluded_protected_attributes': {'derived_race': 'prohibited basis'}})
    write('model_selection.json', {'selection': {'model': 'lightgbm_tuned'}})
    write('run.json', {'split': {'train_years': [2021]}, 'git': {'sha': 'abc'}})
    write('legal_compliance.json', {
        'standard': 'ECOA/Reg B', 'decision': 'fail',
        'criteria': [
            {'criterion': 'prohibited_basis_not_a_feature', 'passed': True, 'observed': [], 'detail': 'none'},
            {'criterion': 'disparate_impact_amplification', 'passed': False,
             'observed': {'applicant_age/>74': 1.82}, 'threshold': '<= 1.25', 'detail': 'age gap'},
            {'criterion': 'disparate_treatment_scoring_path', 'passed': False,
             'observed': None, 'detail': 'not exercised; fail closed'}],
        'failed_criteria': ['disparate_impact_amplification', 'disparate_treatment_scoring_path']})
    write('bias_decomposition.json', {'axes': {'derived_race': {
        'axis': 'derived_race', 'axis_label': 'Race', 'reference_group': 'White', 'n': 10,
        'legitimate_factors': ['dti_band'],
        'data_vs_model': [
            {'group': 'A', 'n': 5, 'data_gap': 0.01, 'model_gap': 0.02, 'amplification_ratio': 2.0},
            {'group': 'B', 'n': 5, 'data_gap': 0.02, 'model_gap': 0.01, 'amplification_ratio': 0.5}]}}})
    with (tmp_path / 'shap_importance.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['feature', 'mean_abs_shap', 'mean_signed_shap', 'share_of_total_abs_shap'])
        writer.writerow(['dti_pct', '0.26', '0.03', '0.15'])
    for dimension in ['derived_race', 'applicant_age', 'derived_sex', 'derived_ethnicity']:
        with (tmp_path / f'fairness_{dimension}.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(FAIRNESS_COLUMNS)
            writer.writerow(['White', '100', '10', '0.1', '0.9', '0.08', '0.92', '0.09',
                             '0.45', '0.63', '0.52', '0.02', '0.55', '0.71', '0.81', '0.53',
                             '0.09', '0.1', '1.13', '0.47', 'False', 'False'])
            writer.writerow(['Race Not Available', '40', '4', '0.1', '0.9', '0.08', '0.92', '0.09',
                             '0.45', '0.63', '0.52', '0.02', '0.55', '0.71', '0.81', '0.53',
                             '0.09', '0.1', '1.13', '0.47', 'True', 'False'])
    return Reports(tmp_path)


@pytest.fixture
def client(reports, monkeypatch):
    monkeypatch.setattr(classifier_demo.model_api, 'score',
                        lambda record: {'denial_probability': 0.2861, 'approval_probability': 0.7139,
                                        'flagged_as_denial_risk': True, 'threshold': 0.28,
                                        'top_factors': ['ltv +1.050'],
                                        'registered_model_name': 'hmda-denial-lightgbm',
                                        'registered_model_version': '7', 'request_id': 'R1',
                                        'model_time_in_ms': 9})
    return TestClient(create_app(service=object(), reports=reports), raise_server_exceptions=False)


def test_health_and_ready(client):
    assert client.get('/api/health').status_code == 200
    assert client.get('/api/ready').json()['checks']['model_comparison'] == 'ready'


def test_missing_reports_degrade_rather_than_crash(tmp_path):
    client = TestClient(create_app(service=object(), reports=Reports(tmp_path)),
                        raise_server_exceptions=False)
    assert client.get('/api/ready').status_code == 503
    assert client.get('/api/model/headline').status_code == 503
    assert 'error' in client.get('/api/model/headline').json()


def test_headline_reports_both_models(client):
    body = client.get('/api/model/headline').json()
    assert body['champion']['model'] == 'lightgbm_tuned'
    assert body['baseline']['model'] == 'logistic_regression'
    assert body['champion']['roc_auc'] > body['baseline']['roc_auc']


def test_performance_marks_reporting_gaps(client):
    rows = {r['group']: r for r in client.get('/api/performance').json()['rows']}
    assert rows['White']['reporting_gap'] is False
    assert rows['Race Not Available']['reporting_gap'] is True


def test_dimensions_offer_every_axis(client):
    values = [d['value'] for d in client.get('/api/dimensions').json()['dimensions']]
    assert values == ['derived_race', 'applicant_age', 'derived_sex', 'derived_ethnicity']


def test_unknown_dimension_is_rejected(client):
    assert client.get('/api/performance?dimension=credit_score').status_code == 422


def test_compliance_separates_findings_from_unrun_checks(client):
    body = client.get('/api/compliance').json()
    assert [c['criterion'] for c in body['findings']] == ['disparate_impact_amplification']
    assert [c['criterion'] for c in body['not_exercised']] == ['disparate_treatment_scoring_path']
    assert [c['criterion'] for c in body['passed_criteria']] == ['prohibited_basis_not_a_feature']


def test_bias_sorts_amplifying_groups_first(client):
    rows = client.get('/api/bias?dimension=derived_race').json()['rows']
    assert [r['group'] for r in rows] == ['A', 'B']


def test_classifier_scores_and_reports_its_server(client):
    response = client.post('/api/classifier', json={'loan_amount': 420000})
    body = response.json()
    assert response.status_code == 200
    assert body['denial_probability'] == 0.2861
    assert body['served_by']['registered_model_version'] == '7'


def test_classifier_refuses_a_prohibited_basis(client):
    response = client.post('/api/classifier',
                           json={'loan_amount': 420000, 'derived_race': 'White'})
    assert response.status_code == 422


def test_classifier_requires_a_loan_amount(client):
    assert client.post('/api/classifier', json={}).status_code == 422


def test_scoring_path_check_demonstrates_blindness(client, monkeypatch):
    def refuse_demographics(record):
        extra = set(record) - set(classifier_demo.SCORING_FIELDS)
        if extra:
            raise ValueError(f'Unsupported input fields {sorted(extra)}')
        return {'denial_probability': 0.2861, 'approval_probability': 0.7139,
                'flagged_as_denial_risk': True, 'threshold': 0.28, 'top_factors': [],
                'registered_model_name': 'm', 'registered_model_version': '7',
                'request_id': 'R', 'model_time_in_ms': 1}

    monkeypatch.setattr(classifier_demo.model_api, 'score', refuse_demographics)
    body = client.post('/api/classifier/scoring-path-check', json={'loan_amount': 420000}).json()
    assert body['deterministic'] is True
    assert body['all_demographics_refused'] is True
    assert all(r['refused'] for r in body['refusals'])


def test_disclosure_states_what_leaves_the_deployment(client, monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('HMDA_LLM_PROVIDER', raising=False)
    body = client.get('/api/analyst/disclosure').json()
    assert body['leaves_domino'] is False
    assert any('Individual loan records' in x for x in body['what_is_never_sent'])
    assert any('request_id' in x for x in body['audit_trail'])

    # External routing requires an explicit opt-in: a key alone must not do it.
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    assert client.get('/api/analyst/disclosure').json()['leaves_domino'] is False

    monkeypatch.setenv('HMDA_LLM_PROVIDER', 'openai')
    external = client.get('/api/analyst/disclosure').json()
    assert external['provider'] == 'openai' and external['leaves_domino'] is True


# Shape regressions -----------------------------------------------------
# The Fairness page went blank in production because `limitations` is a string
# in the real artifact while the UI assumed a list: `"str".length > 0` is true,
# then `.map` throws and React unmounts the whole tree. These pin the contract
# the pages rely on so a shape change fails here instead of on screen.

def test_limitations_may_be_a_string_or_a_list(client, reports):
    (reports.dir / 'legal_compliance.json').write_text(json.dumps(
        {'standard': 'ECOA', 'decision': 'fail', 'criteria': [], 'limitations': 'one long sentence'}))
    reports.__dict__.pop('legal', None)
    assert client.get('/api/compliance').json()['limitations'] == 'one long sentence'


def test_protected_attributes_are_always_a_list_of_names(reports):
    card = json.loads((reports.dir / 'model_card.json').read_text())

    card['excluded_protected_attributes'] = ['derived_race', 'applicant_age']
    (reports.dir / 'model_card.json').write_text(json.dumps(card))
    reports.__dict__.pop('card', None)
    assert reports.model_detail()['excluded_protected_attributes'] == ['derived_race', 'applicant_age']

    card['excluded_protected_attributes'] = {'derived_race': 'prohibited', 'applicant_age': 'prohibited'}
    (reports.dir / 'model_card.json').write_text(json.dumps(card))
    reports.__dict__.pop('card', None)
    # A mapping must yield names, never keys the UI would print as indices.
    assert reports.model_detail()['excluded_protected_attributes'] == ['applicant_age', 'derived_race']


def test_split_years_are_always_lists(reports):
    (reports.dir / 'run.json').write_text(json.dumps(
        {'split': {'train': [2021, 2022], 'validation': 2024, 'holdout': 2025}}))
    reports.__dict__.pop('run', None)
    assert reports.model_detail()['split'] == {
        'train': [2021, 2022], 'validation': [2024], 'holdout': [2025]}


def test_every_fairness_page_field_survives_the_real_artifacts():
    """Exercise the production artifacts, not fixtures, if they are mounted."""
    from backend.reports_v2 import Reports as Live
    live = Live()
    if any(v != 'ready' for v in live.available().values()):
        pytest.skip('production reports not mounted')
    detail = live.model_detail()
    assert isinstance(detail['excluded_protected_attributes'], list)
    assert all(isinstance(name, str) for name in detail['excluded_protected_attributes'])
    assert all(isinstance(years, list) for years in detail['split'].values())
    compliance = live.compliance()
    assert isinstance(compliance['limitations'], (str, list))
    for axis in ['derived_race', 'applicant_age', 'derived_sex', 'derived_ethnicity']:
        assert isinstance(live.bias(axis)['rows'], list)


def test_capacity_reports_lift_over_random(client, reports):
    (reports.dir / 'interpretation.json').write_text(json.dumps({
        'threshold': {'threshold': 0.28, 'selected': {'denial_recall': 0.455}},
        'review_capacity': {'population': 3246319, 'denials': 287784, 'prevalence': 0.0886,
                            'rows': [{'capacity': 0.01, 'reviews': 32463, 'capture_rate': 0.111,
                                      'queue_precision': 0.988, 'lift_vs_random': 11.14}]}}))
    reports.__dict__.pop('interpretation', None)
    body = client.get('/api/capacity').json()
    assert body['rows'][0]['lift_vs_random'] == 11.14
    assert body['threshold'] == 0.28
