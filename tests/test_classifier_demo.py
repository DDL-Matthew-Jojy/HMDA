"""The Classifier must score only through the live registered model."""
import pytest

from backend import classifier_demo, model_api
from backend.classifier_demo import Application, options, predict
from backend.data_service import DataUnavailable

RESPONSE = {'denial_probability': 0.2861, 'approval_probability': 0.7139,
            'flagged_as_denial_risk': True, 'threshold': 0.28,
            'top_factor_1': 'ltv +1.050', 'top_factor_2': 'state_code +0.326',
            'top_factor_3': None,
            'top_factors': ['ltv +1.050', 'state_code +0.326'],
            'registered_model_name': 'hmda-denial-lightgbm',
            'registered_model_version': '7', 'request_id': 'ABC123',
            'model_time_in_ms': 85}

FULL = dict(loan_amount=420000.0, income=52.0, combined_loan_to_value_ratio=98.0,
            property_value=440000.0, loan_term=360, debt_to_income_ratio='49',
            loan_type='1', total_units='1', state_code='GA')


@pytest.fixture
def sent(monkeypatch):
    """Capture exactly what the app would put on the wire."""
    captured = {}

    def fake_score(record):
        captured['record'] = record
        return dict(RESPONSE)

    monkeypatch.setattr(classifier_demo.model_api, 'score', fake_score)
    return captured


def test_scores_through_the_endpoint(sent):
    result = predict(Application(**FULL))
    assert result['denial_probability'] == 0.2861
    assert result['flagged_as_denial_risk'] is True
    assert result['outcome'] == 'Flagged as denial risk'
    assert result['served_by']['registered_model_version'] == '7'
    assert result['served_by']['algorithm'] == 'LightGBM, Optuna-tuned, Platt-calibrated'
    assert result['served_by']['request_id'] == 'ABC123'


def test_only_scoring_fields_are_sent(sent):
    predict(Application(**FULL))
    assert set(sent['record']) <= set(classifier_demo.SCORING_FIELDS)


def test_blank_optional_fields_are_omitted_not_defaulted(sent):
    predict(Application(loan_amount=250000.0))
    assert sent['record'] == {'loan_amount': 250000.0, 'loan_type': '1', 'total_units': '1'}
    assert 'income' not in sent['record']


@pytest.mark.parametrize('field,value', [
    ('derived_race', 'White'), ('derived_sex', 'Female'),
    ('applicant_age', '>74'), ('derived_ethnicity', 'Hispanic or Latino'),
    ('denial_reason_1', '1'), ('interest_rate', 3.5),
])
def test_prohibited_and_leaky_fields_are_refused_by_the_schema(field, value):
    with pytest.raises(Exception):
        Application(loan_amount=300000.0, **{field: value})


def test_unknown_dti_band_is_rejected_before_the_call(sent):
    with pytest.raises(ValueError, match='debt-to-income'):
        predict(Application(loan_amount=300000.0, debt_to_income_ratio='about 40'))
    assert 'record' not in sent


def test_unknown_state_is_rejected_before_the_call(sent):
    with pytest.raises(ValueError, match='state code'):
        predict(Application(loan_amount=300000.0, state_code='ZZ'))
    assert 'record' not in sent


def test_there_is_no_local_fallback(monkeypatch):
    def unavailable(record):
        raise DataUnavailable('endpoint down')

    monkeypatch.setattr(classifier_demo.model_api, 'score', unavailable)
    with pytest.raises(DataUnavailable):
        predict(Application(**FULL))


def test_options_report_endpoint_configuration(monkeypatch):
    monkeypatch.delenv('HMDA_MODEL_API_ID', raising=False)
    assert options()['configured'] is False
    monkeypatch.setenv('HMDA_MODEL_API_ID', 'abc')
    monkeypatch.setenv('DOMINO_URL', 'https://example.invalid')
    assert options()['configured'] is True


def test_model_api_surfaces_the_models_own_rejection():
    class Fake:
        status_code = 400

        @staticmethod
        def json():
            return {'error': {'message': "Unsupported input fields ['derived_race']"}}

    assert 'derived_race' in model_api._rejection(Fake())
