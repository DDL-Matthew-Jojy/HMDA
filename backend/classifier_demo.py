"""Interactive scoring against the live registered model.

Every score is a call to the Domino Model API serving `hmda-denial-lightgbm`
(LightGBM, Optuna-tuned, Platt-calibrated). Nothing is approximated locally and
no model is loaded from disk: if the endpoint is unreachable the page says so
rather than showing a number that did not come from the registered model.

The accepted fields are exactly `pipeline.cleaning.SCORING_FIELDS`. Demographic
and leaky fields are not accepted here and are rejected by the model itself -
the request never carries a prohibited basis, so there is nothing to strip.
"""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend import model_api

SCORING_FIELDS = ['loan_amount', 'income', 'combined_loan_to_value_ratio', 'property_value',
                  'loan_term', 'debt_to_income_ratio', 'loan_type', 'total_units', 'state_code']

DTI = ['<20%', '20%-<30%', '30%-<36%', *map(str, range(36, 50)), '50%-60%', '>60%', 'Exempt']

LOAN_TYPES = [('1', 'Conventional'), ('2', 'FHA-insured'),
              ('3', 'VA-guaranteed'), ('4', 'USDA RHS/FSA-guaranteed')]

TOTAL_UNITS = ['1', '2', '3', '4']

STATES = ['AL','AK','AZ','AR','CA','CO','CT','DE','DC','FL','GA','HI','ID','IL','IN','IA','KS',
          'KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV','NH','NJ','NM','NY','NC',
          'ND','OH','OK','OR','PA','RI','SC','SD','TN','TX','UT','VT','VA','WA','WV','WI','WY']

TARGET_NOTE = ('The model estimates P(denied): the probability an application was denied '
               '(HMDA action_taken 3) rather than originated or approved (actions 1 and 2).')

DISCLAIMER = ('Decision support for fair-lending research and monitoring. Not an underwriting '
              'decision and not a credit denial. Use fictional or de-identified inputs only.')


class Application(BaseModel):
    """Raw HMDA application fields. Optional fields are genuinely optional: HMDA
    reporters routinely omit LTV, term and property value, and the model handles
    their absence through explicit missingness indicators."""
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    loan_amount: float = Field(gt=0, le=100_000_000)
    income: Optional[float] = Field(default=None, ge=0, le=1_000_000)
    combined_loan_to_value_ratio: Optional[float] = Field(default=None, ge=0, le=1000)
    property_value: Optional[float] = Field(default=None, gt=0, le=100_000_000)
    loan_term: Optional[int] = Field(default=None, gt=0, le=600)
    debt_to_income_ratio: Optional[str] = None
    loan_type: Literal['1', '2', '3', '4'] = '1'
    total_units: Literal['1', '2', '3', '4'] = '1'
    state_code: Optional[str] = None


def options():
    return {'debt_to_income_ratio': DTI, 'loan_type': [dict(zip(('value', 'label'), t)) for t in LOAN_TYPES],
            'total_units': TOTAL_UNITS, 'state_code': STATES,
            'required': ['loan_amount'], 'target_note': TARGET_NOTE, 'disclaimer': DISCLAIMER,
            **model_api.status()}


def predict(application: Application):
    if application.debt_to_income_ratio not in (None, '') and application.debt_to_income_ratio not in DTI:
        raise ValueError('Choose a supported HMDA debt-to-income category.')
    if application.state_code not in (None, '') and application.state_code not in STATES:
        raise ValueError('Choose a supported two-letter state code.')

    record = {key: value for key, value in application.model_dump().items() if value not in (None, '')}
    for key in ('loan_amount', 'income', 'combined_loan_to_value_ratio', 'property_value', 'loan_term'):
        if key in record:
            record[key] = float(record[key])

    row = model_api.score(record)
    probability = float(row['denial_probability'])
    threshold = float(row['threshold'])
    return {
        'denial_probability': probability,
        'approval_probability': float(row['approval_probability']),
        'flagged_as_denial_risk': bool(row['flagged_as_denial_risk']),
        'threshold': threshold,
        'outcome': 'Flagged as denial risk' if probability >= threshold else 'Not flagged',
        'top_factors': row['top_factors'],
        'served_by': {'registered_model_name': row.get('registered_model_name'),
                      'registered_model_version': row.get('registered_model_version'),
                      'request_id': row.get('request_id'),
                      'model_time_in_ms': row.get('model_time_in_ms'),
                      'algorithm': 'LightGBM, Optuna-tuned, Platt-calibrated'},
        'fields_sent': sorted(record),
        'target_note': TARGET_NOTE,
        'disclaimer': DISCLAIMER,
    }
