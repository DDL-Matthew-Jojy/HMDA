"""Domino Model API entry point for the HMDA denial classifier.

Publish with **Publish -> Model APIs -> New Model**, file `model.py`, function
`predict`. The project's default Compute Environment must contain `uwsgi`,
`lightgbm`, `scikit-learn`, `pandas` and `pyarrow` (see `requirements-v2.txt`).

Request:

    {"data": {"loan_amount": 355000, "income": 95,
              "combined_loan_to_value_ratio": 96.5, "property_value": 370000,
              "loan_term": 360, "debt_to_income_ratio": "43",
              "loan_type": "1", "total_units": "1", "state_code": "GA"}}

Batch form: `{"data": {"applications": [ {...}, {...} ]}}` (max 1000).

Response carries the denial probability, the approval probability, the flag at
the frozen operating threshold, and the three features that moved this particular
score most, computed from LightGBM's native prediction contributions.

Scope: this scores *historical research records* for fair-lending monitoring. It
is not an underwriting service and must not be used to decide a real application.
Protected attributes are rejected on input and are never model features.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

_STATE = {}

MODEL_CANDIDATES = [
    os.getenv('HMDA_MODEL_PATH'),
    str(ROOT / 'models/hmda_denial_lightgbm.joblib'),
]
CARD_CANDIDATES = [
    os.getenv('HMDA_MODEL_CARD'),
    str(ROOT / 'models/hmda_denial_model_card.json'),
]
DEFAULT_THRESHOLD = 0.5


def _first_existing(candidates):
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def _load():
    """Load once per worker. Falls back to the Model Registry when no file is bundled."""
    if _STATE:
        return _STATE
    import joblib

    path = _first_existing(MODEL_CANDIDATES)
    if path is not None:
        _STATE['model'] = joblib.load(path)
        _STATE['source'] = str(path)
    else:
        registered = os.getenv('HMDA_REGISTERED_MODEL', 'hmda-denial-lightgbm')
        stage = os.getenv('HMDA_REGISTERED_MODEL_VERSION', 'latest')
        import mlflow
        _STATE['model'] = mlflow.sklearn.load_model(f'models:/{registered}/{stage}')
        _STATE['source'] = f'models:/{registered}/{stage}'

    card_path = _first_existing(CARD_CANDIDATES)
    card = json.loads(card_path.read_text()) if card_path else {}
    _STATE['card'] = card
    _STATE['threshold'] = float(os.getenv('HMDA_THRESHOLD', card.get('operating_threshold', DEFAULT_THRESHOLD)))
    _STATE['model_sha256'] = card.get('model_sha256')
    _STATE['holdout_metrics'] = card.get('holdout_metrics', {})
    return _STATE


def _contributions(model, frame, feature_names, top_n=3):
    """Per-row feature contributions from LightGBM (`pred_contrib`), no SHAP import.

    Same mechanism the registered pyfunc scorer uses (`pipeline.serving`); this
    route just returns it as structured JSON rather than flattened strings.
    """
    try:
        classifier = model.named_steps['classifier']
        cast = model.named_steps['cast']
        raw = classifier.booster_.predict(cast.transform(frame), pred_contrib=True)
    except Exception:
        return [None] * len(frame)
    out = []
    for row in raw:
        pairs = sorted(zip(feature_names, row[:-1]), key=lambda pair: -abs(pair[1]))[:top_n]
        out.append([{'feature': name,
                     'contribution_log_odds': round(float(value), 5),
                     'direction': 'towards denial' if value > 0 else 'towards approval'}
                    for name, value in pairs])
    return out


def predict(**payload):
    """Score one or more applications. Returns JSON-serialisable results."""
    from pipeline.cleaning import SCORING_FIELDS, clean_records

    state = _load()
    model, threshold = state['model'], state['threshold']

    applications = payload.pop('applications', None)
    if applications is None:
        applications = [payload] if payload else None
    elif payload:
        return {'error': 'Send either a single application object or `applications`, not both.',
                'accepted_fields': SCORING_FIELDS}
    if not applications:
        return {'error': 'No application supplied.', 'accepted_fields': SCORING_FIELDS}

    try:
        frame, _ = clean_records(applications)
    except ValueError as error:
        return {'error': str(error), 'accepted_fields': SCORING_FIELDS}

    probabilities = model.predict_proba(frame)[:, 1]
    drivers = _contributions(model, frame, list(frame.columns))

    results = []
    for position, probability in enumerate(probabilities):
        probability = float(probability)
        results.append({
            'denial_probability': round(probability, 6),
            'approval_probability': round(1.0 - probability, 6),
            'flagged_as_denial_risk': bool(probability >= threshold),
            'threshold': threshold,
            'top_factors': drivers[position],
        })

    response = {
        'model': {
            'name': state['card'].get('name', 'hmda-denial-lightgbm'),
            'source': state['source'],
            'sha256': state['model_sha256'],
            'threshold': threshold,
            'holdout_metrics': state['holdout_metrics'],
        },
        'target': ('denial_probability is P(action_taken == 3, denied), Platt-calibrated on the '
                   '2024 validation split. It is a population-level estimate from historical public '
                   'records, not any individual applicant\'s probability of being denied.'),
        'scope': ('Historical fair-lending research and monitoring only. Not underwriting, not a '
                  'decision for any real applicant. Race, ethnicity, sex and age are not model '
                  'inputs and are rejected if supplied.'),
        'count': len(results),
    }
    response['results' if len(results) > 1 else 'result'] = results if len(results) > 1 else results[0]
    return response


def health(**_payload):
    """Lightweight readiness probe for the endpoint."""
    try:
        state = _load()
        return {'status': 'ok', 'model_source': state['source'], 'threshold': state['threshold']}
    except Exception as error:
        return {'status': 'error', 'detail': f'{type(error).__name__}: {error}'}
