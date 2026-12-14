"""Client for the live Domino Model API serving the registered LightGBM model.

The app never loads a model from disk. Every score on the Classifier page is a
round trip to the Model API that serves `hmda-denial-lightgbm` - the
Optuna-tuned, Platt-calibrated LightGBM registered in the Model Registry. The
endpoint runs `pipeline.serving.HMDADenialScorer`, so the request is cleaned
through the exact training code path and the response carries the calibrated
denial probability, the frozen operating threshold, and the per-request top
factors.

Authentication uses the Domino runtime token sidecar rather than a stored
secret. The sidecar mints a short-lived token scoped to the executing user, so
there is no model access token in the environment, the image, or the repo.
"""
import os
import threading
import time

import requests

from backend.data_service import DataUnavailable

TOKEN_URL = os.getenv('DOMINO_TOKEN_URL', 'http://localhost:8899/access-token')
OUTPUT_COLUMNS = ['denial_probability', 'approval_probability', 'flagged_as_denial_risk',
                  'threshold', 'top_factor_1', 'top_factor_2', 'top_factor_3']
_TOKEN_TTL = 240
_lock = threading.Lock()
_cached = {'token': None, 'fetched': 0.0}


def runtime_token():
    """The short-lived runtime token, for other modules that call Domino."""
    return _token()


def endpoint_url():
    model_id = os.getenv('HMDA_MODEL_API_ID', '').strip()
    host = os.getenv('HMDA_MODEL_API_HOST', os.getenv('DOMINO_URL', '')).strip().rstrip('/')
    if not model_id or not host:
        return None
    return f'{host}/models/{model_id}/latest/model'


def _token():
    """Short-lived runtime token. Cached briefly so a burst of scores is one fetch."""
    with _lock:
        now = time.monotonic()
        if _cached['token'] and now - _cached['fetched'] < _TOKEN_TTL:
            return _cached['token']
        try:
            response = requests.get(TOKEN_URL, timeout=5)
            response.raise_for_status()
            token = response.text.strip()
        except requests.RequestException as exc:
            raise DataUnavailable(
                'Cannot reach the Domino runtime token service. The classifier is only '
                'available when this app runs inside Domino.') from exc
        if not token:
            raise DataUnavailable('The Domino runtime returned an empty access token.')
        _cached.update(token=token, fetched=now)
        return token


def status():
    url = endpoint_url()
    return {'configured': bool(url), 'endpoint': url,
            'registered_model': os.getenv('HMDA_REGISTERED_MODEL', 'hmda-denial-lightgbm'),
            'auth': 'Domino runtime access token (no stored secret)',
            'configuration_error': None if url else
            'Set HMDA_MODEL_API_ID (and DOMINO_URL) in the App environment so the '
            'Classifier can reach the registered model.'}


def score(record):
    """Score one application. Returns the parsed row plus the serving model version."""
    url = endpoint_url()
    if not url:
        raise DataUnavailable(status()['configuration_error'])
    try:
        response = requests.post(url, headers={'Authorization': f'Bearer {_token()}'},
                                 json={'data': record}, timeout=(5, 30), allow_redirects=False)
    except requests.Timeout:
        raise DataUnavailable('The model endpoint timed out. Retry in a moment.') from None
    except requests.RequestException:
        raise DataUnavailable('Cannot reach the model endpoint from this runtime.') from None

    if response.status_code == 400:
        raise ValueError(_rejection(response))
    if response.status_code in (401, 403):
        raise DataUnavailable('The model endpoint refused this runtime token. Check that the '
                              'app runs as a user with access to the Model API.')
    if response.status_code == 404:
        raise DataUnavailable('The model endpoint was not found. Check HMDA_MODEL_API_ID.')
    if response.status_code != 200:
        raise DataUnavailable('The model endpoint returned an error. Check its status in Domino.')

    try:
        body = response.json()
        values = body['result'][0]
        release = body.get('release', {})
    except (ValueError, KeyError, IndexError, TypeError):
        raise DataUnavailable('The model endpoint returned an unreadable response.') from None
    if len(values) < len(OUTPUT_COLUMNS):
        raise DataUnavailable('The model endpoint returned an unexpected response shape.')

    row = dict(zip(OUTPUT_COLUMNS, values))
    probability = row['denial_probability']
    if not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
        raise DataUnavailable('The model endpoint returned an invalid probability.')
    row['registered_model_name'] = release.get('registered_model_name')
    row['registered_model_version'] = release.get('registered_model_version')
    row['request_id'] = body.get('request_id')
    row['model_time_in_ms'] = body.get('model_time_in_ms')
    row['top_factors'] = [row[f'top_factor_{i}'] for i in (1, 2, 3) if row.get(f'top_factor_{i}')]
    return row


def _rejection(response):
    """Surface the model's own validation message; it names the offending field."""
    default = ('The model rejected this application. Check the field values and that no '
               'excluded field was sent.')
    try:
        body = response.json()
    except ValueError:
        return default
    # The harness nests the model's own ValueError under {"error": {"message": ...}}.
    if isinstance(body, dict) and isinstance(body.get('error'), dict):
        nested = body['error'].get('message')
        if isinstance(nested, str) and nested.strip():
            return nested.strip()[:400]
    for key in ('errors', 'error', 'message', 'detail'):
        value = body.get(key) if isinstance(body, dict) else None
        if isinstance(value, str) and value.strip():
            return value.strip()[:400]
        if isinstance(value, list) and value and isinstance(value[0], str):
            return value[0].strip()[:400]
    return default
