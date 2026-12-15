"""Client for the analyst served as a Domino Model API.

The app calls the analyst in its own deployment so the work happens there
rather than in this container. A Model API is the one deployment shape this
cluster lets an App reach: /apps-internal/<id> is 404 for every deployment,
there is no in-cluster DNS, and the SDK has no agent invocation API. The
Classifier page already calls a Model API the same way.

Authentication reuses the Domino runtime token sidecar, so no model access
token is stored in the environment, the image, or the repo.
"""
import os

import requests

from backend.model_api import runtime_token

DEFAULT_ANALYST_API_ID = '6b20a8120822e667684f7e73'


def analyst_endpoint():
    model_id = os.getenv('HMDA_ANALYST_API_ID', DEFAULT_ANALYST_API_ID).strip()
    host = os.getenv('HMDA_MODEL_API_HOST', os.getenv('DOMINO_URL', '')).strip().rstrip('/')
    if not model_id or not host:
        return None
    return f'{host}/models/{model_id}/latest/model'


def ask_analyst(question, timeout=150):
    """Answer through the analyst Model API.

    Returns (result, error). A None result is not fatal: the caller answers in
    process instead. The error carries the status and body, because a bare
    'unavailable' is what hid every failed handoff before this.
    """
    url = analyst_endpoint()
    if not url:
        return None, 'No analyst Model API configured.'
    token = runtime_token()
    if not token:
        return None, 'No Domino runtime token available.'
    payload = {'data': {'message': question.message, 'history': list(question.history)[:6]}}
    try:
        response = requests.post(url, headers={'Authorization': f'Bearer {token}',
                                               'Content-Type': 'application/json'},
                                 json=payload, timeout=timeout)
    except requests.RequestException as exc:
        return None, f'analyst API call failed: {type(exc).__name__}: {str(exc)[:160]}'
    if response.status_code != 200:
        body = (response.text or '')[:200].replace('\n', ' ')
        return None, f'analyst API HTTP {response.status_code} :: {body}'
    try:
        result = response.json().get('result')
    except ValueError:
        return None, 'analyst API returned a non-JSON body.'
    # pyfunc returns one row per question; take the first.
    if isinstance(result, list):
        result = result[0] if result else None
    if not isinstance(result, dict):
        return None, f'analyst API returned an unexpected shape: {type(result).__name__}'
    return result, None
