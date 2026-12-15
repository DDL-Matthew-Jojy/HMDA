"""Resolve the live URL of the hmda-analyst Agent deployment.

The Analyst page calls the agent from the browser rather than from this
server. That is not a style choice. Domino's app proxy serves the platform's
own SPA shell to token-authenticated callers, so a server-to-server call never
reaches the agent, and even if it did the trace would carry this App's
container ids and be filtered out of the Agent's Performance tab. A request
made by the browser executes inside the Agent deployment, so its trace is the
Agent's by origin and needs no re-tagging.

The agent is served under its running instance id, which changes on every
restart, so the path is resolved at request time instead of being pinned.
"""
import os
import threading
import time

import requests

from backend.model_api import runtime_token

DEFAULT_AGENT_ID = '6b2065c879c7ab7dd8acc206'
_TTL = 60
_lock = threading.Lock()
_cached = {'base': None, 'fetched': 0.0, 'error': None, 'woke': 0.0}


def agent_id():
    return os.getenv('HMDA_ANALYST_AGENT_ID', DEFAULT_AGENT_ID).strip()


def _resolve(identifier):
    host = os.getenv('DOMINO_API_HOST', 'http://127.0.0.1:8763').rstrip('/')
    token = runtime_token()
    if not token:
        return None, 'No Domino runtime token; cannot locate the agent.'
    response = requests.get(f'{host}/v4/modelProducts/{identifier}',
                            headers={'Authorization': f'Bearer {token}'}, timeout=8)
    if response.status_code != 200:
        return None, f'Agent lookup returned HTTP {response.status_code}.'
    product = response.json()
    # Sleeping counts as reachable: Domino parks an idle App and wakes it on
    # the next request, and the record keeps serving the instance path. Only
    # Running was accepted at first, which meant an idle agent silently sent
    # every question back to the app and out of the agent's Performance tab.
    status = product.get('status')
    if status not in ('Running', 'Sleeping'):
        return None, f"Agent is {status or 'unavailable'}."
    # Two paths can serve a Domino App and only the browser can tell which one
    # answers: the vanity path, and the instance path the platform reports.
    # Both are offered rather than guessed at, because picking one and being
    # wrong is indistinguishable from the agent being down.
    candidates = []
    vanity = (product.get('vanityUrl') or '').strip()
    if vanity:
        candidates.append((f'/apps/{vanity}?scope=project', 'agent'))
    running = (product.get('runningAppUrl') or '').strip()
    if running:
        candidates.append((running.rstrip('/') + '/', 'agent-instance'))
    if not candidates:
        return None, f'Agent is {status} but reports no URL.'
    if status == 'Sleeping':
        _wake(identifier, product, host, token)
    return candidates, None


def _wake(identifier, product, host, token):
    """Ask a parked agent to come back, at most once a minute.

    A sleeping agent answers the browser with Domino's own HTML rather than
    the analyst's JSON, so the question falls back to this app and its trace
    leaves the agent's Performance tab. Waking is best effort: the answer
    still works either way, it is only attributed to the wrong deployment.
    """
    now = time.monotonic()
    if now - _cached.get('woke', 0.0) < 60:
        return
    _cached['woke'] = now
    try:
        requests.post(f'{host}/v4/modelProducts/{identifier}/start',
                      headers={'Authorization': f'Bearer {token}'},
                      json={'hardwareTierId': product.get('hardwareTierId'),
                            'environmentId': product.get('environmentId'),
                            'externalVolumeMounts': []}, timeout=8)
    except Exception:
        pass


def agent_base():
    """Browser-reachable base path of the running agent, with a short cache.

    Returns (candidates, error), each candidate a (base, label) pair. No
    candidate is not fatal: the caller answers in process instead, which still
    works but traces against this App.
    """
    identifier = agent_id()
    if not identifier:
        return None, 'No agent configured.'
    with _lock:
        if _cached['base'] and time.monotonic() - _cached['fetched'] < _TTL:
            return _cached['base'], None
        try:
            base, error = _resolve(identifier)
        except Exception as exc:
            base, error = None, f'{type(exc).__name__}: {exc}'
        _cached.update(base=base, fetched=time.monotonic(), error=error)
        return base, error
