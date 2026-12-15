"""HMDA Mortgage Intelligence API.

Four pages, three sources, no recomputation:

* Overview and Fairness read the artifacts the v2 pipeline published to the
  Domino Dataset, so the app and the governance record cannot disagree.
* Classifier calls the live Domino Model API serving the registered LightGBM
  model. No model is loaded here and nothing is approximated; if the endpoint
  is unreachable the page says so.
* Analyst answers from aggregate evidence only, with the provider disclosed.
"""
import os
import platform
import re
import subprocess
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlsplit

import requests
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import model_api
from backend.analyst import Question, answer
from backend.classifier_demo import Application, options as classifier_options, predict
from backend.config import ROOT
from backend.data_service import DataUnavailable
from backend.agent_link import agent_base
from backend.analyst_api import ask_analyst
from backend.tracing import (child_span, set_client_notes, set_span_outputs,
                             trace_agent_call, tracing_status)
from backend.llm_provider import provider_status
from backend.reports_v2 import DIMENSIONS, Reports

DIMENSION = Literal['derived_race', 'applicant_age', 'derived_sex', 'derived_ethnicity']


def _request_agent(path, question=None):
    agent_url = os.getenv('HMDA_ANALYST_AGENT_URL')
    if not agent_url:
        return None
    parsed = urlsplit(agent_url)
    if (parsed.scheme != 'https' or not parsed.netloc or parsed.username or parsed.password
            or parsed.query or parsed.fragment
            or not re.fullmatch(r'/apps-internal/[A-Za-z0-9_-]+/?', parsed.path)):
        raise DataUnavailable('Connected agent configuration is invalid.')
    url = f'{agent_url.rstrip("/")}/{path.lstrip("/")}'
    try:
        token_response = requests.get('http://localhost:8899/access-token', timeout=5)
        token_response.raise_for_status()
        token = token_response.text.strip()
        if not token:
            raise requests.RequestException('Empty Domino access token')
        headers = {'Authorization': f'Bearer {token}'}
        if question is None:
            response = requests.get(url, headers=headers, timeout=15, allow_redirects=False)
        else:
            headers['Content-Type'] = 'application/json'
            response = requests.post(url, headers=headers, json=question.model_dump(),
                                     timeout=150, allow_redirects=False)
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as exc:
        # Say what came back. 'Unavailable. Retry later.' hid the cause of every
        # failed handoff, which is how a routing question stayed open for hours.
        got = exc.response
        body = (got.text or '')[:160].replace('\n', ' ') if got is not None else ''
        raise DataUnavailable(
            f'agent HTTP {got.status_code if got is not None else "?"} '
            f'{got.headers.get("content-type", "?") if got is not None else ""} :: {body}') from exc
    except (requests.RequestException, ValueError) as exc:
        raise DataUnavailable(f'agent call failed: {type(exc).__name__}: {str(exc)[:160]}') from exc


@asynccontextmanager
async def _lifespan(_app):
    """Auto-instrument the LLM clients before the first request is served.

    Without this the agent's spans carry tool lineage but no token counts,
    latency or cost, because those come from the client library rather than
    from our own spans. Each framework is enabled on its own so a client that
    is absent from the environment cannot stop the others being traced, and a
    tracing failure never prevents the app from starting.
    """
    if os.getenv('HMDA_DISABLE_DOMINO_TRACING') != '1':
        try:
            import mlflow
        except Exception:
            mlflow = None
        if mlflow is not None:
            for framework in ('openai', 'anthropic'):
                try:
                    getattr(mlflow, framework).autolog()
                except Exception:
                    pass
    yield


# "Joint" is not a group. HMDA assigns it when the applicant and co-applicant
# report different races, so the row is a mix of people rather than anyone's
# experience and cannot be read beside the named groups. Dropped here, at the
# API, so every surface in the app is consistent: filtering it per component is
# how it survived in one chart after being removed from two tables. The
# published artifacts keep it, and the response names what was dropped so the
# page can say so rather than silently showing a shorter list.
COMPOSITE_GROUPS = {'Joint'}


def without_composite_groups(report):
    rows = report.get('rows')
    if not isinstance(rows, list):
        return report
    dropped = sorted({row.get('group') for row in rows
                      if row.get('group') in COMPOSITE_GROUPS})
    if dropped:
        report = dict(report)
        report['rows'] = [row for row in rows if row.get('group') not in COMPOSITE_GROUPS]
    report['omitted_groups'] = dropped
    return report


def create_app(service=None, reports=None):
    app = FastAPI(title='HMDA Mortgage Intelligence', docs_url=None, redoc_url=None,
                  openapi_url='/api/openapi.json', lifespan=_lifespan)
    # The analyst reads the same published artifacts the pages do; `service` is
    # retained only so existing callers can inject a stub.
    rep = reports or Reports()

    origins = os.getenv('HMDA_CORS_ORIGINS', '').split(',')
    if origins != ['']:
        app.add_middleware(CORSMiddleware, allow_origins=origins,
                           allow_methods=['GET', 'POST'], allow_headers=['Accept', 'Content-Type'])

    @app.exception_handler(DataUnavailable)
    async def unavailable(request: Request, exc: DataUnavailable):
        return JSONResponse(status_code=503,
                            content={'error': {'code': 'artifact_unavailable', 'message': str(exc)}})

    @app.get('/api/docs', include_in_schema=False)
    def docs():
        return get_swagger_ui_html(openapi_url='./openapi.json', title=app.title)

    # Health --------------------------------------------------------------
    @app.get('/api/health')
    def health():
        return {'status': 'alive'}

    @app.get('/api/ready')
    def ready():
        checks = dict(rep.available())
        checks['model_endpoint'] = ('ready' if model_api.status()['configured']
                                    else model_api.status()['configuration_error'])
        ok = all(v == 'ready' for v in checks.values())
        return JSONResponse(status_code=200 if ok else 503,
                            content={'status': 'ready' if ok else 'degraded', 'checks': checks})

    # Overview ------------------------------------------------------------
    @app.get('/api/model/headline')
    def model_headline():
        return rep.headline()

    @app.get('/api/model/detail')
    def model_detail():
        return rep.model_detail()

    @app.get('/api/dimensions')
    def dimensions():
        return {'dimensions': [{'value': k, 'label': v} for k, v in DIMENSIONS.items()]}

    @app.get('/api/performance')
    def performance(dimension: DIMENSION = 'derived_race',
                    min_samples: int = Query(0, ge=0, le=10_000_000)):
        """Model performance by group. Descriptive: the model never sees these fields."""
        report = without_composite_groups(rep.fairness(dimension, min_samples=min_samples))
        report['note'] = ('Groups are reported from HMDA demographic fields held out of the '
                          'model. They label rows for monitoring; they are not model inputs.')
        return report

    @app.get('/api/capacity')
    def capacity():
        return rep.capacity()

    # Classifier ----------------------------------------------------------
    @app.get('/api/classifier/options')
    def classifier_opts():
        return classifier_options()

    @app.post('/api/classifier')
    def classifier(application: Application):
        try:
            return predict(application)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post('/api/classifier/scoring-path-check')
    def scoring_path_check(application: Application):
        """Exercise the disparate-treatment check against the live endpoint.

        Two things are demonstrated, not asserted: the same feature row returns
        the same score on repeated calls, and the endpoint refuses a demographic
        field outright, so no demographic value can reach the scoring path.
        """
        base = predict(application)
        repeat = predict(application)
        deterministic = base['denial_probability'] == repeat['denial_probability']
        record = {k: v for k, v in application.model_dump().items() if v not in (None, '')}
        for key in ('loan_amount', 'income', 'combined_loan_to_value_ratio',
                    'property_value', 'loan_term'):
            if key in record:
                record[key] = float(record[key])
        refusals = []
        for field, value in [('derived_race', 'White'), ('derived_sex', 'Female'),
                             ('applicant_age', '>74'), ('derived_ethnicity', 'Hispanic or Latino')]:
            try:
                model_api.score({**record, field: value})
                refusals.append({'field': field, 'refused': False, 'message': 'ACCEPTED - investigate'})
            except ValueError as exc:
                refusals.append({'field': field, 'refused': True, 'message': str(exc)})
        return {'score': base['denial_probability'], 'repeat_score': repeat['denial_probability'],
                'deterministic': deterministic,
                'all_demographics_refused': all(r['refused'] for r in refusals),
                'refusals': refusals,
                'served_by': base['served_by'],
                'conclusion': ('The scoring path cannot observe a prohibited basis: the endpoint '
                               'refuses demographic fields and repeated identical requests return '
                               'an identical score.')
                if deterministic and all(r['refused'] for r in refusals)
                else 'Check failed. Do not present this model as treatment-neutral until resolved.'}

    # Fairness ------------------------------------------------------------
    @app.get('/api/fairness')
    def fairness(dimension: DIMENSION = 'derived_race',
                 min_samples: int = Query(0, ge=0, le=10_000_000)):
        return without_composite_groups(rep.fairness(dimension, min_samples=min_samples))

    @app.get('/api/fairness/glossary')
    def fairness_glossary():
        return {'entries': rep.glossary}

    @app.get('/api/compliance')
    def compliance():
        return rep.compliance()

    @app.get('/api/bias')
    def bias(dimension: DIMENSION = 'derived_race'):
        return without_composite_groups(rep.bias(dimension))

    # Analyst -------------------------------------------------------------
    @app.get('/api/analyst/status')
    def analyst_status():
        if os.getenv('HMDA_ANALYST_AGENT_URL'):
            return _request_agent('api/analyst/status')
        return {'available': True, **provider_status(), 'max_steps': 6,
                'read_only': True, **tracing_status()}

    @app.get('/api/analyst/agent')
    def analyst_agent():
        # The browser calls the agent directly so the question executes inside
        # the Agent deployment and is traced there. See backend/agent_link.
        candidates, error = agent_base()
        return {'candidates': [{'base': base, 'via': via} for base, via in (candidates or [])],
                'available': bool(candidates), 'error': error}

    @app.get('/api/analyst/disclosure')
    def analyst_disclosure():
        status = provider_status()
        external = status['provider'] == 'openai'
        return {
            'provider': status['provider'],
            'provider_label': status['provider_label'],
            'provider_configured': status['provider_configured'],
            'leaves_domino': external,
            'what_is_sent': [
                'Your typed question.',
                'The names of the read-only tools the assistant may call.',
                'Aggregate results returned by those tools: group-level rates and counts '
                'from the published reports.',
            ],
            'what_is_never_sent': [
                'Individual loan records or any row-level data.',
                'Applicant identities, names, addresses or any direct identifier.',
                'Credentials, API keys or Domino access tokens.',
                'Anything you type into the Classifier page.',
            ],
            'who_can_access': [
                'The app is reachable only by Domino users this project is shared with.',
                'The model endpoint authenticates with a short-lived Domino runtime token '
                'scoped to the signed-in user; no model secret is stored in the app.',
                'The provider key is a server-side environment variable and is never sent '
                'to the browser.',
            ],
            'audit_trail': [
                'Domino records app access and the executing user.',
                'Every Classifier score returns a request_id from the Model API, logged with '
                'the endpoint invocation.',
                'The model version serving each score is returned with the response and shown '
                'on the page.',
                'Published reports carry the git SHA and run id of the pipeline that produced them.',
            ],
            'retention': ('Requests are sent with store=false, so the provider is asked not to '
                          'retain them for training. Provider-side operational logging is '
                          'outside Domino control.') if external else
                         'No request leaves the Domino deployment in this configuration.',
        }

    @app.post('/api/analyst')
    def analyst(question: Question):
        # Ask the agent deployment first. It runs the same analyst on the same
        # reports, but in its own container, so Domino attributes the trace to
        # the agent and it appears in the agent's Performance tab. This is how
        # v1 did it. Falling back keeps the page working when the agent is
        # down, and records why so the handoff is diagnosable from the trace.
        notes = list(question.notes)
        # Explicit: configured by app.sh, so tests and local runs stay off the network.
        if os.getenv('HMDA_ANALYST_API_ID'):
            # Trace the forward itself. The analyst runs in the Model API, which
            # records no traces, so without this a question answered there
            # produces none at all - the app returns before its own tracing
            # starts. The remote work is one span; its inner tool and LLM steps
            # happen in a container that cannot reach the tracking server.
            outcome = {}

            def via_api():
                with child_span('analyst_model_api', 'TOOL',
                                {'deployment': 'hmda-analyst-api',
                                 'question_chars': len(question.message),
                                 'history_turns': len(question.history)}) as span:
                    served, error = ask_analyst(question)
                    outcome['served'], outcome['error'] = served, error
                    set_span_outputs(span, {'status': 'ok' if served else 'error',
                                            'provider': (served or {}).get('provider'),
                                            'error': error})
                if served is None:
                    return {'status': 'error', 'answer': error or 'analyst API unavailable',
                            'evidence': None}
                return served

            trace_agent_call(via_api)
            served, error = outcome.get('served'), outcome.get('error')
            if served is not None:
                # A Model API does not inherit the project's environment, so if
                # its key is missing it answers from the local lookup. Prefer a
                # worse-placed good answer over a well-placed poor one: fall
                # back here, where the key is present, and say why.
                degraded = (served.get('provider') == 'local'
                            and provider_status()['provider'] != 'local')
                if not degraded:
                    served['served_by'] = 'analyst-api'
                    return served
                notes.append('analyst API has no LLM provider configured; '
                             'set OPENAI_API_KEY and HMDA_LLM_PROVIDER on that deployment')
            else:
                notes.append(error or 'analyst API unavailable')
        if os.getenv('HMDA_ANALYST_AGENT_URL'):
            try:
                served = _request_agent('api/analyst', question)
                if isinstance(served, dict):
                    served['served_by'] = 'agent'
                    return served
            except DataUnavailable as exc:
                notes.append(str(exc))
        set_client_notes(notes)
        result = answer(rep, question)
        if isinstance(result, dict):
            result['served_by'] = 'app'
            result['handoff_notes'] = notes
        return result

    # Lineage -------------------------------------------------------------
    @app.get('/api/lineage')
    def lineage():
        try:
            sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                                          stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            sha = 'Unavailable'
        detail = rep.model_detail()
        return {'source': 'Public HMDA (CFPB), 2021-2025 modified LAR',
                'report_dir': detail['source'], 'git_sha': sha,
                'pipeline_git': detail.get('git'), 'pipeline_version': detail.get('pipeline_version'),
                'split': detail.get('split'), 'leakage_policy': detail.get('leakage_policy'),
                'python': platform.python_version(),
                'compute_environment': os.getenv('DOMINO_COMPUTE_ENVIRONMENT_ID', 'Not provided'),
                'model_endpoint': model_api.status(),
                'checks': rep.available()}

    dist = ROOT / 'frontend/dist'
    if dist.is_dir():
        app.mount('/assets', StaticFiles(directory=dist / 'assets'), name='assets')

        @app.get('/')
        def index():
            return FileResponse(dist / 'index.html')
    return app


app = create_app()
