"""The analyst agent as its own Domino Agent deployment.

Domino Agents run on the same hosting infrastructure as Domino Apps: a launch
script serves HTTP on port 8888, and traces from the `@add_tracing` decorated
entry point flow into the agent's monitoring dashboard. `backend.tracing`
already applies that decorator around the tool loop, so this module only has to
expose the analyst over HTTP and stay out of the way.

Deliberately not the whole application. The four report pages read published
artifacts and have nothing to do with the agent; serving them here would put a
second copy of the UI behind a second URL. This exposes the analyst alone, which
is what `backend.main._request_agent` expects to call when
`HMDA_ANALYST_AGENT_URL` names this deployment.

The experiment is left unpinned on purpose. A Domino Agent routes its own
traces; naming an experiment here would divert them away from the dashboard,
which is the same mistake that kept the App's Performance tab empty.
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.analyst import Question, answer
from backend.data_service import DataUnavailable
from backend.llm_provider import provider_status
from backend.reports_v2 import Reports


@asynccontextmanager
async def _lifespan(_app):
    """Auto-instrument LLM clients before the first request, never fatally."""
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


def create_agent_app(reports=None):
    app = FastAPI(title='HMDA Analyst Agent', docs_url=None, redoc_url=None,
                  openapi_url='/api/openapi.json', lifespan=_lifespan)
    rep = reports or Reports()

    @app.exception_handler(DataUnavailable)
    async def unavailable(request: Request, exc: DataUnavailable):
        return JSONResponse(status_code=503, content={'status': 'unavailable', 'answer': str(exc)})

    @app.get('/api/health')
    def health():
        return {'status': 'alive'}

    @app.get('/api/analyst/status')
    def status():
        return {'available': True, **provider_status(), 'max_steps': 6, 'read_only': True}

    @app.post('/api/analyst')
    def analyst(question: Question):
        return answer(rep, question)

    return app


app = create_agent_app()
