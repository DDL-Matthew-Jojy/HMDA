"""Domino-native agent tracing with a no-op fallback outside Domino runtimes."""
import contextlib
from contextlib import contextmanager
from contextvars import ContextVar
import os
import sys

_TRACE_ACTIVE = ContextVar('hmda_trace_active', default=False)
_CLIENT_NOTES = ContextVar('hmda_client_notes', default=())


def set_client_notes(notes):
    """Record why the browser fell back to this app, for the next trace."""
    _CLIENT_NOTES.set(tuple(notes or ()))


# Pin an experiment only when one is named explicitly, and never by default.
# A deployed Domino App auto-creates `agent_experiment_<app_id>` and its
# Performance tab reads from that experiment alone, so calling set_experiment()
# here sends every production trace to a custom experiment and leaves the
# Performance tab empty. Workspaces and Jobs have no such routing and would
# otherwise emit against experiment 0, whose artifact location rejects spans
# and drops them with a 404 that surfaces only as a warning - tracing looks
# enabled while recording nothing. So they set HMDA_TRACE_EXPERIMENT and land
# in the Experiments UI; the App sets nothing and lands in its Performance tab.
EXPERIMENT = os.getenv('HMDA_TRACE_EXPERIMENT') or None
_experiment_ready = False


def ensure_experiment():
    """Pin the named experiment, creating it if absent; no-op when unnamed."""
    global _experiment_ready
    if _experiment_ready or not EXPERIMENT:
        return True
    try:
        import mlflow
        if mlflow.get_experiment_by_name(EXPERIMENT) is None:
            mlflow.create_experiment(EXPERIMENT)
        mlflow.set_experiment(EXPERIMENT)
        _experiment_ready = True
    except Exception:
        return False
    return True


_last_error = None


def _note(message):
    """Record and print why tracing degraded. Silent fallback hid a dead
    pipeline for days: the decorator ran, no span was ever stored."""
    global _last_error
    _last_error = message
    print(f'[hmda-tracing] {message}', file=sys.stderr, flush=True)


def tracing_status():
    """Reportable tracing state, safe to expose on a status endpoint."""
    if os.getenv('HMDA_DISABLE_DOMINO_TRACING') == '1':
        return {'tracing': 'disabled', 'destination': None, 'error': None}
    try:
        from domino.agents.tracing._util import is_agent, get_running_agent_experiment_name
    except Exception as exc:
        return {'tracing': 'unavailable', 'destination': None,
                'error': f'{type(exc).__name__}: {exc}'}
    if is_agent():
        return {'tracing': 'deployment', 'destination': get_running_agent_experiment_name(),
                'error': _last_error}
    if EXPERIMENT:
        return {'tracing': 'experiment', 'destination': EXPERIMENT, 'error': _last_error}
    # Neither routing applies, so spans would be emitted against experiment 0
    # and dropped. Say so rather than report tracing as healthy.
    return {'tracing': 'unrouted', 'destination': None,
            'error': 'Set DOMINO_AGENT_IS_PROD=true and DOMINO_APP_ID for a deployment, '
                     'or HMDA_TRACE_EXPERIMENT for a Workspace or Job.'}


def _question_run():
    """Attach the trace to an MLflow run, when a named experiment is pinned.

    Domino's Experiments UI lists traces underneath a run: an experiment-level
    trace is stored and returned by the API, but never shown on screen. A trace
    created inside an active run carries `mlflow.sourceRun` and appears there.

    Only the named-experiment path opens a run. A deployment that routes to its
    own agent experiment must not, since a run would redirect the trace away
    from the Performance tab that reads it.
    """
    if not EXPERIMENT:
        return contextlib.nullcontext()
    try:
        import mlflow
        return mlflow.start_run(run_name='analyst-question')
    except Exception as exc:
        _note(f'could not open a run for the trace: {type(exc).__name__}: {exc}')
        return contextlib.nullcontext()


def _load_add_tracing():
    from domino.agents.tracing import add_tracing
    return add_tracing


def _start_span(name, span_type):
    import mlflow
    return mlflow.start_span(name=name, span_type=span_type)


def artifact_references(tool, dimension=None):
    """Published artifacts each tool reads, recorded on the span for lineage."""
    axis = dimension or 'derived_race'
    return {
        'performance': ['model_comparison.json', 'model_selection.json'],
        'group_performance': [f'fairness_{axis}.csv', 'fairness_summary.csv'],
        'bias': ['bias_decomposition.json', f'bias_data_vs_model_{axis}.csv'],
        'capacity': ['interpretation.json'],
        'compliance': ['legal_compliance.json'],
        'definitions': ['fairness_glossary.csv'],
    }.get(tool, [])


def _trace_output(result):
    citations = []
    for evidence in result.get('evidence') or []:
        tool = evidence.get('tool') or {}
        name, dimension = tool.get('name'), tool.get('dimension')
        citations.append({
            'evidence_id': evidence.get('id'),
            'tool': name,
            'artifacts': evidence.get('artifacts') or artifact_references(name, dimension),
        })
    return {
        'status': result.get('status'),
        'answer': result.get('answer', ''),
        'citations': citations,
    }


def trace_agent_call(execute):
    """Trace a no-argument closure so the SDK cannot capture questions or raw evidence."""
    if os.getenv('HMDA_DISABLE_DOMINO_TRACING') == '1':
        return execute()
    try:
        add_tracing = _load_add_tracing()
    except Exception as exc:
        _note(f'domino.agents.tracing unavailable, running untraced: {type(exc).__name__}: {exc}')
        return execute()

    ensure_experiment()
    state = {}

    def traced_entry():
        state['started'] = True
        try:
            import mlflow
            span = mlflow.get_current_active_span()
            if span is not None:
                state['trace_id'] = span.trace_id
            run = mlflow.active_run()
            if run is not None:
                state['run_id'] = run.info.run_id
                state['experiment_id'] = run.info.experiment_id
        except Exception:
            pass
        notes = _CLIENT_NOTES.get()
        if notes:
            try:
                import mlflow
                mlflow.update_current_trace(tags={'hmda.agent_handoff': ' | '.join(notes)[:900]})
            except Exception:
                pass
        token = _TRACE_ACTIVE.set(True)
        try:
            result = execute()
            state['result'] = result
            return _trace_output(result)
        finally:
            _TRACE_ACTIVE.reset(token)

    try:
        traced = add_tracing(name='hmda_analyst_request', span_type='AGENT')(traced_entry)
        with _question_run():
            traced()
    except Exception as exc:
        _note(f'trace export failed: {type(exc).__name__}: {exc}')
        if 'result' in state:
            return state['result']
        if state.get('started'):
            raise
        return execute()
    result = state['result']
    # Carry the record's identifiers back with the answer. Without them an
    # answer on screen and its trace in Experiments are two unconnected things,
    # and a reviewer cannot get from one to the other, which is the point of
    # recording it at all.
    if isinstance(result, dict):
        for key in ('trace_id', 'run_id', 'experiment_id'):
            if state.get(key):
                result[key] = state[key]
    return result


def set_span_outputs(span, outputs):
    if span is None:
        return
    try:
        span.set_outputs(outputs)
    except Exception:
        pass


@contextmanager
def child_span(name, span_type, inputs):
    """Record safe metadata only; tracing/export failures never block tool work."""
    if not _TRACE_ACTIVE.get():
        yield None
        return
    try:
        manager = _start_span(name, span_type)
        span = manager.__enter__()
    except Exception:
        yield None
        return

    try:
        try:
            span.set_inputs(inputs)
        except Exception:
            pass
        yield span
    except BaseException as exc:
        set_span_outputs(span, {'status': 'error', 'error_type': type(exc).__name__})
        try:
            manager.__exit__(type(exc), exc, exc.__traceback__)
        except Exception:
            pass
        raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception:
            pass