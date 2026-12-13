"""Domino managed MLflow: experiment runs, artifacts and Model Registry entries.

The v1 helper hard-coded the tracking proxy port (8768) it happened to see, which
fails on any deployment that injects a different one. This accepts whatever
Domino injects as long as it is a loopback HTTP proxy, and still refuses to fall
back to a local `mlruns` directory.
"""
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def tracking_uri():
    uri = os.getenv('MLFLOW_TRACKING_URI', '')
    parsed = urlsplit(uri)
    if (parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost'}
            or not parsed.port or parsed.username or parsed.password
            or parsed.path not in {'', '/'}):
        raise RuntimeError(
            'Expected a Domino-injected loopback MLFLOW_TRACKING_URI (for example '
            f'http://127.0.0.1:8763); got {uri!r}. Refusing to log to a local store.')
    if not os.getenv('DOMINO_PROJECT_ID'):
        raise RuntimeError('DOMINO_PROJECT_ID is not set; run this inside a Domino execution.')
    return uri


# A liveness probe has to use a route the server actually serves. On this
# deployment `experiments/search` and `registered-models/search` both answer 502
# while every other tracking and registry route is healthy, and MLflow's retry
# backoff turns that into a slow failure minutes into a Job. `get-by-name` for a
# name that cannot exist answers 404 - a real answer from a working service -
# so it is the cheaper and more reliable check.
PROBE_EXPERIMENT = '__hmda_liveness_probe__'


def client():
    import mlflow
    from mlflow import MlflowClient
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    handle = MlflowClient(tracking_uri=uri)
    try:
        handle.get_experiment_by_name(PROBE_EXPERIMENT)
    except Exception as error:
        raise RuntimeError(
            f'Domino managed MLflow at {uri} did not answer a get-by-name probe: '
            f'{type(error).__name__}: {error}. Check the tracking proxy before retrying; '
            'this run will not fall back to a local store.') from error
    return mlflow, handle, uri


def experiment_name(suffix='HMDA Denial Model v2'):
    """Experiment names must be unique across the whole Domino deployment."""
    project = os.getenv('DOMINO_PROJECT_NAME', 'HMDA')
    user = os.getenv('DOMINO_STARTING_USERNAME', os.getenv('DOMINO_USER_NAME', 'unknown'))
    return f'{suffix} - {project} - {user}'


def domino_tags(extra=None):
    tags = {
        'domino.project_id': os.getenv('DOMINO_PROJECT_ID', ''),
        'domino.project_name': os.getenv('DOMINO_PROJECT_NAME', ''),
        'domino.run_id': os.getenv('DOMINO_RUN_ID', ''),
        'domino.user': os.getenv('DOMINO_STARTING_USERNAME', ''),
        'hmda.pipeline_version': 'v2',
        'hmda.target': 'denied (action_taken == 3)',
    }
    tags.update(extra or {})
    return {k: str(v) for k, v in tags.items() if v != ''}


def flatten_metrics(prefix, payload):
    """MLflow metrics must be finite scalars; everything else is logged as an artifact."""
    import math
    out = {}
    for key, value in payload.items():
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)) and math.isfinite(value):
            out[f'{prefix}.{key}'] = float(value)
    return out


def log_json(mlflow, name, payload, directory=None):
    target = Path(directory or '/tmp') / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=str))
    mlflow.log_artifact(str(target))
    return target


def register_lightgbm(mlflow, pipeline_object, example, signature, registered_model_name,
                      artifact_path='model', description=None, tags=None, code_paths=None,
                      threshold=0.5, metadata=None):
    """Log the scorer and create a Model Registry version from it.

    Logged as a pyfunc rather than a bare sklearn model: a Domino Model API
    served from the registry calls `predict()`, and the sklearn flavour would
    answer a 0/1 class label while forcing callers to rebuild the feature
    engineering themselves. The pyfunc wrapper takes raw application fields and
    answers with the calibrated probability, the flag at the frozen threshold and
    the drivers. `code_paths` ships the `pipeline` package so the cleaning code
    travels with the model.
    """
    from pipeline.serving import HMDADenialScorer
    info = mlflow.pyfunc.log_model(
        name=artifact_path,
        python_model=HMDADenialScorer(pipeline_object, threshold, metadata),
        signature=signature,
        input_example=example,
        registered_model_name=registered_model_name,
        code_paths=code_paths if code_paths is not None else [str(ROOT / 'pipeline')],
        pip_requirements=['lightgbm==%s' % __import__('lightgbm').__version__,
                          'scikit-learn==%s' % __import__('sklearn').__version__,
                          'pandas==%s' % __import__('pandas').__version__,
                          'numpy==%s' % __import__('numpy').__version__,
                          'scipy==%s' % __import__('scipy').__version__,
                          'pyarrow==%s' % __import__('pyarrow').__version__],
    )
    from mlflow import MlflowClient
    handle = MlflowClient()
    if description:
        try:
            handle.update_registered_model(registered_model_name, description=description)
        except Exception as error:                     # description is cosmetic; never fail the run
            print(f'[tracking] could not set registered-model description: {error}')
    versions = handle.search_model_versions(f"name='{registered_model_name}'")
    latest = max(versions, key=lambda v: int(v.version)) if versions else None
    if latest is not None:
        if description:
            handle.update_model_version(registered_model_name, latest.version, description=description)
        for key, value in (tags or {}).items():
            handle.set_model_version_tag(registered_model_name, latest.version, key, str(value))
    return info, (latest.version if latest else None)
