"""Domino plumbing for the v2 pipeline: Dataset upload, Jobs, Model API.

    python scripts/domino_ops.py push-dataset            # files appear under Data -> Datasets
    python scripts/domino_ops.py run-job --command "..."  # start a Job
    python scripts/domino_ops.py demo-failed-job          # start the deliberate failure demo
    python scripts/domino_ops.py push-code                # bridge: ship code via the Dataset
    python scripts/domino_ops.py publish-endpoint --registered-model-version 3
    python scripts/domino_ops.py endpoint-status          # Model API build/deploy state
    python scripts/domino_ops.py status                   # jobs, registered models, endpoints

Uses the API key Domino injects into the execution; no credentials are stored.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DATASET = os.getenv('HMDA_DATASET_NAME', 'HMDA-Loan-Analysis')
DEFAULT_MODEL_API = os.getenv('HMDA_MODEL_API_NAME', 'hmda-denial-lightgbm')
DEFAULT_AGENT_API = os.getenv('HMDA_AGENT_API_NAME', 'hmda-analyst-agent')


def client():
    from domino import Domino
    owner = os.environ['DOMINO_PROJECT_OWNER']
    project = os.environ['DOMINO_PROJECT_NAME']
    return Domino(f'{owner}/{project}', api_key=os.environ['DOMINO_USER_API_KEY'],
                  host=os.environ.get('DOMINO_API_HOST', os.environ.get('DOMINO_URL')))


def api(path, method='GET', payload=None):
    """Thin wrapper over the Domino public API for routes the SDK does not cover."""
    import requests
    host = os.environ.get('DOMINO_API_HOST', os.environ['DOMINO_URL']).rstrip('/')
    response = requests.request(method, f'{host}{path}', timeout=120,
                                headers={'X-Domino-Api-Key': os.environ['DOMINO_USER_API_KEY'],
                                         'Content-Type': 'application/json'},
                                json=payload)
    response.raise_for_status()
    return response.json() if response.content else {}


def dataset_id(handle, name=DEFAULT_DATASET):
    project = os.environ['DOMINO_PROJECT_ID']
    for entry in handle.datasets_list():
        if entry['datasetName'] == name and entry['projectId'] == project:
            return entry['datasetId']
    raise SystemExit(f'Dataset {name!r} not found in this project. Create it under Data -> Datasets.')


# ---------------------------------------------------------------------------
def push_dataset(args):
    """Upload the staged raw cohort and cleaned splits into the project Dataset.

    Used when the Dataset is not mounted in the current execution. When it *is*
    mounted, `python jobs/build_hmda_dataset.py` writes straight to the mount and
    this step is unnecessary.
    """
    handle = client()
    target = dataset_id(handle, args.dataset)
    source = Path(args.source)
    if not source.is_dir():
        raise SystemExit(f'{source} does not exist. Run jobs/build_hmda_dataset.py --dataset-dir {source} first.')

    # The SDK derives `resumableRelativePath` from the process working directory.
    # Uploading an absolute path from elsewhere produces a `../..`-prefixed path
    # that the server rejects with HTTP 400, so run from the source directory.
    previous = os.getcwd()
    uploaded = []
    try:
        os.chdir(source)
        for child in sorted(Path('.').iterdir()):
            # No `target_relative_path`: the SDK already derives the destination from
            # the cwd-relative path, and passing both makes the server reject the
            # session with "destination directory does not exist".
            print(f'[domino] uploading {child} -> {args.dataset}/{child}', flush=True)
            handle.datasets_upload_files(target, str(child), file_upload_setting='Overwrite')
            uploaded.append(str(child))
    finally:
        os.chdir(previous)
    print(json.dumps({'dataset': args.dataset, 'dataset_id': target, 'uploaded': uploaded}, indent=2))


CODE_PATHS = ['pipeline', 'jobs', 'scripts', 'flows', 'model.py', 'requirements-v2.txt']
DATASET_CODE_DIR = '/mnt/data/{dataset}/code'


def push_code(args):
    """Ship the pipeline source to the Dataset so Jobs can run it without Git.

    Jobs in a Git-based project run the code at a pushed commit. When the
    project's Git credential is read-only - which is the case whenever Domino
    provisions a fine-grained PAT without `Contents: Read and write` - nothing
    can be pushed, and the Jobs would run stale code without saying so.

    This copies the packages into the project Dataset instead, so a Job can run
    them with `PYTHONPATH=/mnt/data/<dataset>/code`. It is a bridge, not the
    destination: once the credential can push, run the Jobs against the branch
    and drop the PYTHONPATH prefix.
    """
    import shutil
    import tempfile

    handle = client()
    target = dataset_id(handle, args.dataset)
    staging = Path(tempfile.mkdtemp(prefix='hmda-code-')) / 'code'
    staging.mkdir(parents=True)
    for name in CODE_PATHS:
        source = ROOT / name
        if not source.exists():
            continue
        if source.is_dir():
            shutil.copytree(source, staging / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        else:
            shutil.copyfile(source, staging / name)
    previous = os.getcwd()
    try:
        os.chdir(staging.parent)
        print(f'[domino] uploading code -> {args.dataset}/code', flush=True)
        handle.datasets_upload_files(target, 'code', file_upload_setting='Overwrite')
    finally:
        os.chdir(previous)
    prefix = DATASET_CODE_DIR.format(dataset=args.dataset)
    print(json.dumps({'dataset': args.dataset, 'code_dir': prefix,
                      'run_jobs_with': f'PYTHONPATH={prefix} python {prefix}/<script>'}, indent=2))


def run_job(args):
    handle = client()
    job = handle.job_start(command=args.command, title=args.title,
                           hardware_tier_name=args.hardware_tier,
                           **({'branch': args.branch} if args.branch else {}))
    job_id = job.get('id') or job.get('runId')
    print(json.dumps({'job_id': job_id, 'command': args.command, 'title': args.title}, indent=2))
    if args.wait:
        print('[domino] waiting for completion...', flush=True)
        while True:
            status = handle.job_status(job_id)
            if not status.get('isRunning', True):
                print(json.dumps(status, indent=2))
                break
            time.sleep(10)
    return job_id


def demo_failed_job(args):
    prefix = f'PYTHONPATH={DATASET_CODE_DIR.format(dataset=args.dataset)} ' if args.from_dataset else ''
    script = (f'{DATASET_CODE_DIR.format(dataset=args.dataset)}/jobs/preflight_check.py'
              if args.from_dataset else 'jobs/preflight_check.py')
    args.command = f'{prefix}python {script} --mode {args.fault}'
    args.title = f'HMDA preflight — deliberate {args.fault} failure (demo)'
    return run_job(args)


def publish_endpoint(args):
    """Publish a Model API, either from the Model Registry or from `model.py`.

    `POST /v1/models` accepts *either* `file` + `function` *or*
    `registeredModelName` + `registeredModelVersion`. The registry route is the
    default because it needs nothing in Git: the MLflow model already carries the
    fitted pipeline and, via `code_paths`, the `pipeline` package itself. Use
    `--from-file` once `model.py` is on the branch the project builds from - that
    route gives the richer response envelope (approval probability, the frozen
    threshold, per-request top factors) that the registry's generic scoring
    interface does not.
    """
    if args.from_file:
        handle = client()
        environment = args.environment_id or handle.get_default_environment()['id']
        result = handle.model_publish(file='model.py', function='predict',
                                      environment_id=environment, name=args.name,
                                      description=args.description)
    else:
        payload = {'projectId': os.environ['DOMINO_PROJECT_ID'], 'name': args.name,
                   'description': args.description,
                   'registeredModelName': args.registered_model_name,
                   'registeredModelVersion': args.registered_model_version}
        if args.environment_id:
            payload['environmentId'] = args.environment_id
        result = api('/v1/models', method='POST', payload=payload)
    print(json.dumps(result, indent=2))
    return result


def publish_agent(args):
    """Publish the registered analyst agent as a Model API, its own deployment.

    The registry route, not the file route. A Model API cannot mount the Domino
    Dataset, so the agent's evidence travels with the registered version as
    MLflow artifacts (`scripts/register_agent.py`) rather than as a second copy
    of published evidence committed to Git.
    """
    project = os.environ['DOMINO_PROJECT_ID']
    payload = {'projectId': project, 'name': args.name,
               'description': args.description,
               'registeredModelName': args.registered_model_name,
               'registeredModelVersion': args.registered_model_version}
    if args.environment_id:
        payload['environmentId'] = args.environment_id
    # POST /v1/models always creates a *new* Model API, so publishing twice under
    # one name leaves two deployments side by side in the Deployments tab with
    # nothing to tell them apart. Add a version to the existing one instead.
    existing = [m for m in api(f'/v4/modelManager/getModels?projectId={project}')
                if m.get('name') == args.name]
    if existing:
        model_id = existing[0]['id']
        result = api(f'/v1/models/{model_id}/versions', method='POST', payload=payload)
        print(f'Added a version to existing Model API {model_id} ({args.name}).')
    else:
        result = api('/v1/models', method='POST', payload=payload)
    print(json.dumps(result, indent=2))
    return result


def endpoint_status(args):
    """Model APIs in this project, with build/deploy state."""
    project = os.environ['DOMINO_PROJECT_ID']
    models = api(f'/v4/modelManager/getModels?projectId={project}')
    print(json.dumps([{'name': m['name'], 'id': m['id'],
                       'active_version': m.get('activeVersionNumber'),
                       'status': m.get('activeVersionStatus')} for m in models], indent=2))
    return models


def status(args):
    handle = client()
    project = os.environ['DOMINO_PROJECT_ID']
    out = {}
    try:
        out['jobs'] = [{'number': j.get('number'), 'title': j.get('title'),
                        'status': j.get('statuses', {}).get('executionStatus'),
                        'command': j.get('command')}
                       for j in handle.jobs_list(project).get('jobs', [])[:15]]
    except Exception as error:
        out['jobs'] = f'unavailable: {error}'
    try:
        out['registered_models'] = api(f'/api/registeredmodels/v1?projectId={project}').get('items', [])
    except Exception as error:
        out['registered_models'] = f'unavailable: {error}'
    try:
        out['model_apis'] = [{'name': m.get('name'), 'id': m.get('id'),
                              'status': m.get('status') or m.get('activeVersionStatus')}
                             for m in handle.models_list().get('data', [])
                             if m.get('projectId') == project]
    except Exception as error:
        out['model_apis'] = f'unavailable: {error}'
    print(json.dumps(out, indent=2, default=str))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='action', required=True)

    push = sub.add_parser('push-dataset', help='Upload staged files into the project Dataset')
    push.add_argument('--dataset', default=DEFAULT_DATASET)
    push.add_argument('--source', default='/mnt/artifacts/hmda-dataset-staging')
    push.set_defaults(handler=push_dataset)

    code = sub.add_parser('push-code', help='Ship the pipeline source to the Dataset (read-only-Git bridge)')
    code.add_argument('--dataset', default=DEFAULT_DATASET)
    code.set_defaults(handler=push_code)

    job = sub.add_parser('run-job', help='Start a Domino Job')
    job.add_argument('--command', required=True)
    job.add_argument('--title', default='HMDA job')
    job.add_argument('--hardware-tier', default=None)
    job.add_argument('--branch', default=None)
    job.add_argument('--wait', action='store_true')
    job.set_defaults(handler=run_job)

    fail = sub.add_parser('demo-failed-job', help='Start the deliberate preflight failure')
    fail.add_argument('--fault', choices=['leakage', 'schema', 'class_balance', 'drift'], default='leakage')
    fail.add_argument('--from-dataset', action='store_true',
                      help='Run the Dataset copy of the code (see push-code) instead of the Git checkout')
    fail.add_argument('--dataset', default=DEFAULT_DATASET)
    fail.add_argument('--hardware-tier', default=None)
    fail.add_argument('--branch', default=None)
    fail.add_argument('--wait', action='store_true')
    fail.set_defaults(handler=demo_failed_job)

    endpoint = sub.add_parser('publish-endpoint', help='Publish model.py:predict as a Model API')
    endpoint.add_argument('--name', default=DEFAULT_MODEL_API)
    endpoint.add_argument('--description',
                          default='HMDA denial-risk classifier (LightGBM, Optuna-tuned). '
                                  'Historical fair-lending research only; not underwriting.')
    endpoint.add_argument('--environment-id', default=None)
    endpoint.add_argument('--registered-model-name', default='hmda-denial-lightgbm')
    endpoint.add_argument('--registered-model-version', type=int, default=None,
                          help='Registry version to serve; required unless --from-file')
    endpoint.add_argument('--from-file', action='store_true',
                          help='Publish model.py:predict instead of a registry version '
                               '(requires the file on the branch the project builds from)')
    endpoint.set_defaults(handler=publish_endpoint)

    agent_api = sub.add_parser('publish-agent', help='Publish agent.py:analyst as a Model API')
    agent_api.add_argument('--name', default=DEFAULT_AGENT_API)
    agent_api.add_argument('--description',
                           default='HMDA analyst agent: a bounded read-only tool loop over the '
                                   'published 2025 holdout evidence, answering with cited '
                                   'artifacts. Aggregate research only; scores no applicant.')
    agent_api.add_argument('--environment-id', default=None)
    agent_api.add_argument('--registered-model-name', default='hmda-analyst-agent')
    agent_api.add_argument('--registered-model-version', type=int, required=True,
                           help='Registry version to serve; register with scripts/register_agent.py')
    agent_api.set_defaults(handler=publish_agent)

    endpoint_state = sub.add_parser('endpoint-status', help='Show Model API build/deploy state')
    endpoint_state.set_defaults(handler=endpoint_status)

    state = sub.add_parser('status', help='Show jobs, registered models and model APIs')
    state.set_defaults(handler=status)
    return p


if __name__ == '__main__':
    arguments = parser().parse_args()
    arguments.handler(arguments)
