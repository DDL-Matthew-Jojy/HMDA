"""Domino plumbing for the v2 pipeline: Dataset upload, Jobs, Model API.

    python scripts/domino_ops.py push-dataset            # files appear under Data -> Datasets
    python scripts/domino_ops.py run-job --command "..."  # start a Job
    python scripts/domino_ops.py demo-failed-job          # start the deliberate failure demo
    python scripts/domino_ops.py publish-endpoint         # publish model.py:predict as a Model API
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

    uploaded = []
    for child in sorted(source.iterdir()):
        relative = child.name if child.is_dir() else ''
        print(f'[domino] uploading {child} -> {args.dataset}/{relative or child.name}', flush=True)
        handle.datasets_upload_files(target, str(child), file_upload_setting='Overwrite',
                                     target_relative_path=relative or None)
        uploaded.append(str(child))
    print(json.dumps({'dataset': args.dataset, 'dataset_id': target, 'uploaded': uploaded}, indent=2))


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
    args.command = f'python jobs/preflight_check.py --mode {args.fault}'
    args.title = f'HMDA preflight — deliberate {args.fault} failure (demo)'
    return run_job(args)


def publish_endpoint(args):
    handle = client()
    environment = args.environment_id or handle.get_default_environment()['id']
    result = handle.model_publish(file='model.py', function='predict',
                                  environment_id=environment, name=args.name,
                                  description=args.description)
    print(json.dumps(result, indent=2))
    return result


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

    job = sub.add_parser('run-job', help='Start a Domino Job')
    job.add_argument('--command', required=True)
    job.add_argument('--title', default='HMDA job')
    job.add_argument('--hardware-tier', default=None)
    job.add_argument('--branch', default=None)
    job.add_argument('--wait', action='store_true')
    job.set_defaults(handler=run_job)

    fail = sub.add_parser('demo-failed-job', help='Start the deliberate preflight failure')
    fail.add_argument('--fault', choices=['leakage', 'schema', 'class_balance', 'drift'], default='leakage')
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
    endpoint.set_defaults(handler=publish_endpoint)

    state = sub.add_parser('status', help='Show jobs, registered models and model APIs')
    state.set_defaults(handler=status)
    return p


if __name__ == '__main__':
    arguments = parser().parse_args()
    arguments.handler(arguments)
