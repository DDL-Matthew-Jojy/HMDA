"""HMDA v2 as a Domino Flow: preflight -> build dataset -> train -> promotion gate.

Requires `flytekit` plus `flytekitplugins-dominojob` in the Compute Environment
and a Flows-enabled Domino deployment (the control plane is reached through
`~/.flyte/config.yaml`, which Domino symlinks to `/domino/workflows/config.yaml`).
Both packages are present in this project's environment; see flows/README.md for
the register-and-run commands and for the node-to-Job mapping.

Why this exists
---------------
Jobs 8, 11 and 13 already ran these three steps by hand, in the right order,
reading each other's output. That ordering lived in a human's head. The Flow
makes it a typed DAG:

* each node is the *same command* the standalone Job ran - no second pipeline;
* each node consumes the previous node's JSON payload, so the dependency is a
  real data dependency rather than a convention;
* a failed preflight stops the DAG before any training compute is spent, and the
  Flyte console marks exactly which node failed;
* the final node turns "is this model promotable" into a recorded, evidence-
  backed decision instead of a conversation.

Failure semantics
-----------------
`retries=0` everywhere, deliberately. These nodes are gates; a leakage failure or
a four-fifths failure is a true finding, and retrying it would only hide it. The
one thing worth retrying - a flaky infrastructure error - is also the one thing
that should be visible, so it is surfaced rather than papered over.

Why the hand-off is a FlyteFile and not a str
---------------------------------------------
flytecopilot - the sidecar that turns `/workflow/outputs/<var>` into a Flyte
literal - caps a *primitive* output at 1024 bytes:

    const maxPrimitiveSize = 1024
    if info.Size() > maxPrimitiveSize {
        return nil, fmt.Errorf("maximum allowed filesize is [%d], but found [%d]", ...)
    }
                    -- dominodatalab/flyte, flytecopilot/data/upload.go

Nothing in the SDK mentions that ceiling, and nothing checks it at registration
time. A node whose payload is bigger runs to completion, writes its output and
exits 0; the sidecar then exits 1 and the execution fails with "Workflow output
contract not satisfied: sidecar uploader exited with code 1" - a message that
names neither the variable nor the size. That is exactly what node n2 did: a
4,793-byte training payload against a 1,024-byte ceiling. n0 (527 bytes) and n1
(881 bytes) passed only by being small, and n1 had 143 bytes of headroom left.

Declaring the payload as a `FlyteFile` routes it through the uploader's blob
path instead, which streams the file and has no size limit. The stage adapters
are unchanged by this: with no `PathConfig`, flytecopilot reads and writes blobs
at the same `/workflow/{outputs,inputs}/<variable>` paths it uses for
primitives, so a stage still just writes `o0` and reads its upstream input by
name.
"""
import os
from datetime import timedelta

from flytekit import workflow
from flytekit.types.file import FlyteFile
from flytekitplugins.domino.task import (DatasetSnapshot, DominoJobConfig, DominoJobTask,
                                         EnvironmentRevisionSpecification, EnvironmentRevisionType,
                                         GitRef)

STAGES = '/mnt/code/flows/stages'

# `use_latest=True` otherwise resolves the project's *default* branch, which is
# `main` - and main predates the v2 pipeline, so every node would silently run
# the wrong code. The branch is read at registration time (a DominoJobConfig is
# built when this module is imported, not per execution), so it is an
# environment variable rather than a workflow input.
FLOW_GIT_BRANCH = os.getenv('HMDA_FLOW_BRANCH', 'hmda-v2-pipeline')

# Domino's job-default resolution returns `DatasetSnapshots=[]`, so a node gets
# no Dataset mount at all and `/mnt/data/<name>` does not exist inside it. The
# first run of this Flow failed on exactly that: the preflight gate reported
# `No HMDA parquet cohort found` and listed every path it had looked in. The
# mount has to be named explicitly, per node.
HMDA_DATASET = os.getenv('HMDA_DATASET_NAME', 'HMDA-Loan-Analysis')


def _dataset_mounts():
    """Resolve the project Dataset to the (id, version) the resolver demands.

    `DatasetSnapshot(Name=...)` alone is rejected - the API wants a string
    `datasetId` and a numeric `snapshotVersion`. Version 0 is the read-write
    snapshot, which is what the Jobs mount and what the dataset-build stage
    needs to write into. The id is looked up by name so nothing environment-
    specific is hard-coded; `HMDA_DATASET_ID` short-circuits the lookup for an
    offline registration.
    """
    import requests
    host = os.environ.get('DOMINO_API_HOST', os.environ.get('DOMINO_URL', '')).rstrip('/')
    auth = {'X-Domino-Api-Key': os.environ['DOMINO_USER_API_KEY']}
    project = os.environ['DOMINO_PROJECT_ID']

    dataset_id = os.getenv('HMDA_DATASET_ID')
    snapshot_ids = None
    if not dataset_id:
        response = requests.get(f'{host}/v4/datasetrw/datasets-v2',
                                params={'projectIdsToInclude': project}, headers=auth, timeout=60)
        response.raise_for_status()
        matches = [d['datasetRwDto'] for d in response.json()
                   if d['datasetRwDto']['name'] == HMDA_DATASET]
        if not matches:
            raise RuntimeError(f'Dataset {HMDA_DATASET!r} not found in project {project}; '
                               'set HMDA_DATASET_NAME or HMDA_DATASET_ID before registering.')
        dataset_id, snapshot_ids = matches[0]['id'], matches[0].get('snapshotIds') or []

    version = os.getenv('HMDA_DATASET_VERSION')
    if version is None:
        version = _latest_readonly_version(host, auth, dataset_id, snapshot_ids)
    return [DatasetSnapshot(Id=dataset_id, Version=int(version))]


def _latest_readonly_version(host, auth, dataset_id, snapshot_ids):
    """Highest Active read-only snapshot. Version 0 is deliberately excluded.

    Version 0 is the mutable read-write snapshot, and Domino rejects it for a
    Flow node outright - "Dataset snapshot version must be greater than 0". That
    is the right rule: a Flow execution is supposed to be reproducible, so it
    pins to immutable bytes. Publishing a new Dataset version stays a separate,
    deliberate act (jobs/build_hmda_dataset.py as a standalone Job), which is why
    the build node inside this Flow writes to the run's artifacts instead.
    """
    import requests
    if snapshot_ids is None:
        response = requests.get(f'{host}/v4/datasetrw/datasets/{dataset_id}', headers=auth, timeout=60)
        response.raise_for_status()
        snapshot_ids = response.json().get('snapshotIds') or []
    versions = []
    for snapshot_id in snapshot_ids:
        response = requests.get(f'{host}/v4/datasetrw/snapshot/{snapshot_id}', headers=auth, timeout=60)
        if not response.ok:
            continue
        payload = response.json()
        snapshot = payload.get('snapshot', payload)
        if snapshot.get('lifecycleStatus') == 'Active' and not snapshot.get('isReadWrite') \
                and int(snapshot.get('version', 0)) > 0:
            versions.append(int(snapshot['version']))
    if not versions:
        raise RuntimeError(
            f'Dataset {HMDA_DATASET!r} has no Active read-only snapshot. Create one in '
            'Data -> Datasets -> Create Snapshot (or POST /v4/datasetrw/snapshot) before '
            'registering the Flow; a Flow node cannot mount the read-write snapshot.')
    return max(versions)


DATASET_MOUNTS = _dataset_mounts()

# The project default environment is the Domino Standard Environment, which does
# not carry optuna, shap or statsmodels. A standalone Job can prefix its command
# with `pip install`; a Flow node runs a fixed command and cannot, so node 3
# failed with `PackageNotFoundError: No package metadata was found for optuna`.
# Installing at run time would undermine the reproducibility the Flow exists for,
# so the nodes pin a built environment instead - see requirements-v2.txt.
HMDA_ENVIRONMENT = os.getenv('HMDA_FLOW_ENVIRONMENT', 'HMDA v2 pipeline')


def _environment():
    """Resolve (environment id, revision id) for the pinned Compute Environment."""
    environment_id = os.getenv('HMDA_FLOW_ENVIRONMENT_ID')
    revision_id = os.getenv('HMDA_FLOW_ENVIRONMENT_REVISION_ID')
    if environment_id and revision_id:
        return environment_id, revision_id

    import requests
    host = os.environ.get('DOMINO_API_HOST', os.environ.get('DOMINO_URL', '')).rstrip('/')
    response = requests.get(f'{host}/v4/environments/self',
                            headers={'X-Domino-Api-Key': os.environ['DOMINO_USER_API_KEY']},
                            timeout=60)
    response.raise_for_status()
    for environment in response.json():
        if HMDA_ENVIRONMENT.lower() in (environment.get('name') or '').lower():
            revision = environment.get('latestRevision') or {}
            if revision.get('status') == 'Succeeded':
                return environment['id'], revision['id']
    raise RuntimeError(
        f'No successfully built Compute Environment matching {HMDA_ENVIRONMENT!r}. Build one from '
        'requirements-v2.txt, or set HMDA_FLOW_ENVIRONMENT_ID and '
        'HMDA_FLOW_ENVIRONMENT_REVISION_ID to pin an existing revision.')


ENVIRONMENT_ID, ENVIRONMENT_REVISION_ID = _environment()

# Training holds the cleaned splits, the SHAP sample and the Optuna study in one
# process, and the project default tier (small-k8s) is 4 GiB. Everything else is
# cheap, so only this node is given a larger tier.
TRAIN_HARDWARE_TIER = 'medium-k8s'


def stage_task(name, script, inputs, *, minutes=60, **overrides):
    """One Domino Job per node, running a stage adapter from flows/stages/.

    `use_latest=True` resolves the project's default hardware tier, Compute
    Environment and synced commit at registration time. Note what that means:
    the Job runs the *remote* repository state, not the working copy, so the
    branch and the Dataset mount are both named explicitly above rather than
    inherited - the resolver supplies neither.
    """
    config = DominoJobConfig(Command=f"bash -c 'PYTHONPATH=/mnt/code python {STAGES}/{script}'",
                             MainRepoGitRef=GitRef(Type='branches', Value=FLOW_GIT_BRANCH),
                             DatasetSnapshots=list(DATASET_MOUNTS),
                             EnvironmentId=ENVIRONMENT_ID,
                             EnvironmentRevisionSpec=EnvironmentRevisionSpecification(
                                 EnvironmentRevisionType=EnvironmentRevisionType.SomeRevision,
                                 EnvironmentRevisionId=ENVIRONMENT_REVISION_ID),
                             **overrides)
    return DominoJobTask(name=name, domino_job_config=config,
                         inputs=inputs, outputs={'o0': FlyteFile},
                         use_latest=True, retries=0,
                         timeout=timedelta(minutes=minutes))


preflight_task = stage_task(
    'Gate 1: Preflight (a failure here stops the flow)', 'preflight.py',
    inputs={'mode': str, 'data_dir': str}, minutes=30)

# Only the upstream *payloads* are FlyteFile. The scalar inputs stay primitives:
# the 1024-byte ceiling applies to the uploader, not the downloader, so reading a
# primitive input is never size constrained, and keeping `trials` an int keeps the
# launch form and `pyflyte run --trials 3` honest about its type.
build_dataset_task = stage_task(
    'Stage 2: Build HMDA Dataset (raw + leakage-free splits)', 'build_dataset.py',
    inputs={'preflight': FlyteFile, 'dataset_dir': str, 'archive': str},
    VolumeSizeGiB=20, minutes=60)

train_task = stage_task(
    'Stage 3: Train, tune, explain, audit, register', 'train_model.py',
    inputs={'dataset': FlyteFile, 'trials': int, 'tuning_timeout': int, 'sampler': str,
            'tracking': str, 'register_model': bool},
    HardwareTierId=TRAIN_HARDWARE_TIER, VolumeSizeGiB=20, minutes=240)

promotion_gate_task = stage_task(
    'Gate 4: Promotion check (performance, fairness, provenance)', 'promotion_gate.py',
    inputs={'training': FlyteFile, 'min_roc_auc': float, 'min_auc_pr': float,
            'min_denial_recall': float, 'min_adverse_impact_ratio': float}, minutes=20)


@workflow
def hmda_denial_pipeline(
    preflight_mode: str = 'all',
    data_dir: str = '',
    # The Dataset mounts read-only here (see `_latest_readonly_version`), so the
    # build node writes the cleaned splits into the run's own artifacts. The Flow
    # consumes a versioned Dataset; it does not publish one.
    dataset_dir: str = '/mnt/artifacts/hmda-flow-dataset',
    archive: str = '',
    trials: int = 40,
    tuning_timeout: int = 1800,
    sampler: str = 'tpe',
    tracking: str = 'required',
    # Named `register_model`, not `register`: `pyflyte run` has its own
    # `--register` option, and a workflow input of the same name is silently
    # swallowed by the CLI parser.
    register_model: bool = True,
    # Floors sit below the current holdout run (ROC-AUC 0.7973, AUC-PR 0.5278,
    # denial recall 0.4296) so an ordinary rerun passes, but a materially
    # degraded model does not. They are inputs, not constants, so moving one is
    # a visible act recorded on the execution.
    min_roc_auc: float = 0.75,
    min_auc_pr: float = 0.45,
    min_denial_recall: float = 0.35,
    min_adverse_impact_ratio: float = 0.80,
) -> FlyteFile:
    """Run the full v2 pipeline end to end and return the promotion decision.

    The return is the gate's JSON payload as a file, for the same reason every
    inter-node hand-off is one: a `str` output is capped at 1024 bytes by the
    sidecar uploader (see the module docstring). The human-readable verdict is
    in the node's log and in the decision record the gate writes to
    `/mnt/artifacts/hmda-promotion/`.

    `preflight_mode='all'` runs the gate honestly. Any of `leakage`, `schema`,
    `class_balance`, `drift` or `serving` injects that fault, which fails node 1
    and leaves nodes 2-4 unscheduled - the demonstration that the gate is load
    bearing rather than decorative.
    """
    preflight = preflight_task(mode=preflight_mode, data_dir=data_dir)
    dataset = build_dataset_task(preflight=preflight, dataset_dir=dataset_dir, archive=archive)
    training = train_task(dataset=dataset, trials=trials, tuning_timeout=tuning_timeout,
                          sampler=sampler, tracking=tracking, register_model=register_model)
    return promotion_gate_task(training=training,
                               min_roc_auc=min_roc_auc, min_auc_pr=min_auc_pr,
                               min_denial_recall=min_denial_recall,
                               min_adverse_impact_ratio=min_adverse_impact_ratio)
