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
"""
from datetime import timedelta

from flytekit import workflow
from flytekitplugins.domino.task import DominoJobConfig, DominoJobTask

STAGES = '/mnt/code/flows/stages'

# Training holds the cleaned splits, the SHAP sample and the Optuna study in one
# process, and the project default tier (small-k8s) is 4 GiB. Everything else is
# cheap, so only this node is given a larger tier.
TRAIN_HARDWARE_TIER = 'medium-k8s'


def stage_task(name, script, inputs, *, minutes=60, **overrides):
    """One Domino Job per node, running a stage adapter from flows/stages/.

    `use_latest=True` resolves the project's default hardware tier, Compute
    Environment and synced commit at registration time. Note what that means:
    the Job runs the *remote* repository state, not the working copy. Explicit
    `DominoJobConfig` fields survive that resolution; `DatasetSnapshots` does
    not, so Dataset mounts come from the project defaults (flows/README.md).
    """
    config = DominoJobConfig(Command=f"bash -c 'PYTHONPATH=/mnt/code python {STAGES}/{script}'",
                             **overrides)
    return DominoJobTask(name=name, domino_job_config=config,
                         inputs=inputs, outputs={'o0': str},
                         use_latest=True, retries=0,
                         timeout=timedelta(minutes=minutes))


preflight_task = stage_task(
    'Gate 1: Preflight (a failure here stops the flow)', 'preflight.py',
    inputs={'mode': str, 'data_dir': str}, minutes=30)

build_dataset_task = stage_task(
    'Stage 2: Build HMDA Dataset (raw + leakage-free splits)', 'build_dataset.py',
    inputs={'preflight': str, 'dataset_dir': str, 'archive': str},
    VolumeSizeGiB=20, minutes=60)

train_task = stage_task(
    'Stage 3: Train, tune, explain, audit, register', 'train_model.py',
    inputs={'dataset': str, 'trials': int, 'tuning_timeout': int, 'sampler': str,
            'tracking': str, 'register': bool},
    HardwareTierId=TRAIN_HARDWARE_TIER, VolumeSizeGiB=20, minutes=240)

promotion_gate_task = stage_task(
    'Gate 4: Promotion check (performance, fairness, provenance)', 'promotion_gate.py',
    inputs={'training': str, 'min_roc_auc': float, 'min_auc_pr': float,
            'min_denial_recall': float, 'min_adverse_impact_ratio': float}, minutes=20)


@workflow
def hmda_denial_pipeline(
    preflight_mode: str = 'all',
    data_dir: str = '',
    dataset_dir: str = '',
    archive: str = '',
    trials: int = 40,
    tuning_timeout: int = 1800,
    sampler: str = 'tpe',
    tracking: str = 'required',
    register: bool = True,
    # Floors sit below the current holdout run (ROC-AUC 0.7973, AUC-PR 0.5278,
    # denial recall 0.4296) so an ordinary rerun passes, but a materially
    # degraded model does not. They are inputs, not constants, so moving one is
    # a visible act recorded on the execution.
    min_roc_auc: float = 0.75,
    min_auc_pr: float = 0.45,
    min_denial_recall: float = 0.35,
    min_adverse_impact_ratio: float = 0.80,
) -> str:
    """Run the full v2 pipeline end to end and return the promotion decision.

    `preflight_mode='all'` runs the gate honestly. Any of `leakage`, `schema`,
    `class_balance`, `drift` or `serving` injects that fault, which fails node 1
    and leaves nodes 2-4 unscheduled - the demonstration that the gate is load
    bearing rather than decorative.
    """
    preflight = preflight_task(mode=preflight_mode, data_dir=data_dir)
    dataset = build_dataset_task(preflight=preflight, dataset_dir=dataset_dir, archive=archive)
    training = train_task(dataset=dataset, trials=trials, tuning_timeout=tuning_timeout,
                          sampler=sampler, tracking=tracking, register=register)
    return promotion_gate_task(training=training,
                               min_roc_auc=min_roc_auc, min_auc_pr=min_auc_pr,
                               min_denial_recall=min_denial_recall,
                               min_adverse_impact_ratio=min_adverse_impact_ratio)
