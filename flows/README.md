# Domino Flows: the HMDA v2 pipeline as one DAG

Jobs 8, 11 and 13 already ran these steps in the right order, each reading the
previous one's output. That ordering lived in a person's head and in
`docs/FAILED_JOBS.md`. This Flow makes it a typed, executable DAG.

**It is the same pipeline, not a second one.** Every node shells out to the exact
command the standalone Job ran. If the Flow and the Jobs ever disagree, it is a
bug in one thin adapter under `flows/stages/`, not two diverging pipelines.

```
┌──────────────────────────────────────┐
│ n0  Gate 1: Preflight                │  jobs/preflight_check.py --mode all
│     schema · leakage · balance ·     │  ✗ failure here stops the DAG
│     drift · serving                  │     before any training compute
└──────────────┬───────────────────────┘
               │ {status, data_dir, rows, checks[]}
┌──────────────▼───────────────────────┐
│ n1  Stage 2: Build Dataset           │  jobs/build_hmda_dataset.py
│     raw/ + leakage-free clean/       │
└──────────────┬───────────────────────┘
               │ {dataset_dir, raw_dir, clean{rows,sha256,denial_rate}}
┌──────────────▼───────────────────────┐
│ n2  Stage 3: Train                   │  python -m pipeline.train
│     tune · explain · audit · register│  (medium-k8s, 20 GiB)
└──────────────┬───────────────────────┘
               │ {holdout metrics, paired bootstrap, fairness, contract, registry version}
┌──────────────▼───────────────────────┐
│ n3  Gate 4: Promotion check          │  flows/stages/promotion_gate.py
│     leakage · lift · floors ·        │  advisory decision record
│     four-fifths · provenance         │
└──────────────────────────────────────┘
```

## Requirements

| Requirement | Status in this project |
|---|---|
| `flytekit` | installed, 1.15.5 |
| `flytekitplugins-dominojob` | installed, 0.18.10 |
| Flows-enabled deployment | yes — `~/.flyte/config.yaml` → `/domino/workflows/config.yaml`, admin `dns:///127.0.0.1:8764`, console `<deployment>/flows` |

If you move this project to a Compute Environment without those two packages,
`flows/hmda_pipeline.py` will not import. The four stage scripts under
`flows/stages/` have no flytekit dependency at all — they are ordinary Python
that reads `/workflow/inputs` and writes `/workflow/outputs/o0` — so they can be
rehearsed without Flows (see [Rehearsing a node](#rehearsing-a-node-without-flows)).

## Register and run

Flow nodes execute against the **remote** repository state, not your working
copy. Commit and push first, or the nodes run older code.

```bash
# 1. push the branch the Flow should run (now possible; see the resolved note below)
git add -A && git commit -m "..." && git push

# 2. point the nodes at the branch to run (defaults to hmda-v2-pipeline;
#    without this the Domino default branch `main` is resolved, which predates v2)
export HMDA_FLOW_BRANCH=hmda-v2-pipeline

# 3. run the honest pipeline
PYTHONPATH=/mnt/code pyflyte run --remote \
    flows/hmda_pipeline.py hmda_denial_pipeline \
    --trials 40 --tuning_timeout 1800 --tracking required --register_model

# 4. demonstrate the gate stopping the DAG: node n0 fails, n1-n3 never schedule
PYTHONPATH=/mnt/code pyflyte run --remote \
    flows/hmda_pipeline.py hmda_denial_pipeline \
    --preflight_mode leakage

# 5. a fast end-to-end shakeout (minutes, no registry write)
PYTHONPATH=/mnt/code pyflyte run --remote \
    flows/hmda_pipeline.py hmda_denial_pipeline \
    --trials 3 --tuning_timeout 120 --tracking off --no_register_model
```

Two CLI gotchas, both found the hard way. The workflow input is
`register_model`, not `register`, because `pyflyte run` has its own `--register`
option and silently swallows a workflow input of the same name. And the boolean
off-switch is `--no_register_model` with an underscore: click derives it from the
parameter name, so the hyphenated `--no-register_model` is rejected.

`pyflyte run --remote` registers and launches in one step and prints an
execution name. Open it in the Flows console, or poll it:

```python
from flytekit.remote import FlyteRemote
from flytekit.configuration import Config

PHASES = {0: 'UNDEFINED', 1: 'QUEUED', 2: 'RUNNING', 3: 'SUCCEEDING', 4: 'SUCCEEDED',
          5: 'FAILING', 6: 'FAILED', 7: 'ABORTED', 8: 'TIMED_OUT'}
remote = FlyteRemote(config=Config.auto(), default_project='<DOMINO_PROJECT_ID>',
                     default_domain='development')
execution = remote.fetch_execution(name='<execution-name>')
remote.sync(execution, sync_nodes=True)
print(PHASES[execution.closure.phase])
for node_id, node in sorted(execution.node_executions.items()):
    print(node_id, PHASES[node.closure.phase])          # n0 FAILED, n1-n3 never appear
```

To read the failing node's traceback:

```python
for node_id, node in execution.node_executions.items():
    if PHASES[node.closure.phase] in {'FAILED', 'FAILING'}:
        for te in (node.task_executions or []):
            error = remote.client.get_task_execution(te.id).closure.error
            if error:
                print(f'=== {node_id} ===\n{error.message}')
```

## Flow node ↔ standalone Job

This is the mapping a reviewer should check: Flows is an orchestration upgrade
over the Jobs we already ran, not a different pipeline.

| Flow node | Stage adapter | Command it runs | Equivalent standalone Job |
|---|---|---|---|
| `n0` Gate 1: Preflight | `flows/stages/preflight.py` | `python jobs/preflight_check.py --mode <mode> [--data-dir ...]` | **Job #8** (`--mode all`, Succeeded) and **Job #9** (`--mode leakage`, Failed) |
| `n1` Stage 2: Build Dataset | `flows/stages/build_dataset.py` | `python jobs/build_hmda_dataset.py [--source ...] [--dataset-dir ...]` | **Job #11** (Succeeded, after #7 exposed the `SameFileError`) |
| `n2` Stage 3: Train | `flows/stages/train_model.py` | `python -m pipeline.train --data-dir ... --trials ... --tracking required --register` | **Job #13** (Succeeded, registered `hmda-denial-lightgbm` v4) |
| `n3` Gate 4: Promotion check | `flows/stages/promotion_gate.py` | the gate itself — see below | *no standalone equivalent*; this check previously happened by a human reading `reports/` |

Launch the standalone versions with
`python scripts/domino_ops.py demo-failed-job --fault leakage` and the commands
in `docs/FAILED_JOBS.md`. Those remain the right tool for debugging a single
step; the Flow is for running the sequence.

### What the Flow adds over the four Jobs

1. **The gate is load bearing.** With `--preflight_mode leakage`, node `n0`
   exits 1 and `n1`, `n2`, `n3` are never scheduled. Running the Jobs by hand,
   nothing stops someone from starting the training Job anyway.
2. **The hand-off is typed data, not a filesystem convention.** Each node reads
   the previous node's JSON payload and refuses to proceed unless it says
   `status: succeeded` (`_stage.require_upstream`). Node `n1` builds the Dataset
   from the *same* cohort directory the gate approved.
3. **The failing node is named.** The Flows console shows which of the four
   nodes failed and its traceback, instead of four separate Job runs to
   correlate by timestamp.
4. **The promotion decision is recorded.** Node `n3` turns "is this model
   promotable" into a JSON decision record with the evidence attached.
5. **One execution is one lineage.** All four Jobs are children of a single
   execution, so "which dataset build produced the model registered on Tuesday"
   stops being archaeology.

## Node 4: the promotion gate

It does **not** promote anything. Promotion into the live App or a Model API
stays an explicit human action (`docs/PRODUCTION_READINESS.md`). The gate
produces an advisory pass/fail with evidence, written to
`/mnt/artifacts/hmda-promotion/decision_<timestamp>.json`.

| Check | Fails when | Default |
|---|---|---|
| `leakage_contract` | `assert_no_leakage` trips on the recorded feature list, or a protected attribute is in it | — |
| `challenger_beats_baseline` | LightGBM's AUC-PR is not above the logistic baseline's with a paired bootstrap interval excluding zero | — |
| `holdout_performance` | ROC-AUC, AUC-PR or denial recall is below its floor | 0.75 / 0.45 / 0.35 |
| `four_fifths` | the lowest adverse impact ratio across axes/intersections is below the floor, or any group fails the four-fifths rule | 0.80 |
| `provenance` | no `model_sha256`, or registration was requested but recorded no version | — |

The floors sit below the current holdout run (ROC-AUC 0.7973, AUC-PR 0.5278,
denial recall 0.4296), so an ordinary rerun passes while a materially degraded
model does not. They are **Flow inputs, not constants** — moving one is a
visible act recorded on the execution, which is the point.

The gate re-runs `assert_no_leakage` even though node `n0` already did. A gate
that trusts its input is not a gate, and the check costs microseconds.

### Relationship to `pipeline/approval.py`

`pipeline/approval.py` and `scripts/governance.py` implement the registry-side
promotion control: the same style of machine-checkable criteria, plus a named
human approver, writing the decision onto the registered model version. The two
overlap deliberately but operate at different points:

| | `flows/stages/promotion_gate.py` | `pipeline/approval.py` |
|---|---|---|
| Input | the training node's flow payload | the artifacts behind a **registered** model version |
| Runs | inside every Flow execution, including `--register false` | when someone proposes promoting a version |
| Output | an advisory decision record; fails the Flow | an approval record written onto the version |

The sensible consolidation is for node `n3` to shell out to
`python scripts/governance.py check --version <n>` once the Flow registers a
version, and keep the payload-based checks only for the `--register false`
path. That was not done here because the two were written in the same pass and
the criteria thresholds have not yet been reconciled — **do that reconciliation
before anyone relies on both.**

## Failure semantics

* `retries=0` on every node, deliberately. These are gates. A leakage failure or
  a four-fifths failure is a true finding; retrying it would hide it.
* A failing stage writes **no** `o0`, so Flyte cannot propagate a partial result.
* Stage failures print the same banner style as the Jobs — what failed, how to
  fix it, where the report is, and a pointer to `docs/FAILED_JOBS.md`.
* Every stage runs through `_stage.run_stage()`, which guarantees the node ends
  in **either** an `o0` **or** a banner. An exception raised in the adapter
  after the wrapped command returned 0 gets the banner plus its traceback
  instead of a bare interpreter exit; so does a stage that returns without
  writing `o0` at all. Both used to end a node with no legible reason.
* Banners go to **stdout**, not stderr. Domino's job-log API serves `setup` and
  `stdout` only, and a node that fails its output contract never commits
  `results/stderr.txt` — so a banner on stderr cannot be read back afterwards.
* Child-process stderr is merged into stdout so the preflight banner appears in
  the node's log in the right order relative to the `PASS` lines.
* Per-node timeouts: 30 min (preflight), 60 min (build), 240 min (train),
  20 min (gate).

## Known constraints on this deployment

**Read-only Git credential.** `.claude-brief.md` records that this project's Git
credential cannot push. `use_latest=True` resolves `branches/main` at commit
`29b9e7e`, which predates the v2 pipeline — so a Flow launched today would run
the *old* code. Three options, in order of preference:

> **RESOLVED — 10 Dec 2026.** The credential now has `Contents: Read and write`.
> Branch `hmda-v2-pipeline` is pushed at `ea70313d`, and Domino Jobs #20 and #21 ran
> from that pinned commit. `use_latest=True` against this branch now resolves the v2
> pipeline rather than the pre-v2 `main`, so a Flow run executes the intended code.
> The Dataset `code/` bridge remains available but is no longer required.


1. push `hmda-v2-pipeline` and set the project's default branch, then relaunch;
2. pin `MainRepoGitRef` on each `DominoJobConfig` to the branch once it is
   pushed;
3. use the Dataset code bridge — `python scripts/domino_ops.py push-code` ships
   `pipeline/`, `jobs/` and `scripts/` to `/mnt/data/<dataset>/code`, and the
   stage `Command` becomes
   `PYTHONPATH=/mnt/data/HMDA-Loan-Analysis/code python /mnt/data/HMDA-Loan-Analysis/code/flows/stages/preflight.py`.
   `_stage.CODE_ROOT` resolves from `__file__`, so the adapters already work from
   that location — but `CODE_PATHS` in `scripts/domino_ops.py` does not yet
   include `flows/`, so the bridge needs that one-line addition first.

**Dataset mounts.** `resolveJobDefaults` unconditionally overwrites
`DatasetSnapshots`, and this project resolves to `[]`. The nodes therefore get
whatever the project's defaults mount. That is survivable because
`pipeline.train.resolve_data_dir` falls back from
`/mnt/data/HMDA-Loan-Analysis/raw` to `/mnt/artifacts/hmda-v2-staging`, and
because `data_dir` / `dataset_dir` are Flow inputs you can set explicitly. If
you want a pinned snapshot, set `DatasetSnapshots` with a `snapshotVersion` that
really exists — an invalid version returns a 500 at job creation, not a
validation error.

**Cross-node filesystem.** Each node is a separate Domino Job with its own
`/mnt/artifacts`. Node `n2`'s run directory is **not** visible to node `n3`,
which is why `train_model.py` extracts the metrics the gate needs into the flow
payload rather than passing a path. Anything that must survive the node boundary
goes into the payload or into the Dataset.

**A `str` output is capped at 1024 bytes.** This is the one that cost the most
time, so it gets its own section below.

**Hardware.** Only the training node overrides the project default
(`medium-k8s`, 20 GiB) — the 125k-row cohort plus SHAP needs ~4 GB, and the
project default tier is small. Explicit `DominoJobConfig` fields survive
`use_latest=True`; `DatasetSnapshots` is the documented exception.

## When a node succeeds internally but fails its output contract

This is the most confusing failure mode in Domino Flows, because every signal
you normally trust says the node worked.

### What it looks like

```
WORKFLOW FAILED
n0 SUCCEEDED
n1 SUCCEEDED
n2 FAILED
   failed to run the job: Workflow output contract not satisfied:
   sidecar uploader exited with code 1
```

and the node's own Domino log ends like a clean success:

```
HMDA v2 pipeline SUCCEEDED: /mnt/artifacts/hmda-v2/20261210T025550Z-9536f473
[flow:train] exit code 0
[flow] wrote /workflow/outputs/o0 (4793 bytes)
Evaluating cleanup command on EXIT with exit code 0: ...
Caught termination signal!
-- killed by pod termination --
```

Two things in that tail are **not** evidence of a problem, and both mislead:
`Caught termination signal! -- killed by pod termination` is printed by every
node, including the ones that succeed, and the trailing wall of
`Pulling image "...` lines is Kubernetes event noise appended to every log.

### The cause

Each node is a Domino Job; a `flytecopilot` sidecar turns
`/workflow/outputs/<variable>` into a Flyte literal after the job exits. For a
**primitive** output (`str`, `int`, `float`, `bool`) that uploader refuses
anything over 1024 bytes:

```go
const maxPrimitiveSize = 1024
...
if info.Size() > maxPrimitiveSize {
    return nil, fmt.Errorf("maximum allowed filesize is [%d], but found [%d]", maxPrimitiveSize, info.Size())
}
// dominodatalab/flyte, flytecopilot/data/upload.go, handleSimpleType
```

Nothing warns you. Registration accepts the task, the node runs to completion
and exits 0, and only then does the sidecar exit 1. The error message quotes
neither the variable name nor the size, and the uploader's own log is not
exposed through any API this project can reach.

The training payload is 4,793 bytes against a 1,024-byte ceiling. The two nodes
that passed did so only by being small — `n0` wrote 527 bytes and `n1` wrote
881, which is 86% of the way to the same cliff.

### The fix

`o0` is declared as a **`FlyteFile`**, not a `str`, so the uploader takes its
blob path, which streams the file and has no size limit. The stage adapters did
not change: with no `PathConfig` annotation, flytecopilot reads and writes blobs
at the same `/workflow/outputs/<variable>` and `/workflow/inputs/<variable>`
paths it uses for primitives, so a stage still writes `o0` and reads its
upstream payload by name. Only the *scalar* inputs (`trials`, `tracking`,
`min_roc_auc`, …) stay primitives — the ceiling is on the uploader, not the
downloader, so reading a primitive input is never size constrained.

### How to debug the next one

1. **Get the node's Domino Job id from the Flyte task execution**, not from the
   Jobs list — the logs link on the task execution names it directly:

   ```python
   for node_id, node in execution.node_executions.items():
       for te in (node.task_executions or []):
           tex = remote.client.get_task_execution(te.id)
           print(node_id, tex.closure.error and tex.closure.error.message)
           for log in (tex.closure.logs or []):
               print('   ', log.name, log.uri)   # -> /jobs/<owner>/<project>/<jobId>/logs
   ```

2. **Read that job's stdout over the API.** `domino.Domino.runs_stdout()` works,
   or directly:

   ```python
   requests.get(f'{host}/v1/projects/{owner}/{project}/run/{job_id}/stdout',
                headers={'X-Domino-Api-Key': key}).json()   # keys: setup, stdout
   ```

   The body is HTML; `re.sub(r'<[^>]+>', '\n', ...)` then `html.unescape` makes
   it readable.

3. **Do not go looking for stderr.** That response has `setup` and `stdout` and
   nothing else. `results/stderr.txt` only exists for a job that reached the
   results-commit step, and a job that failed its output contract never does —
   `GET /v4/jobs/<id>/results?projectId=...` returns `null` for it. This is why
   `_stage.die()` prints its banner to **stdout**: a banner on stderr would be
   unrecoverable.

4. **Check the payload size line.** Every stage logs
   `[flow] wrote /workflow/outputs/o0 (N bytes)`, and `write_output()` prints an
   explicit note when `N` exceeds 1024. If the node wrote `o0` and exited 0, the
   stage did its job and the problem is in the contract, not the code.

5. **Rule out the cheap explanations with numbers, not intuition.** For the run
   above: `GET /v4/jobs/<id>` reported `usage.memory` of 928 MB (so not the OOM
   killer) and a training run directory is ~4 MB against a 20 GiB volume (so not
   a full disk).

## Rehearsing a node without Flows

The stage adapters read `FLYTE_INPUTS_LOCAL_DIR` and `FLYTE_OUTPUTS_LOCAL_DIR`,
so the whole chain can be rehearsed locally before anything is registered:

```bash
# /var/tmp, not /tmp: /tmp shares a 4.9 GB volume with /mnt/code and /mnt/artifacts
export FLYTE_INPUTS_LOCAL_DIR=/var/tmp/rehearsal/in
export FLYTE_OUTPUTS_LOCAL_DIR=/var/tmp/rehearsal/out
mkdir -p "$FLYTE_INPUTS_LOCAL_DIR" "$FLYTE_OUTPUTS_LOCAL_DIR"

printf 'all' > "$FLYTE_INPUTS_LOCAL_DIR/mode"
printf '/mnt/artifacts/hmda-v2-staging/raw' > "$FLYTE_INPUTS_LOCAL_DIR/data_dir"
python flows/stages/preflight.py                      # exit 0, writes out/o0

cp "$FLYTE_OUTPUTS_LOCAL_DIR/o0" "$FLYTE_INPUTS_LOCAL_DIR/preflight"
python flows/stages/build_dataset.py                  # chain continues
```

Swap `all` for `leakage` to watch node 1 exit 1 and write no output, which is the
behaviour the DAG relies on.

### What was verified this way

All four adapters were rehearsed locally against the real 125,000-row cohort on
2026-12-10, before any Flow was registered:

| Rehearsal | Result |
|---|---|
| `preflight.py --mode all` | exit 0; all five gates passed; payload carried `{train: 74999, validation: 25000, holdout: 25000}` |
| `preflight.py --mode leakage` | exit 1; banner printed; **no `o0` written** |
| `build_dataset.py` with a failed preflight payload | exit 1, refused before running anything |
| `build_dataset.py` with the real payload | exit 0; wrote train/validation/holdout with sha256s; holdout denial rate 0.08716 |
| `train_model.py` (3 trials, tracking off) | exit 0; holdout ROC-AUC 0.7995, AUC-PR 0.5243, denial recall 0.4277; 4,921-byte payload |
| `promotion_gate.py` on that payload | exit 0; all five checks passed; lowest adverse impact ratio 0.909 on `applicant_age__derived_race` across 7 axes |
| `promotion_gate.py` on a payload with an injected leak, a zero-crossing interval, recall 0.11 and AIR 0.71 | exit 1; all five checks failed; no `o0` written |

The hardening added with the output-contract fix was rehearsed the same way:

| Rehearsal | Result |
|---|---|
| `main()` raising after the subprocess returned 0 | exit 1; banner **on stdout** with the traceback; no `o0` |
| a stage returning without calling `write_output()` | exit 1; banner naming the missing `o0`; no silent exit |
| `write_output()` with a >1024-byte payload | writes normally and logs the size plus the ceiling note |

### Executed remotely

`extremely-maximum-gnat-9qfr` (10 Dec 2026) ran the full DAG end to end and
**SUCCEEDED** — `n0 → n1 → n2 → n3` all green, Domino Jobs #36–#39 all
Succeeded, on `--trials 3 --tuning_timeout 120 --tracking off
--no_register_model`:

```
[gate] PASS  leakage_contract: 19 features, none on the blocked or protected lists
[gate] PASS  challenger_beats_baseline: AUC-PR 0.5243 vs baseline 0.4320 (difference +0.0924);
             95% paired bootstrap [0.0782, 0.1049] excludes zero
[gate] PASS  holdout_performance: roc_auc=0.7995, auc_pr=0.5243, denial_recall=0.4277
[gate] PASS  four_fifths: lowest adverse impact ratio 0.909 on `applicant_age__derived_race`
[gate] PASS  provenance: artifact sha256 a5d5eb522c42…; no registry version requested
```

Node `n2` wrote the same 4,793-byte payload that failed the output contract in
the two preceding executions (`jointly-solid-fly-tz5r`,
`constantly-eternal-sole-9qtp`); with `o0` typed as a `FlyteFile` the uploader
accepted it and `n3` consumed it.

## Files

```
flows/
  hmda_pipeline.py          the @workflow and its four DominoJobTasks
  README.md                 this file
  stages/
    _stage.py               input/output plumbing, subprocess tee, failure banner
    preflight.py            node 1 adapter → jobs/preflight_check.py
    build_dataset.py        node 2 adapter → jobs/build_hmda_dataset.py
    train_model.py          node 3 adapter → python -m pipeline.train
    promotion_gate.py       node 4, the only stage with logic of its own
```
