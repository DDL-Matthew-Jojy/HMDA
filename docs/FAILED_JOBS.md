# Failed Domino Jobs: what they look like and what to do

The project ships a Job that is designed to fail on demand, so the failure path
can be rehearsed instead of discovered during an incident.

```bash
python jobs/preflight_check.py --mode leakage        # forces a failure
python jobs/preflight_check.py --mode all            # the honest gate; exits 0
```

`--mode` accepts `leakage`, `schema`, `class_balance` and `drift`. Each injects a
fault into one real gate and leaves the others running normally, so the Job output
shows which checks passed before the failure.

Start it from a Workspace with:

```bash
python scripts/domino_ops.py demo-failed-job --fault leakage
```

## What a well-behaved failed Job does

| Behaviour | Why it matters |
|---|---|
| Exits non-zero | Domino marks the run **Failed**. A script that catches everything and exits 0 shows up as Succeeded and the pipeline keeps going on bad data. |
| Prints the failing gate and its remediation to stderr | The Job's **Logs** tab is the first thing anyone opens. The fix belongs there, not only in a file. |
| Writes a structured report to `/mnt/artifacts/hmda-preflight/` | `/mnt/artifacts` is captured as Job artifacts, so the report survives the container and is downloadable from the run's **Artifacts** tab. |
| Records the checks that *passed* | Narrows where the problem is. A leakage failure after a clean schema check means the Dataset is fine and the code is not. |
| Leaves no partial model, no registered version, no Dataset write | A failed run must not be able to half-promote anything. |

## Reading a failure

The log ends with a banner:

```
==============================================================================
HMDA PREFLIGHT FAILED  |  gate: leakage  |  mode: leakage
==============================================================================
What failed : Leakage guard tripped in preflight_check: denial_reason_1 (only
              populated for denied applications ...)

How to fix  :
  A column on the blocked list in pipeline/config.LEAKY_COLUMNS reached the
  feature matrix. ...

Report      : /mnt/artifacts/hmda-preflight/preflight_<timestamp>_leakage.json
Runbook     : docs/FAILED_JOBS.md
==============================================================================
```

Then:

1. Open the run in **Jobs**, confirm the status is **Failed** and the exit code is 1.
2. Read the stderr banner in **Logs** - it names the gate and the remediation.
3. Download the JSON from **Artifacts**. `checks[]` lists every gate with
   `status`, and the failing entry carries `detail` and `remediation`.
4. Fix the cause, not the gate. Each remediation says explicitly what *not* to do
   (do not relax the leakage guard, do not widen the drift tolerance).
5. Re-run. The Job is idempotent: it writes a new timestamped report and touches
   nothing else.

## The four gates

| Gate | Fails when | Typical real cause |
|---|---|---|
| `schema` | a required feature, the target or a protected attribute is missing from the cleaned frame | the Dataset was built by an older commit than the code |
| `leakage` | any column in `LEAKY_COLUMNS` reaches the feature matrix | a merge or `copy()` reattached raw columns; **any model trained through this path must be retrained and its registered version archived** |
| `class_balance` | the denial rate in a split leaves `[0.02, 0.40]` | the cohort filter or the `action_taken` mapping changed |
| `drift` | population stability index > 0.25 for a numeric feature | the holdout year no longer resembles the training years |

## Common Domino-side failures that are *not* this gate

| Symptom in Logs | Cause | Fix |
|---|---|---|
| `FileNotFoundError: ... hmda_2025.parquet` | Dataset not attached to the Job | attach the project Dataset in the Job's configuration, or set `HMDA_V2_DATA_DIR` |
| `PermissionError: /mnt/data/... not writable` | Dataset attached read-only | re-attach read-write for `jobs/build_hmda_dataset.py` |
| `ModuleNotFoundError: lightgbm` / `optuna` / `shap` | Compute Environment missing packages | rebuild the environment with `requirements-v2.txt` |
| `RuntimeError: Expected a Domino-injected loopback MLFLOW_TRACKING_URI` | running outside a Domino execution, or tracking proxy down | run as a Job/Workspace; do not point tracking at a local `mlruns` |
| Job killed with no traceback | out of memory on the hardware tier | use Medium or larger; the 125k-row cohort plus SHAP needs ~4 GB |
