"""Shared plumbing for the Flow stage scripts.

A stage is an *adapter*, never a reimplementation. It reads the typed inputs
Domino wrote into `/workflow/inputs`, shells out to exactly the command a
standalone Domino Job runs, and writes a small JSON payload to
`/workflow/outputs/o0` for the next node. Every line of modelling logic stays in
`pipeline/` and `jobs/`, so the Flow and the Jobs we already ran cannot drift
apart - the Flow only adds ordering, typed hand-off and lineage.

Two conventions matter for the failure semantics:

* the child process's stderr is merged into stdout, so the preflight failure
  banner lands in the node's Domino log where whoever is debugging will look;
* a stage that fails exits non-zero *without* writing `o0`, so Flyte marks the
  node Failed and never schedules a downstream node.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

INPUTS = Path(os.getenv('FLYTE_INPUTS_LOCAL_DIR', '/workflow/inputs'))
OUTPUTS = Path(os.getenv('FLYTE_OUTPUTS_LOCAL_DIR', '/workflow/outputs'))

# flows/stages/_stage.py -> flows/stages -> flows -> repo root. Resolving from
# __file__ rather than hard-coding /mnt/code keeps the stages working when they
# are run from the Dataset code bridge (see scripts/domino_ops.py push-code).
CODE_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = Path(os.getenv('DOMINO_ARTIFACTS_DIR', '/mnt/artifacts'))


def read_input(name, cast=str, default=None):
    """Read one Domino Flows input. Absent inputs fall back to `default`."""
    path = INPUTS / name
    if not path.is_file():
        return default
    text = path.read_text().strip()
    if cast is bool:
        return text.lower() in {'true', '1', 'yes'}
    return cast(text) if text else default


def read_json_input(name):
    raw = read_input(name)
    if not raw:
        die(name, f'upstream payload `{name}` is empty',
            'A previous node produced no output. Open the Flow execution and read the log of the '
            'node immediately upstream of this one; it failed or wrote nothing to /workflow/outputs/o0.')
    try:
        return json.loads(raw)
    except ValueError:
        die(name, f'upstream payload `{name}` is not valid JSON: {raw[:200]!r}',
            'The upstream stage wrote something other than the agreed JSON envelope. Stages must '
            'write their payload with _stage.write_output().')


def require_upstream(payload, expected_stage):
    """Re-check the upstream verdict instead of trusting the DAG edge.

    Flyte already guarantees this node did not start unless the upstream node
    succeeded. Asserting it again is cheap and makes the dependency a real data
    dependency rather than a decorative arrow - if someone later reruns this
    stage by hand with a stale payload, it still refuses.
    """
    if payload.get('stage') != expected_stage or payload.get('status') != 'succeeded':
        die(expected_stage,
            f'upstream payload is not a successful `{expected_stage}` result: '
            f"stage={payload.get('stage')!r} status={payload.get('status')!r}",
            'Do not rerun this node in isolation with a hand-edited payload. Rerun the whole Flow '
            'so the gate upstream of it executes against the current cohort and code.')
    return payload


def run_script(argv, label):
    """Run a repo script, tee its combined output, return (exit code, text).

    stderr is folded into stdout so the ordering of `[preflight] PASS schema`
    and the failure banner is preserved in the Domino log.
    """
    argv = [str(a) for a in argv]
    print(f'[flow:{label}] cwd={CODE_ROOT}', flush=True)
    print(f'[flow:{label}] $ {" ".join(argv)}', flush=True)
    environment = dict(os.environ)
    existing = environment.get('PYTHONPATH', '')
    environment['PYTHONPATH'] = f'{CODE_ROOT}:{existing}' if existing else str(CODE_ROOT)
    process = subprocess.Popen(argv, cwd=str(CODE_ROOT), env=environment, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    captured = []
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        captured.append(line)
    code = process.wait()
    print(f'[flow:{label}] exit code {code}', flush=True)
    return code, ''.join(captured)


def last_match(pattern, text):
    """Last capture group of `pattern` in `text`, or None. Last, not first:
    a rerun inside one node would otherwise return the earlier run's path."""
    import re
    found = re.findall(pattern, text, flags=re.MULTILINE)
    return found[-1].strip() if found else None


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def write_output(payload, name='o0'):
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / name).write_text(json.dumps(payload, default=str))
    print(f'[flow] wrote {OUTPUTS / name} ({len(json.dumps(payload, default=str))} bytes)', flush=True)


def write_artifact(relative, payload):
    """Persist a stage report into the node's Domino Job artifacts."""
    path = ARTIFACT_DIR / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    print(f'[flow] report: {path}', flush=True)
    return str(path)


def die(stage, detail, remediation):
    """Fail this node loudly: banner on stderr, non-zero exit, no o0 written."""
    bar = '=' * 78
    print('\n'.join([bar,
                     f'HMDA FLOW NODE FAILED  |  stage: {stage}',
                     bar,
                     f'What failed : {detail}',
                     '',
                     'How to fix  :',
                     *[f'  {line}' for line in textwrap.wrap(remediation, 72)],
                     '',
                     'Runbook     : docs/FAILED_JOBS.md',
                     'Flow nodes  : flows/README.md',
                     bar]), file=sys.stderr, flush=True)
    raise SystemExit(1)
