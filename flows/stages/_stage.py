"""Shared plumbing for the Flow stage scripts.

A stage is an *adapter*, never a reimplementation. It reads the typed inputs
Domino wrote into `/workflow/inputs`, shells out to exactly the command a
standalone Domino Job runs, and writes a small JSON payload to
`/workflow/outputs/o0` for the next node. Every line of modelling logic stays in
`pipeline/` and `jobs/`, so the Flow and the Jobs we already ran cannot drift
apart - the Flow only adds ordering, typed hand-off and lineage.

Three conventions matter for the failure semantics:

* the child process's stderr is merged into stdout, so the preflight failure
  banner lands in the node's Domino log where whoever is debugging will look;
* a stage that fails exits non-zero *without* writing `o0`, so Flyte marks the
  node Failed and never schedules a downstream node;
* every exit path is either `o0` or a banner. `run_stage()` enforces that: an
  exception anywhere in a stage - including after the subprocess returned 0 -
  produces the same diagnosable banner a subprocess failure does, and a stage
  that somehow finishes without writing `o0` is failed deliberately rather than
  left to fail opaquely in the uploader.

Why the banner goes to **stdout**: Domino serves a job's stdout over
`/v1/projects/<owner>/<project>/run/<id>/stdout`, and that response carries only
`setup` and `stdout`. There is no stderr key and no `results/stderr.txt` for a
job that failed before committing results, so anything printed to stderr by a
Flow node is effectively unrecoverable afterwards. A failure banner nobody can
read is not a failure banner.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import traceback

INPUTS = Path(os.getenv('FLYTE_INPUTS_LOCAL_DIR', '/workflow/inputs'))
OUTPUTS = Path(os.getenv('FLYTE_OUTPUTS_LOCAL_DIR', '/workflow/outputs'))
OUTPUT_NAME = 'o0'

# flytecopilot's uploader refuses a *primitive* output file larger than this:
#   const maxPrimitiveSize = 1024
#   if info.Size() > maxPrimitiveSize { return nil, fmt.Errorf(...) }
# (dominodatalab/flyte, flytecopilot/data/upload.go, handleSimpleType). A node
# that writes a bigger payload to a `str`-typed output succeeds, exits 0, and is
# then failed by the sidecar with "Workflow output contract not satisfied". The
# Flow therefore declares `o0` as a FlyteFile, which the uploader streams as a
# blob with no size ceiling - but the ceiling is still worth naming here,
# because this is the number that silently decides whether a hand-off works.
COPILOT_PRIMITIVE_LIMIT = 1024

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


def write_output(payload, name=OUTPUT_NAME):
    """Write the hand-off payload and say how big it is.

    The size is logged on purpose. It is the one number that decides whether the
    sidecar uploader accepts the node's output, and it is invisible everywhere
    else - the uploader's own refusal never reaches the job log.
    """
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, default=str)
    path = OUTPUTS / name
    path.write_text(body)
    size = len(body.encode())
    print(f'[flow] wrote {path} ({size} bytes)', flush=True)
    if size > COPILOT_PRIMITIVE_LIMIT:
        print(f'[flow] note: {size} bytes exceeds the {COPILOT_PRIMITIVE_LIMIT}-byte ceiling '
              f'flytecopilot enforces on *primitive* outputs. This is fine only because '
              f'flows/hmda_pipeline.py declares `{name}` as a FlyteFile (a blob, uploaded with no '
              f'size limit). If that output is ever changed back to `str`, this node will exit 0 '
              f'and then fail with "Workflow output contract not satisfied".', flush=True)
    return path


def write_artifact(relative, payload):
    """Persist a stage report into the node's Domino Job artifacts."""
    path = ARTIFACT_DIR / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    print(f'[flow] report: {path}', flush=True)
    return str(path)


def die(stage, detail, remediation, trace=None):
    """Fail this node loudly: banner on stdout, non-zero exit, no o0 written.

    stdout, not stderr - see the module docstring. A Flow node's stderr is not
    served by any Domino API we can reach once the job has failed.
    """
    bar = '=' * 78
    print('\n'.join([bar,
                     f'HMDA FLOW NODE FAILED  |  stage: {stage}',
                     bar,
                     f'What failed : {detail}',
                     '',
                     'How to fix  :',
                     *[f'  {line}' for line in textwrap.wrap(remediation, 72)],
                     *(['', 'Traceback   :', *[f'  {line}' for line in trace.rstrip().splitlines()]]
                       if trace else []),
                     '',
                     'Runbook     : docs/FAILED_JOBS.md',
                     'Flow nodes  : flows/README.md',
                     bar]), flush=True)
    raise SystemExit(1)


def run_stage(stage, main):
    """Entry point for every stage: `o0` or a banner, never a silent exit.

    Three things used to be able to end a node without either:

    * an exception raised *after* the subprocess returned 0 - the interpreter's
      traceback went to stderr, which no Domino API serves back, so the node
      looked like it had simply stopped;
    * a stage falling off the end of `main()` without calling `write_output()`;
    * a payload too large for the output contract (now caught in
      `write_output`, which prints its size either way).

    Catching BaseException is deliberate: a KeyboardInterrupt or a MemoryError
    in a Flow node is exactly the case where an unexplained exit is most
    expensive. SystemExit passes through so `die()` keeps its own banner.
    """
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:                       # noqa: BLE001 - see docstring
        die(stage, f'{type(error).__name__}: {error}',
            'This is a bug in the stage adapter itself, not in the pipeline it wraps: the traceback '
            'below is from flows/stages/, after the wrapped command had already run. Fix the adapter '
            'and rerun the Flow; the upstream nodes are cheap to repeat and nothing was promoted.',
            trace=traceback.format_exc())
    path = OUTPUTS / OUTPUT_NAME
    if not path.is_file():
        die(stage, f'the stage finished without writing {path}',
            'Every stage must end in exactly one of _stage.write_output() or _stage.die(). A stage '
            'that returns without doing either would otherwise exit 0 and be failed by the sidecar '
            'uploader with "Workflow output contract not satisfied", which names neither the node '
            'nor the reason. Add the missing write_output() call.')
