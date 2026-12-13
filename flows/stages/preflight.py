"""Flow node 1 - the pre-training gate.

Runs the identical command as standalone Job #8/#9:

    python jobs/preflight_check.py --mode <mode> [--data-dir <dir>]

`--mode all` is the honest gate. Any other mode injects that fault, which is how
the Flow's stop-before-training behaviour is demonstrated: with
`--preflight_mode leakage` this node fails, and the build/train/gate nodes are
never scheduled. See docs/FAILED_JOBS.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _stage


def main():
    mode = _stage.read_input('mode', default='all') or 'all'
    data_dir = _stage.read_input('data_dir', default='') or ''

    argv = [sys.executable, _stage.CODE_ROOT / 'jobs' / 'preflight_check.py', '--mode', mode]
    if data_dir:
        argv += ['--data-dir', data_dir]
    code, text = _stage.run_script(argv, 'preflight')

    # The script prints `[preflight] report: <path>` on both the success and the
    # failure path, so the structured report is locatable either way.
    report_path = _stage.last_match(r'^\[preflight\] report: (.+)$', text)
    report = _stage.load_json(report_path) if report_path else None
    resolved = (report or {}).get('data_dir') or data_dir

    if code != 0:
        failed = (report or {}).get('failed_check', 'unknown')
        _stage.die('preflight',
                   f'gate `{failed}` failed in mode `{mode}` (exit code {code})',
                   (report or {}).get('remediation',
                                      'Read the banner above: it names the gate and the fix. Do not '
                                      'rerun the Flow until the cause is fixed - the downstream build, '
                                      'training and promotion nodes were deliberately not scheduled.'))

    _stage.write_output({
        'stage': 'preflight', 'status': 'succeeded', 'mode': mode,
        'data_dir': resolved,
        'report_path': report_path,
        'rows': (report or {}).get('rows'),
        'checks': [{'check': c['check'], 'status': c['status']}
                   for c in (report or {}).get('checks', [])],
        'domino_run_id': (report or {}).get('domino_run_id'),
    })


if __name__ == '__main__':
    _stage.run_stage('preflight', main)
