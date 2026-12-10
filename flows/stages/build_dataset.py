"""Flow node 2 - publish raw + cleaned splits to the Domino Dataset.

Runs the identical command as standalone Job #11:

    python jobs/build_hmda_dataset.py [--source <dir>] [--dataset-dir <dir>] [--archive <zip>]

The cohort directory comes from the preflight payload, so this node builds the
Dataset from the *same* bytes the gate just approved rather than re-resolving it
independently. Source and destination may legitimately be the same Dataset (the
normal refresh path that broke Job #7); `copy_raw` now treats that as a hashing
no-op.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _stage


def main():
    upstream = _stage.require_upstream(_stage.read_json_input('preflight'), 'preflight')
    dataset_dir = _stage.read_input('dataset_dir', default='') or ''
    archive = _stage.read_input('archive', default='') or ''

    argv = [sys.executable, _stage.CODE_ROOT / 'jobs' / 'build_hmda_dataset.py']
    if archive:
        argv += ['--archive', archive]
    elif upstream.get('data_dir'):
        argv += ['--source', upstream['data_dir']]
    if dataset_dir:
        argv += ['--dataset-dir', dataset_dir]

    code, text = _stage.run_script(argv, 'build_dataset')
    target = _stage.last_match(r'^\[dataset\] HMDA dataset build SUCCEEDED: (.+)$', text)

    if code != 0 or not target:
        _stage.die('build_dataset',
                   f'dataset build exited {code}' + ('' if target else ' without reporting a target directory'),
                   'Check the log above. The usual causes are a Dataset attached read-only '
                   '(jobs/build_hmda_dataset.py needs read-write) or no Dataset attached at all, in '
                   'which case pass --dataset-dir through the Flow input `dataset_dir`. See the '
                   '"Common Domino-side failures" table in docs/FAILED_JOBS.md.')

    manifest = _stage.load_json(Path(target) / 'clean' / 'cleaning_manifest.json') or {}
    _stage.write_output({
        'stage': 'build_dataset', 'status': 'succeeded',
        'dataset_dir': target,
        # The cohort the preflight gate approved, carried forward so the training
        # node trains on those exact bytes. `dataset_dir`/`raw_dir` below are this
        # node's own artifacts and are NOT readable from another Job.
        'approved_cohort': upstream.get('data_dir'),
        'raw_dir': str(Path(target) / 'raw'),
        'source': upstream.get('data_dir'),
        'clean': manifest.get('clean'),
        'rows': (manifest.get('cleaning') or {}).get('rows'),
        'denial_rate': (manifest.get('cleaning') or {}).get('denial_rate'),
        'leakage_policy_columns': len(manifest.get('leakage_policy') or {}),
        'preflight_report': upstream.get('report_path'),
    })


if __name__ == '__main__':
    _stage.run_stage('build_dataset', main)
