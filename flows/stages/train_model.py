"""Flow node 3 - clean, tune, explain, audit, register.

Runs the identical command as standalone Job #13:

    python -m pipeline.train --data-dir <raw> --trials N --timeout S --sampler tpe
                             --tracking required [--register]

The run directory this writes lives under this node's `/mnt/artifacts`, which the
*next* container cannot see. So rather than passing a path and hoping, this stage
extracts the numbers the promotion gate actually needs - holdout metrics for both
models, the paired bootstrap verdict, the fairness worst cases, the feature
contract and the registered version - into the flow payload itself. The gate then
decides from evidence it was handed, not from a filesystem it has to trust.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _stage

GATE_METRICS = ['threshold', 'roc_auc', 'auc_pr', 'auc_pr_lift', 'denial_recall',
                'denial_precision', 'denial_f1', 'balanced_accuracy', 'brier_score']
FAIRNESS_COLUMNS = ['scope', 'key', 'axis', 'reference_group', 'eligible_groups',
                    'min_adverse_impact_ratio', 'four_fifths_threshold',
                    'groups_failing_four_fifths', 'max_equalised_odds_gap']


def fairness_rows(manifest, run_dir):
    """Prefer the manifest's own summary; fall back to the published CSV."""
    rows = manifest.get('fairness_headline')
    if not rows:
        path = Path(run_dir) / 'reports' / 'fairness_summary.csv'
        rows = list(csv.DictReader(path.open())) if path.is_file() else []
    trimmed = []
    for row in rows:
        entry = {k: row.get(k) for k in FAIRNESS_COLUMNS}
        ratio = entry.get('min_adverse_impact_ratio')
        entry['min_adverse_impact_ratio'] = float(ratio) if ratio not in (None, '', 'None') else None
        trimmed.append(entry)
    return trimmed


def main():
    upstream = _stage.require_upstream(_stage.read_json_input('dataset'), 'build_dataset')
    trials = _stage.read_input('trials', int, 40)
    timeout = _stage.read_input('tuning_timeout', int, 1800)
    sampler = _stage.read_input('sampler', default='tpe') or 'tpe'
    tracking = _stage.read_input('tracking', default='required') or 'required'
    register = _stage.read_input('register_model', bool, False)

    # pipeline.train rejects this combination too, but failing here keeps a
    # typo from costing a full tuning study before it is noticed.
    if register and tracking == 'off':
        _stage.die('train', 'register=True requires tracking="required"',
                   'Set the Flow input `tracking` to "required" (Domino injects the managed MLflow '
                   'URI into the node), or set `register` to false. There is no local mlruns fallback.')

    # Each Domino Job gets its own /mnt/artifacts, so the cleaned copy node 2
    # wrote is not visible here. Train from the immutable Dataset snapshot that
    # node 1 approved and node 2 validated - the bytes are the same, and pinning
    # a snapshot is what makes the execution reproducible. `raw_dir` is kept as a
    # fallback for a single-machine rehearsal where the paths do coexist.
    cohort = next((c for c in (upstream.get('approved_cohort'), upstream.get('source'),
                                upstream.get('raw_dir'))
                   if c and Path(c).is_dir()), None)
    if not cohort:
        _stage.die('train',
                   f"neither the approved cohort {upstream.get('approved_cohort')!r} nor the build output "
                   f"{upstream.get('raw_dir')!r} is readable from this node",
                   'Mount the Dataset snapshot on this node (flows/hmda_pipeline.py pins it via '
                   'DatasetSnapshots) rather than relying on an upstream node\'s /mnt/artifacts, '
                   'which is per-Job and not shared.')

    argv = [sys.executable, '-m', 'pipeline.train',
            '--data-dir', cohort,
            '--trials', trials, '--timeout', timeout, '--sampler', sampler,
            '--tracking', tracking]
    if register:
        argv.append('--register')

    code, text = _stage.run_script(argv, 'train')
    run_dir = _stage.last_match(r'^HMDA v2 pipeline SUCCEEDED: (.+)$', text)

    if code != 0 or not run_dir:
        failed_dir = _stage.last_match(r'^HMDA v2 pipeline (?:FAILED|SUCCEEDED): (.+)$', text)
        manifest = _stage.load_json(Path(failed_dir) / 'run.json') if failed_dir else None
        _stage.die('train',
                   f"training exited {code}: {(manifest or {}).get('error', 'see log above')}",
                   'The run directory still holds run.json with status "failed" plus whatever '
                   'artifacts were produced before the error, so diagnose from those rather than '
                   'rerunning blind. A registration-contract failure at the end of a tuning study '
                   'belongs in jobs/preflight_check.py instead; see docs/FAILED_JOBS.md.')

    manifest = _stage.load_json(Path(run_dir) / 'run.json') or {}
    comparison = _stage.load_json(Path(run_dir) / 'reports' / 'model_comparison.json') or {}
    results = manifest.get('results') or {}
    card = manifest.get('model_card') or {}

    _stage.write_output({
        'stage': 'train', 'status': manifest.get('status', 'unknown'),
        'run_dir': run_dir,
        'dataset_dir': upstream.get('dataset_dir'),
        'holdout': {name: {k: payload.get('holdout', {}).get(k) for k in GATE_METRICS}
                    for name, payload in results.items()},
        'paired_bootstrap': {k: v for k, v in (comparison.get('paired_bootstrap_difference') or {}).items()
                             if k in {'roc_auc', 'auc_pr'}},
        'headline': manifest.get('comparison_headline'),
        'fairness': fairness_rows(manifest, run_dir),
        'contract': {'features': card.get('features') or manifest.get('features'),
                     'excluded_leaky_fields': sorted(manifest.get('leakage_policy') or {}),
                     'excluded_protected_attributes':
                         manifest.get('protected_attributes_excluded_from_features'),
                     'operating_threshold': card.get('operating_threshold'),
                     'calibration': card.get('calibration'),
                     'model_sha256': card.get('model_sha256')},
        'registered_model': manifest.get('registered_model'),
        'tracking': manifest.get('tracking'),
        'tuning': {'sampler': sampler, 'requested_trials': trials, 'timeout_seconds': timeout},
    })


if __name__ == '__main__':
    _stage.run_stage('train', main)
