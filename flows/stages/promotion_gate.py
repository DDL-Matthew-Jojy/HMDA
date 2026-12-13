"""Flow node 4 - the promotion gate.

This node does **not** promote anything. Promotion of a model into the live App
or a Model API stays an explicit human action (docs/PRODUCTION_READINESS.md);
what this produces is a pass/fail recommendation with the evidence attached, so
the reviewer argues with numbers instead of with a vibe.

It re-derives its verdict from the payload the training node handed over, and it
re-runs `assert_no_leakage` on the feature list that run actually recorded. The
point of re-checking a guard that already ran upstream is that a gate which
trusts its input is not a gate.

Exits non-zero when any check fails, so the Flow execution is marked Failed and
the failing node is obvious in the DAG view.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _stage

sys.path.insert(0, str(_stage.CODE_ROOT))
from pipeline.approval import Thresholds as RegistryThresholds
from pipeline.config import PROTECTED_COLUMNS, assert_no_leakage

CHALLENGER, BASELINE = 'lightgbm_tuned', 'logistic_regression'


def check_leakage_contract(payload, _):
    features = (payload.get('contract') or {}).get('features') or []
    if not features:
        return False, 'the run recorded no feature list', None
    assert_no_leakage(features, 'promotion_gate')
    protected = sorted(set(features) & set(PROTECTED_COLUMNS))
    if protected:
        return False, f'protected attributes reached the feature matrix: {protected}', None
    return True, f'{len(features)} features, none on the blocked or protected lists', {
        'features': len(features),
        'excluded_leaky_fields': len((payload.get('contract') or {}).get('excluded_leaky_fields') or []),
    }


def check_challenger_beats_baseline(payload, _):
    holdout = payload.get('holdout') or {}
    challenger, baseline = holdout.get(CHALLENGER), holdout.get(BASELINE)
    if not challenger or not baseline:
        return False, 'the run did not produce both a baseline and a challenger', None
    difference = challenger['auc_pr'] - baseline['auc_pr']
    interval = (payload.get('paired_bootstrap') or {}).get('auc_pr') or {}
    excludes_zero = bool(interval.get('excludes_zero'))
    passed = difference > 0 and excludes_zero
    detail = (f"AUC-PR {challenger['auc_pr']:.4f} vs baseline {baseline['auc_pr']:.4f} "
              f"(difference {difference:+.4f}); 95% paired bootstrap "
              f"[{interval.get('lower', float('nan')):.4f}, {interval.get('upper', float('nan')):.4f}] "
              f"{'excludes' if excludes_zero else 'includes'} zero")
    return passed, detail, {'auc_pr_difference': difference, 'excludes_zero': excludes_zero}


def check_holdout_performance(payload, floors):
    challenger = (payload.get('holdout') or {}).get(CHALLENGER)
    if not challenger:
        return False, 'no challenger holdout metrics in the payload', None
    checked = {'roc_auc': floors['min_roc_auc'], 'auc_pr': floors['min_auc_pr'],
               'denial_recall': floors['min_denial_recall']}
    failures = {k: (challenger.get(k), floor) for k, floor in checked.items()
                if challenger.get(k) is None or challenger[k] < floor}
    detail = ', '.join(f'{k}={challenger.get(k):.4f} (floor {floor})' if challenger.get(k) is not None
                       else f'{k}=missing (floor {floor})' for k, floor in checked.items())
    return not failures, detail, {'floors': checked, 'below_floor': sorted(failures)}


def check_four_fifths(payload, floors):
    rows = payload.get('fairness') or []
    if not rows:
        return False, 'the run produced no fairness summary', None
    ratios = [(row['key'], row['min_adverse_impact_ratio']) for row in rows
              if row.get('min_adverse_impact_ratio') is not None]
    if not ratios:
        return False, f'{len(rows)} fairness rows but no computable adverse impact ratio', None
    failing = sorted({group.strip() for row in rows
                      for group in (row.get('groups_failing_four_fifths') or '').split(',')
                      if group.strip() and group.strip() != 'None'})
    key, worst = min(ratios, key=lambda pair: pair[1])
    floor = floors['min_adverse_impact_ratio']
    detail = (f'lowest adverse impact ratio {worst:.3f} on `{key}` across {len(ratios)} '
              f'axes/intersections (floor {floor})'
              + (f'; groups failing four-fifths: {failing}' if failing else '; no group fails four-fifths'))
    return (worst >= floor and not failing), detail, {'worst_key': key, 'worst_ratio': worst,
                                                      'groups_failing_four_fifths': failing}


def check_provenance(payload, _):
    registered = payload.get('registered_model')
    sha = (payload.get('contract') or {}).get('model_sha256')
    if not sha:
        return False, 'no model_sha256 on the model card; the artifact is not identifiable', None
    if registered is None:
        return True, f'artifact sha256 {sha[:12]}…; no registry version requested for this run', {
            'registered': False, 'model_sha256': sha}
    if not registered.get('version'):
        return False, f'registration was attempted but recorded no version: {registered}', None
    return True, (f"registered {registered['name']} version {registered['version']}; "
                  f'artifact sha256 {sha[:12]}…'), {'registered': True, **registered,
                                                    'model_sha256': sha}


CHECKS = [
    ('leakage_contract', check_leakage_contract),
    ('challenger_beats_baseline', check_challenger_beats_baseline),
    ('holdout_performance', check_holdout_performance),
    ('four_fifths', check_four_fifths),
    ('provenance', check_provenance),
]

REMEDIATION = {
    'leakage_contract':
        'A blocked or protected column reached the feature contract after the preflight gate ran. '
        'Treat every model trained through this path as invalid: retrain and archive the registered '
        'version. Do not relax pipeline/config.LEAKY_COLUMNS.',
    'challenger_beats_baseline':
        'The tuned LightGBM did not beat the tuned logistic baseline by a margin whose paired '
        'bootstrap interval excludes zero. Ship the baseline, or widen the tuning budget and rerun - '
        'do not promote a challenger that is only nominally ahead.',
    'holdout_performance':
        'The challenger is below a floor on the untouched holdout year. Floors are Flow inputs, not '
        'constants: if the floor is genuinely wrong, change it in the launch command and say so in '
        'the review, rather than editing it quietly to make the gate pass.',
    'four_fifths':
        'A demographic group falls below the four-fifths adverse impact ratio. This is a fair-lending '
        'finding, not a tuning problem. Do not add a protected attribute or a fairness-through-awareness '
        'correction - both are prohibited under ECOA/Regulation B here. Escalate the audit.',
    'provenance':
        'The run cannot be tied to a specific artifact or registry version, so nothing about it is '
        'auditable later. Rerun with --tracking required (and --register if a version is wanted).',
}


def main():
    payload = _stage.require_upstream(_stage.read_json_input('training'), 'train')
    # One source of truth for the floors. `pipeline.approval.Thresholds`
    # is the registry gate's contract; this node screens the same numbers earlier,
    # off the training payload, so a run that could never be promoted fails inside
    # the Flow instead of after a registry version has already been created. Two
    # gates with two sets of floors would be worse than one gate.
    registry = RegistryThresholds()
    floors = {name: _stage.read_input(name, float, default) for name, default in
              [('min_roc_auc', 0.75),
               ('min_auc_pr', registry.min_holdout_auc_pr),
               ('min_denial_recall', registry.min_denial_recall),
               ('min_adverse_impact_ratio', registry.min_disparate_impact_ratio)]}

    results = []
    for name, check in CHECKS:
        try:
            passed, detail, extra = check(payload, floors)
        except Exception as error:                      # a gate that errors is a gate that failed
            passed, detail, extra = False, f'{type(error).__name__}: {error}', None
        results.append({'check': name, 'status': 'passed' if passed else 'failed',
                        'detail': detail, 'evidence': extra,
                        **({} if passed else {'remediation': REMEDIATION[name]})})
        print(f"[gate] {'PASS' if passed else 'FAIL'}  {name}: {detail}", flush=True)

    failed = [r for r in results if r['status'] == 'failed']
    decision = {
        'decided_at': datetime.now(timezone.utc).isoformat(),
        'recommendation': 'block' if failed else 'promote',
        'note': ('Advisory only. This gate never promotes a model, deploys an App or writes to the '
                 'Model Registry; it produces the evidence a human promotion decision is made from.'),
        'floors': floors,
        'floor_source': ('min_auc_pr, min_denial_recall and min_adverse_impact_ratio default to '
                         'pipeline.approval.Thresholds, the registry gate\'s contract; '
                         'min_roc_auc is a Flow-only screen. scripts/governance.py re-checks all of '
                         'them against the registered version, plus the per-group calibration band '
                         'this node cannot see from the payload.'),
        'checks': results,
        'run_dir': payload.get('run_dir'),
        'headline': payload.get('headline'),
        'holdout': payload.get('holdout'),
        'registered_model': payload.get('registered_model'),
        'tracking': payload.get('tracking'),
    }
    report_path = _stage.write_artifact(
        f"hmda-promotion/decision_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json", decision)

    if failed:
        first = failed[0]
        _stage.die('promotion_gate',
                   f"{len(failed)} of {len(results)} checks failed; first was `{first['check']}`: {first['detail']}",
                   first['remediation'] + f' Full decision record: {report_path}')

    print(f"[gate] PROMOTION RECOMMENDED (advisory): {payload.get('headline')}", flush=True)
    _stage.write_output({'stage': 'promotion_gate', 'status': 'succeeded',
                         'recommendation': 'promote', 'decision_path': report_path,
                         'checks': [{'check': r['check'], 'status': r['status']} for r in results],
                         'run_dir': payload.get('run_dir'),
                         'registered_model': payload.get('registered_model')})


if __name__ == '__main__':
    _stage.run_stage('promotion_gate', main)
