"""Pre-training gate: schema, leakage, class balance and drift checks.

Two jobs in one. Run honestly it is the gate that should sit in front of every
training job:

    python jobs/preflight_check.py --mode all          # exits 0 when the cohort is sound

Run with an injected fault it is a *deliberate failure demo*, so the behaviour of
a failed Domino Job can be inspected without waiting for a real incident:

    python jobs/preflight_check.py --mode leakage      # a blocked column reached the features
    python jobs/preflight_check.py --mode schema       # a required column is missing
    python jobs/preflight_check.py --mode drift        # holdout drifted past tolerance

Every failure path does the same four things, which is the point of the demo:
write a machine-readable failure report into the Job's artifacts, print the
failing check and its remediation to stderr, leave successful checks visible so
the failure can be located, and exit non-zero so Domino marks the Job Failed.
See docs/FAILED_JOBS.md for the runbook.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.cleaning import clean_all, feature_frame, split
from pipeline.config import (FEATURES, HOLDOUT_YEAR, LEAKY_COLUMNS, PROTECTED_COLUMNS, TARGET,
                             TRAIN_YEARS, VALIDATION_YEAR, assert_no_leakage)
from pipeline.train import resolve_data_dir

ARTIFACT_DIR = Path(os.getenv('DOMINO_ARTIFACTS_DIR', '/mnt/artifacts')) / 'hmda-preflight'
DRIFT_TOLERANCE = 0.25        # max population stability index per numeric feature
MIN_DENIAL_RATE, MAX_DENIAL_RATE = 0.02, 0.40


class CheckFailed(Exception):
    """A gate failed. Carries the remediation text shown to whoever reruns the Job."""

    def __init__(self, check, detail, remediation):
        super().__init__(f'{check}: {detail}')
        self.check, self.detail, self.remediation = check, detail, remediation


def psi(expected, actual, bins=10):
    """Population stability index between two numeric distributions."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    expected, actual = expected[np.isfinite(expected)], actual[np.isfinite(actual)]
    if expected.size < 100 or actual.size < 100:
        return None
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:
        return None
    expected_share = np.histogram(expected, edges)[0] / expected.size
    actual_share = np.histogram(actual, edges)[0] / actual.size
    floor = 1e-6
    expected_share, actual_share = np.maximum(expected_share, floor), np.maximum(actual_share, floor)
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_schema(parts, inject):
    frame = parts['train']
    required = set(FEATURES) | {TARGET} | set(PROTECTED_COLUMNS)
    if inject:
        required = required | {'credit_score_at_application'}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise CheckFailed(
            'schema',
            f'cleaned training frame is missing required columns: {missing}',
            'Rebuild the Dataset with `python jobs/build_hmda_dataset.py`. If the column was added to '
            'pipeline/config.py after the Dataset was built, the Dataset is stale, not the code. '
            'If the column genuinely does not exist upstream, remove it from the feature contract '
            'instead of imputing it.')
    return {'columns_checked': len(required), 'rows': int(len(frame))}


def check_leakage(parts, inject):
    features = feature_frame(parts['train'])
    if inject:
        # Exactly the mistake this gate exists to catch: a post-decision column
        # joined back onto the feature frame because it was "useful".
        features = features.assign(denial_reason_1=parts['train'][TARGET].map({1: '1', 0: '10'}))
    try:
        assert_no_leakage(features.columns, 'preflight_check')
    except ValueError as error:
        raise CheckFailed(
            'leakage',
            str(error),
            'A column on the blocked list in pipeline/config.LEAKY_COLUMNS reached the feature '
            'matrix. Do not relax the guard. Find where the column is joined back on - usually a '
            '`frame.copy()` that kept every raw column, or a merge on the raw Dataset - and drop it '
            'there. Any model already trained through this path must be retrained and its registered '
            'version archived, because its metrics are not real.') from error
    return {'features_checked': len(features.columns),
            'blocked_columns': len(LEAKY_COLUMNS),
            'present_in_raw_but_excluded': sorted(set(parts['train'].columns) & set(LEAKY_COLUMNS))}


def check_class_balance(parts, inject):
    rates = {name: float(part[TARGET].mean()) for name, part in parts.items()}
    if inject:
        rates['holdout'] = 0.004
    offenders = {k: v for k, v in rates.items() if not MIN_DENIAL_RATE <= v <= MAX_DENIAL_RATE}
    if offenders:
        raise CheckFailed(
            'class_balance',
            f'denial rate outside [{MIN_DENIAL_RATE}, {MAX_DENIAL_RATE}] for {offenders}',
            'The cohort filter or the action_taken mapping has changed. Confirm action_taken is still '
            '1/2/3 and that the sampling in the Dataset build was not re-run with different filters. '
            'Training on a split this unbalanced will produce an AUC-PR that is not comparable to '
            'previous runs.')
    return {'denial_rate': rates}


def check_drift(parts, inject):
    numeric = [c for c in FEATURES if parts['train'][c].dtype.kind in 'fc']
    scores = {c: psi(parts['train'][c], parts['holdout'][c]) for c in numeric}
    if inject:
        scores['loan_amount'] = 0.63
    offenders = {k: v for k, v in scores.items() if v is not None and v > DRIFT_TOLERANCE}
    if offenders:
        raise CheckFailed(
            'drift',
            f'population stability index above {DRIFT_TOLERANCE} for {offenders}',
            f'The {HOLDOUT_YEAR} holdout no longer resembles the {TRAIN_YEARS} training years for these '
            'features. Holdout metrics will understate real-world performance. Either retrain on more '
            'recent years, or accept the drift explicitly and record it on the model card - do not '
            'widen DRIFT_TOLERANCE to make the gate pass.')
    return {'population_stability_index': {k: (round(v, 4) if v is not None else None)
                                           for k, v in scores.items()},
            'tolerance': DRIFT_TOLERANCE}


def check_serving(parts, inject):
    """Can the thing we are about to train actually be registered and served?

    Job #12 died on `MlflowException: 'python_model' must be a PythonModel
    instance` - at the registration call, ten minutes into a training run, after
    the tuning study had already been paid for. The contract between the scorer
    and MLflow is checkable in milliseconds against a two-tree stand-in, so it
    belongs here rather than at the end of the expensive work.
    """
    import mlflow.pyfunc

    from pipeline.models import LightGBMModel
    from pipeline.serving import HMDADenialScorer, scoring_example, scoring_signature

    try:
        sample = parts['validation'].head(2000)
        stand_in = LightGBMModel(params={'n_estimators': 2, 'num_leaves': 3}).fit(
            feature_frame(sample), sample[TARGET].to_numpy())
        scorer = HMDADenialScorer(stand_in.to_sklearn_pipeline(), 0.5, {})
        if inject:
            scorer = object()                     # exactly the Job #12 shape
        if not isinstance(scorer, mlflow.pyfunc.PythonModel):
            raise TypeError(f'{type(scorer).__name__} is not an mlflow.pyfunc.PythonModel; '
                            'mlflow.pyfunc.log_model would reject it')
        example = scoring_example()
        predicted = scorer.predict(None, example)
        missing = {'denial_probability', 'approval_probability', 'flagged_as_denial_risk',
                   'threshold'} - set(predicted.columns)
        if missing:
            raise ValueError(f'scorer output is missing required columns: {sorted(missing)}')
        scoring_signature(predicted)
    except CheckFailed:
        raise
    except Exception as error:
        raise CheckFailed(
            'serving',
            f'{type(error).__name__}: {error}',
            'The scorer cannot be logged as an MLflow pyfunc, so training would run to '
            'completion and then fail at registration. Confirm HMDADenialScorer still '
            'subclasses mlflow.pyfunc.PythonModel, that predict() returns the documented '
            'columns, and that pipeline/ is importable in this environment.') from error
    return {'scorer': 'pipeline.serving.HMDADenialScorer',
            'output_columns': list(predicted.columns),
            'stand_in_trees': 2}


CHECKS = [('schema', check_schema), ('leakage', check_leakage),
          ('class_balance', check_class_balance), ('drift', check_drift),
          ('serving', check_serving)]


def execute(args):
    started = datetime.now(timezone.utc)
    report = {'started_at': started.isoformat(), 'mode': args.mode,
              'domino_run_id': os.getenv('DOMINO_RUN_ID'),
              'domino_project': os.getenv('DOMINO_PROJECT_NAME'),
              'checks': [], 'status': 'running'}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = ARTIFACT_DIR / f"preflight_{started:%Y%m%dT%H%M%SZ}_{args.mode}.json"

    try:
        data_dir = resolve_data_dir(args.data_dir)
        report['data_dir'] = str(data_dir)
        print(f'[preflight] cohort: {data_dir}', flush=True)
        frame, cleaning = clean_all(data_dir)
        parts = split(frame, TRAIN_YEARS, VALIDATION_YEAR, HOLDOUT_YEAR)
        report['rows'] = {k: int(len(v)) for k, v in parts.items()}

        for name, check in CHECKS:
            inject = args.mode == name
            try:
                detail = check(parts, inject)
                report['checks'].append({'check': name, 'status': 'passed',
                                         'fault_injected': inject, 'detail': detail})
                print(f'[preflight] PASS  {name}', flush=True)
            except CheckFailed as failure:
                report['checks'].append({'check': name, 'status': 'failed',
                                         'fault_injected': inject,
                                         'detail': failure.detail,
                                         'remediation': failure.remediation})
                raise

        report['status'] = 'succeeded'
        print('[preflight] HMDA preflight SUCCEEDED: all gates passed', flush=True)
        return 0

    except CheckFailed as failure:
        report.update(status='failed', failed_check=failure.check, error=str(failure),
                      remediation=failure.remediation)
        _print_failure(failure.check, str(failure), failure.remediation, report_path, args.mode)
        return 1
    except Exception as error:
        report.update(status='failed', failed_check='unhandled', error=f'{type(error).__name__}: {error}',
                      traceback=traceback.format_exc(),
                      remediation='Unexpected error before any gate completed. Check that the Dataset is '
                                  'attached and that the Compute Environment matches requirements-v2.txt.')
        _print_failure('unhandled', f'{type(error).__name__}: {error}', report['remediation'],
                       report_path, args.mode)
        return 1
    finally:
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        report_path.write_text(json.dumps(report, indent=2, default=str))
        print(f'[preflight] report: {report_path}', flush=True)


def _print_failure(check, detail, remediation, report_path, mode):
    banner = '=' * 78
    lines = [banner,
             f'HMDA PREFLIGHT FAILED  |  gate: {check}  |  mode: {mode}',
             banner,
             f'What failed : {detail}',
             '',
             'How to fix  :',
             *[f'  {line}' for line in _wrap(remediation)],
             '',
             f'Report      : {report_path}',
             '              (open the Job run\'s Artifacts tab to download it)',
             'Runbook     : docs/FAILED_JOBS.md',
             banner]
    print('\n'.join(lines), file=sys.stderr, flush=True)


def _wrap(text, width=72):
    import textwrap
    return textwrap.wrap(text, width=width)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['all', 'schema', 'leakage', 'class_balance', 'drift', 'serving'],
                   default='all',
                   help='all = run the gate honestly; any other value injects that fault to force a failure')
    p.add_argument('--data-dir', default=None)
    return p


if __name__ == '__main__':
    raise SystemExit(execute(parser().parse_args()))
