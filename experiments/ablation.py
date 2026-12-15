"""Ablations behind the model choice, logged to Experiments.

Two questions the review asked us to answer with evidence rather than assertion:

  1. Do regularised logistic families beat the out-of-the-box fit? The search
     already answered this, so those rows are logged from the published
     selection artifact rather than refitted, with the C and l1_ratio that won.

  2. What do Optuna and Platt scaling actually buy on LightGBM? That needs
     models the pipeline never kept: an untuned fit, and both fits scored with
     and without calibration. Four arms, two fits.

The tuned-and-calibrated arm should reproduce the published holdout figures.
If it does not, this script is wrong, not the pipeline.
"""
import argparse
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.metrics import evaluate, select_threshold          # noqa: E402
from pipeline.models import DEFAULT_LGBM_PARAMS, LightGBMModel   # noqa: E402

DATA = Path('/mnt/data/HMDA-Loan-Analysis/clean-2021-2025')
REPORTS = Path('/mnt/data/HMDA-Loan-Analysis/reports-v2')
TARGET = 'denied'
METRICS = ('roc_auc', 'auc_pr', 'denial_recall', 'denial_precision',
           'balanced_accuracy', 'brier', 'log_loss', 'accuracy',
           'validation_auc_pr', 'validation_roc_auc',
           'n_coefficients', 'n_nonzero_coefficients', 'sparsity')


def log_run(experiment_id, name, params, metrics, tags):
    with mlflow.start_run(experiment_id=experiment_id, run_name=name):
        mlflow.set_tags(tags)
        mlflow.log_params({k: v for k, v in params.items() if v is not None})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                            if v is not None and k in METRICS})
    print(f'  logged {name}: ' + ', '.join(
        f'{k}={metrics[k]:.4f}' for k in ('roc_auc', 'auc_pr') if metrics.get(k) is not None))


def linear_arms(experiment_id, card):
    """The linear question, from the selection artifact that already answered it."""
    selection = json.loads((REPORTS / 'model_selection.json').read_text())
    rows = selection['selection']['rows']
    for row in rows:
        family = row.get('family') or row.get('name') or row.get('model')
        if family and 'lightgbm' in str(family).lower():
            continue
        hyper = row.get('hyperparameters') or {}
        # Every family on every axis, so a parallel-coordinates line reaches the
        # metric instead of being cut off at a hyperparameter it does not carry.
        # Strength is 1/C, which is 0 when there is no penalty at all; l1_share
        # is what each penalty actually is: pure L2 is 0, pure L1 is 1.
        penalty = (row.get('penalty') or 'none').lower()
        strength = 0.0 if penalty in ('none', '') else 1.0 / float(hyper.get('C', 1.0))
        l1_share = {'none': 0.0, 'l2': 0.0, 'l1': 1.0}.get(
            penalty, float(hyper.get('l1_ratio', 0.0)))
        log_run(experiment_id, f'linear:{family}',
                {'family': family, 'penalty': row.get('penalty'), 'solver': row.get('solver'),
                 'tuned': bool(hyper), 'penalty_strength': strength, 'l1_share': l1_share,
                 **{f'hp.{k}': v for k, v in hyper.items()},
                 'fit_seconds': row.get('fit_seconds'), 'converged': row.get('converged'),
                 'selected_on': 'validation 2024'},
                {'auc_pr': row.get('holdout_auc_pr'),
                 'roc_auc': row.get('holdout_roc_auc'),
                 'validation_auc_pr': row.get('validation_auc_pr'),
                 'validation_roc_auc': row.get('validation_roc_auc'),
                 'n_coefficients': row.get('n_coefficients'),
                 'n_nonzero_coefficients': row.get('n_nonzero_coefficients'),
                 'sparsity': row.get('sparsity')},
                {'ablation': 'linear-regularisation', 'question':
                 'do L1, L2 or elastic net beat the unregularised fit'})


def lightgbm_arms(experiment_id, card, train, validation, holdout, features):
    """The two fits, each scored uncalibrated and Platt-calibrated."""
    tuned = {k: v for k, v in (card.get('hyperparameters') or {}).items()}
    arms = [('default', {**DEFAULT_LGBM_PARAMS}), ('optuna-tuned', {**DEFAULT_LGBM_PARAMS, **tuned})]

    for label, params in arms:
        print(f'fitting lightgbm:{label} ...', flush=True)
        try:
            model = LightGBMModel(params=params)
            model.fit(train[features], train[TARGET], validation[features], validation[TARGET])
        except Exception as exc:                      # noqa: BLE001
            # Report and continue: a failed arm should not discard the arms that
            # already succeeded, which is what losing a 22-minute job costs.
            print(f'  ARM FAILED lightgbm:{label}: {type(exc).__name__}: {exc}', flush=True)
            continue
        best_iteration = getattr(model, 'best_iteration_', None)

        for calibrated in (False, True):
            if calibrated:
                model.calibrate(validation[features], validation[TARGET])
            v_score = model.score_denial(validation[features])
            threshold, _ = select_threshold(validation[TARGET], v_score)
            h_score = model.score_denial(holdout[features])
            metrics = evaluate(holdout[TARGET], h_score, threshold)
            name = f'lightgbm:{label}:{"platt" if calibrated else "raw"}'
            log_run(experiment_id, name,
                    {'tuning': label, 'calibration': 'platt' if calibrated else 'none',
                     'best_iteration': best_iteration, 'threshold': threshold,
                     **{f'hp.{k}': v for k, v in params.items()}},
                    metrics,
                    {'ablation': 'lightgbm-tuning-and-calibration', 'question':
                     'what do Optuna and Platt scaling buy'})


def smoke(train, validation, holdout, features, rows=40_000):
    """Run the whole path on a tiny sample before paying for the real fit.

    Job 119 spent 22 minutes before failing on its first scoring call. A fit
    this small finishes in seconds and exercises the same code: fit, score,
    threshold, evaluate, calibrate, score again. Nothing is logged; this only
    decides whether the expensive pass is worth starting.
    """
    print(f'smoke pass on {rows:,} rows ...', flush=True)
    seed = 20240101
    t = train.sample(n=min(rows, len(train)), random_state=seed)
    v = validation.sample(n=min(rows, len(validation)), random_state=seed)
    h = holdout.sample(n=min(rows, len(holdout)), random_state=seed)
    params = {**DEFAULT_LGBM_PARAMS, 'n_estimators': 60}
    model = LightGBMModel(params=params, early_stopping_rounds=20)
    model.fit(t[features], t[TARGET], v[features], v[TARGET])
    for calibrated in (False, True):
        if calibrated:
            model.calibrate(v[features], v[TARGET])
        threshold, _ = select_threshold(v[TARGET], model.score_denial(v[features]))
        metrics = evaluate(h[TARGET], model.score_denial(h[features]), threshold)
        assert metrics.get('roc_auc') is not None, 'smoke pass produced no metrics'
    print('  smoke pass clean', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', default='HMDA Model Ablations')
    parser.add_argument('--rows', type=int, default=0, help='subsample train, 0 for all')
    parser.add_argument('--skip-smoke', action='store_true',
                        help='skip the tiny validation pass before the real fits')
    args = parser.parse_args()

    card = json.loads((REPORTS / 'run.json').read_text())['model_card']
    features = list(card['features'])

    print('loading splits ...', flush=True)
    columns = features + [TARGET]
    train = pd.read_parquet(DATA / 'train.parquet', columns=columns)
    if args.rows:
        train = train.sample(n=min(args.rows, len(train)), random_state=20240101)
    validation = pd.read_parquet(DATA / 'validation.parquet', columns=columns)
    holdout = pd.read_parquet(DATA / 'holdout.parquet', columns=columns)
    if args.rows:
        # Subsample the eval splits too, so a smoke run exercises scoring and
        # thresholding end to end without a full-size scoring pass.
        validation = validation.sample(n=min(args.rows, len(validation)), random_state=20240101)
        holdout = holdout.sample(n=min(args.rows, len(holdout)), random_state=20240101)
    print(f'train {len(train):,}  validation {len(validation):,}  holdout {len(holdout):,}', flush=True)

    mlflow.set_experiment(args.experiment)
    experiment_id = mlflow.get_experiment_by_name(args.experiment).experiment_id
    linear_arms(experiment_id, card)
    if not args.skip_smoke:
        smoke(train, validation, holdout, features)
    lightgbm_arms(experiment_id, card, train, validation, holdout, features)
    print('done')


if __name__ == '__main__':
    main()
