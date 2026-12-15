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
           'balanced_accuracy', 'brier', 'log_loss', 'accuracy')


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
        log_run(experiment_id, f'linear:{family}',
                {'family': family, 'regularisation': family,
                 'tuned': bool(hyper), **{f'hp.{k}': v for k, v in hyper.items()},
                 'search_seconds': row.get('seconds'), 'selected_on': 'validation 2024'},
                {'auc_pr': row.get('score') or row.get('auc_pr')},
                {'ablation': 'linear-regularisation', 'question':
                 'do L1, L2 or elastic net beat the unregularised fit'})


def lightgbm_arms(experiment_id, card, train, validation, holdout, features):
    """The two fits, each scored uncalibrated and Platt-calibrated."""
    tuned = {k: v for k, v in (card.get('hyperparameters') or {}).items()}
    arms = [('default', {**DEFAULT_LGBM_PARAMS}), ('optuna-tuned', {**DEFAULT_LGBM_PARAMS, **tuned})]

    for label, params in arms:
        print(f'fitting lightgbm:{label} ...', flush=True)
        model = LightGBMModel(params=params)
        model.fit(train[features], train[TARGET], validation[features], validation[TARGET])
        best_iteration = getattr(model, 'best_iteration_', None)

        for calibrated in (False, True):
            if calibrated:
                model.calibrate(validation[features], validation[TARGET])
            v_score = model.predict_proba(validation[features])
            threshold, _ = select_threshold(validation[TARGET], v_score)
            h_score = model.predict_proba(holdout[features])
            metrics = evaluate(holdout[TARGET], h_score, threshold)
            name = f'lightgbm:{label}:{"platt" if calibrated else "raw"}'
            log_run(experiment_id, name,
                    {'tuning': label, 'calibration': 'platt' if calibrated else 'none',
                     'best_iteration': best_iteration, 'threshold': threshold,
                     **{f'hp.{k}': v for k, v in params.items()}},
                    metrics,
                    {'ablation': 'lightgbm-tuning-and-calibration', 'question':
                     'what do Optuna and Platt scaling buy'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', default='HMDA Model Ablations')
    parser.add_argument('--rows', type=int, default=0, help='subsample train, 0 for all')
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
    print(f'train {len(train):,}  validation {len(validation):,}  holdout {len(holdout):,}', flush=True)

    mlflow.set_experiment(args.experiment)
    experiment_id = mlflow.get_experiment_by_name(args.experiment).experiment_id
    linear_arms(experiment_id, card)
    lightgbm_arms(experiment_id, card, train, validation, holdout, features)
    print('done')


if __name__ == '__main__':
    main()
