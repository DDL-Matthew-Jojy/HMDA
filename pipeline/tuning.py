"""Hyper-parameter search for LightGBM with three independent stopping rules.

1. Per-trial *early stopping* on the validation AUC-PR, so `n_estimators` is
   decided by the data rather than guessed.
2. Mid-trial *pruning*: each trial reports its running validation AUC-PR to Optuna
   and is killed as soon as it falls behind the median of previous trials.
3. Study-level stopping: a wall-clock timeout plus a patience callback that ends
   the study once N consecutive trials fail to improve the best score.

`--sampler random` swaps TPE for a plain random search over the same space, which
keeps the two search strategies directly comparable.
"""
import math
import time

import lightgbm as lgb
import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import RandomSampler, TPESampler

from pipeline.config import SEED
from pipeline.metrics import threshold_free
from pipeline.models import LightGBMModel

optuna.logging.set_verbosity(optuna.logging.WARNING)


def search_space(trial, scale_pos_weight_ceiling):
    """Space covering tree capacity, sampling, regularisation and class weighting."""
    return {
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 15, 255, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 300, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'subsample_freq': trial.suggest_int('subsample_freq', 0, 5),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
        'max_bin': trial.suggest_categorical('max_bin', [127, 255, 511]),
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, scale_pos_weight_ceiling, log=True),
        'min_child_weight': trial.suggest_float('min_child_weight', 1e-4, 10.0, log=True),
    }


class PruningCallback:
    """Report the running validation AUC-PR to Optuna so weak trials die early."""

    def __init__(self, trial, metric='average_precision', dataset='validation', period=25):
        self.trial, self.metric, self.dataset, self.period = trial, metric, dataset, period

    def __call__(self, env):
        if env.iteration % self.period:
            return
        for dataset, metric, value, _ in env.evaluation_result_list:
            if dataset == self.dataset and metric == self.metric:
                self.trial.report(value, env.iteration)
                if self.trial.should_prune():
                    raise optuna.TrialPruned(f'pruned at iteration {env.iteration} ({metric}={value:.5f})')


class NoImprovementStopper:
    """End the study once `patience` consecutive trials fail to beat the best."""

    def __init__(self, patience=15, min_delta=1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.stale = -math.inf, 0

    def __call__(self, study, trial):
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return
        if trial.value is not None and trial.value > self.best + self.min_delta:
            self.best, self.stale = trial.value, 0
            return
        self.stale += 1
        if self.stale >= self.patience:
            study.stop()


def tune(X_train, y_train, X_validation, y_validation, n_trials=40, timeout=1200,
         sampler='tpe', seed=SEED, patience=15, early_stopping_rounds=150,
         warmup_iterations=100, startup_trials=8):
    """Return (best params, best validation AUC-PR, search report)."""
    y_train, y_validation = np.asarray(y_train), np.asarray(y_validation)
    positives = max(int(y_train.sum()), 1)
    ceiling = float(max(2.0, (len(y_train) - positives) / positives))

    sampler_object = (TPESampler(seed=seed, multivariate=True) if sampler == 'tpe'
                      else RandomSampler(seed=seed))
    pruner = MedianPruner(n_startup_trials=startup_trials, n_warmup_steps=warmup_iterations,
                          interval_steps=25)
    study = optuna.create_study(direction='maximize', sampler=sampler_object, pruner=pruner,
                                study_name='hmda-lightgbm-denial')

    history = []

    def objective(trial):
        params = search_space(trial, ceiling)
        model = LightGBMModel(params=params, seed=seed, early_stopping_rounds=early_stopping_rounds)
        started = time.time()
        model.fit(X_train, y_train, X_validation, y_validation,
                  extra_callbacks=[PruningCallback(trial)])
        score = threshold_free(y_validation, model.score_denial(X_validation))['auc_pr']
        trial.set_user_attr('best_iteration', model.best_iteration_)
        trial.set_user_attr('seconds', round(time.time() - started, 2))
        history.append({'number': trial.number, 'auc_pr': score,
                        'best_iteration': model.best_iteration_,
                        'seconds': round(time.time() - started, 2), 'params': params})
        return score

    started = time.time()
    stopper = NoImprovementStopper(patience=patience)
    study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[stopper],
                   gc_after_trial=True)

    states = {state.name: 0 for state in optuna.trial.TrialState}
    for trial in study.trials:
        states[trial.state.name] += 1

    report = {
        'sampler': sampler,
        'objective': 'validation AUC-PR (average precision) on 2024, denial = positive class',
        'requested_trials': n_trials,
        'timeout_seconds': timeout,
        'elapsed_seconds': round(time.time() - started, 2),
        'trial_states': states,
        'stopping_rules': {
            'per_trial_early_stopping': f'LightGBM early_stopping({early_stopping_rounds}) on validation average_precision',
            'mid_trial_pruning': f'Optuna MedianPruner(n_startup_trials={startup_trials}, n_warmup_steps={warmup_iterations}, interval_steps=25)',
            'study_patience': f'stop after {patience} consecutive non-improving trials',
            'study_timeout': f'{timeout}s wall clock',
        },
        'stopped_early': states['COMPLETE'] + states['PRUNED'] + states['FAIL'] < n_trials,
        'best_value': float(study.best_value),
        'best_trial_number': study.best_trial.number,
        'best_iteration': study.best_trial.user_attrs.get('best_iteration'),
        'history': sorted(history, key=lambda r: -r['auc_pr'])[:20],
        'search_space': {
            'learning_rate': 'loguniform 0.01-0.3', 'num_leaves': 'logint 15-255',
            'max_depth': 'int 3-12', 'min_child_samples': 'logint 10-300',
            'subsample': 'uniform 0.5-1.0', 'subsample_freq': 'int 0-5',
            'colsample_bytree': 'uniform 0.4-1.0', 'reg_alpha': 'loguniform 1e-8-10',
            'reg_lambda': 'loguniform 1e-8-10', 'min_split_gain': 'uniform 0-1',
            'max_bin': 'choice [127, 255, 511]',
            'scale_pos_weight': f'loguniform 1-{ceiling:.2f}', 'min_child_weight': 'loguniform 1e-4-10',
        },
    }
    return dict(study.best_params), float(study.best_value), report
