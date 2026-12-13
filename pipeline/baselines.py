"""Regularised logistic-regression family: the evidence behind the model choice.

The v2 pipeline compares a tuned LightGBM against one logistic baseline (L2,
lbfgs, a four-point C grid). That is a tuned challenger against a near-default
opponent, which is not a model-selection argument. This module searches the whole
regularised linear family - unpenalised, L2, L1 and elastic net - with a real
hyper-parameter search, so "the gradient-boosted model earns its opacity" rests on
a properly tuned linear competitor rather than on an out-of-the-box one.

Every penalty sees the *identical* design matrix. The preprocessing is taken from
`pipeline.models.build_logistic_regression` and only the final estimator is
swapped, so median-impute + StandardScaler on MODEL_NUMERIC and
OneHotEncoder(drop='first', min_frequency=50) on CATEGORICAL_FEATURES are shared
by construction and cannot drift apart. That is what makes the coefficients - and
the non-zero counts that L1 is judged on - comparable across families.

MLflow is never imported here. `mlflow_payload` and `child_run_payloads` return
plain flat dicts, so the caller logs them inside whatever (nested) run structure
it owns and this module stays importable without a tracking server.
"""
from dataclasses import dataclass
import math
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from pipeline.config import SEED, assert_no_leakage
from pipeline.metrics import threshold_free
from pipeline.models import build_logistic_regression

# saga reaches exact zeros only in the limit; anything below this is a dropped term.
NONZERO_TOLERANCE = 1e-8

# Iteration caps, measured on the real 74,999 x 80 design matrix: lbfgs converges in
# ~80 iterations (13s), liblinear in ~20 (4s), saga is still moving at 500 (60-75s).
# saga is therefore capped hard during the search - where only the *ranking* of
# hyper-parameters matters and a subsample is used anyway - and given a much larger
# cap for the single refit that produces the reported model. Both caps are recorded
# per family alongside a convergence flag, so a tuned-but-unconverged result is
# never passed off as a converged one.
SOLVER_MAX_ITER = {'lbfgs': 2000, 'liblinear': 2000, 'saga': 300}
# Measured: the saga refit at 1500 iterations costs ~4 minutes on the full split and
# still does not reach tolerance (it improves validation AUC-PR from 0.4297 to 0.4354
# over a 300-iteration fit, so the iterations are not wasted). It is the single most
# expensive fit in this module; drop it if a run has to be fast.
REFIT_MAX_ITER = {'lbfgs': 2000, 'liblinear': 2000, 'saga': 1500}

# Wide enough to span "almost unpenalised" to "almost everything shrunk away".
C_BOUNDS = (1e-4, 1e2)
L1_RATIO_BOUNDS = (0.05, 0.95)


@dataclass(frozen=True)
class LinearCandidate:
    """One member of the regularised linear family plus its search space.

    `c_bounds` / `l1_ratio_bounds` are log-uniform and uniform search ranges;
    `None` means the family has no such hyper-parameter (an unpenalised fit has
    no C to tune, so it is fitted once rather than searched).
    """

    name: str
    penalty: str | None
    solver: str
    c_bounds: tuple | None = C_BOUNDS
    l1_ratio_bounds: tuple | None = None
    max_iter: int = 2000
    refit_max_iter: int | None = None
    rationale: str = ''

    @property
    def tunable(self):
        return self.c_bounds is not None or self.l1_ratio_bounds is not None

    @property
    def final_max_iter(self):
        """Iteration cap for the refit that produces the reported model."""
        return self.refit_max_iter or max(REFIT_MAX_ITER.get(self.solver, 0), self.max_iter)

    def spec(self, C=None, l1_ratio=None, max_iter=None):
        """A fully-specified, JSON-safe estimator description."""
        return {'family': self.name, 'penalty': self.penalty, 'solver': self.solver,
                'C': None if self.c_bounds is None else float(C),
                'l1_ratio': None if self.l1_ratio_bounds is None else float(l1_ratio),
                'max_iter': max_iter or self.max_iter, 'class_weight': 'balanced'}

    def as_dict(self):
        return {'name': self.name, 'penalty': self.penalty, 'solver': self.solver,
                'C_search': None if self.c_bounds is None else f'loguniform {self.c_bounds[0]:g}-{self.c_bounds[1]:g}',
                'l1_ratio_search': None if self.l1_ratio_bounds is None else f'uniform {self.l1_ratio_bounds[0]:g}-{self.l1_ratio_bounds[1]:g}',
                'max_iter': self.max_iter, 'refit_max_iter': self.final_max_iter,
                'rationale': self.rationale}


LINEAR_CANDIDATES = (
    LinearCandidate(
        'unregularised', None, 'lbfgs', c_bounds=None, max_iter=SOLVER_MAX_ITER['lbfgs'],
        rationale=('Reference point with no penalty at all. Without it the table cannot show '
                   'whether regularisation bought anything on this feature set.')),
    LinearCandidate(
        'l2', 'l2', 'lbfgs', max_iter=SOLVER_MAX_ITER['lbfgs'],
        rationale=('Ridge: shrinks correlated terms together and keeps every feature, which is '
                   'the behaviour the current pipeline baseline assumes.')),
    LinearCandidate(
        'l1', 'l1', 'liblinear', max_iter=SOLVER_MAX_ITER['liblinear'],
        rationale=('Lasso: drives coefficients to exact zero, so the fitted model doubles as a '
                   'feature-selection statement. liblinear is used rather than saga because on '
                   'the real design matrix it converges in ~20 iterations (4s) where saga is '
                   'still at its iteration cap after a minute; both give exact zeros.')),
    LinearCandidate(
        'elastic_net', 'elasticnet', 'saga', l1_ratio_bounds=L1_RATIO_BOUNDS,
        max_iter=SOLVER_MAX_ITER['saga'],
        rationale=('Mixes L1 sparsity with L2 grouping, which is the right prior when one-hot '
                   'state levels and the DTI band/percent pair are correlated. saga is the only '
                   'sklearn solver that supports it, hence the lower iteration cap.')),
)

# Available for callers that want the saga/L1 comparison in the table despite the
# cost; not in the default tuple because it adds ~1 minute per fit for a result
# that liblinear reaches in seconds.
L1_SAGA = LinearCandidate('l1_saga', 'l1', 'saga', max_iter=SOLVER_MAX_ITER['saga'],
                          rationale='Same penalty as `l1`, solved by saga; included only for solver comparison.')

INTERPRETABILITY_NOTE = (
    'A linear model stays worth fitting even when it loses on AUC-PR. Under ECOA / Regulation B '
    '(12 CFR 1002.9) a lender that takes adverse action owes the applicant the specific principal '
    'reasons for it. A penalised logistic regression answers that directly: every term is a signed '
    'log-odds contribution against a stated reference level, the per-application reason codes are '
    'the largest contributions, and an L1 fit additionally states on the record which features were '
    'dropped entirely. Nothing has to be reconstructed by a post-hoc attribution method whose own '
    'faithfulness would then need defending in a fair-lending review. The linear family is therefore '
    'retained as the adverse-action and fair-lending reference model regardless of which family wins '
    'on ranking quality, and the AUC-PR gap below is the price of that transparency, stated in numbers.'
)


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
def build_penalised_logistic(penalty='l2', C=1.0, solver='lbfgs', l1_ratio=None, seed=SEED,
                             max_iter=None):
    """A logistic regression on the pipeline's standard preprocessing contract.

    `pipeline.models.build_logistic_regression` hardcodes L2/lbfgs, so rather than
    re-declaring (and risking a drift in) the ColumnTransformer, that pipeline is
    built and only its `classifier` step is replaced. The design matrix is then
    provably the same one the shipped baseline uses.
    """
    max_iter = max_iter or SOLVER_MAX_ITER.get(solver, 2000)
    estimator = build_logistic_regression(C=1.0, seed=seed, max_iter=max_iter)
    kwargs = {'penalty': penalty, 'solver': solver, 'class_weight': 'balanced',
              'max_iter': max_iter, 'random_state': seed}
    if penalty is not None:
        kwargs['C'] = float(C)
    if penalty == 'elasticnet':
        kwargs['l1_ratio'] = float(l1_ratio)
    estimator.set_params(classifier=LogisticRegression(**kwargs))
    return estimator


def estimator_from_spec(spec, seed=SEED):
    """Rebuild an estimator from a spec dict produced by `LinearCandidate.spec`."""
    return build_penalised_logistic(penalty=spec['penalty'], C=spec.get('C') or 1.0,
                                    solver=spec['solver'], l1_ratio=spec.get('l1_ratio'),
                                    seed=seed, max_iter=spec.get('max_iter'))


def coefficient_summary(estimator):
    """Non-zero coefficient count and sparsity - the whole point of the L1 arm."""
    coefficients = np.asarray(estimator.named_steps['classifier'].coef_).ravel()
    nonzero = int(np.sum(np.abs(coefficients) > NONZERO_TOLERANCE))
    total = int(coefficients.size)
    return {'n_coefficients': total,
            'n_nonzero_coefficients': nonzero,
            'n_zero_coefficients': total - nonzero,
            'sparsity': float((total - nonzero) / total) if total else 0.0,
            'max_abs_coefficient': float(np.max(np.abs(coefficients))) if total else 0.0}


def _converged(estimator):
    n_iter = np.asarray(getattr(estimator.named_steps['classifier'], 'n_iter_', [0])).ravel()
    return bool(n_iter.max() < estimator.named_steps['classifier'].max_iter)


def fit_and_score(spec, X_train, y_train, X_validation, y_validation, seed=SEED):
    """Fit one fully-specified candidate and score it on validation.

    Returns (fitted estimator, record). The record is JSON-safe and carries
    everything the selection table needs: both threshold-free metrics, the
    non-zero coefficient count, the hyper-parameters and the wall-clock fit time.
    """
    assert_no_leakage(X_train.columns, 'baselines.fit_and_score')
    estimator = estimator_from_spec(spec, seed=seed)
    started = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        estimator.fit(X_train, np.asarray(y_train))
        convergence_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    seconds = round(time.time() - started, 2)
    scored = threshold_free(y_validation, estimator.predict_proba(X_validation)[:, 1])
    record = {**spec,
              'validation_auc_pr': scored['auc_pr'],
              'validation_roc_auc': scored['roc_auc'],
              'validation_auc_pr_lift': scored['auc_pr_lift'],
              'validation_brier_score': scored['brier_score'],
              'fit_seconds': seconds,
              'converged': _converged(estimator) and not convergence_warnings,
              'n_train_rows': int(len(X_train)),
              **coefficient_summary(estimator)}
    return estimator, record


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def _subsample(X, y, size, seed):
    """Stratified row subsample used for the SEARCH ONLY (never for scoring)."""
    y = np.asarray(y)
    if size is None or size >= len(X):
        return X, y, None
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    take_positive = max(1, round(size * len(positive) / len(y)))
    keep = np.concatenate([rng.choice(positive, take_positive, replace=False),
                           rng.choice(negative, size - take_positive, replace=False)])
    keep.sort()
    note = (f'search only: {size} of {len(X)} training rows, stratified on the denial label '
            f'(seed {seed}). Validation and holdout are never subsampled, and the winning '
            f'specification of every family is refitted on the full training split before any '
            f'reported number is taken.')
    return X.iloc[keep], y[keep], note


def tune_linear_models(X_train, y_train, X_validation, y_validation, candidates=LINEAR_CANDIDATES,
                       n_trials=12, timeout=300, seed=SEED, search_subsample=25_000,
                       startup_trials=4):
    """Tune every regularised linear family on validation AUC-PR.

    Search engine: Optuna TPE, one bounded study per family, matching the house
    style in `pipeline.tuning`. A grid was rejected because C is continuous on a
    log scale and elastic net adds a second continuous axis (`l1_ratio`); a grid
    fine enough to resolve both costs far more fits than a 12-trial TPE study,
    and saga fits are the expensive part. Each study is bounded twice - by
    `n_trials` and by a wall-clock `timeout` - so a slow solver degrades to fewer
    trials instead of hanging the job. Families with nothing to tune (the
    unpenalised reference) are fitted once, not searched.

    Objective: validation AUC-PR, i.e. `pipeline.metrics.threshold_free(...)['auc_pr']`
    with denial as the positive class - the same objective `pipeline.tuning.tune`
    optimises for LightGBM, so the two searches are directly comparable.

    Cost control, both parts of which are recorded in the report:

    * `search_subsample` (default 25,000 of 74,999 rows, stratified on the label):
      saga needs ~70s per fit on the full training split, so the trials run on a
      subsample. ONLY the search is subsampled - the best specification of every
      family is refitted on the FULL training split and every number in
      `report['families']` comes from that refit. Validation and holdout are never
      subsampled.
    * two iteration caps: `SOLVER_MAX_ITER` during the search, where only the
      ranking of hyper-parameters matters, and the larger `REFIT_MAX_ITER` for the
      one refit that produces the reported model. `converged` in each family record
      says whether the refit actually reached the optimiser's tolerance.

    Returns (best_estimator, best_spec, report).
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    y_train, y_validation = np.asarray(y_train), np.asarray(y_validation)
    X_search, y_search, subsample_note = _subsample(X_train, y_train, search_subsample, seed)
    started = time.time()
    families, fitted = {}, {}
    best_name, best_estimator, best_record = None, None, None

    for candidate in candidates:
        trials, study_summary = [], None
        if not candidate.tunable:
            chosen = candidate.spec(max_iter=candidate.final_max_iter)
        else:
            def objective(trial, candidate=candidate, trials=trials):
                C = (trial.suggest_float('C', *candidate.c_bounds, log=True)
                     if candidate.c_bounds else None)
                l1_ratio = (trial.suggest_float('l1_ratio', *candidate.l1_ratio_bounds)
                            if candidate.l1_ratio_bounds else None)
                _, record = fit_and_score(candidate.spec(C, l1_ratio), X_search, y_search,
                                          X_validation, y_validation, seed=seed)
                trials.append({'number': trial.number, **record})
                return record['validation_auc_pr']

            study = optuna.create_study(
                direction='maximize', study_name=f'hmda-linear-{candidate.name}',
                sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup_trials,
                                                   multivariate=True))
            study.optimize(objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)
            chosen = candidate.spec(study.best_params.get('C'), study.best_params.get('l1_ratio'),
                                    max_iter=candidate.final_max_iter)
            study_summary = {'n_trials_run': len(study.trials),
                             'n_trials_requested': n_trials,
                             'timeout_seconds': timeout,
                             'stopped_on_timeout': len(study.trials) < n_trials,
                             'search_auc_pr': float(study.best_value),
                             'best_trial_number': study.best_trial.number}

        estimator, record = fit_and_score(chosen, X_train, y_train, X_validation, y_validation,
                                          seed=seed)
        families[candidate.name] = {
            **record,
            'rationale': candidate.rationale,
            'search_max_iter': candidate.max_iter,
            'search': study_summary,
            'search_trials': sorted(trials, key=lambda r: -r['validation_auc_pr']),
            'refit_on_full_training_split': True,
        }
        fitted[candidate.name] = estimator
        if best_record is None or record['validation_auc_pr'] > best_record['validation_auc_pr']:
            best_name, best_estimator, best_record = candidate.name, estimator, record

    report = {
        'objective': 'validation AUC-PR (average precision), denial = positive class',
        'engine': 'optuna TPE, one bounded study per family',
        'seed': int(seed),
        'preprocessing': ('identical to pipeline.models.build_logistic_regression: median impute + '
                          'StandardScaler on MODEL_NUMERIC, OneHotEncoder(drop="first", '
                          'min_frequency=50) on CATEGORICAL_FEATURES; only the final estimator differs'),
        'class_weight': 'balanced (all families)',
        'search_budget': {'n_trials_per_family': n_trials, 'timeout_seconds_per_family': timeout,
                          'startup_trials': startup_trials},
        'subsampling': subsample_note or 'none: the full training split was used for the search',
        'n_train_rows': int(len(X_train)),
        'n_validation_rows': int(len(X_validation)),
        'candidates': [c.as_dict() for c in candidates],
        'families': families,
        'best_family': best_name,
        'best_spec': {k: v for k, v in (best_record or {}).items()
                      if k in {'family', 'penalty', 'solver', 'C', 'l1_ratio', 'max_iter', 'class_weight'}},
        'elapsed_seconds': round(time.time() - started, 2),
        # The only non-JSON entry: fitted estimators, so `selection_report` can score the
        # holdout without refitting. `json_report()` strips it before serialisation.
        'estimators': fitted,
    }
    return best_estimator, report['best_spec'], report


def refit_family(report, name, X_train, y_train, seed=SEED):
    """Refit one family's chosen specification - used to recover an estimator from a
    report that was round-tripped through JSON."""
    family = report['families'][name]
    spec = {k: family[k] for k in ('family', 'penalty', 'solver', 'C', 'l1_ratio', 'max_iter')}
    return estimator_from_spec(spec, seed=seed).fit(X_train, np.asarray(y_train))


# ---------------------------------------------------------------------------
# Selection justification
# ---------------------------------------------------------------------------
def _split_metrics(payload, split):
    """Pull auc_pr / roc_auc out of either {'holdout': {...}} or flat 'holdout_auc_pr' keys."""
    if not payload:
        return {}
    nested = payload.get(split) if isinstance(payload.get(split), dict) else {}
    out = {}
    for key in ('auc_pr', 'roc_auc'):
        value = nested.get(key, payload.get(f'{split}_{key}'))
        if isinstance(value, (int, float)) and math.isfinite(value):
            out[key] = float(value)
    return out


def selection_report(report, holdout=None, estimators=None, lightgbm=None,
                     holdout_label='holdout'):
    """MODEL SELECTION JUSTIFICATION: one row per family, plus a derived verdict.

    `holdout` is an optional `(X_holdout, y_holdout)` pair; when given, each family
    is scored on it using `estimators`, which defaults to the fitted estimators
    `tune_linear_models` left in `report['estimators']`. A report that has been
    round-tripped through JSON no longer carries them, so pass `estimators=
    {name: refit_family(report, name, X_train, y_train) for name in report['families']}`.
    Without a holdout the table and the verdict fall back to validation.

    `lightgbm` is the challenger's result, accepted either as the shape
    `pipeline.train` already builds - `{'validation': {...}, 'holdout': {...}}` -
    or as flat `validation_auc_pr` / `holdout_roc_auc` keys. It occupies a row in
    the same table so the reviewer reads one comparison, not two.

    The verdict sentence is computed from the numbers in the table; nothing about
    which family wins is hardcoded.
    """
    estimators = estimators if estimators is not None else report.get('estimators') or {}
    X_holdout, y_holdout = holdout if holdout else (None, None)
    rows = []

    for name, family in report['families'].items():
        row = {'family': name,
               'kind': 'linear (interpretable)',
               'penalty': family['penalty'] or 'none',
               'solver': family['solver'],
               'hyperparameters': {k: family[k] for k in ('C', 'l1_ratio') if family.get(k) is not None} or None,
               'validation_auc_pr': family['validation_auc_pr'],
               'validation_roc_auc': family['validation_roc_auc'],
               'holdout_auc_pr': None, 'holdout_roc_auc': None,
               'n_coefficients': family['n_coefficients'],
               'n_nonzero_coefficients': family['n_nonzero_coefficients'],
               'sparsity': family['sparsity'],
               'fit_seconds': family['fit_seconds'],
               'converged': family['converged']}
        if X_holdout is not None:
            estimator = estimators.get(name)
            if estimator is not None:
                scored = threshold_free(y_holdout, estimator.predict_proba(X_holdout)[:, 1])
                row['holdout_auc_pr'], row['holdout_roc_auc'] = scored['auc_pr'], scored['roc_auc']
        rows.append(row)

    if lightgbm is not None:
        validation, holdout_metrics = _split_metrics(lightgbm, 'validation'), _split_metrics(lightgbm, 'holdout')
        rows.append({'family': lightgbm.get('name', 'lightgbm_tuned'),
                     'kind': 'gradient-boosted trees (post-hoc explanation only)',
                     'penalty': lightgbm.get('penalty', 'n/a (leaf-wise trees, L1/L2 leaf penalties tuned separately)'),
                     'solver': 'lightgbm',
                     'hyperparameters': lightgbm.get('hyperparameters'),
                     'validation_auc_pr': validation.get('auc_pr'),
                     'validation_roc_auc': validation.get('roc_auc'),
                     'holdout_auc_pr': holdout_metrics.get('auc_pr'),
                     'holdout_roc_auc': holdout_metrics.get('roc_auc'),
                     'n_coefficients': None, 'n_nonzero_coefficients': None, 'sparsity': None,
                     'fit_seconds': lightgbm.get('fit_seconds'),
                     'converged': None})

    basis = 'holdout' if any(r['holdout_auc_pr'] is not None for r in rows) else 'validation'
    return {'criterion': f'{basis} AUC-PR (average precision), denial = positive class',
            'holdout_label': holdout_label,
            'rows': rows,
            'winner': _winner(rows, basis),
            'verdict': _verdict(rows, basis, holdout_label),
            'interpretability_note': INTERPRETABILITY_NOTE,
            'search': {k: report[k] for k in ('engine', 'search_budget', 'subsampling',
                                              'preprocessing', 'class_weight', 'seed')
                       if k in report},
            'caveats': _caveats(report, rows)}


def _value(row, basis, metric='auc_pr'):
    value = row.get(f'{basis}_{metric}')
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _winner(rows, basis):
    scored = [r for r in rows if _value(r, basis) is not None]
    return max(scored, key=lambda r: _value(r, basis))['family'] if scored else None


def _caveats(report, rows):
    notes = []
    unconverged = [r['family'] for r in rows if r['converged'] is False]
    if unconverged:
        notes.append('Hit the iteration cap without converging: ' + ', '.join(unconverged) +
                     '. Their coefficients, and therefore their non-zero counts, are the state of '
                     'the optimiser at the cap rather than the penalised optimum.')
    if report.get('subsampling') and 'search only' in str(report['subsampling']):
        notes.append(report['subsampling'])
    stopped = [name for name, f in report['families'].items()
               if (f.get('search') or {}).get('stopped_on_timeout')]
    if stopped:
        notes.append('Search ended on the wall-clock timeout rather than the trial budget for: '
                     + ', '.join(stopped) + '.')
    return notes


def _verdict(rows, basis, holdout_label):
    """Generate the 'why the winner won' sentence from the table itself."""
    scored = [r for r in rows if _value(r, basis) is not None]
    if not scored:
        return 'No family produced a finite AUC-PR; nothing can be concluded.'
    where = f'the untouched {holdout_label} split' if basis == 'holdout' else 'the validation split'
    ordered = sorted(scored, key=lambda r: -_value(r, basis))
    winner, parts = ordered[0], []
    parts.append(f'On {where} the winner on AUC-PR is {winner["family"]} at '
                 f'{_value(winner, basis):.4f} (ROC-AUC {_value(winner, basis, "roc_auc"):.4f}).')
    if len(ordered) > 1:
        runner_up = ordered[1]
        gap = _value(winner, basis) - _value(runner_up, basis)
        relative = gap / _value(runner_up, basis) if _value(runner_up, basis) else float('nan')
        parts.append(f'It beats the next family, {runner_up["family"]}, by {gap:.4f} AUC-PR '
                     f'({relative:+.1%} relative).')

    linear = [r for r in ordered if r['n_coefficients'] is not None]
    if linear:
        spread = _value(linear[0], basis) - _value(linear[-1], basis)
        parts.append(f'Within the linear family the best is {linear[0]["family"]} at '
                     f'{_value(linear[0], basis):.4f} and the worst is {linear[-1]["family"]} at '
                     f'{_value(linear[-1], basis):.4f}, a spread of {spread:.4f} AUC-PR - so the '
                     f'choice of penalty '
                     f'{"matters less than the choice of model class" if spread < 0.01 else "is itself material"}.')
        unpenalised = next((r for r in linear if r['penalty'] == 'none'), None)
        best_penalised = next((r for r in linear if r['penalty'] != 'none'), None)
        if unpenalised and best_penalised:
            delta = _value(best_penalised, basis) - _value(unpenalised, basis)
            parts.append(f'Regularisation is worth {delta:+.4f} AUC-PR against the unpenalised '
                         f'reference ({best_penalised["penalty"]} {_value(best_penalised, basis):.4f} '
                         f'vs none {_value(unpenalised, basis):.4f}).')
        sparse = min(linear, key=lambda r: r['n_nonzero_coefficients'])
        dense = max(linear, key=lambda r: r['n_nonzero_coefficients'])
        if sparse['n_nonzero_coefficients'] < dense['n_nonzero_coefficients']:
            cost = ('the smaller model is also the better ranker'
                    if _value(sparse, basis) >= _value(dense, basis)
                    else 'that is what the smaller model costs in ranking quality')
            parts.append(f'{sparse["family"]} keeps {sparse["n_nonzero_coefficients"]} of '
                         f'{sparse["n_coefficients"]} coefficients against {dense["family"]}\'s '
                         f'{dense["n_nonzero_coefficients"]}, for an AUC-PR difference of '
                         f'{_value(sparse, basis) - _value(dense, basis):+.4f} - {cost}.')

    non_linear = [r for r in ordered if r['n_coefficients'] is None]
    if non_linear and linear:
        tree, best_linear = non_linear[0], linear[0]
        gap = _value(tree, basis) - _value(best_linear, basis)
        if gap > 0:
            parts.append(f'{tree["family"]} leads the tuned linear family by {gap:.4f} AUC-PR, which '
                         f'is the margin that has to justify giving up direct coefficient '
                         f'interpretability.')
        else:
            parts.append(f'The tuned linear family matches or beats {tree["family"]} by '
                         f'{-gap:.4f} AUC-PR, so the interpretable model is also the better '
                         f'ranker and there is no accuracy argument for the tree model here.')
    return ' '.join(parts)


def selection_frame(selection):
    """The justification table as a DataFrame, in reporting order."""
    frame = pd.DataFrame([{k: v for k, v in row.items() if k != 'hyperparameters'}
                          | {'hyperparameters': _format_hyperparameters(row['hyperparameters'])}
                          for row in selection['rows']])
    sort_key = 'holdout_auc_pr' if frame['holdout_auc_pr'].notna().any() else 'validation_auc_pr'
    return frame.sort_values(sort_key, ascending=False, na_position='last').reset_index(drop=True)


def _format_hyperparameters(payload):
    if not payload:
        return ''
    return ', '.join(f'{k}={v:.4g}' if isinstance(v, (int, float)) else f'{k}={v}'
                     for k, v in payload.items())


def markdown_table(selection):
    """The same table as markdown, for dropping straight into a review document."""
    columns = [('family', 'Family'), ('penalty', 'Penalty'), ('hyperparameters', 'Chosen'),
               ('validation_auc_pr', 'Val AUC-PR'), ('validation_roc_auc', 'Val ROC-AUC'),
               ('holdout_auc_pr', 'Holdout AUC-PR'), ('holdout_roc_auc', 'Holdout ROC-AUC'),
               ('n_nonzero_coefficients', 'Non-zero coefs'), ('fit_seconds', 'Fit s')]
    # A missing count in the LightGBM row turns the whole column to float, so counts
    # are formatted by column rather than by Python type.
    counts, seconds = {'n_nonzero_coefficients', 'n_coefficients'}, {'fit_seconds'}
    frame = selection_frame(selection)

    def cell(key, value):
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return '-'
        if key in counts:
            return str(int(value))
        if key in seconds:
            return f'{float(value):.1f}'
        return f'{value:.4f}' if isinstance(value, float) else str(value)

    lines = ['| ' + ' | '.join(title for _, title in columns) + ' |',
             '| ' + ' | '.join('---' for _ in columns) + ' |']
    for _, row in frame.iterrows():
        lines.append('| ' + ' | '.join(cell(key, row.get(key)) for key, _ in columns) + ' |')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# MLflow payloads (no mlflow import; the caller owns the run structure)
# ---------------------------------------------------------------------------
_METRIC_KEYS = ('validation_auc_pr', 'validation_roc_auc', 'validation_auc_pr_lift',
                'validation_brier_score', 'holdout_auc_pr', 'holdout_roc_auc',
                'n_coefficients', 'n_nonzero_coefficients', 'n_zero_coefficients', 'sparsity',
                'fit_seconds', 'max_abs_coefficient')
_PARAM_KEYS = ('family', 'penalty', 'solver', 'C', 'l1_ratio', 'max_iter', 'search_max_iter',
               'class_weight', 'converged', 'kind')


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _entry_payload(entry, prefix):
    """Flatten one family/row dict the way `tracking.flatten_metrics` flattens metrics."""
    params = {f'{prefix}.{k}': str(entry[k]) for k in _PARAM_KEYS
              if k in entry and entry[k] is not None}
    metrics = {f'{prefix}.{k}': float(entry[k]) for k in _METRIC_KEYS if _finite(entry.get(k))}
    search = entry.get('search') or {}
    for key in ('n_trials_run', 'search_auc_pr'):
        if _finite(search.get(key)):
            metrics[f'{prefix}.{key}'] = float(search[key])
    return params, metrics


def mlflow_payload(report, prefix='linear'):
    """Flat (params, metrics) ready for `mlflow.log_params` / `mlflow.log_metrics`.

    Accepts a `tune_linear_models` report, a `selection_report`, or a single
    family/row entry. Values follow `pipeline.tracking.flatten_metrics`: metrics
    are finite floats under dotted keys, everything else becomes a string param,
    so nothing in here can fail an MLflow type check at the end of a long run.
    """
    params, metrics = {}, {}
    entries = {}
    if 'families' in report:
        entries = dict(report['families'])
        params[f'{prefix}.objective'] = str(report.get('objective', ''))
        params[f'{prefix}.engine'] = str(report.get('engine', ''))
        params[f'{prefix}.best_family'] = str(report.get('best_family', ''))
        params[f'{prefix}.subsampling'] = str(report.get('subsampling', ''))[:450]
        for key, value in (report.get('search_budget') or {}).items():
            params[f'{prefix}.{key}'] = str(value)
        if _finite(report.get('elapsed_seconds')):
            metrics[f'{prefix}.search_elapsed_seconds'] = float(report['elapsed_seconds'])
        best = report.get('best_spec') or {}
        for key in ('penalty', 'solver', 'C', 'l1_ratio'):
            if best.get(key) is not None:
                params[f'{prefix}.best_{key}'] = str(best[key])
    elif 'rows' in report:
        entries = {row['family']: row for row in report['rows']}
        params[f'{prefix}.criterion'] = str(report.get('criterion', ''))
        params[f'{prefix}.winner'] = str(report.get('winner', ''))
    else:
        return _entry_payload(report, prefix)

    for name, entry in entries.items():
        entry_params, entry_metrics = _entry_payload(entry, f'{prefix}.{name}')
        params.update(entry_params)
        metrics.update(entry_metrics)
    return params, metrics


def child_run_payloads(report, prefix='linear', run_name_prefix='linear_'):
    """One payload per family, so each can be logged as its own MLflow child run.

    Each item is `{'run_name', 'tags', 'params', 'metrics'}`; the caller does
    `with mlflow.start_run(run_name=item['run_name'], nested=True): ...`. Pass a
    `selection_report` rather than the tuning report when the child runs should
    carry the holdout numbers as well as the validation ones.
    """
    entries = (report['families'].items() if 'families' in report
               else ((row['family'], row) for row in report['rows']))
    payloads = []
    for name, entry in entries:
        params, metrics = _entry_payload(entry, prefix)
        payloads.append({'run_name': f'{run_name_prefix}{name}',
                         'tags': {'hmda.model_family': name,
                                  'hmda.model_class': str(entry.get('kind', 'linear')),
                                  'hmda.selection_objective': 'validation AUC-PR'},
                         'params': params,
                         'metrics': metrics})
    return payloads


def json_report(report):
    """The report minus the fitted estimators, i.e. safe for `json.dumps`."""
    return {k: v for k, v in report.items() if k != 'estimators'}
