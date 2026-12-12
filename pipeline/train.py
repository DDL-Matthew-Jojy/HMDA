"""End-to-end HMDA v2 run: clean -> baseline -> tuned LightGBM -> explain -> audit.

    python -m pipeline.train --tracking required --register

Produces one timestamped run directory containing the cleaned splits, both fitted
models, the comparison, the explanations and the fairness audit, and (optionally)
mirrors all of it into Domino managed MLflow plus the Model Registry.
"""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from pipeline import metrics as M
from pipeline.cleaning import clean_all, feature_frame, sha256, split
from pipeline.config import (CATEGORICAL_FEATURES, DATASET_DIR, FEATURES, HOLDOUT_YEAR, LEAKY_COLUMNS,
                             MODEL_NUMERIC, OUTPUT_ROOT, PROTECTED_COLUMNS, SEED, STAGING_DIR, TARGET,
                             TARGET_NOTE, TRAIN_YEARS, VALIDATION_YEAR, assert_no_leakage)
from pipeline.explain import logistic_coefficients, shap_report
from pipeline.fairness import build_report, summary_table, to_frame
from pipeline.models import LightGBMModel, PlattCalibrated

REGISTERED_MODEL_NAME = os.getenv('HMDA_REGISTERED_MODEL', 'hmda-denial-lightgbm')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git_provenance():
    def run(*args):
        try:
            return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=15).stdout.strip() or None
        except Exception:
            return None
    return {'commit_sha': run('git', 'rev-parse', 'HEAD'),
            'branch': run('git', 'rev-parse', '--abbrev-ref', 'HEAD'),
            'dirty': bool(run('git', 'status', '--porcelain'))}


def resolve_data_dir(explicit=None):
    """Resolve the cohort directory. An explicit path is honoured or it fails.

    Falling back from an explicit `--data-dir` to the mounted Dataset was a
    correctness bug, not a convenience: a Flow node asked for one cohort,
    silently trained on another, and reported success. Searching the defaults is
    only reasonable when the caller named nothing.
    """
    if explicit:
        candidate = Path(explicit)
        if (candidate / f'hmda_{HOLDOUT_YEAR}.parquet').is_file():
            return candidate
        raise FileNotFoundError(
            f'--data-dir {candidate} does not contain hmda_{HOLDOUT_YEAR}.parquet. Refusing to fall '
            'back to another cohort: a run that trains on data the caller did not ask for is worse '
            'than a run that stops. Note that each Domino Job has its own /mnt/artifacts, so a path '
            'produced by an upstream Job is not visible here - pass a Dataset path instead.')
    candidates = [DATASET_DIR / 'raw', DATASET_DIR, STAGING_DIR / 'raw', STAGING_DIR]
    for candidate in candidates:
        if (candidate / f'hmda_{HOLDOUT_YEAR}.parquet').is_file():
            return candidate
    raise FileNotFoundError(
        'No HMDA parquet cohort found. Looked in: ' + ', '.join(str(c) for c in candidates) +
        '. Attach the Domino Dataset or set HMDA_V2_DATA_DIR.')


# Columns that are 0/1 or a small integer; int64 is 8 bytes a row for nothing.
NARROW_INTS = {'denied': 'int8', 'action_taken': 'int8', 'source_year': 'int16',
               'reporter_claimed_exempt': 'int8', 'income_missing': 'int8',
               'ltv_missing': 'int8', 'property_value_missing': 'int8',
               'loan_term_missing': 'int8', 'dti_missing': 'int8',
               'income_nonpositive': 'int8'}


def read_split_frame(path):
    """Read one cleaned split without materialising a string object per row.

    The split carries seven low-cardinality string columns - loan_type,
    total_units, state_code and the four protected attributes, 4 to 55 distinct
    values each. `pd.read_parquet` turns those into Python objects: 12.2M
    training rows is 85 million of them, and loading the three splits that way
    took 16.4 GB and an exitCode 137 on a Large tier.

    Dictionary-encoding in Arrow first costs nothing - the Arrow string array is
    offsets plus bytes, not objects - and `to_pandas()` then yields a Categorical,
    which is what `models.CategoryCaster` wants anyway. The integer flags are
    narrowed in the same pass.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    for position, field in enumerate(table.schema):
        column = table.column(position)
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            table = table.set_column(position, field.name, column.dictionary_encode())
        elif field.name in NARROW_INTS and pa.types.is_integer(field.type):
            table = table.set_column(position, field.name,
                                     column.cast(pa.type_for_alias(NARROW_INTS[field.name])))
    frame = table.to_pandas()
    del table
    return frame


def M_sample_index(y, cap, seed):
    """Indices of a stratified draw of at most `cap` rows, preserving the target rate.

    Returns everything when the cohort already fits, so small-cohort runs are
    bit-identical to the uncapped behaviour.
    """
    y = np.asarray(y)
    if cap is None or len(y) <= cap:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    chosen = []
    for value in (0, 1):
        pool = np.flatnonzero(y == value)
        take = max(1, int(round(cap * len(pool) / len(y))))
        chosen.append(rng.choice(pool, size=min(take, len(pool)), replace=False))
    index = np.sort(np.concatenate(chosen))
    return index


def load_splits(splits_dir):
    """Read the cleaned splits written by jobs/build_clean_splits.py.

    `clean_all()` builds one frame from every year, which is right for the
    25,000-row-per-year sample and impossible for the 18.7M-row national cohort.
    When the splits already exist on disk they are read directly - the cleaning
    rules were applied in SQL by `pipeline.clean_sql`, which is differentially
    tested against `clean()` element-wise at zero tolerance.
    """
    splits_dir = Path(splits_dir)
    parts, summary = {}, {}
    for name in ('train', 'validation', 'holdout'):
        path = splits_dir / f'{name}.parquet'
        if not path.is_file():
            raise FileNotFoundError(
                f'{path} not found. Build the splits first:\n'
                f'    python jobs/build_clean_splits.py --output-dir {splits_dir}')
        part = read_split_frame(path)
        if part.empty or part[TARGET].nunique() < 2:
            raise ValueError(f'{path} is empty or single-class')
        parts[name] = part
        summary[name] = {'path': str(path), 'rows': int(len(part)), 'sha256': sha256(path),
                         'years': sorted(int(y) for y in part.source_year.unique()),
                         'denial_rate': float(part[TARGET].mean())}

    # The split is the argument of the whole evaluation; assert it rather than trust it.
    expected = {'train': set(TRAIN_YEARS), 'validation': {VALIDATION_YEAR}, 'holdout': {HOLDOUT_YEAR}}
    for name, years in expected.items():
        actual = set(summary[name]['years'])
        if actual != years:
            raise ValueError(f'{name} split holds years {sorted(actual)}, expected {sorted(years)}')
    manifest_path = splits_dir / 'cleaning_manifest.json'
    cleaning = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {
        'note': f'no cleaning_manifest.json beside {splits_dir}'}
    return parts, {'splits_dir': str(splits_dir), 'splits': summary, 'cleaning': cleaning}


# ---------------------------------------------------------------------------
# Modelling steps
# ---------------------------------------------------------------------------
def fit_baseline(X_train, y_train, X_validation, y_validation, seed=SEED,
                 trials=12, timeout=300, search_subsample=25000, refit_max_rows=2_000_000):
    """Tune the whole regularised logistic family, not one arbitrary ridge.

    An untuned baseline makes the challenger look better than it is, and a single
    L2 fit cannot answer whether the gap is about model class or about penalty.
    This searches unregularised / L1 / L2 / elastic net over C (and l1_ratio),
    selecting on validation AUC-PR, and records coefficient sparsity so the L1
    arm's feature-selection claim is visible rather than asserted.
    """
    from pipeline.baselines import tune_linear_models

    # One-hot on state_code gives an ~80-column DENSE design matrix. At 12.2M
    # training rows that is 7.8 GB per fit, and the family fits four, which is
    # what killed the first full-cohort run at 16.5 GB. A logistic regression's
    # learning curve is flat long before two million rows, so the refit is
    # capped - stratified, so the denial rate is preserved - and the cap is
    # recorded in the report rather than left implicit. LightGBM still trains on
    # every row; `linear_refit_rows` in the comparison says so.
    index = M_sample_index(y_train, refit_max_rows, seed)
    capped = len(index) < len(y_train)
    if capped:
        X_train, y_train = X_train.iloc[index], np.asarray(y_train)[index]

    model, spec, report = tune_linear_models(X_train, y_train, X_validation, y_validation,
                                             n_trials=trials, timeout=timeout, seed=seed,
                                             search_subsample=search_subsample)
    report['refit_rows'] = int(len(y_train))
    report['refit_capped'] = bool(capped)
    report['refit_cap'] = refit_max_rows
    report['criterion'] = 'validation AUC-PR'
    report['selected_spec'] = spec
    report['selected_family'] = (getattr(spec, 'name', None)
                                 or (spec.get('family') if isinstance(spec, dict) else None)
                                 or str(spec))
    return model, report


def fit_lightgbm(X_train, y_train, X_validation, y_validation, trials, timeout, sampler,
                 seed=SEED, patience=15, early_stopping_rounds=150):
    from pipeline.tuning import tune
    best_params, best_value, search = tune(X_train, y_train, X_validation, y_validation,
                                           n_trials=trials, timeout=timeout, sampler=sampler,
                                           seed=seed, patience=patience,
                                           early_stopping_rounds=early_stopping_rounds)
    model = LightGBMModel(params=best_params, seed=seed, early_stopping_rounds=early_stopping_rounds)
    model.fit(X_train, y_train, X_validation, y_validation)
    search['refit_best_iteration'] = model.best_iteration_
    search['best_params'] = best_params
    return model, search


def comparison_table(results):
    rows = []
    for name, payload in results.items():
        holdout = payload['holdout']
        rows.append({'model': name,
                     'threshold': holdout['threshold'],
                     'roc_auc': holdout['roc_auc'],
                     'auc_pr': holdout['auc_pr'],
                     'auc_pr_lift_over_prevalence': holdout['auc_pr_lift'],
                     'denial_recall': holdout['denial_recall'],
                     'denial_precision': holdout['denial_precision'],
                     'denial_f1': holdout['denial_f1'],
                     'false_positive_rate': holdout['false_positive_rate'],
                     'balanced_accuracy': holdout['balanced_accuracy'],
                     'accuracy': holdout['accuracy'],
                     'brier_score': holdout['brier_score'],
                     'log_loss': holdout['log_loss'],
                     'validation_auc_pr': payload['validation']['auc_pr']})
    return pd.DataFrame(rows)


def headline(table, paired):
    """Plain-language verdict, derived from the numbers rather than asserted."""
    baseline = table[table.model == 'logistic_regression'].iloc[0]
    challenger = table[table.model == 'lightgbm_tuned'].iloc[0]
    significant = paired['auc_pr']['excludes_zero']
    direction = 'higher' if challenger.auc_pr > baseline.auc_pr else 'lower'
    return (
        f'On the untouched {HOLDOUT_YEAR} holdout the tuned LightGBM reaches ROC-AUC '
        f'{challenger.roc_auc:.4f} and AUC-PR {challenger.auc_pr:.4f} against the logistic '
        f'baseline at {baseline.roc_auc:.4f} / {baseline.auc_pr:.4f}. AUC-PR is {direction} by '
        f'{abs(challenger.auc_pr - baseline.auc_pr):.4f}, a difference whose 95% paired bootstrap '
        f"interval {'excludes' if significant else 'includes'} zero. At each model's own "
        f'validation-selected threshold, denial recall is {challenger.denial_recall:.4f} '
        f'(LightGBM) versus {baseline.denial_recall:.4f} (baseline), at denial precision '
        f'{challenger.denial_precision:.4f} versus {baseline.denial_precision:.4f}.')


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def execute(args):
    run_dir = Path(args.output_root) / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                        + '-' + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    for sub in ['data', 'models', 'reports', 'plots']:
        (run_dir / sub).mkdir()

    manifest = {
        'status': 'running', 'started_at': utc_now(), 'run_dir': str(run_dir),
        'pipeline_version': 'v2', 'target': TARGET, 'target_note': TARGET_NOTE,
        'git': git_provenance(), 'arguments': {k: str(v) for k, v in vars(args).items()},
        'domino': {k: os.getenv(k) for k in ['DOMINO_PROJECT_ID', 'DOMINO_PROJECT_NAME',
                                             'DOMINO_RUN_ID', 'DOMINO_STARTING_USERNAME']},
        'python': platform.python_version(),
        'versions': {p: importlib.metadata.version(p) for p in
                     ['numpy', 'pandas', 'scikit-learn', 'lightgbm', 'optuna', 'shap', 'mlflow', 'pyarrow']},
        'split': {'train': TRAIN_YEARS, 'validation': VALIDATION_YEAR, 'holdout': HOLDOUT_YEAR},
        'leakage_policy': LEAKY_COLUMNS,
        'features': FEATURES,
        'protected_attributes_excluded_from_features': list(PROTECTED_COLUMNS),
    }

    mlflow = tracking = None
    parent_run = None
    try:
        # ---------------- data ----------------
        if args.splits_dir:
            parts, split_manifest = load_splits(args.splits_dir)
            manifest.update(data_dir=str(args.splits_dir), **split_manifest)
            print(f"[hmda-v2] splits from {args.splits_dir}: "
                  + ', '.join(f"{k} {v['rows']:,}" for k, v in split_manifest['splits'].items()),
                  flush=True)
        else:
            data_dir = resolve_data_dir(args.data_dir)
            print(f'[hmda-v2] reading cohort from {data_dir}', flush=True)
            frame, cleaning_manifest = clean_all(data_dir)
            manifest['data_dir'] = str(data_dir)
            manifest['cleaning'] = cleaning_manifest
            parts = split(frame, TRAIN_YEARS, VALIDATION_YEAR, HOLDOUT_YEAR)
            # Copying the splits into the run is replay evidence; at national scale
            # it is a quarter of a gigabyte of duplicate parquet, so it is skipped
            # when the splits already exist on disk under their own hashes.
            for name, part in parts.items():
                path = run_dir / 'data' / f'{name}.parquet'
                part.to_parquet(path, index=False)
                manifest.setdefault('split_files', {})[name] = {
                    'path': str(path), 'rows': int(len(part)), 'sha256': sha256(path),
                    'denial_rate': float(part[TARGET].mean())}
        X = {k: feature_frame(v) for k, v in parts.items()}
        y = {k: v[TARGET].to_numpy() for k, v in parts.items()}
        protected = {k: v[list(PROTECTED_COLUMNS)] for k, v in parts.items()}
        assert_no_leakage(X['train'].columns, 'train.execute')

        if args.tracking != 'off':
            from pipeline.tracking import client, domino_tags, experiment_name
            mlflow, tracking, uri = client()
            mlflow.set_experiment(experiment_name())
            parent_run = mlflow.start_run(run_name=f'hmda-v2 {datetime.now(timezone.utc):%Y-%m-%d %H:%M}Z',
                                          tags=domino_tags({'hmda.stage': 'parent'}))
            manifest['tracking'] = {'uri': uri, 'experiment': experiment_name(),
                                    'parent_run_id': parent_run.info.run_id, 'status': 'running'}
            mlflow.log_params({'train_years': str(TRAIN_YEARS), 'validation_year': VALIDATION_YEAR,
                               'holdout_year': HOLDOUT_YEAR, 'n_features': len(FEATURES),
                               'target': TARGET, 'seed': args.seed,
                               'rows_train': len(X['train']), 'rows_validation': len(X['validation']),
                               'rows_holdout': len(X['holdout'])})
            mlflow.set_tag('hmda.leaky_fields_removed', ', '.join(sorted(LEAKY_COLUMNS)))

        results = {}

        # ---------------- baseline ----------------
        print('[hmda-v2] fitting logistic-regression baseline', flush=True)
        baseline, baseline_search = fit_baseline(X['train'], y['train'], X['validation'],
                                                 y['validation'], seed=args.seed,
                                                 trials=args.linear_trials,
                                                 timeout=args.linear_timeout,
                                                 refit_max_rows=args.linear_max_rows)
        print(f"[hmda-v2] linear family winner: {baseline_search['selected_family']}", flush=True)
        baseline_scorer = baseline
        if args.calibrate:
            baseline_scorer = PlattCalibrated(baseline).fit(X['validation'], y['validation'])
            baseline_search['calibration'] = 'Platt scaling fitted on the 2024 validation split'
        baseline_scores = {k: baseline_scorer.predict_proba(X[k])[:, 1] for k in X}
        baseline_threshold, baseline_threshold_report = M.select_threshold(
            y['validation'], baseline_scores['validation'], rule=args.threshold_rule,
            min_denial_recall=args.min_denial_recall)
        results['logistic_regression'] = {
            'validation': M.evaluate(y['validation'], baseline_scores['validation'], baseline_threshold),
            'holdout': M.evaluate(y['holdout'], baseline_scores['holdout'], baseline_threshold),
            'search': baseline_search, 'threshold_selection': baseline_threshold_report}

        # ---------------- challenger ----------------
        print(f'[hmda-v2] tuning LightGBM ({args.sampler}, <= {args.trials} trials, '
              f'<= {args.timeout}s)', flush=True)
        challenger, search = fit_lightgbm(X['train'], y['train'], X['validation'], y['validation'],
                                          trials=args.trials, timeout=args.timeout,
                                          sampler=args.sampler, seed=args.seed,
                                          patience=args.patience,
                                          early_stopping_rounds=args.early_stopping_rounds)
        if args.calibrate:
            challenger.calibrate(X['validation'], y['validation'])
            search['calibration'] = ('Platt scaling fitted on the 2024 validation split; strictly '
                                     'monotone, so ROC-AUC and AUC-PR are unchanged while Brier score, '
                                     'log loss and per-group calibration become interpretable')
        challenger_scores = {k: challenger.score_denial(X[k]) for k in X}
        challenger_threshold, challenger_threshold_report = M.select_threshold(
            y['validation'], challenger_scores['validation'], rule=args.threshold_rule,
            min_denial_recall=args.min_denial_recall)
        results['lightgbm_tuned'] = {
            'validation': M.evaluate(y['validation'], challenger_scores['validation'], challenger_threshold),
            'holdout': M.evaluate(y['holdout'], challenger_scores['holdout'], challenger_threshold),
            'search': search, 'threshold_selection': challenger_threshold_report}

        # ---------------- model-selection justification ----------------
        from pipeline.baselines import (child_run_payloads, json_report, markdown_table,
                                        mlflow_payload, selection_frame, selection_report)
        selection = selection_report(
            baseline_search, holdout=(X['holdout'], y['holdout']),
            lightgbm={'validation': results['lightgbm_tuned']['validation'],
                      'holdout': results['lightgbm_tuned']['holdout']})
        (run_dir / 'reports/model_selection.json').write_text(
            json.dumps({'search': json_report(baseline_search), 'selection': selection},
                       indent=2, default=str))
        selection_frame(selection).to_csv(run_dir / 'reports/model_selection.csv', index=False)
        (run_dir / 'reports/model_selection.md').write_text(markdown_table(selection))
        linear_params, linear_metrics = mlflow_payload(baseline_search)
        print('[hmda-v2] ' + selection['verdict'], flush=True)

        # ---------------- comparison ----------------
        table = comparison_table(results)
        table.to_csv(run_dir / 'reports/model_comparison.csv', index=False)
        # Bootstrap intervals resample the holdout 400 times. On a 25,000-row
        # cohort that is free; on 3.2M it is 400 ROC curves over 3.2M rows for
        # precision no one can see. The draw is capped, stratified on the target
        # so the denial rate is preserved, and the cap is recorded beside the
        # interval so nobody reads it as a full-cohort figure.
        boot_index = M_sample_index(y['holdout'], args.bootstrap_rows, args.seed)
        boot_y = y['holdout'][boot_index]
        boot_scores = {'logistic_regression': baseline_scores['holdout'][boot_index],
                       'lightgbm_tuned': challenger_scores['holdout'][boot_index]}
        paired = M.delong_free_comparison(boot_y, boot_scores['logistic_regression'],
                                          boot_scores['lightgbm_tuned'], seed=args.seed)
        intervals = {name: M.bootstrap_ci(boot_y, boot_scores[name],
                                          results[name]['holdout']['threshold'], seed=args.seed)
                     for name in results}
        for payload in list(intervals.values()) + [paired]:
            payload['rows_resampled'] = int(len(boot_y))
            payload['holdout_rows'] = int(len(y['holdout']))
        comparison = {'holdout_year': HOLDOUT_YEAR, 'target_note': TARGET_NOTE,
                      'training_rows': {'lightgbm_tuned': int(len(y['train'])),
                                        'logistic_regression': baseline_search.get('refit_rows')},
                      'training_rows_note': (
                          'LightGBM trains on every training row. The linear family is refitted on a '
                          'stratified cap because one-hot state_code makes its design matrix dense; '
                          'see --linear-max-rows. Treat the comparison as indicative of model class, '
                          'not as a like-for-like sample-size experiment.'),
                      'table': table.to_dict(orient='records'),
                      'paired_bootstrap_difference': paired,
                      'bootstrap_intervals': intervals,
                      'headline': headline(table, paired),
                      'curves': {'logistic_regression': M.curves(y['holdout'], baseline_scores['holdout']),
                                 'lightgbm_tuned': M.curves(y['holdout'], challenger_scores['holdout'])},
                      'caveat': ('Thresholds are selected on 2024 validation data, which is also the '
                                 'LightGBM tuning and early-stopping set, so validation numbers are '
                                 'optimistic. The 2025 holdout is scored once with those frozen choices.')}
        (run_dir / 'reports/model_comparison.json').write_text(json.dumps(comparison, indent=2, default=str))
        print('[hmda-v2] ' + comparison['headline'], flush=True)

        # ---------------- business interpretation ----------------
        # Metric values alone do not tell a lender anything actionable. This turns
        # them into counts on the real cohort, a review-capacity table and a cost
        # sensitivity sweep, so the operating point can be argued about in files
        # and reviewer-hours rather than in decimals.
        from pipeline.interpretation import build_interpretation, render_interpretation
        interpretation = build_interpretation(
            results['lightgbm_tuned']['holdout'], y['holdout'], challenger_scores['holdout'],
            challenger_threshold_report, period=str(HOLDOUT_YEAR),
            cost_false_negative=args.cost_false_negative,
            cost_false_positive=args.cost_false_positive)
        (run_dir / 'reports/interpretation.json').write_text(json.dumps(interpretation, indent=2, default=str))
        (run_dir / 'reports/interpretation.txt').write_text(render_interpretation(interpretation))
        print('[hmda-v2] interpretation, capacity and cost tables written', flush=True)

        # ---------------- explanations ----------------
        print('[hmda-v2] computing SHAP and baseline coefficients', flush=True)
        shap_payload, shap_values, shap_sample = shap_report(
            challenger, X['holdout'], protected=protected['holdout'],
            output_dir=run_dir / 'plots', seed=args.seed,
            max_rows=args.shap_rows)
        (run_dir / 'reports/shap_lightgbm.json').write_text(json.dumps(shap_payload, indent=2, default=str))
        pd.DataFrame(shap_payload['global_ranking']).to_csv(run_dir / 'reports/shap_importance.csv', index=False)

        coefficients = logistic_coefficients(baseline, X['train'], y['train'])
        (run_dir / 'reports/logistic_coefficients.json').write_text(json.dumps(coefficients, indent=2, default=str))
        pd.DataFrame(coefficients['terms']).to_csv(run_dir / 'reports/logistic_coefficients.csv', index=False)

        # ---------------- fairness ----------------
        print('[hmda-v2] building demographic breakdown', flush=True)
        fairness = {}
        for name, scores, threshold in [('lightgbm_tuned', challenger_scores['holdout'], challenger_threshold),
                                        ('logistic_regression', baseline_scores['holdout'], baseline_threshold)]:
            fairness[name] = build_report(parts['holdout'], scores, threshold,
                                          X_train=X['train'], protected_train=protected['train'],
                                          X_holdout=X['holdout'], seed=args.seed,
                                          bootstrap=not args.no_bootstrap,
                                          run_proxy_probe=(name == 'lightgbm_tuned' and not args.no_proxy_probe))
        (run_dir / 'reports/fairness.json').write_text(json.dumps(fairness, indent=2, default=str))

        # Separate bias in the data from bias the model adds. A raw group gap is a
        # property of the lending record; what this run is accountable for is the
        # difference between that gap and the one its own scores produce, and what
        # survives conditioning on the legitimate factors we can actually observe.
        from pipeline.bias_decomposition import (build_report as bias_report, conditional_frame,
                                                 headline as bias_headline, regression_frame,
                                                 residual_frame, to_frame as bias_data_vs_model)
        from pipeline.fairness import glossary_frame
        decomposition = bias_report(parts['holdout'], challenger_scores['holdout'], challenger_threshold)
        (run_dir / 'reports/bias_decomposition.json').write_text(json.dumps(decomposition, indent=2, default=str))
        for axis in PROTECTED_COLUMNS:
            for name, builder in [('data_vs_model', lambda a: bias_data_vs_model(decomposition, a)),
                                  ('conditional', lambda a: conditional_frame(decomposition, a, 'data')),
                                  ('regression', lambda a: regression_frame(decomposition, a, 'data')),
                                  ('residual', lambda a: residual_frame(decomposition, a))]:
                try:
                    frame_out = builder(axis)
                except Exception:
                    continue
                if frame_out is not None and not frame_out.empty:
                    frame_out.to_csv(run_dir / f'reports/bias_{name}_{axis}.csv', index=False)
        glossary_frame().to_csv(run_dir / 'reports/fairness_glossary.csv', index=False)

        # ---------------- ECOA / Regulation B gate ----------------
        # The fairness reports measure disparity; this decides whether what they
        # measured is lawful. Without it the amplification finding is reported and
        # nothing stops the version being promoted on criteria that never look at
        # a prohibited basis.
        from pipeline.legal import ComplianceGate, LegalEvidence
        group_labels = tuple(sorted({str(g['group'])
                                     for axis in fairness['lightgbm_tuned']['axes'].values()
                                     for g in (axis.get('groups') or [])}))
        scoring_rows = min(args.legal_scoring_rows, len(X['holdout']))
        compliance = ComplianceGate().evaluate(LegalEvidence(
            features=FEATURES,
            proxy_probe=fairness['lightgbm_tuned'].get('proxy_probe'),
            decomposition=decomposition,
            artifacts={'run.json': manifest, 'fairness.json': fairness,
                       'bias_decomposition.json': decomposition},
            score_fn=challenger.score_denial,
            scoring_features=X['holdout'].head(scoring_rows),
            demographics=protected['holdout'].head(scoring_rows),
            group_labels=group_labels, model_key='lightgbm_tuned',
            run_id=os.getenv('DOMINO_RUN_ID', ''), source=str(run_dir)))
        (run_dir / 'reports/legal_compliance.json').write_text(
            json.dumps(compliance.to_dict(), indent=2, default=str))
        manifest['legal_compliance'] = {
            'decision': 'pass' if compliance.passed else 'fail',
            'failed_criteria': [c.name for c in compliance.failures]}
        print('[hmda-v2] ECOA gate: '
              + ('PASS' if compliance.passed else
                 'FAIL on ' + ', '.join(c.name for c in compliance.failures)), flush=True)
        manifest['bias_headline'] = bias_headline(decomposition, 'derived_race')
        print('[hmda-v2] ' + str(manifest['bias_headline'])[:300], flush=True)
        summary = summary_table(fairness['lightgbm_tuned'])
        summary.to_csv(run_dir / 'reports/fairness_summary.csv', index=False)
        for axis in PROTECTED_COLUMNS:
            frame_axis = to_frame(fairness['lightgbm_tuned'], axis)
            if not frame_axis.empty:
                frame_axis.to_csv(run_dir / f'reports/fairness_{axis}.csv', index=False)
        manifest['fairness_headline'] = summary.to_dict(orient='records')

        # ---------------- persist models ----------------
        pipeline_object = challenger.to_sklearn_pipeline()
        joblib.dump(baseline_scorer, run_dir / 'models/logistic_regression.joblib')
        joblib.dump(pipeline_object, run_dir / 'models/lightgbm_denial_pipeline.joblib')
        reloaded = joblib.load(run_dir / 'models/lightgbm_denial_pipeline.joblib')
        if not np.allclose(reloaded.predict_proba(X['holdout'])[:, 1], challenger_scores['holdout'], atol=0):
            raise ValueError('Serialized LightGBM pipeline does not reproduce its own holdout scores')

        model_card = {
            'name': REGISTERED_MODEL_NAME,
            'task': 'Binary classification of HMDA mortgage application denial',
            'target': TARGET_NOTE,
            'features': FEATURES,
            'numeric_features': MODEL_NUMERIC,
            'categorical_features': CATEGORICAL_FEATURES,
            'excluded_leaky_fields': LEAKY_COLUMNS,
            'excluded_protected_attributes': list(PROTECTED_COLUMNS),
            'training_years': TRAIN_YEARS, 'validation_year': VALIDATION_YEAR, 'holdout_year': HOLDOUT_YEAR,
            'hyperparameters': search['best_params'],
            'best_iteration': challenger.best_iteration_,
            'operating_threshold': challenger_threshold,
            'calibration': 'Platt scaling on the 2024 validation split' if args.calibrate else 'none',
            'threshold_rule': challenger_threshold_report['rule'],
            'holdout_metrics': {k: results['lightgbm_tuned']['holdout'][k] for k in
                                ['roc_auc', 'auc_pr', 'denial_recall', 'denial_precision',
                                 'balanced_accuracy', 'brier_score']},
            'intended_use': ('Retrospective fair-lending research and monitoring on historical public '
                             'HMDA records. Not an underwriting system and not a decision service for '
                             'individual applicants.'),
            'known_limitations': comparison['caveat'] + ' ' + fairness['lightgbm_tuned']['limitations'],
            'model_sha256': sha256(run_dir / 'models/lightgbm_denial_pipeline.joblib'),
        }
        (run_dir / 'models/model_card.json').write_text(json.dumps(model_card, indent=2, default=str))

        # ---------------- tracking + registry ----------------
        if mlflow is not None:
            from pipeline.tracking import domino_tags, flatten_metrics, register_lightgbm
            for name in results:
                with mlflow.start_run(run_name=name, nested=True,
                                      tags=domino_tags({'hmda.stage': 'model', 'hmda.model': name})):
                    mlflow.log_params({'model': name, 'threshold': results[name]['holdout']['threshold'],
                                       'threshold_rule': args.threshold_rule})
                    if name == 'lightgbm_tuned':
                        mlflow.log_params({f'lgbm.{k}': v for k, v in search['best_params'].items()})
                        mlflow.log_param('lgbm.best_iteration', challenger.best_iteration_)
                        mlflow.log_param('tuning.sampler', args.sampler)
                        mlflow.log_param('tuning.trials_completed', search['trial_states']['COMPLETE'])
                        mlflow.log_param('tuning.trials_pruned', search['trial_states']['PRUNED'])
                    else:
                        mlflow.log_param('lr.family', baseline_search['selected_family'])
                        mlflow.log_params(linear_params)
                        mlflow.log_metrics(linear_metrics)
                    mlflow.log_metrics(flatten_metrics('validation', results[name]['validation']))
                    mlflow.log_metrics(flatten_metrics('holdout', results[name]['holdout']))
            mlflow.log_metrics({f'holdout.{row["model"]}.{k}': float(row[k])
                                for row in table.to_dict(orient='records')
                                for k in ['roc_auc', 'auc_pr', 'denial_recall']
                                if row[k] is not None})
            for relative in ['reports/model_comparison.json', 'reports/model_comparison.csv',
                             'reports/fairness.json', 'reports/fairness_summary.csv',
                             'reports/shap_lightgbm.json', 'reports/shap_importance.csv',
                             'reports/logistic_coefficients.json', 'reports/logistic_coefficients.csv',
                             'reports/interpretation.json', 'reports/interpretation.txt',
                             'reports/bias_decomposition.json', 'reports/fairness_glossary.csv',
                             'reports/model_selection.json', 'reports/model_selection.md',
                             'reports/legal_compliance.json',
                             'models/model_card.json']:
                mlflow.log_artifact(str(run_dir / relative), artifact_path=str(Path(relative).parent))
            for plot in sorted((run_dir / 'plots').glob('*.png')):
                mlflow.log_artifact(str(plot), artifact_path='plots')
            for path in sorted((run_dir / 'reports').glob('*.csv')):
                mlflow.log_artifact(str(path), artifact_path='reports')

            if args.register:
                from pipeline.serving import HMDADenialScorer, scoring_example, scoring_signature
                example = scoring_example()
                scorer = HMDADenialScorer(pipeline_object, challenger_threshold, model_card)
                signature = scoring_signature(scorer.predict(None, example))
                info, version = register_lightgbm(
                    mlflow, pipeline_object, example, signature, args.registered_model_name,
                    threshold=challenger_threshold, metadata=model_card,
                    description=(f"HMDA denial classifier (LightGBM, tuned with Optuna). "
                                 f"Holdout {HOLDOUT_YEAR}: ROC-AUC "
                                 f"{results['lightgbm_tuned']['holdout']['roc_auc']:.4f}, AUC-PR "
                                 f"{results['lightgbm_tuned']['holdout']['auc_pr']:.4f}, denial recall "
                                 f"{results['lightgbm_tuned']['holdout']['denial_recall']:.4f} at "
                                 f"threshold {challenger_threshold:.2f}. Leaky fields "
                                 f"(denial_reason*, interest_rate, rate_spread, loan costs, AUS results) "
                                 f"are excluded by policy; demographics are excluded from features."),
                    tags={'hmda.pipeline_version': 'v2',
                          'hmda.holdout_roc_auc': round(results['lightgbm_tuned']['holdout']['roc_auc'], 6),
                          'hmda.holdout_auc_pr': round(results['lightgbm_tuned']['holdout']['auc_pr'], 6),
                          'hmda.holdout_denial_recall': round(results['lightgbm_tuned']['holdout']['denial_recall'], 6),
                          'hmda.threshold': challenger_threshold,
                          'hmda.model_sha256': model_card['model_sha256']})
                manifest['registered_model'] = {'name': args.registered_model_name, 'version': version,
                                                'model_uri': getattr(info, 'model_uri', None)}
                print(f'[hmda-v2] registered {args.registered_model_name} version {version}', flush=True)

            manifest['tracking']['status'] = 'logged'

        manifest['results'] = {name: {'validation': payload['validation'], 'holdout': payload['holdout']}
                               for name, payload in results.items()}
        manifest['comparison_headline'] = comparison['headline']
        manifest['model_card'] = model_card
        manifest['artifact_sha256'] = {str(p.relative_to(run_dir)): sha256(p)
                                       for p in sorted(run_dir.rglob('*')) if p.is_file()}
        manifest['status'] = 'succeeded'
    except Exception as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        manifest['finished_at'] = utc_now()
        (run_dir / 'run.json').write_text(json.dumps(manifest, indent=2, default=str))
        if parent_run is not None:
            try:
                mlflow.set_tag('hmda.status', manifest['status'])
                mlflow.log_artifact(str(run_dir / 'run.json'))
                mlflow.end_run(status='FINISHED' if manifest['status'] == 'succeeded' else 'FAILED')
            except Exception as tracking_error:
                print(f'[hmda-v2] tracking teardown failed: {tracking_error}', file=sys.stderr, flush=True)
        print(f"HMDA v2 pipeline {manifest['status'].upper()}: {run_dir}", flush=True)
    return run_dir, manifest


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', default=None, help='Directory holding hmda_<year>.parquet')
    p.add_argument('--splits-dir', default=None,
                   help='Directory holding pre-built train/validation/holdout.parquet from '
                        'jobs/build_clean_splits.py; skips in-process cleaning entirely')
    p.add_argument('--bootstrap-rows', type=int, default=200_000,
                   help='Cap on rows used for bootstrap intervals. The intervals are a '
                        'resampling approximation, so beyond a few hundred thousand rows the '
                        'extra precision is invisible and the cost is not')
    p.add_argument('--output-root', default=str(OUTPUT_ROOT))
    p.add_argument('--trials', type=int, default=40, help='Optuna trial budget')
    p.add_argument('--timeout', type=int, default=1800, help='Optuna wall-clock budget in seconds')
    p.add_argument('--sampler', choices=['tpe', 'random'], default='tpe',
                   help='tpe = Optuna TPE; random = plain random search over the same space')
    p.add_argument('--patience', type=int, default=15, help='Stop the study after N non-improving trials')
    p.add_argument('--early-stopping-rounds', type=int, default=150)
    p.add_argument('--threshold-rule', choices=['denial_f1', 'balanced_accuracy'], default='denial_f1')
    p.add_argument('--min-denial-recall', type=float, default=None,
                   help='Optional recall floor applied during threshold selection')
    p.add_argument('--shap-rows', type=int, default=10000)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--tracking', choices=['off', 'required'], default='off')
    p.add_argument('--register', action='store_true', help='Create a Domino Model Registry version')
    p.add_argument('--registered-model-name', default=REGISTERED_MODEL_NAME)
    p.add_argument('--no-calibrate', dest='calibrate', action='store_false',
                   help='Skip Platt scaling; raw class-weighted scores stay uncalibrated')
    p.add_argument('--linear-trials', type=int, default=12,
                   help='Optuna trials per regularised-logistic family')
    p.add_argument('--legal-scoring-rows', type=int, default=500,
                   help='Rows re-scored with demographics attached to prove the scoring path is '
                        'not group-conditional; 500 is ample for a behavioural check')
    p.add_argument('--linear-max-rows', type=int, default=2_000_000,
                   help='Cap on rows the linear family is refitted on. One-hot state_code makes '
                        'the design matrix dense, so 12.2M rows is ~7.8 GB per fit')
    p.add_argument('--linear-timeout', type=int, default=300,
                   help='Per-family wall-clock budget; saga/elastic net is the cost centre')
    p.add_argument('--cost-false-negative', type=float, default=10.0,
                   help='Relative cost of a missed denial, used only for the cost-sensitivity '
                        'table; the ratio is a business input the model cannot supply')
    p.add_argument('--cost-false-positive', type=float, default=1.0,
                   help='Relative cost of a falsely flagged approval')
    p.add_argument('--no-bootstrap', action='store_true')
    p.add_argument('--no-proxy-probe', action='store_true')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.register and args.tracking == 'off':
        raise SystemExit('--register requires --tracking required')
    execute(args)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'HMDA v2 pipeline FAILED: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        raise SystemExit(1)
