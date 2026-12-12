"""Explanations: SHAP for LightGBM, inferential coefficients for the baseline."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import CATEGORICAL_FEATURES, MODEL_NUMERIC, PROTECTED_COLUMNS

MAX_SHAP_ROWS = 10_000


def _matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------------
# LightGBM / SHAP
# ---------------------------------------------------------------------------
def shap_report(model, X, protected=None, output_dir=None, seed=42, max_rows=MAX_SHAP_ROWS):
    """TreeSHAP over the holdout: global ranking, plots, and per-group attribution.

    The per-group block is the part that matters for fair lending: the model never
    sees race or sex, so the question is whether the *features it does see* carry
    systematically different weight for different groups.
    """
    import shap

    frame = model.transformed(X)
    index = np.arange(len(frame))
    if len(frame) > max_rows:
        index = np.random.default_rng(seed).choice(len(frame), max_rows, replace=False)
        index.sort()
    sample = frame.iloc[index]

    explainer = shap.TreeExplainer(model.model_.booster_)
    values = explainer.shap_values(sample)
    if isinstance(values, list):                      # older SHAP returns one array per class
        values = values[1]
    values = np.asarray(values, dtype=float)
    if values.ndim == 3:                              # (rows, features, classes)
        values = values[:, :, -1]
    expected = explainer.expected_value
    expected = float(np.asarray(expected).ravel()[-1])

    columns = list(sample.columns)
    mean_abs = np.abs(values).mean(axis=0)
    mean_signed = values.mean(axis=0)
    ranking = (pd.DataFrame({'feature': columns, 'mean_abs_shap': mean_abs,
                             'mean_signed_shap': mean_signed})
               .sort_values('mean_abs_shap', ascending=False).reset_index(drop=True))
    ranking['share_of_total_abs_shap'] = ranking.mean_abs_shap / ranking.mean_abs_shap.sum()

    report = {'explainer': 'shap.TreeExplainer (TreeSHAP, log-odds output)',
              'rows_explained': int(len(sample)),
              'rows_available': int(len(frame)),
              'expected_value_log_odds': expected,
              'global_ranking': ranking.to_dict(orient='records'),
              'note': ('SHAP values are additive contributions to the log-odds of denial. '
                       'Positive values push an application towards denial.')}

    if protected is not None:
        report['by_group'] = _shap_by_group(values, columns, protected.iloc[index],
                                            ranking.feature.head(8).tolist())

    if output_dir is not None:
        report['plots'] = _shap_plots(shap, values, sample, expected, ranking, Path(output_dir))
    return report, values, sample


def _shap_by_group(values, columns, protected, top_features):
    """Mean SHAP per feature within each protected group, plus the spread."""
    out = {}
    position = {name: i for i, name in enumerate(columns)}
    for column, label in PROTECTED_COLUMNS.items():
        if column not in protected:
            continue
        groups = protected[column].astype(str)
        rows = []
        for group in sorted(groups.unique()):
            mask = groups.eq(group).to_numpy()
            if mask.sum() < 30:
                continue
            row = {'group': group, 'n': int(mask.sum()),
                   'mean_total_shap': float(values[mask].sum(axis=1).mean())}
            for feature in top_features:
                row[f'mean_shap__{feature}'] = float(values[mask, position[feature]].mean())
            rows.append(row)
        spread = {}
        for feature in top_features:
            series = [r[f'mean_shap__{feature}'] for r in rows]
            spread[feature] = float(max(series) - min(series)) if len(series) > 1 else None
        out[column] = {'axis': label, 'rows': rows, 'max_minus_min_mean_shap': spread,
                       'min_group_size': 30}
    return out


def _shap_plots(shap, values, sample, expected, ranking, output_dir):
    plt = _matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    produced = {}

    plt.figure(figsize=(9, 7))
    shap.summary_plot(values, sample, show=False, max_display=18)
    plt.title('TreeSHAP — contribution to log-odds of denial', fontsize=11)
    plt.tight_layout()
    path = output_dir / 'shap_beeswarm.png'
    plt.savefig(path, dpi=140)
    plt.close()
    produced['beeswarm'] = str(path)

    plt.figure(figsize=(9, 6))
    top = ranking.head(18).iloc[::-1]
    plt.barh(top.feature, top.mean_abs_shap, color='#2b6cb0')
    plt.xlabel('mean |SHAP| (log-odds)')
    plt.title('Global feature importance — LightGBM denial model')
    plt.tight_layout()
    path = output_dir / 'shap_importance.png'
    plt.savefig(path, dpi=140)
    plt.close()
    produced['importance_bar'] = str(path)

    for feature in ranking.feature.head(3):
        plt.figure(figsize=(7, 5))
        try:
            shap.dependence_plot(feature, values, sample, show=False, interaction_index=None)
            plt.tight_layout()
            path = output_dir / f'shap_dependence_{feature}.png'
            plt.savefig(path, dpi=140)
            produced[f'dependence_{feature}'] = str(path)
        except Exception as error:                     # categorical columns can refuse to plot
            produced[f'dependence_{feature}'] = f'skipped: {type(error).__name__}: {error}'
        finally:
            plt.close()
    return produced


# ---------------------------------------------------------------------------
# Logistic regression
# ---------------------------------------------------------------------------
def logistic_coefficients(model, X, y, block_rows=500_000):
    """Coefficients with odds ratios and Wald intervals.

    Standard errors come from the inverse Hessian of the *same* penalised,
    class-weighted objective sklearn optimised, so they are approximate: the L2
    penalty shrinks the estimates and the intervals do not account for that
    shrinkage. They are reported to rank reliability, not for formal inference.
    """
    preprocess, classifier = model.named_steps['preprocess'], model.named_steps['classifier']
    names = list(preprocess.get_feature_names_out())
    y = np.asarray(y, dtype=int)

    coefficients = classifier.coef_.ravel()
    intercept = float(classifier.intercept_[0])
    beta = np.concatenate([[intercept], coefficients])

    per_class = None
    if classifier.class_weight == 'balanced':
        counts = np.bincount(y, minlength=2)
        per_class = len(y) / (2 * np.maximum(counts, 1))

    # The Hessian is accumulated in row blocks rather than built from one dense
    # design matrix. One-hot state_code gives ~80 columns, so 12.2M training rows
    # is 7.8 GB for the design, another copy for `column_stack` and a third for
    # the variance-weighted product - 23 GB, which is what killed the full-cohort
    # run at 17.4 GB. Blocking gives the identical matrix at bounded cost, so the
    # standard errors are the full-sample ones, not a sampled approximation.
    width = len(coefficients) + 1
    hessian = np.zeros((width, width), dtype=float)
    for start in range(0, len(y), block_rows):
        stop = min(start + block_rows, len(y))
        block = np.asarray(preprocess.transform(X.iloc[start:stop]), dtype=float)
        augmented = np.empty((len(block), width), dtype=float)
        augmented[:, 0] = 1.0
        augmented[:, 1:] = block
        del block
        probability = 1.0 / (1.0 + np.exp(-(augmented @ beta)))
        variance = probability * (1 - probability)
        if per_class is not None:
            variance *= per_class[y[start:stop]]
        hessian += augmented.T @ (augmented * variance[:, None])
        del augmented, probability, variance
    # Only add the ridge term when a penalty was actually fitted; an unpenalised or
    # L1 fit would otherwise get standard errors for a model nobody estimated.
    if getattr(classifier, 'penalty', None) == 'l2':
        hessian[1:, 1:] += np.eye(len(coefficients)) / max(classifier.C, 1e-12)
    try:
        covariance = np.linalg.inv(hessian)
        standard_error = np.sqrt(np.clip(np.diag(covariance), 0, None))
    except np.linalg.LinAlgError:
        standard_error = np.full(len(coefficients) + 1, np.nan)

    from scipy.stats import norm
    rows = []
    for position, name in enumerate(['intercept'] + names, start=0):
        value = intercept if position == 0 else float(coefficients[position - 1])
        error = float(standard_error[position])
        z = value / error if error and np.isfinite(error) and error > 0 else np.nan
        rows.append({
            'term': name,
            'kind': 'intercept' if position == 0 else ('numeric (standardised)'
                                                       if name.startswith('numeric__') else 'categorical (one-hot)'),
            'coefficient_log_odds': value,
            'odds_ratio': float(np.exp(value)),
            'std_error': error if np.isfinite(error) else None,
            'wald_z': float(z) if np.isfinite(z) else None,
            'p_value': float(2 * norm.sf(abs(z))) if np.isfinite(z) else None,
            'ci95_odds_ratio_lower': float(np.exp(value - 1.96 * error)) if np.isfinite(error) else None,
            'ci95_odds_ratio_upper': float(np.exp(value + 1.96 * error)) if np.isfinite(error) else None,
        })
    table = pd.DataFrame(rows)
    table['abs_coefficient'] = table.coefficient_log_odds.abs()
    table = table.sort_values(['kind', 'abs_coefficient'], ascending=[True, False])

    reference_levels = {}
    encoder = preprocess.named_transformers_['categorical']
    dropped_indices = getattr(encoder, 'drop_idx_', None)
    if dropped_indices is not None:
        for position, column in enumerate(CATEGORICAL_FEATURES):
            dropped = dropped_indices[position]
            if dropped is not None and not pd.isna(dropped):
                reference_levels[column] = str(encoder.categories_[position][int(dropped)])

    return {
        'interpretation': ('Positive log-odds increase the modelled probability of denial. '
                           'Numeric terms are standardised, so each coefficient is the effect of a '
                           'one-standard-deviation move; categorical terms are contrasts against the '
                           'reference level listed below.'),
        'penalty': (f'{classifier.penalty}, C={classifier.C}' if getattr(classifier, 'penalty', None)
                    else 'none (unpenalised reference fit)'),
        'solver': getattr(classifier, 'solver', None),
        'nonzero_terms': int(np.count_nonzero(coefficients)),
        'class_weight': str(classifier.class_weight),
        'standardised_numeric_features': MODEL_NUMERIC,
        'reference_levels': reference_levels,
        'n_terms': len(table),
        'standard_error_caveat': ('Wald intervals from the inverse Hessian of the fitted objective. '
                                  'For an L2 fit they ignore the shrinkage the penalty induces; for an '
                                  'L1 fit the sampling distribution at an exact zero is not normal at '
                                  'all. Indicative for ranking reliability, not formal inference.'),
        'terms': table.drop(columns='abs_coefficient').to_dict(orient='records'),
    }


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, default=str))
