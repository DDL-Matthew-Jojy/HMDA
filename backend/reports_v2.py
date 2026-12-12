"""Reader for the v2 pipeline's published artifacts.

Everything the app shows about model quality and group outcomes comes from the
artifacts written by `pipeline/train.py` into the Domino Dataset. Nothing is
recomputed in the app, so the page and the governance record cannot drift
apart. Missing artifacts raise `DataUnavailable` rather than being silently
replaced by a default.
"""
import csv
import json
import os
from functools import cached_property
from pathlib import Path

from backend.data_service import DataUnavailable

# Domino mounts a Dataset at a different path in an App than in a Workspace,
# so resolve rather than hard-code. An explicit HMDA_REPORT_V2_DIR always wins;
# otherwise the first candidate that actually holds the reports is used, and if
# none does the first is kept so the error names a concrete path.
MOUNT_CANDIDATES = (
    '/mnt/data/HMDA-Loan-Analysis/reports-v2',
    '/domino/datasets/local/HMDA-Loan-Analysis/reports-v2',
    '/domino/datasets/HMDA-Loan-Analysis/reports-v2',
    '/mnt/HMDA-Loan-Analysis/reports-v2',
)
MARKER = 'model_comparison.json'


def resolve_report_dir():
    configured = os.getenv('HMDA_REPORT_V2_DIR', '').strip()
    if configured:
        return Path(configured)
    for candidate in MOUNT_CANDIDATES:
        if (Path(candidate) / MARKER).is_file():
            return Path(candidate)
    return Path(MOUNT_CANDIDATES[0])


REPORT_DIR = resolve_report_dir()

DIMENSIONS = {
    'derived_race': 'Race',
    'applicant_age': 'Age',
    'derived_sex': 'Sex',
    'derived_ethnicity': 'Ethnicity',
}

# Groups that describe reporting gaps rather than people. Shown, but never used
# to compute a disparity: a gap against "Race Not Available" is a data-quality
# finding, not a fair-lending one.
NON_GROUPS = {'Race Not Available', 'Free Form Text Only', 'Missing', 'Not Available',
              'Ethnicity Not Available', 'Sex Not Available', 'Age Not Available'}

NUMERIC_FAIRNESS = ['n', 'actual_denials', 'actual_denial_rate', 'actual_approval_rate',
                    'predicted_denial_rate', 'predicted_approval_rate', 'mean_denial_score',
                    'denial_recall', 'denial_precision', 'denial_f1', 'false_positive_rate',
                    'false_negative_rate', 'balanced_accuracy', 'roc_auc', 'auc_pr',
                    'calibration_mean_predicted', 'calibration_observed', 'calibration_ratio',
                    'treatment_equality_fp_over_fn']


def _number(value):
    if value in (None, '', 'nan', 'NaN'):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _flag(value):
    return str(value).strip().lower() in ('true', '1', 'yes')


def _names(value):
    """Field names as a list, whether the artifact stored a list or a mapping.

    model_card has carried both shapes. Leaving the choice to the browser meant
    Object.keys() on a list rendered array indices - "0, 1, 2, 3" - in place of
    the field names, so the shape is settled here instead.
    """
    if isinstance(value, dict):
        return sorted(value)
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return []


def _split(value):
    """Each split entry as a list of years, so the UI can always join them."""
    if not isinstance(value, dict):
        return {}
    out = {}
    for key, years in value.items():
        if isinstance(years, (list, tuple)):
            out[key] = [int(y) for y in years]
        elif years is not None:
            out[key] = [int(years)]
    return out


class Reports:
    def __init__(self, directory=None):
        self.dir = Path(directory) if directory else resolve_report_dir()

    def path(self, name):
        return self.dir / name

    def _json(self, name):
        target = self.path(name)
        if not target.is_file():
            raise DataUnavailable(f'{name} is not present in the mounted report directory. '
                                  'Run the v2 pipeline or mount the Dataset.')
        try:
            with target.open() as handle:
                return json.load(handle)
        except (OSError, ValueError) as exc:
            raise DataUnavailable(f'{name} could not be read.') from exc

    def _csv(self, name):
        target = self.path(name)
        if not target.is_file():
            raise DataUnavailable(f'{name} is not present in the mounted report directory.')
        try:
            with target.open(newline='') as handle:
                return list(csv.DictReader(handle))
        except OSError as exc:
            raise DataUnavailable(f'{name} could not be read.') from exc

    # Artifacts -----------------------------------------------------------
    @cached_property
    def comparison(self):
        return self._json('model_comparison.json')

    @cached_property
    def card(self):
        return self._json('model_card.json')

    @cached_property
    def legal(self):
        return self._json('legal_compliance.json')

    @cached_property
    def decomposition(self):
        return self._json('bias_decomposition.json')

    @cached_property
    def interpretation(self):
        return self._json('interpretation.json')

    @cached_property
    def run(self):
        return self._json('run.json')

    @cached_property
    def shap(self):
        rows = self._csv('shap_importance.csv')
        return [{'feature': r['feature'],
                 'mean_abs_shap': _number(r.get('mean_abs_shap')),
                 'mean_signed_shap': _number(r.get('mean_signed_shap')),
                 'share': _number(r.get('share_of_total_abs_shap'))} for r in rows]

    @cached_property
    def coefficients(self):
        rows = self._csv('logistic_coefficients.csv')
        return [{k: (_number(v) if k != 'feature' else v) for k, v in r.items()} for r in rows]

    @cached_property
    def glossary(self):
        try:
            rows = self._csv('fairness_glossary.csv')
        except DataUnavailable:
            return []
        return [dict(r) for r in rows]

    # Derived views -------------------------------------------------------
    def fairness(self, dimension, min_samples=0):
        if dimension not in DIMENSIONS:
            raise DataUnavailable(f'Unknown dimension {dimension!r}. '
                                  f'Available: {sorted(DIMENSIONS)}')
        rows = []
        for raw in self._csv(f'fairness_{dimension}.csv'):
            row = {'group': raw['group']}
            row.update({key: _number(raw.get(key)) for key in NUMERIC_FAIRNESS})
            row['demographic_unavailable'] = _flag(raw.get('demographic_unavailable'))
            row['small_group'] = _flag(raw.get('small_group'))
            row['reporting_gap'] = row['group'] in NON_GROUPS
            rows.append(row)
        kept = [r for r in rows if (r['n'] or 0) >= min_samples]
        kept.sort(key=lambda r: -(r['n'] or 0))
        return {'dimension': dimension, 'label': DIMENSIONS[dimension], 'rows': kept,
                'excluded_groups': len(rows) - len(kept),
                'source': str(self.path(f'fairness_{dimension}.csv'))}

    def headline(self):
        """The LightGBM-vs-baseline comparison, plus the operating point."""
        table = {row['model']: row for row in self.comparison['table']}
        champion = table.get('lightgbm_tuned', {})
        baseline = table.get('logistic_regression', {})
        return {
            'holdout_year': self.comparison.get('holdout_year'),
            'headline': self.comparison.get('headline'),
            'caveat': self.comparison.get('caveat'),
            'target_note': self.comparison.get('target_note'),
            'training_rows': self.comparison.get('training_rows'),
            'training_rows_note': self.comparison.get('training_rows_note'),
            'champion': champion,
            'baseline': baseline,
            'table': self.comparison['table'],
            'bootstrap_intervals': self.comparison.get('bootstrap_intervals'),
            'paired_bootstrap_difference': self.comparison.get('paired_bootstrap_difference'),
        }

    def model_detail(self):
        card = self.card
        run = self.run
        selection = self._json('model_selection.json').get('selection', {})
        return {
            'name': card.get('name'),
            'algorithm': 'LightGBM, Optuna-tuned, Platt-calibrated',
            'task': card.get('task'),
            'target': card.get('target'),
            'features': card.get('features', []),
            'numeric_features': card.get('numeric_features', []),
            'categorical_features': card.get('categorical_features', []),
            'excluded_leaky_fields': card.get('excluded_leaky_fields', {}),
            'excluded_protected_attributes': _names(card.get('excluded_protected_attributes')),
            'split': _split(run.get('split')),
            'leakage_policy': run.get('leakage_policy'),
            'selection': selection,
            'git': run.get('git'),
            'pipeline_version': run.get('pipeline_version'),
            'shap': self.shap[:12],
            'source': str(self.dir),
        }

    def capacity(self):
        """Capture rate and lift at realistic review capacities.

        The fairest read of a screening model is not its AUC but what it finds
        when a team can only review a small share of files. At 1% capacity this
        model returns ~11x more real denials than random sampling, which is the
        number a reviewer cares about and the one AUC hides.
        """
        interpretation = self.interpretation
        capacity = interpretation.get('review_capacity', {})
        rows = capacity.get('rows', [])
        return {'population': capacity.get('population'),
                'denials': capacity.get('denials'),
                'prevalence': capacity.get('prevalence'),
                'rows': rows,
                'threshold': (interpretation.get('threshold') or {}).get('threshold'),
                'selected': (interpretation.get('threshold') or {}).get('selected', {}),
                'source': str(self.path('interpretation.json'))}

    def compliance(self):
        """Compliance gate result, separating findings from checks that never ran.

        The gate fails closed: a criterion it could not exercise is recorded as
        failed with `observed: null`. Presenting that identically to a measured
        violation would misstate the model in both directions, so the two are
        split here and labelled separately in the UI.
        """
        legal = self.legal
        criteria = legal.get('criteria', [])
        findings, not_exercised = [], []
        for criterion in criteria:
            if criterion.get('passed'):
                continue
            target = not_exercised if criterion.get('observed') is None else findings
            target.append(criterion)
        return {
            'findings': findings,
            'not_exercised': not_exercised,
            'passed_criteria': [c for c in criteria if c.get('passed')],
            'standard': legal.get('standard'),
            'decision': legal.get('decision'),
            'prohibited_bases': legal.get('prohibited_bases', []),
            'illegal_remedies': legal.get('illegal_remedies', []),
            'criteria': legal.get('criteria', []),
            'failed_criteria': legal.get('failed_criteria', []),
            'thresholds': legal.get('thresholds', {}),
            'limitations': legal.get('limitations', []),
            'feature_business_justification': legal.get('feature_business_justification', {}),
            'evaluated_at': legal.get('evaluated_at'),
            'source': str(self.path('legal_compliance.json')),
        }

    def bias(self, dimension):
        """Data gap vs model gap for one axis.

        `axes` is keyed by attribute, and the per-group rows live under
        `data_vs_model`. Rows are sorted by amplification ratio so the groups
        where the model widens an existing gap appear first - that is the
        finding a reviewer is looking for.
        """
        axis = self.decomposition.get('axes', {}).get(dimension)
        if axis is None:
            raise DataUnavailable(f'No bias decomposition recorded for {dimension}.')
        rows = sorted(axis.get('data_vs_model', []),
                      key=lambda r: -(r.get('amplification_ratio') or 0))
        return {'dimension': dimension,
                'label': axis.get('axis_label', DIMENSIONS.get(dimension, dimension)),
                'rows': rows,
                'reference_group': axis.get('reference_group'),
                'reference_rule': axis.get('reference_rule'),
                'legitimate_factors': axis.get('legitimate_factors',
                                               self.decomposition.get('legitimate_factors')),
                'factor_note': self.decomposition.get('factor_note'),
                'does_not_prove': axis.get('does_not_prove',
                                           self.decomposition.get('does_not_prove')),
                'data_vs_model_note': axis.get('data_vs_model_note',
                                               self.decomposition.get('data_vs_model_note')),
                'threshold': axis.get('threshold', self.decomposition.get('threshold')),
                'n': axis.get('n'),
                'source': str(self.path('bias_decomposition.json'))}

    def available(self):
        checks = {}
        for name, probe in [('model_comparison', lambda: self.comparison),
                            ('model_card', lambda: self.card),
                            ('legal_compliance', lambda: self.legal),
                            ('bias_decomposition', lambda: self.decomposition),
                            ('shap_importance', lambda: self.shap),
                            ('fairness', lambda: self.fairness('derived_race'))]:
            try:
                probe()
                checks[name] = 'ready'
            except DataUnavailable as exc:
                checks[name] = str(exc)
        return checks
