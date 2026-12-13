"""MLflow pyfunc wrapper so the registered model *is* the scoring contract.

Registering the bare sklearn pipeline makes the Domino Model API return
`predict()` output - a 0/1 class label with no probability, no threshold and no
reason. Worse, the caller has to reproduce the feature engineering (ratios,
band parsing, missingness indicators) to build a valid input row, and any drift
between their version and `pipeline.cleaning` is silent.

This wrapper moves both problems inside the model: it accepts the raw
application fields, cleans them through the exact training code path, and
returns the calibrated denial probability, the approval probability, the flag at
the frozen operating threshold, and the three features that moved the score.
"""
import mlflow.pyfunc
import numpy as np
import pandas as pd


class HMDADenialScorer(mlflow.pyfunc.PythonModel):
    """Pyfunc model: raw HMDA application fields in, scored decision support out."""

    def __init__(self, pipeline_object=None, threshold=0.5, metadata=None):
        super().__init__()
        self.pipeline_object = pipeline_object
        self.threshold = float(threshold)
        self.metadata = metadata or {}

    # mlflow.pyfunc.PythonModel interface ----------------------------------
    def load_context(self, context):
        return None

    def predict(self, context, model_input, params=None):
        from pipeline.cleaning import SCORING_FIELDS, clean_records

        if isinstance(model_input, dict):
            model_input = pd.DataFrame([model_input])
        frame = pd.DataFrame(model_input).copy()
        extra = [c for c in frame.columns if c not in SCORING_FIELDS]
        if extra:
            raise ValueError(f'Unsupported input fields {sorted(extra)}; accepted: {SCORING_FIELDS}')

        for column in SCORING_FIELDS:
            if column not in frame.columns:
                frame[column] = None
        records = frame[SCORING_FIELDS].where(pd.notna(frame[SCORING_FIELDS]), None).to_dict(orient='records')
        features, _ = clean_records(records)
        probability = self.pipeline_object.predict_proba(features)[:, 1].astype(float)

        out = pd.DataFrame({
            'denial_probability': np.round(probability, 6),
            'approval_probability': np.round(1.0 - probability, 6),
            'flagged_as_denial_risk': probability >= self.threshold,
            'threshold': self.threshold,
        })
        drivers = self._top_factors(features)
        for position in range(3):
            out[f'top_factor_{position + 1}'] = [d[position] if len(d) > position else None for d in drivers]
        return out

    def _top_factors(self, features, top_n=3):
        """Per-row drivers from LightGBM's native prediction contributions."""
        try:
            classifier = self.pipeline_object.named_steps['classifier']
            cast = self.pipeline_object.named_steps['cast']
            booster = getattr(classifier, 'booster_', None)
            contributions = booster.predict(cast.transform(features), pred_contrib=True)
        except Exception:
            return [[] for _ in range(len(features))]
        names = list(features.columns)
        rows = []
        for row in contributions:
            ranked = sorted(zip(names, row[:-1]), key=lambda pair: -abs(pair[1]))[:top_n]
            rows.append([f'{name} {"+" if value > 0 else "-"}{abs(value):.3f}' for name, value in ranked])
        return rows


def scoring_example():
    """A representative raw request, logged with the model to document the shape."""
    from pipeline.cleaning import SCORING_FIELDS
    example = {'loan_amount': 355000.0, 'income': 95.0, 'combined_loan_to_value_ratio': 96.5,
               'property_value': 370000.0, 'loan_term': 360.0, 'debt_to_income_ratio': '43',
               'loan_type': '1', 'total_units': '1', 'state_code': 'GA'}
    return pd.DataFrame([{k: example[k] for k in SCORING_FIELDS}])


def scoring_signature(output_example):
    """Output-only signature: the model validates its own inputs.

    MLflow's input enforcement is the wrong gate here. It refuses a JSON integer
    where the example happened to be a float ("cannot safely convert int64 to
    float64") and refuses nulls for fields that are legitimately absent - HMDA
    reporters omit LTV, term and property value routinely. It also cannot express
    the rule that actually matters: `denial_reason_1` and `derived_race` must be
    *rejected*, not coerced. `clean_records` enforces all of that with messages a
    caller can act on, so the signature carries the output contract and the input
    example documents the shape without policing it.
    """
    from mlflow.models import ModelSignature
    from mlflow.types.utils import _infer_schema
    return ModelSignature(inputs=None, outputs=_infer_schema(output_example))
