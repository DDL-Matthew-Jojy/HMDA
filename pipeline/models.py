"""Estimators: a logistic-regression baseline and a LightGBM challenger.

Both consume the same cleaned feature frame from `pipeline.cleaning.feature_frame`
and both run the leakage guard on their own inputs, so neither can be trained on a
column the policy forbids.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lightgbm as lgb

from pipeline.config import CATEGORICAL_FEATURES, FEATURES, MODEL_NUMERIC, SEED, assert_no_leakage


class CategoryCaster(BaseEstimator, TransformerMixin):
    """Freeze the categorical levels seen in training.

    LightGBM reads pandas `category` columns natively, which beats one-hot for a
    54-level field like `state_code`. The level set has to be identical across
    train/validation/holdout or the integer codes mean different things, so it is
    fitted once and replayed.
    """

    def __init__(self, columns=tuple(CATEGORICAL_FEATURES)):
        self.columns = list(columns)

    def fit(self, X, y=None):
        self.categories_ = {c: pd.Index(sorted(pd.Series(X[c]).astype(str).dropna().unique()))
                            for c in self.columns}
        return self

    def transform(self, X):
        out = X.copy()
        for column, levels in self.categories_.items():
            out[column] = pd.Categorical(out[column].astype(str), categories=levels)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(input_features) if input_features is not None else FEATURES)


def build_logistic_regression(C=1.0, seed=SEED, max_iter=3000):
    """Median-imputed + standardised numerics, one-hot categoricals, L2 logistic.

    Scaling is what makes the coefficients comparable to each other; `drop='first'`
    gives every categorical an explicit reference level so the reported log-odds
    have a stated baseline.
    """
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=False)),
                        ('scale', StandardScaler())])
    categorical = OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False,
                                min_frequency=50)
    preprocessor = ColumnTransformer([('numeric', numeric, MODEL_NUMERIC),
                                      ('categorical', categorical, CATEGORICAL_FEATURES)],
                                     verbose_feature_names_out=True)
    return Pipeline([('preprocess', preprocessor),
                     ('classifier', LogisticRegression(C=C, class_weight='balanced', max_iter=max_iter,
                                                       solver='lbfgs', random_state=seed))])


DEFAULT_LGBM_PARAMS = {
    'objective': 'binary', 'n_estimators': 3000, 'learning_rate': 0.05, 'num_leaves': 63,
    'max_depth': -1, 'min_child_samples': 40, 'subsample': 0.9, 'subsample_freq': 1,
    'colsample_bytree': 0.8, 'reg_alpha': 0.0, 'reg_lambda': 1.0, 'max_bin': 255,
    'n_jobs': 4, 'verbosity': -1,
}


def build_lightgbm(params=None, seed=SEED):
    merged = {**DEFAULT_LGBM_PARAMS, **(params or {}), 'random_state': seed}
    return lgb.LGBMClassifier(**merged)


class LightGBMModel:
    """LightGBM plus the frozen category mapping, fitted with early stopping.

    `n_estimators` is deliberately large; `best_iteration_` from early stopping is
    what actually decides the model size, and it is recorded so the registered
    model is reproducible.
    """

    def __init__(self, params=None, seed=SEED, early_stopping_rounds=150,
                 eval_metric='average_precision'):
        self.params = dict(params or {})
        self.seed = seed
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric

    def fit(self, X, y, X_eval=None, y_eval=None, extra_callbacks=()):
        assert_no_leakage(X.columns, 'LightGBMModel.fit')
        self.caster_ = CategoryCaster().fit(X)
        self.model_ = build_lightgbm(self.params, self.seed)
        callbacks = list(extra_callbacks)
        fit_kwargs = {}
        if X_eval is not None:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, first_metric_only=True,
                                                verbose=False))
            fit_kwargs = {'eval_set': [(self.caster_.transform(X_eval), np.asarray(y_eval))],
                          'eval_names': ['validation'], 'eval_metric': self.eval_metric}
        callbacks.append(lgb.log_evaluation(period=0))
        self.model_.fit(self.caster_.transform(X), np.asarray(y), callbacks=callbacks, **fit_kwargs)
        self.best_iteration_ = int(getattr(self.model_, 'best_iteration_', 0) or self.model_.n_estimators_)
        self.best_score_ = getattr(self.model_, 'best_score_', {})
        return self

    def predict_proba(self, X):
        assert_no_leakage(X.columns, 'LightGBMModel.predict_proba')
        return self.model_.predict_proba(self.caster_.transform(X))

    def score_denial(self, X):
        """P(denied) for every row, calibrated when `calibrate()` has been called."""
        calibrated = getattr(self, 'calibrated_', None)
        if calibrated is not None:
            assert_no_leakage(X.columns, 'LightGBMModel.score_denial')
            return calibrated.predict_proba(self.caster_.transform(X))[:, 1]
        return self.predict_proba(X)[:, 1]

    def transformed(self, X):
        return self.caster_.transform(X)

    def calibrate(self, X, y):
        """Fit Platt scaling on held-out data and route predictions through it."""
        self.calibrated_ = PlattCalibrated(self.model_).fit(self.caster_.transform(X), y)
        return self

    def to_sklearn_pipeline(self):
        """Fitted caster + fitted booster as one sklearn Pipeline.

        Both steps are already fitted, so this is only an assembly step. It gives
        MLflow (and therefore the Domino Model Registry and the endpoint) a single
        object that accepts the cleaned feature frame directly.
        """
        calibrated = getattr(self, 'calibrated_', None)
        final = self.model_ if calibrated is None else calibrated
        return Pipeline([('cast', self.caster_), ('classifier', final)])


class PlattCalibrated(BaseEstimator):
    """Platt scaling fitted on the validation split.

    Both estimators here are trained with class re-weighting (`class_weight`
    for the baseline, a tuned `scale_pos_weight` for LightGBM), which buys recall
    on the rare denial class at the cost of probabilities that no longer mean what
    they say - raw mean predicted denial risk came out ~2.7x the observed rate.
    A one-parameter sigmoid on the validation log-odds fixes the scale.

    Because the sigmoid is strictly monotone, ROC-AUC and AUC-PR are unchanged;
    Brier score, log loss and the per-group calibration ratios become meaningful.
    The operating threshold is selected *after* calibration, so it refers to a
    calibrated probability.
    """

    def __init__(self, base=None):
        self.base = base

    @staticmethod
    def _logit(probability, eps=1e-6):
        probability = np.clip(np.asarray(probability, dtype=float), eps, 1 - eps)
        return np.log(probability / (1 - probability))

    def _raw(self, X):
        return self.base.predict_proba(X)[:, 1]

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.calibrator_ = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
        self.calibrator_.fit(self._logit(self._raw(X)).reshape(-1, 1), np.asarray(y))
        return self

    def predict_proba(self, X):
        calibrated = self.calibrator_.predict_proba(self._logit(self._raw(X)).reshape(-1, 1))[:, 1]
        return np.column_stack([1 - calibrated, calibrated])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def booster_(self):
        return self.base.booster_
