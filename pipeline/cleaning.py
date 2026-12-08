"""Load the raw HMDA cohort and produce a leakage-free, typed feature frame.

The v1 code fed six raw string columns straight into a one-hot encoder, so
`Exempt`, `NA` and genuine missingness all became ordinary categories, the
debt-to-income field became 21 unordered labels, and `denial_reason_1` sat in the
Dataset next to the features. `clean()` fixes those and records exactly what it
changed in a cleaning report, which is logged alongside the model.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import (CONSTANT_BY_COHORT, FEATURES, IDENTIFIER_COLUMNS, LEAKY_COLUMNS,
                             PROTECTED_COLUMNS, PROTECTED_RAW, SENTINELS, TARGET, VALID_RANGES,
                             YEARS, assert_no_leakage)

# HMDA reports an exact ratio only for 36-49; everything else arrives banded.
DTI_BANDS = OrderedDict([
    ('<20%', (0.0, 20.0, 15.0)),
    ('20%-<30%', (20.0, 30.0, 25.0)),
    ('30%-<36%', (30.0, 36.0, 33.0)),
    ('36%-<50%', (36.0, 50.0, 43.0)),
    ('50%-60%', (50.0, 60.0, 55.0)),
    ('>60%', (60.0, 200.0, 65.0)),
])
DTI_BAND_ORDER = list(DTI_BANDS) + ['Missing']
AGE_SENTINELS = {'8888', '9999', 'NA', ''}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _to_numeric(series):
    """Coerce an object column to float, treating HMDA sentinels as missing."""
    text = series.astype('string').str.strip()
    sentinel = text.str.lower().isin(SENTINELS) | text.isna()
    numeric = pd.to_numeric(text.where(~sentinel), errors='coerce')
    return numeric.astype(float).replace([np.inf, -np.inf], np.nan), sentinel.fillna(True)


def _clip_to_range(series, name, report):
    low, high = VALID_RANGES[name]
    out_of_range = series.notna() & ((series < low) | (series > high))
    report['out_of_range'][name] = int(out_of_range.sum())
    return series.mask(out_of_range)


def _parse_dti(series, report):
    """Split the mixed band/exact DTI column into a numeric percent and a band label."""
    text = series.astype('string').str.strip()
    exempt = text.str.lower().eq('exempt').fillna(False)
    exact = pd.to_numeric(text, errors='coerce')

    numeric = exact.astype(float)
    band = pd.Series(pd.NA, index=series.index, dtype='string')
    for label, (low, high, midpoint) in DTI_BANDS.items():
        matched = text.eq(label).fillna(False)
        numeric = numeric.mask(matched, midpoint)
        band = band.mask(matched, label)
    # Fold the exact 36-49 reports into the band they belong to, so the
    # categorical view stays the regulatory bucketing rather than 14 integers.
    for label, (low, high, _) in DTI_BANDS.items():
        inside = exact.notna() & exact.ge(low) & exact.lt(high) if label != '>60%' else exact.ge(60)
        band = band.mask(inside.fillna(False) & band.isna(), label)

    report['dti']['exempt'] = int(exempt.sum())
    report['dti']['exact_reported'] = int(exact.notna().sum())
    report['dti']['banded_reported'] = int(band.notna().sum() - exact.notna().sum())
    return numeric, band.fillna('Missing').astype(str)


def _age_band(series):
    text = series.astype('string').str.strip()
    return text.where(~text.isin(AGE_SENTINELS) & text.notna(), 'Age Not Available').astype(str)


def clean(frame, year=None):
    """Return (features+protected+target frame, cleaning report) for one raw year."""
    report = {'year': year, 'input_rows': int(len(frame)),
              'dropped': {}, 'out_of_range': {}, 'dti': {}, 'missing_after_clean': {}}

    raw = frame.copy()
    duplicates = int(raw.duplicated().sum())
    raw = raw.drop_duplicates()
    report['dropped']['exact_duplicate_rows'] = duplicates

    action = pd.to_numeric(raw.get('action_taken'), errors='coerce')
    valid_action = action.isin([1, 2, 3])
    report['dropped']['invalid_action_taken'] = int((~valid_action).sum())
    raw, action = raw.loc[valid_action], action.loc[valid_action]

    out = pd.DataFrame(index=raw.index)
    out[TARGET] = action.eq(3).astype(int)
    out['action_taken'] = action.astype(int)  # retained for reporting, dropped before modelling

    # --- numeric features -------------------------------------------------
    loan_amount, _ = _to_numeric(raw['loan_amount'])
    income, income_sentinel = _to_numeric(raw['income'])
    ltv, ltv_sentinel = _to_numeric(raw['combined_loan_to_value_ratio'])
    property_value, pv_sentinel = _to_numeric(raw['property_value'])
    loan_term, term_sentinel = _to_numeric(raw['loan_term'])

    out['loan_amount'] = _clip_to_range(loan_amount, 'loan_amount', report)
    out['income_thousands'] = _clip_to_range(income, 'income_thousands', report)
    out['ltv'] = _clip_to_range(ltv, 'ltv', report)
    out['property_value'] = _clip_to_range(property_value, 'property_value', report)
    out['loan_term_months'] = _clip_to_range(loan_term, 'loan_term_months', report)

    dti_pct, dti_band = _parse_dti(raw['debt_to_income_ratio'], report)
    out['dti_pct'] = _clip_to_range(dti_pct, 'dti_pct', report)
    out['dti_band'] = pd.Categorical(dti_band, categories=DTI_BAND_ORDER)

    # --- engineered ratios ------------------------------------------------
    income_dollars = out['income_thousands'] * 1_000
    out['loan_to_income'] = (out['loan_amount'] / income_dollars.where(income_dollars > 0)).replace([np.inf, -np.inf], np.nan)
    out['loan_to_property_value'] = (out['loan_amount'] / out['property_value'].where(out['property_value'] > 0)).replace([np.inf, -np.inf], np.nan)

    # --- missingness / exemption indicators -------------------------------
    # "Exempt" is a reporter choice (small institutions), not a borrower trait,
    # so it is modelled explicitly instead of being imputed away silently.
    exempt_text = pd.concat([raw[c].astype('string').str.strip().str.lower()
                             for c in ['combined_loan_to_value_ratio', 'loan_term', 'property_value',
                                       'debt_to_income_ratio']], axis=1)
    out['reporter_claimed_exempt'] = exempt_text.eq('exempt').any(axis=1).astype(int)
    out['income_missing'] = out['income_thousands'].isna().astype(int)
    out['ltv_missing'] = out['ltv'].isna().astype(int)
    out['property_value_missing'] = out['property_value'].isna().astype(int)
    out['loan_term_missing'] = out['loan_term_months'].isna().astype(int)
    out['dti_missing'] = out['dti_pct'].isna().astype(int)
    out['income_nonpositive'] = out['income_thousands'].le(0).fillna(False).astype(int)

    # --- categorical features ---------------------------------------------
    out['loan_type'] = raw['loan_type'].astype('string').str.strip().fillna('Missing').astype(str)
    out['total_units'] = raw['total_units'].astype('string').str.strip().fillna('Missing').astype(str)
    out['state_code'] = raw['state_code'].astype('string').str.strip().replace({'': pd.NA}).fillna('Missing').astype(str)

    # --- protected attributes (never features) ----------------------------
    for column in PROTECTED_COLUMNS:
        if column == 'applicant_age':
            out[column] = _age_band(raw[column]) if column in raw else 'Age Not Available'
        else:
            out[column] = raw[column].astype('string').str.strip().fillna('Missing').astype(str) if column in raw else 'Missing'

    if year is not None:
        out['source_year'] = int(year)
    elif 'activity_year' in raw:
        out['source_year'] = pd.to_numeric(raw['activity_year'], errors='coerce').astype('Int64')
    else:
        out['source_year'] = pd.NA

    # Drop rows with no usable loan size at all - nothing to model.
    unusable = out['loan_amount'].isna()
    report['dropped']['missing_loan_amount'] = int(unusable.sum())
    out = out.loc[~unusable].reset_index(drop=True)

    for column in FEATURES:
        report['missing_after_clean'][column] = int(out[column].isna().sum()) if out[column].dtype.kind in 'fc' else 0
    report['output_rows'] = int(len(out))
    report['denial_rate'] = float(out[TARGET].mean())
    report['dropped_columns'] = {
        'leaky': sorted(set(raw.columns) & set(LEAKY_COLUMNS)),
        'identifier': sorted(set(raw.columns) & set(IDENTIFIER_COLUMNS)),
        'constant_by_cohort': sorted(set(raw.columns) & set(CONSTANT_BY_COHORT)),
        'protected_raw_codes': sorted(set(raw.columns) & set(PROTECTED_RAW)),
    }
    return out, report


def load_raw(data_dir, years=YEARS):
    """Read the mounted yearly Parquet cohort, hashing every input file."""
    data_dir = Path(data_dir)
    frames, hashes = {}, {}
    for year in years:
        path = data_dir / f'hmda_{year}.parquet'
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. Attach the HMDA Dataset or set HMDA_V2_DATA_DIR.')
        hashes[path.name] = sha256(path)
        frames[year] = pd.read_parquet(path)
    return frames, hashes


def clean_all(data_dir, years=YEARS):
    """Clean every year and return (combined frame, manifest)."""
    frames, hashes = load_raw(data_dir, years)
    cleaned, reports = [], []
    for year, frame in frames.items():
        part, report = clean(frame, year)
        cleaned.append(part)
        reports.append(report)
    combined = pd.concat(cleaned, ignore_index=True)
    assert_no_leakage(feature_frame(combined).columns, 'clean_all')
    manifest = {'input_sha256': hashes, 'per_year': reports,
                'rows': int(len(combined)), 'denial_rate': float(combined[TARGET].mean()),
                'features': FEATURES, 'protected': list(PROTECTED_COLUMNS),
                'leakage_policy': LEAKY_COLUMNS}
    return combined, manifest


def feature_frame(frame):
    """The exact columns an estimator is allowed to see."""
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f'Cleaned frame is missing features: {missing}')
    x = frame[FEATURES].copy()
    assert_no_leakage(x.columns, 'feature_frame')
    return x


def split(frame, train_years, validation_year, holdout_year):
    """Temporal split; no row appears in more than one partition."""
    parts = {}
    for name, years in [('train', train_years), ('validation', [validation_year]), ('holdout', [holdout_year])]:
        part = frame[frame.source_year.isin(years)].reset_index(drop=True)
        if part.empty or part[TARGET].nunique() < 2:
            raise ValueError(f'{name} split ({years}) is empty or single-class')
        parts[name] = part
    return parts


def write_manifest(path, manifest):
    Path(path).write_text(json.dumps(manifest, indent=2, default=str))


# ---------------------------------------------------------------------------
# Scoring-time entry point (model endpoint)
# ---------------------------------------------------------------------------
# Raw fields an API caller may supply. Everything else is either derived, leaky,
# or a protected attribute the model is not allowed to receive.
SCORING_FIELDS = ['loan_amount', 'income', 'combined_loan_to_value_ratio', 'property_value',
                  'loan_term', 'debt_to_income_ratio', 'loan_type', 'total_units', 'state_code']
RAW_COLUMNS_FOR_CLEAN = SCORING_FIELDS + ['action_taken'] + list(PROTECTED_COLUMNS)


def clean_records(records, strict=True):
    """Clean a list of raw application dicts into the model's feature frame.

    Shares `clean()` with training, so a request is normalised exactly the way the
    training rows were: same sentinel handling, same DTI band parsing, same
    engineered ratios, same missingness indicators.
    """
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        raise ValueError('Expected a non-empty application object or list of application objects.')
    if len(records) > 1000:
        raise ValueError('At most 1000 applications per request.')

    rows = []
    for position, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f'Application {position} is not an object.')
        unknown = sorted(set(record) - set(SCORING_FIELDS))
        if unknown and strict:
            blocked = [u for u in unknown if u in LEAKY_COLUMNS or u in PROTECTED_COLUMNS]
            reason = ('these fields are excluded by the leakage/fairness policy and are never used: '
                      f'{blocked}') if blocked else f'unrecognised fields: {unknown}'
            raise ValueError(f'Application {position} rejected; {reason}. '
                             f'Accepted fields: {SCORING_FIELDS}')
        row = {column: record.get(column) for column in SCORING_FIELDS}
        # `action_taken` is required by clean() only to build the label, which is
        # discarded here; 1 is a neutral placeholder and never reaches a feature.
        row['action_taken'] = 1
        for column in PROTECTED_COLUMNS:
            row[column] = None
        rows.append(row)

    raw = pd.DataFrame(rows, columns=RAW_COLUMNS_FOR_CLEAN)
    cleaned, report = clean(raw, year=None)
    if len(cleaned) != len(rows):
        raise ValueError('One or more applications were rejected during cleaning; '
                         'loan_amount must be a positive number.')
    return feature_frame(cleaned), report
