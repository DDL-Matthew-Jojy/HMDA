"""Feature contract, leakage policy and split definition for the HMDA v2 pipeline.

Everything that decides *what the model is allowed to see* lives here so it can be
audited in one place. `assert_no_leakage` is called on every frame that reaches an
estimator, so adding a column anywhere else cannot quietly reintroduce a leak.
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]

# Mounted Domino Dataset first, then a local staging copy for workspace runs.
DATASET_DIR = Path(os.getenv('HMDA_V2_DATA_DIR', '/mnt/data/HMDA-Loan-Analysis'))
STAGING_DIR = Path(os.getenv('HMDA_V2_STAGING_DIR', '/mnt/artifacts/hmda-v2-staging'))
OUTPUT_ROOT = Path(os.getenv('HMDA_V2_OUTPUT_ROOT', '/mnt/artifacts/hmda-v2'))

YEARS = list(range(2021, 2026))
TRAIN_YEARS, VALIDATION_YEAR, HOLDOUT_YEAR = [2021, 2022, 2023], 2024, 2025

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
# HMDA action_taken: 1 originated, 2 approved but not accepted, 3 denied.
# The v2 model predicts P(denied) so that AUC-PR and recall describe the rare,
# decision-relevant class directly instead of the 91% majority class.
TARGET = 'denied'
TARGET_NOTE = ('denied = 1 when action_taken == 3; 0 when action_taken in (1, 2). '
               'This inverts the v1 `approved` label so the positive class is the minority '
               'class (~8.7% prevalence). ROC-AUC is unchanged by the flip; AUC-PR and recall '
               'now refer to denials. Approval-framed rates are reported alongside.')

# ---------------------------------------------------------------------------
# Leakage policy
# ---------------------------------------------------------------------------
# Columns that encode the outcome, are only populated after a decision, or are
# priced from the decision. Each is blocked with its reason; the guard below
# matches on exact name and on the documented prefixes.
LEAKY_COLUMNS = {
    'action_taken': 'the decision itself',
    'approved': 'v1 label derived from action_taken',
    'denied': 'v2 label derived from action_taken',
    'denial_reason': 'only populated for denied applications',
    'denial_reason_1': 'only populated for denied applications (code 10 == not applicable == approved)',
    'denial_reason_2': 'only populated for denied applications',
    'denial_reason_3': 'only populated for denied applications',
    'denial_reason_4': 'only populated for denied applications',
    'interest_rate': 'priced only once a loan is approved/originated',
    'rate_spread': 'derived from the interest rate of an originated loan',
    'total_loan_costs': 'disclosed on originated loans only',
    'total_points_and_fees': 'disclosed on originated loans only',
    'origination_charges': 'disclosed on originated loans only',
    'discount_points': 'disclosed on originated loans only',
    'lender_credits': 'disclosed on originated loans only',
    'loan_costs': 'disclosed on originated loans only',
    'purchaser_type': 'secondary-market sale happens after origination',
    'hoepa_status': 'determined from the originated loan terms',
    'initially_payable_to_institution': 'reported for originated loans',
    'submission_of_application': 'post-decision reporting field',
    'aus_1': 'automated underwriting result is the decision upstream of action_taken',
    'aus_2': 'automated underwriting result',
    'aus_3': 'automated underwriting result',
    'aus_4': 'automated underwriting result',
    'aus_5': 'automated underwriting result',
}
LEAKY_PREFIXES = ('denial_reason', 'aus_', 'interest_rate', 'rate_spread')

# Protected attributes: held out of the feature matrix, retained for fairness analysis.
PROTECTED_COLUMNS = {
    'derived_race': 'Race',
    'derived_ethnicity': 'Ethnicity',
    'derived_sex': 'Sex',
    'applicant_age': 'Age band',
}
# Raw applicant_* codes duplicate the derived fields; excluded from features too.
PROTECTED_RAW = ['applicant_race_1', 'applicant_ethnicity_1', 'applicant_sex']

# Identifiers and near-identifiers. `lei` is the lender; tract/county are
# fine-grained geography that acts as a race proxy. Excluded from features.
IDENTIFIER_COLUMNS = ['lei', 'census_tract', 'county_code', 'activity_year', 'source_year', 'year']

# Cohort filters that are constant by construction (purchase / first lien /
# principal residence / site-built), so they carry zero signal.
CONSTANT_BY_COHORT = ['loan_purpose', 'lien_status', 'occupancy_type', 'construction_method']

# ---------------------------------------------------------------------------
# Feature matrix produced by pipeline.cleaning.clean()
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    'loan_amount',            # USD, HMDA midpoint-rounded
    'income_thousands',       # USD thousands as reported
    'ltv',                    # combined loan-to-value, percent
    'property_value',         # USD, HMDA midpoint-rounded
    'loan_term_months',
    'dti_pct',                # parsed to a numeric percent (band midpoint where banded)
    'loan_to_income',         # engineered: loan_amount / (income_thousands * 1000)
    'loan_to_property_value',  # engineered: loan_amount / property_value
]
INDICATOR_FEATURES = [
    'income_missing', 'ltv_missing', 'property_value_missing',
    'loan_term_missing', 'dti_missing', 'income_nonpositive', 'reporter_claimed_exempt',
]
CATEGORICAL_FEATURES = [
    'loan_type',      # 1 conventional, 2 FHA, 3 VA, 4 RHS/FSA
    'total_units',
    'dti_band',       # normalized band label, keeps the regulatory bucketing
    'state_code',     # geography; see docs for the proxy caveat
]
FEATURES = NUMERIC_FEATURES + INDICATOR_FEATURES + CATEGORICAL_FEATURES
MODEL_NUMERIC = NUMERIC_FEATURES + INDICATOR_FEATURES

LOAN_TYPE_LABELS = {'1': 'Conventional', '2': 'FHA-insured', '3': 'VA-guaranteed', '4': 'RHS/FSA-guaranteed'}

# Physically implausible or sentinel values rejected during cleaning.
VALID_RANGES = {
    'loan_amount': (1_000, 50_000_000),
    'property_value': (5_000, 100_000_000),
    'ltv': (0.1, 250.0),
    'loan_term_months': (1, 600),
    'dti_pct': (0.0, 200.0),
    'income_thousands': (-10_000, 100_000),
}
SENTINELS = {'exempt', 'na', 'n/a', 'none', '', 'nan', '8888', '9999', '1111'}

SEED = 42


def assert_no_leakage(columns, where):
    """Raise if any outcome-bearing column reached a model input. Fail closed."""
    found = []
    for column in columns:
        name = str(column).lower()
        base = name.split('__')[-1]  # survives sklearn ColumnTransformer prefixes
        for candidate in (name, base):
            if candidate in LEAKY_COLUMNS or candidate.startswith(LEAKY_PREFIXES):
                found.append((column, LEAKY_COLUMNS.get(candidate, 'matched blocked prefix')))
                break
    if found:
        detail = '; '.join(f'{c} ({why})' for c, why in found)
        raise ValueError(f'Leakage guard tripped in {where}: {detail}')
    return True
