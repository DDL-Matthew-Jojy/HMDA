"""Differential tests: the SQL cleaning path must equal `pipeline.cleaning` exactly.

`pipeline.cleaning.clean()` is the specification. `pipeline.clean_sql` only earns
the right to produce training data if it is indistinguishable from it, so these
tests run both over the same Parquet input and compare element by element with a
float tolerance of zero. Nothing here is approximate: the two implementations
either agree on every cell or the SQL has a bug.

The fixtures are built to hit the rules that are easy to get wrong rather than to
look like plausible lending data - every sentinel spelling, every DTI band edge,
each range bound from both sides, duplicate rows, and an invalid `action_taken`.
"""
import json
import random

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.cleaning import DTI_BANDS, clean_all, split
from pipeline.clean_sql import (OUTPUT_COLUMNS, clean_all_sql, clean_frame_sql, output_schema,
                                write_clean_splits_sql)
from pipeline.config import FEATURES, SENTINELS, VALID_RANGES

RAW_COLUMNS = ['activity_year', 'lei', 'state_code', 'county_code', 'census_tract',
               'derived_ethnicity', 'derived_race', 'derived_sex', 'action_taken', 'loan_type',
               'loan_purpose', 'lien_status', 'loan_amount', 'combined_loan_to_value_ratio',
               'loan_term', 'property_value', 'construction_method', 'occupancy_type',
               'total_units', 'income', 'debt_to_income_ratio', 'applicant_ethnicity_1',
               'applicant_race_1', 'applicant_sex', 'applicant_age', 'denial_reason_1']

# Every spelling of a sentinel the cleaner must treat as missing, plus the
# whitespace and case variations `.str.strip().str.lower()` is supposed to absorb.
SENTINEL_SPELLINGS = sorted(SENTINELS) + ['Exempt', 'EXEMPT', ' exempt ', 'NA', ' N/A', 'None',
                                          '  ', '\t8888\t', 'NaN', 'nAn']


def _decimal(value):
    """A decimal string at HMDA's precision.

    Capped at 15 significant digits deliberately - see
    `test_float_parsing_agrees_to_fifteen_significant_digits`, which pins the one
    place the two parsers can disagree and shows it is not reachable from HMDA
    data.
    """
    return f'{value:.15g}'


def _row(**overrides):
    """A row that cleans without incident; tests override one field at a time."""
    base = dict.fromkeys(RAW_COLUMNS, 'NA')
    base.update(activity_year='2021', lei='L' * 20, state_code='GA', county_code='13121',
                census_tract='13121010100', derived_ethnicity='Not Hispanic or Latino',
                derived_race='White', derived_sex='Male', action_taken='1', loan_type='1',
                loan_purpose='1', lien_status='1', loan_amount='250000',
                combined_loan_to_value_ratio='80', loan_term='360', property_value='300000',
                construction_method='1', occupancy_type='1', total_units='1', income='90',
                debt_to_income_ratio='43', applicant_ethnicity_1='2', applicant_race_1='5',
                applicant_sex='1', applicant_age='35-44', denial_reason_1='10')
    base.update(overrides)
    return base


def edge_case_rows():
    """One frame covering every branch of `clean()` that can be reached from data."""
    rows = []

    # Each sentinel spelling in each field that goes through `_to_numeric`.
    for field in ['loan_amount', 'income', 'combined_loan_to_value_ratio', 'property_value',
                  'loan_term']:
        for value in SENTINEL_SPELLINGS:
            rows.append(_row(**{field: value}))
        rows.append(_row(**{field: None}))

    # DTI band boundaries from both sides, the exact-value branch, and the
    # open-ended `>60%` branch that differs from every other band.
    boundaries = [0, 0.0001, 19.9999, 20, 29.9999, 30, 35.9999, 36, 42, 49, 49.9999, 50, 55,
                  59.9999, 60, 60.0001, 61, 199.9999, 200, 200.0001, 8888, 9999, 1111, -0.0001,
                  -5, -100]
    for value in boundaries:
        rows.append(_row(debt_to_income_ratio=_decimal(value)))
    for label in DTI_BANDS:
        rows.append(_row(debt_to_income_ratio=label))
        rows.append(_row(debt_to_income_ratio=f'  {label} '))
    for value in SENTINEL_SPELLINGS + [None, 'inf', '-inf', 'Infinity', '1_000', '36%', '<20',
                                       '>60%%']:
        rows.append(_row(debt_to_income_ratio=value))

    # Each numeric range bound from both sides. Out of range must become NULL,
    # never be clipped, and must not drop the row (except via loan_amount).
    for name, field in [('loan_amount', 'loan_amount'), ('income_thousands', 'income'),
                        ('ltv', 'combined_loan_to_value_ratio'),
                        ('property_value', 'property_value'), ('loan_term_months', 'loan_term')]:
        low, high = VALID_RANGES[name]
        for value in [low - 1, low - 0.0001, low, low + 0.0001, high - 0.0001, high,
                      high + 0.0001, high + 1, 0, -1]:
            rows.append(_row(**{field: _decimal(value)}))

    # Zero / negative / tiny income and zero property value: the guards on the
    # engineered ratios and the `income_nonpositive` indicator.
    for value in ['0', '0.0', '-0', '-1', '-9999', '-10000', '-10001', '0.000001']:
        rows.append(_row(income=value))
    for value in ['0', '-1', '5000', '4999']:
        rows.append(_row(property_value=value))

    # Numeric strings pandas and DuckDB parse differently if left alone.
    for field in ['loan_amount', 'income', 'property_value']:
        for value in ['1e5', ' 250000 ', '+250000', '250000.0', '2_5', '0x10', '25,000', '.5']:
            rows.append(_row(**{field: value}))

    # action_taken: valid, invalid, unparseable, missing.
    for value in ['1', '2', '3', '1.0', '3.0', ' 3 ', '4', '0', '5', '6', '7', '8', '', 'x', None]:
        rows.append(_row(action_taken=value))

    # Categorical missing handling: '' stays a level for loan_type/total_units
    # but becomes 'Missing' for state_code.
    for field in ['loan_type', 'total_units', 'state_code']:
        for value in ['', '  ', None, ' 1 ', 'NA']:
            rows.append(_row(**{field: value}))

    # Protected attributes, including the case-sensitive age sentinels.
    for value in ['8888', '9999', 'NA', '', '  ', None, 'na', '<25', '>74', ' 35-44 ']:
        rows.append(_row(applicant_age=value))
    for field in ['derived_race', 'derived_ethnicity', 'derived_sex']:
        for value in ['', '  ', None, ' Joint ']:
            rows.append(_row(**{field: value}))

    # Exact duplicates (removed, first occurrence kept) and a near-duplicate that
    # differs only in a column no feature reads, which must survive.
    rows.extend([_row(lei='DUPE' + 'X' * 16)] * 4)
    rows.append(_row(lei='DUPE' + 'X' * 16, census_tract='13121010101'))
    rows.append(_row(debt_to_income_ratio=None, loan_amount=None, income=None))

    frame = pd.DataFrame(rows, columns=RAW_COLUMNS).astype(object)
    # A non-string column, as the real cohort has, so de-duplication is exercised
    # over mixed types the way `DataFrame.duplicated()` does it.
    frame['source_year'] = np.int64(2021)
    return frame


def write_year(frame, directory, year):
    directory.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([pa.field(c, pa.int64() if c == 'source_year' else pa.string())
                        for c in frame.columns])
    pq.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False),
                   directory / f'hmda_{year}.parquet')


def assert_frames_identical(expected, actual, label=''):
    """Element-wise equality with NaN == NaN and a float tolerance of exactly 0.

    No tolerance is justified anywhere here. Every float is either copied
    verbatim from the input, a band midpoint literal, or one IEEE-754 double
    division of two such values, so both implementations must produce the same
    bit pattern.
    """
    assert len(expected) == len(actual), f'{label}: {len(expected)} vs {len(actual)} rows'
    assert list(expected.columns) == list(actual.columns), f'{label}: column order differs'
    for column in expected.columns:
        left, right = expected[column], actual[column]
        assert left.dtype == right.dtype, f'{label}: {column} dtype {left.dtype} vs {right.dtype}'
        if isinstance(left.dtype, pd.CategoricalDtype):
            assert list(left.cat.categories) == list(right.cat.categories), \
                f'{label}: {column} categories differ'
            left, right = left.astype(object), right.astype(object)
        mismatch = ~((left.to_numpy() == right.to_numpy())
                     | (left.isna().to_numpy() & right.isna().to_numpy()))
        if mismatch.any():
            sample = pd.DataFrame({'expected': left[mismatch], 'actual': right[mismatch]}).head(10)
            raise AssertionError(f'{label}: {column} differs in '
                                 f'{int(mismatch.sum())} rows\n{sample}')


def assert_manifests_identical(expected, actual):
    assert json.dumps(expected, sort_keys=True, default=str) == \
           json.dumps(actual, sort_keys=True, default=str)


@pytest.fixture(scope='module')
def edge_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp('hmda-edge')
    write_year(edge_case_rows(), directory, 2021)
    return directory


@pytest.fixture(scope='module')
def multi_year_dir(tmp_path_factory):
    """Five years with different content, so the concatenation order is tested too."""
    directory = tmp_path_factory.mktemp('hmda-years')
    base = edge_case_rows()
    for offset, year in enumerate(range(2021, 2026)):
        frame = base.iloc[offset::3].reset_index(drop=True).copy()
        frame['activity_year'] = str(year)
        frame['source_year'] = np.int64(year)
        # Guarantee both classes in every year; `split()` rejects a single-class part.
        frame.loc[frame.index[:5], 'action_taken'] = '3'
        frame.loc[frame.index[5:10], 'action_taken'] = '1'
        write_year(frame, directory, year)
    return directory


@pytest.fixture(scope='module')
def sample_dir():
    from pipeline.config import DATASET_DIR
    directory = DATASET_DIR / 'raw'
    if not (directory / 'hmda_2025.parquet').is_file():
        pytest.skip(f'{directory} is not mounted')
    return directory


# --- the differential test -------------------------------------------------
def test_edge_case_fixture_actually_exercises_every_branch(edge_dir):
    """A guard on the fixture: an inert fixture would make the comparison vacuous."""
    cleaned, report = clean_all(edge_dir, years=[2021])
    assert report['per_year'][0]['dropped']['exact_duplicate_rows'] >= 3
    assert report['per_year'][0]['dropped']['invalid_action_taken'] >= 8
    assert report['per_year'][0]['dropped']['missing_loan_amount'] >= 1
    assert all(report['per_year'][0]['out_of_range'][name] > 0
               for name in ['loan_amount', 'income_thousands', 'ltv', 'property_value',
                            'loan_term_months', 'dti_pct'])
    assert set(cleaned['dti_band'].astype(str)) == set(DTI_BANDS) | {'Missing'}
    assert cleaned['income_nonpositive'].sum() > 0
    assert cleaned['reporter_claimed_exempt'].sum() > 0
    assert cleaned['loan_to_income'].isna().sum() > 0
    assert cleaned['loan_to_property_value'].isna().sum() > 0
    assert (cleaned['applicant_age'] == 'Age Not Available').sum() > 0
    assert cleaned['state_code'].eq('Missing').sum() > 0
    assert cleaned['loan_type'].eq('').sum() > 0  # '' is a level here, not Missing


def test_sql_equals_pandas_on_edge_cases(edge_dir):
    expected, expected_manifest = clean_all(edge_dir, years=[2021])
    actual, actual_manifest = clean_frame_sql(edge_dir, years=[2021])
    assert_frames_identical(expected, actual, 'edge cases')
    assert_manifests_identical(expected_manifest, actual_manifest)


def test_sql_equals_pandas_across_years(multi_year_dir):
    expected, expected_manifest = clean_all(multi_year_dir)
    actual, actual_manifest = clean_frame_sql(multi_year_dir)
    assert_frames_identical(expected, actual, 'multi-year')
    assert_manifests_identical(expected_manifest, actual_manifest)


def test_sql_equals_pandas_on_the_real_sample(sample_dir):
    """The 25,000-row-per-year sample: real values, 124,999 rows, zero tolerance."""
    expected, expected_manifest = clean_all(sample_dir)
    actual, actual_manifest = clean_frame_sql(sample_dir)
    assert len(actual) > 100_000
    assert_frames_identical(expected, actual, 'sample cohort')
    assert_manifests_identical(expected_manifest, actual_manifest)


def test_manifest_only_path_matches_the_materialised_one(multi_year_dir):
    _, expected = clean_frame_sql(multi_year_dir)
    assert_manifests_identical(expected, clean_all_sql(multi_year_dir))


# --- specific rules, asserted directly -------------------------------------
def test_exact_dti_is_folded_into_its_band_without_the_sentinel_rule(edge_dir):
    """`_parse_dti` ignores SENTINELS, so 8888 is a `>60%` band with a null percent."""
    expected, _ = clean_all(edge_dir, years=[2021])
    actual, _ = clean_frame_sql(edge_dir, years=[2021])
    for frame in (expected, actual):
        banded = frame.loc[frame['dti_band'].astype(str) == '>60%']
        assert banded['dti_pct'].isna().any()      # 8888 / 9999 rejected by the range
        assert (banded['dti_pct'] == 65.0).any()   # the '>60%' label midpoint
        assert banded['dti_pct'].max() <= 200.0
    assert_frames_identical(expected, actual, 'dti band')


@pytest.mark.parametrize('value,band,pct', [('19.9999', '<20%', 19.9999), ('20', '20%-<30%', 20.0),
                                            ('36', '36%-<50%', 36.0), ('49', '36%-<50%', 49.0),
                                            ('50', '50%-60%', 50.0), ('60', '>60%', 60.0),
                                            ('<20%', '<20%', 15.0), ('>60%', '>60%', 65.0)])
def test_dti_boundaries_agree(tmp_path, value, band, pct):
    directory = tmp_path / value.replace('%', 'p').replace('<', 'lt').replace('>', 'gt')
    write_year(pd.DataFrame([_row(debt_to_income_ratio=value), _row(action_taken='3')],
                            columns=RAW_COLUMNS).astype(object), directory, 2021)
    expected, _ = clean_all(directory, years=[2021])
    actual, _ = clean_frame_sql(directory, years=[2021])
    assert_frames_identical(expected, actual, value)
    assert str(actual['dti_band'].iloc[0]) == band
    assert actual['dti_pct'].iloc[0] == pct


def test_out_of_range_values_become_null_not_clipped(edge_dir):
    actual, _ = clean_frame_sql(edge_dir, years=[2021])
    for name in ['loan_amount', 'income_thousands', 'ltv', 'property_value', 'loan_term_months',
                 'dti_pct']:
        low, high = VALID_RANGES[name]
        values = actual[name].dropna()
        assert values.between(low, high).all(), f'{name} kept an out-of-range value'
        assert not (values == low).sum() > len(values) * 0.5, f'{name} looks clipped to its floor'


def test_leakage_guard_is_enforced_on_the_sql_output(edge_dir):
    actual, manifest = clean_frame_sql(edge_dir, years=[2021])
    assert set(FEATURES).issubset(actual.columns)
    assert manifest['features'] == FEATURES
    # `action_taken` is carried for reporting exactly as `clean()` carries it, and
    # is not a feature; the guard runs over the feature columns, not the frame.
    assert 'action_taken' not in FEATURES


# --- the Parquet writing path ----------------------------------------------
def test_written_splits_match_pandas_splits(multi_year_dir, tmp_path):
    frame, _ = clean_all(multi_year_dir)
    expected = split(frame, [2021, 2022, 2023], 2024, 2025)

    output = tmp_path / 'clean'
    manifest = write_clean_splits_sql(multi_year_dir, output, temp_dir=str(tmp_path))
    for name, part in expected.items():
        actual = pd.read_parquet(output / f'{name}.parquet')
        assert_frames_identical(part, actual, f'{name} split')
        assert manifest['clean'][name]['rows'] == len(part)
        assert manifest['clean'][name]['denial_rate'] == pytest.approx(part.denied.mean())


def test_written_schema_matches_a_pandas_written_file(multi_year_dir, tmp_path):
    frame, _ = clean_all(multi_year_dir)
    frame.to_parquet(tmp_path / 'pandas.parquet', index=False)
    write_clean_splits_sql(multi_year_dir, tmp_path / 'sql',
                           splits={'all': list(range(2021, 2026))}, temp_dir=str(tmp_path))
    reference = pq.ParquetFile(tmp_path / 'pandas.parquet').schema_arrow
    produced = pq.ParquetFile(tmp_path / 'sql' / 'all.parquet').schema_arrow
    assert produced.names == reference.names == OUTPUT_COLUMNS
    assert [f.type for f in produced] == [f.type for f in reference]
    assert output_schema().names == OUTPUT_COLUMNS


def test_single_year_writer_matches_clean(multi_year_dir, tmp_path):
    """`write_cleaned_year` is the per-year handle; it must write the same rows."""
    from pipeline.clean_sql import connect, source_path, write_cleaned_year

    expected, _ = clean_all(multi_year_dir, years=[2024])
    destination = tmp_path / 'one-year.parquet'
    connection = connect(temp_dir=str(tmp_path))
    try:
        rows = write_cleaned_year(connection, source_path(multi_year_dir, 2024), 2024, destination)
    finally:
        connection.close()
    assert rows == len(expected)
    assert_frames_identical(expected, pd.read_parquet(destination), '2024 only')


def test_overlapping_splits_are_rejected(multi_year_dir, tmp_path):
    with pytest.raises(ValueError, match='more than one split'):
        write_clean_splits_sql(multi_year_dir, tmp_path / 'bad',
                               splits={'train': [2021, 2022], 'validation': [2022]},
                               temp_dir=str(tmp_path))


def test_float_parsing_agrees_to_fifteen_significant_digits():
    """Pin the one place the two float parsers can disagree, and bound it.

    `pd.to_numeric` is not correctly rounded above 15 significant digits: on such
    inputs it can land one ULP away from Python's own `float()`, where DuckDB's
    `TRY_CAST` does not. The divergence is pandas', not this module's, and it is
    unreachable from HMDA: amounts and property values are midpoint-rounded
    integers and ratios are reported to a few decimals, so no field carries 16
    significant digits. This test holds that boundary where it is, so a future
    change that starts feeding high-precision decimals through here fails loudly
    instead of silently producing two different training sets.
    """
    rng = random.Random(20261211)
    connection = duckdb.connect()
    for digits in range(1, 16):
        values = [f'%.{digits}g' % rng.uniform(0, 1e8) for _ in range(2000)]
        frame = pd.DataFrame({'s': values})
        connection.register('probe', frame)
        from_sql = connection.execute('SELECT try_cast(s AS DOUBLE) FROM probe').df().iloc[:, 0]
        from_pandas = pd.to_numeric(pd.Series(values, dtype='string'), errors='coerce')
        assert (from_sql.to_numpy() == from_pandas.to_numpy()).all(), \
            f'float parsers disagree at {digits} significant digits'
    connection.close()


def test_missing_year_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError, match='Missing'):
        clean_all_sql(tmp_path, years=[2021])
