"""A SQL translation of `pipeline.cleaning.clean()` that runs on the national cohort.

`clean_all()` reads every raw year into pandas and concatenates them. A raw HMDA
row is ~26 Python strings, so the 18.7M-row 2021-2025 cohort needs tens of GB of
object memory before a single feature is computed - more than any workspace here
has, and more than the training Job should spend. This module expresses the same
cleaning rules as a DuckDB query, so the work happens in a columnar engine under
an explicit `memory_limit` and streams to Parquet instead of materialising in
Python.

`pipeline.cleaning.clean()` stays the specification and the scoring path. The
contract here is *equality*, not approximation: `tests/test_clean_sql.py` runs
both implementations over the same input and asserts the frames are identical,
element for element. Any disagreement is a bug in this file.

Rules that are easy to get wrong, and are therefore called out at the SQL below:

* duplicate removal keeps the *first* occurrence, so row order survives - the
  Parquet `file_row_number` carries the pandas index position through the
  aggregation that does the de-duplication.
* `SENTINELS` are matched case-insensitively on the *stripped* text, and only in
  the numeric coercion. `_parse_dti()` deliberately does not consult them, which
  is why an exact DTI of `8888` lands in the `>60%` band with a null `dti_pct`.
* out-of-range values become NULL; they are never clipped to the bound.
* the `>60%` branch of `DTI_BANDS` is open-ended (`>= 60`), unlike every other
  band, which is half-open.

One known divergence, bounded by a test rather than papered over: above 15
significant digits `pd.to_numeric` is not correctly rounded and can land one ULP
away from Python's own `float()`, where DuckDB's `TRY_CAST` does not. HMDA
reports midpoint-rounded integer amounts and ratios to a few decimals, so no
field reaches 16 significant digits and the two parsers agree on every value in
the cohort. `test_float_parsing_agrees_to_fifteen_significant_digits` holds that
boundary where it is.
"""
from collections import OrderedDict
import json
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.cleaning import AGE_SENTINELS, DTI_BAND_ORDER, DTI_BANDS, sha256
from pipeline.config import (CONSTANT_BY_COHORT, FEATURES, HOLDOUT_YEAR, IDENTIFIER_COLUMNS,
                             INDICATOR_FEATURES, LEAKY_COLUMNS, NUMERIC_FEATURES,
                             PROTECTED_COLUMNS, PROTECTED_RAW, SENTINELS, TARGET, TRAIN_YEARS,
                             VALID_RANGES, VALIDATION_YEAR, YEARS, assert_no_leakage)

# The column order `clean()` produces, built from the same constants so the two
# cannot drift. `action_taken` is retained for reporting exactly as it is there.
OUTPUT_COLUMNS = (
    [TARGET, 'action_taken', 'loan_amount', 'income_thousands', 'ltv', 'property_value',
     'loan_term_months', 'dti_pct', 'dti_band', 'loan_to_income', 'loan_to_property_value',
     'reporter_claimed_exempt', 'income_missing', 'ltv_missing', 'property_value_missing',
     'loan_term_missing', 'dti_missing', 'income_nonpositive', 'loan_type', 'total_units',
     'state_code']
    + list(PROTECTED_COLUMNS) + ['source_year'])
INT_COLUMNS = [TARGET, 'action_taken', 'source_year'] + INDICATOR_FEATURES

# (cleaned column, raw column) for the five plain numeric fields.
NUMERIC_SOURCES = [('loan_amount', 'loan_amount'), ('income_thousands', 'income'),
                   ('ltv', 'combined_loan_to_value_ratio'), ('property_value', 'property_value'),
                   ('loan_term_months', 'loan_term')]
RANGE_CHECKED = [name for name, _ in NUMERIC_SOURCES] + ['dti_pct']
EXEMPT_SOURCES = ['combined_loan_to_value_ratio', 'loan_term', 'property_value',
                  'debt_to_income_ratio']
CATEGORICAL_SOURCES = ['loan_type', 'total_units', 'state_code']
# Only these raw columns are read as text; the rest are needed solely to decide
# whether two rows are exact duplicates.
TEXT_SOURCES = sorted({'action_taken', 'debt_to_income_ratio'}
                      | {src for _, src in NUMERIC_SOURCES}
                      | set(EXEMPT_SOURCES) | set(CATEGORICAL_SOURCES) | set(PROTECTED_COLUMNS))

DEFAULT_SPLITS = OrderedDict([('train', list(TRAIN_YEARS)),
                              ('validation', [VALIDATION_YEAR]),
                              ('holdout', [HOLDOUT_YEAR])])
WRITE_BATCH_ROWS = 262_144


# ---------------------------------------------------------------------------
# SQL fragment builders
# ---------------------------------------------------------------------------
def _literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def _in_list(values):
    return '(' + ', '.join(_literal(v) for v in sorted(values)) + ')'


def _strip(expression):
    r"""`pandas.Series.str.strip()`: drop leading/trailing whitespace, keep NULL.

    RE2's `\s` is `[\t\n\f\r ]`, so `\v` is added to cover the same set Python's
    `str.strip()` removes for ASCII input. HMDA text is ASCII; an exotic Unicode
    space would be stripped by pandas and kept here, which the differential test
    would surface as an inequality rather than hide.
    """
    return rf"regexp_replace(CAST({expression} AS VARCHAR), '^[\s\v]+|[\s\v]+$', '', 'g')"


def _out_of_range(column, name):
    low, high = VALID_RANGES[name]
    return f'({column} IS NOT NULL AND ({column} < {low!r} OR {column} > {high!r}))'


def _band_from_exact(exact):
    """Fold an exactly-reported ratio into its band; first match in band order wins."""
    branches = [f'WHEN {exact} >= {low!r}' + ('' if label == '>60%' else f' AND {exact} < {high!r}')
                + f' THEN {_literal(label)}'
                for label, (low, high, _) in DTI_BANDS.items()]
    return 'CASE ' + ' '.join(branches) + ' ELSE NULL END'


def _prepped_sql(path, year, columns):
    """Every derived column for one year, before the `loan_amount` drop.

    One CTE chain, so the cleaning report and the cleaned rows are read off the
    same computation rather than two queries that could disagree. Each stage
    refers only to column names from the stage below it: the expressions are
    small, and DuckDB evaluates `TRY_CAST`-and-test once instead of three times.
    """
    present = set(columns)
    quoted = ', '.join(f'"{c}"' for c in columns)
    sentinels = _in_list(SENTINELS)
    text = {name: (f't."{name}"' if name in present else 'NULL') for name in TEXT_SOURCES}

    # 1. de-duplicate on every source column, keeping the first row index.
    #    GROUP BY treats NULLs as equal, which is what `DataFrame.duplicated()` does.
    dedup = (f'SELECT {quoted}, min(file_row_number) AS __rn '
             f'FROM read_parquet({_literal(str(path))}, file_row_number=true) '
             f'GROUP BY {quoted}')

    # 2. strip once; every rule downstream reads the stripped text.
    stripped = ('SELECT __rn, ' + ', '.join(f'{_strip(expression)} AS "{name}__s"'
                                            for name, expression in text.items())
                + ' FROM dedup t')

    # 3. sentinels -> NULL. `debt_to_income_ratio` and `action_taken` are exempt
    #    from this: `_parse_dti()` and the action filter use raw `to_numeric`.
    # The stripped text is kept as well as the masked copy: `reporter_claimed_exempt`
    # reads the unmasked text of three of these same columns.
    masked = ['SELECT *']
    masked += [f', CASE WHEN lower("{src}__s") IN {sentinels} THEN NULL ELSE "{src}__s" END '
               f'AS "{out}__t"' for out, src in NUMERIC_SOURCES]
    masked.append(' FROM stripped')

    # 4. `pd.to_numeric(..., errors="coerce")`. DuckDB's TRY_CAST is more
    #    permissive than pandas in two places: it accepts PEP-515 underscores
    #    (`1_000`) and returns float NaN for the literal `'NaN'`. Both are
    #    normalised away so the two parsers agree on every input.
    def parse(expression):
        return (f"CASE WHEN {expression} IS NULL OR contains({expression}, '_') THEN NULL "
                f'ELSE TRY_CAST({expression} AS DOUBLE) END')

    def quote(name):
        return f'"{name}"'

    parsed = ['SELECT *']
    parsed += [f', {parse(quote(out + "__t"))} AS "{out}__p"' for out, _ in NUMERIC_SOURCES]
    parsed.append(f', {parse(quote("debt_to_income_ratio__s"))} AS "__dti_p"')
    parsed.append(f', {parse(quote("action_taken__s"))} AS "__act_p"')
    parsed.append(' FROM masked')

    # 5. `_to_numeric()` finishes with `.replace([inf, -inf], nan)`; `_parse_dti()`
    #    does not, so inf survives there and is rejected by the range check below.
    finite = ['SELECT *']
    finite += [f', CASE WHEN isnan("{out}__p") OR isinf("{out}__p") THEN NULL ELSE "{out}__p" END '
               f'AS "{out}__n"' for out, _ in NUMERIC_SOURCES]
    finite += [', CASE WHEN isnan("__dti_p") THEN NULL ELSE "__dti_p" END AS "__dti_exact"',
               ', CASE WHEN isnan("__act_p") THEN NULL ELSE "__act_p" END AS "__act"',
               ' FROM parsed']

    # 6. DTI: a band label gives the midpoint, an exact ratio is kept and folded
    #    into the band it falls in. The two are mutually exclusive by construction.
    label_band = 'CASE ' + ' '.join(
        f'WHEN "debt_to_income_ratio__s" = {_literal(label)} THEN {_literal(label)}'
        for label in DTI_BANDS) + ' ELSE NULL END'
    label_mid = 'CASE ' + ' '.join(
        f'WHEN "debt_to_income_ratio__s" = {_literal(label)} THEN {mid!r}'
        for label, (_, _, mid) in DTI_BANDS.items()) + ' ELSE "__dti_exact" END'
    banded = (f'SELECT *, {label_band} AS "__label_band", '
              f'{_band_from_exact(quote("__dti_exact"))} AS "__exact_band", '
              f'{label_mid} AS "__dti_raw" FROM finite')

    # 7. per-field range rejection: out of range becomes NULL, never clipped.
    ranged = ['SELECT *']
    for name in RANGE_CHECKED:
        source = '"__dti_raw"' if name == 'dti_pct' else f'"{name}__n"'
        ranged.append(f', {_out_of_range(source, name)} AS "__oor_{name}"')
        ranged.append(f', CASE WHEN {_out_of_range(source, name)} THEN NULL '
                      f'ELSE {source} END AS "{name}"')
    ranged.append(' FROM banded')

    # 8. the output contract, plus the flags the cleaning report counts.
    exempt_any = ' OR '.join(f"""coalesce(lower("{c}__s") = 'exempt', false)"""
                             for c in EXEMPT_SOURCES) or 'false'
    protected = []
    for column in PROTECTED_COLUMNS:
        if column == 'applicant_age':
            # `_age_band()` matches its sentinels case-sensitively; do not lower().
            protected.append(f'CASE WHEN "{column}__s" IS NULL '
                             f'OR "{column}__s" IN {_in_list(AGE_SENTINELS)} '
                             f"""THEN 'Age Not Available' ELSE "{column}__s" END AS "{column}\"""")
        else:
            protected.append(f"""coalesce("{column}__s", 'Missing') AS "{column}\"""")
    band_codes = ', '.join(_literal(label) for label in DTI_BAND_ORDER)
    source_year = f'CAST({int(year)} AS BIGINT)' if year is not None else 'CAST(NULL AS BIGINT)'
    final = f'''SELECT
        __rn,
        ("__act" IS NOT NULL AND "__act" IN (1, 2, 3)) AS __valid_action,
        CAST(coalesce("__act" = 3, false) AS BIGINT) AS "{TARGET}",
        CAST("__act" AS BIGINT) AS action_taken,
        "loan_amount", "income_thousands", "ltv", "property_value", "loan_term_months", "dti_pct",
        CAST(list_position([{band_codes}],
                           coalesce("__label_band", "__exact_band", 'Missing')) - 1 AS TINYINT)
            AS dti_band_code,
        CASE WHEN "income_thousands" * 1000.0 > 0
             THEN "loan_amount" / ("income_thousands" * 1000.0) END AS loan_to_income,
        CASE WHEN "property_value" > 0
             THEN "loan_amount" / "property_value" END AS loan_to_property_value,
        CAST(({exempt_any}) AS BIGINT) AS reporter_claimed_exempt,
        CAST("income_thousands" IS NULL AS BIGINT) AS income_missing,
        CAST("ltv" IS NULL AS BIGINT) AS ltv_missing,
        CAST("property_value" IS NULL AS BIGINT) AS property_value_missing,
        CAST("loan_term_months" IS NULL AS BIGINT) AS loan_term_missing,
        CAST("dti_pct" IS NULL AS BIGINT) AS dti_missing,
        CAST(coalesce("income_thousands" <= 0, false) AS BIGINT) AS income_nonpositive,
        coalesce("loan_type__s", 'Missing') AS loan_type,
        coalesce("total_units__s", 'Missing') AS total_units,
        coalesce(nullif("state_code__s", ''), 'Missing') AS state_code,
        {', '.join(protected)},
        {source_year} AS source_year,
        "debt_to_income_ratio__s" AS "__dti_text", "__dti_exact",
        coalesce("__label_band", "__exact_band") AS "__any_band",
        {', '.join(f'"__oor_{name}"' for name in RANGE_CHECKED)}
      FROM ranged'''

    return (f'WITH dedup AS ({dedup}),\n'
            f'stripped AS ({stripped}),\n'
            f'masked AS ({"".join(masked)}),\n'
            f'parsed AS ({"".join(parsed)}),\n'
            f'finite AS ({"".join(finite)}),\n'
            f'banded AS ({banded}),\n'
            f'ranged AS ({"".join(ranged)}),\n'
            f'prepped AS ({final})')


KEPT = 'WHERE __valid_action AND "loan_amount" IS NOT NULL'


def _cleaned_sql(path, year, columns):
    """The cleaned rows for one year, in `clean()`'s column and row order.

    `ORDER BY __rn` restores the input order that de-duplication's GROUP BY
    discards. It is not cosmetic: it is what makes the output reproducible and
    row-for-row comparable with `clean()`.
    """
    select = ', '.join('dti_band_code' if c == 'dti_band' else f'"{c}"' for c in OUTPUT_COLUMNS)
    return (_prepped_sql(path, year, columns)
            + f'\nSELECT {select} FROM prepped {KEPT} ORDER BY __rn')


# ---------------------------------------------------------------------------
# Connection and schema helpers
# ---------------------------------------------------------------------------
def connect(memory_limit=None, threads=None, temp_dir=None):
    """Open a connection sized for this container.

    `memory_limit=None` means "derive it from the cgroup" rather than "use the
    DuckDB default", because the DuckDB default is read from the host and on a
    4 GB container that is how you lose the container. See pipeline/duck.py.
    """
    from pipeline.duck import connect as duck_connect
    return duck_connect(memory_limit=memory_limit, threads=threads, temp_dir=temp_dir)

def source_path(data_dir, year):
    path = Path(data_dir) / f'hmda_{year}.parquet'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Attach the HMDA Dataset or set HMDA_V2_DATA_DIR.')
    return path


def _source_columns(path):
    return list(pq.ParquetFile(path).schema_arrow.names)


def output_schema():
    """The Arrow schema `clean()` -> `to_parquet()` produces, column for column."""
    def arrow_type(column):
        if column == 'dti_band':
            return pa.dictionary(pa.int8(), pa.string())
        if column in INT_COLUMNS:
            return pa.int64()
        return pa.float64() if column in NUMERIC_FEATURES else pa.string()
    return pa.schema([pa.field(c, arrow_type(c)) for c in OUTPUT_COLUMNS])


def _with_band(batch):
    """Swap the integer band code for the dictionary column `clean()` produces.

    `clean()` stores `dti_band` as a pandas Categorical over `DTI_BAND_ORDER`,
    which Parquet records as `dictionary<int8, string>`. Emitting the code from
    SQL and attaching the dictionary here keeps the category list and its order
    identical instead of letting Arrow infer it from the values present.
    """
    codes = batch.column(batch.schema.get_field_index('dti_band_code'))
    band = pa.DictionaryArray.from_arrays(codes, pa.array(DTI_BAND_ORDER, pa.string()))
    arrays = [band if c == 'dti_band' else batch.column(batch.schema.get_field_index(c))
              for c in OUTPUT_COLUMNS]
    return pa.RecordBatch.from_arrays(arrays, schema=output_schema())


def _to_pandas(table):
    """Arrow -> pandas with `clean()`'s dtypes: int64, float64, object, Categorical."""
    batches = table.to_batches()
    converted = (pa.Table.from_batches([_with_band(b) for b in batches], schema=output_schema())
                 if batches else output_schema().empty_table())
    frame = converted.to_pandas()
    frame['dti_band'] = pd.Categorical(frame['dti_band'].astype(object), categories=DTI_BAND_ORDER)
    for column in OUTPUT_COLUMNS:
        if output_schema().field(column).type == pa.string():
            frame[column] = frame[column].astype(object)
    return frame[OUTPUT_COLUMNS]


# ---------------------------------------------------------------------------
# Cleaning report
# ---------------------------------------------------------------------------
def _report(connection, path, year, columns):
    """`clean()`'s cleaning report, computed from the same CTE chain as the rows.

    Every count is taken at the stage `clean()` takes it: duplicates before the
    action filter, out-of-range and DTI counts after it, missingness and the
    denial rate after the `loan_amount` drop.
    """
    aggregates = [
        'count(*) AS distinct_rows',
        'count(*) FILTER (WHERE NOT __valid_action) AS invalid_action',
        'count(*) FILTER (WHERE __valid_action AND "loan_amount" IS NULL) AS missing_loan_amount',
        'count(*) FILTER (WHERE __valid_action AND lower("__dti_text") = \'exempt\') AS dti_exempt',
        'count(*) FILTER (WHERE __valid_action AND "__dti_exact" IS NOT NULL) AS dti_exact',
        'count(*) FILTER (WHERE __valid_action AND "__any_band" IS NOT NULL) AS dti_any_band',
        f'count(*) FILTER ({KEPT}) AS output_rows',
        f'avg(CAST("{TARGET}" AS DOUBLE)) FILTER ({KEPT}) AS denial_rate',
    ]
    aggregates += [f'count(*) FILTER (WHERE __valid_action AND "__oor_{name}") AS "oor_{name}"'
                   for name in RANGE_CHECKED]
    aggregates += [f'count(*) FILTER ({KEPT} AND "{name}" IS NULL) AS "miss_{name}"'
                   for name in NUMERIC_FEATURES]
    query = (_prepped_sql(path, year, columns)
             + '\nSELECT ' + ', '.join(aggregates) + ' FROM prepped')
    row = dict(zip([a.rsplit(' AS ', 1)[1].strip('"') for a in aggregates],
                   connection.execute(query).fetchall()[0]))

    input_rows = int(pq.ParquetFile(path).metadata.num_rows)
    report = {'year': year, 'input_rows': input_rows, 'dropped': {}, 'out_of_range': {},
              'dti': {}, 'missing_after_clean': {}}
    report['dropped']['exact_duplicate_rows'] = input_rows - int(row['distinct_rows'])
    report['dropped']['invalid_action_taken'] = int(row['invalid_action'])
    report['out_of_range'] = {name: int(row[f'oor_{name}']) for name in RANGE_CHECKED}
    report['dti'] = {'exempt': int(row['dti_exempt']), 'exact_reported': int(row['dti_exact']),
                     'banded_reported': int(row['dti_any_band']) - int(row['dti_exact'])}
    report['dropped']['missing_loan_amount'] = int(row['missing_loan_amount'])
    report['missing_after_clean'] = {c: int(row[f'miss_{c}']) if c in NUMERIC_FEATURES else 0
                                     for c in FEATURES}
    report['output_rows'] = int(row['output_rows'])
    # `clean()` takes the mean of an empty frame as NaN; mirror that exactly.
    report['denial_rate'] = float(row['denial_rate']) if row['denial_rate'] is not None \
        else float('nan')
    report['dropped_columns'] = {
        'leaky': sorted(set(columns) & set(LEAKY_COLUMNS)),
        'identifier': sorted(set(columns) & set(IDENTIFIER_COLUMNS)),
        'constant_by_cohort': sorted(set(columns) & set(CONSTANT_BY_COHORT)),
        'protected_raw_codes': sorted(set(columns) & set(PROTECTED_RAW)),
    }
    return report


def _manifest(hashes, reports):
    rows = sum(r['output_rows'] for r in reports)
    denials = sum(r['denial_rate'] * r['output_rows'] for r in reports)
    assert_no_leakage(FEATURES, 'clean_all_sql')
    return {'input_sha256': hashes, 'per_year': reports, 'rows': int(rows),
            'denial_rate': float(denials / rows) if rows else float('nan'),
            'features': FEATURES, 'protected': list(PROTECTED_COLUMNS),
            'leakage_policy': LEAKY_COLUMNS}


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def clean_all_sql(data_dir, years=None, memory_limit='2GB', threads=None, temp_dir='/var/tmp',
                  hash_inputs=True, connection=None):
    """Clean every year in SQL and return the manifest `clean_all()` returns.

    Nothing is materialised in Python: the row-level work stays inside DuckDB and
    only the per-year counts come back. That is what makes this runnable over the
    national cohort inside a 4 GB container.

    `hash_inputs=False` skips the SHA-256 of each input file. The hashes are the
    manifest's provenance, so only drop them for a throwaway probe.
    """
    years = list(YEARS if years is None else years)
    owned = connection is None
    connection = connection or connect(memory_limit, threads, temp_dir)
    try:
        hashes, reports = {}, []
        for year in years:
            path = source_path(data_dir, year)
            if hash_inputs:
                hashes[path.name] = sha256(path)
            reports.append(_report(connection, path, year, _source_columns(path)))
        return _manifest(hashes, reports)
    finally:
        if owned:
            connection.close()


def clean_frame_sql(data_dir, years=None, memory_limit='2GB', threads=None, temp_dir='/var/tmp',
                    hash_inputs=True, connection=None):
    """`clean_all()`'s exact return value - (frame, manifest) - computed in SQL.

    Only for inputs that fit in memory: fixtures, the 25,000-row sample, one
    state. The national cohort goes through `write_clean_splits_sql()`.
    """
    years = list(YEARS if years is None else years)
    owned = connection is None
    connection = connection or connect(memory_limit, threads, temp_dir)
    try:
        hashes, reports, parts = {}, [], []
        for year in years:
            path = source_path(data_dir, year)
            if hash_inputs:
                hashes[path.name] = sha256(path)
            columns = _source_columns(path)
            reports.append(_report(connection, path, year, columns))
            parts.append(_to_pandas(connection.sql(_cleaned_sql(path, year, columns))
                                              .to_arrow_table()))
        frame = pd.concat(parts, ignore_index=True)
        frame['dti_band'] = pd.Categorical(frame['dti_band'].astype(object),
                                           categories=DTI_BAND_ORDER)
        assert_no_leakage([c for c in frame.columns if c in FEATURES], 'clean_frame_sql')
        return frame, _manifest(hashes, reports)
    finally:
        if owned:
            connection.close()


def write_cleaned_year(connection, path, year, destination, columns=None,
                       batch_rows=WRITE_BATCH_ROWS):
    """Stream one cleaned year straight to Parquet. Returns the rows written."""
    columns = columns or _source_columns(path)
    with pq.ParquetWriter(str(destination), output_schema()) as writer:
        return _append_year(connection, writer, path, year, columns, batch_rows)


def _append_year(connection, writer, path, year, columns, batch_rows):
    reader = connection.sql(_cleaned_sql(path, year, columns)).to_arrow_reader(batch_rows)
    written = 0
    for batch in reader:
        writer.write_batch(_with_band(batch))
        written += batch.num_rows
    return written


def write_clean_splits_sql(data_dir, output_dir, splits=None, memory_limit='2GB', threads=None,
                           temp_dir='/var/tmp', batch_rows=WRITE_BATCH_ROWS, hash_inputs=True):
    """Write `{train,validation,holdout}.parquet` without materialising a frame.

    Each split is one Parquet file written batch by batch, years appended in the
    order `clean_all()` concatenates them, so a file holds exactly the rows
    `clean_all()` + `split()` would have produced, in the same order. Returns the
    cleaning manifest with a `clean` section describing what landed.
    """
    splits = OrderedDict(splits or DEFAULT_SPLITS)
    years = [y for part in splits.values() for y in part]
    overlapping = sorted({y for y in years if years.count(y) > 1})
    if overlapping:
        raise ValueError(f'Years {overlapping} appear in more than one split; the temporal split '
                         f'must not overlap.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    connection = connect(memory_limit, threads, temp_dir)
    try:
        hashes, reports, written = {}, [], OrderedDict()
        for name, part_years in splits.items():
            destination = output_dir / f'{name}.parquet'
            rows = 0
            with pq.ParquetWriter(str(destination), output_schema()) as writer:
                for year in part_years:
                    path = source_path(data_dir, year)
                    if hash_inputs:
                        hashes[path.name] = sha256(path)
                    columns = _source_columns(path)
                    report = _report(connection, path, year, columns)
                    reports.append(report)
                    rows += _append_year(connection, writer, path, year, columns, batch_rows)
            part = [r for r in reports if r['year'] in part_years]
            if rows == 0:
                raise ValueError(f'{name} split ({part_years}) is empty')
            if rows != sum(r['output_rows'] for r in part):
                raise RuntimeError(f'{name}: wrote {rows} rows but the cleaning report counted '
                                   f'{sum(r["output_rows"] for r in part)}')
            written[name] = {'path': str(destination), 'rows': int(rows),
                             'columns': len(OUTPUT_COLUMNS), 'years': list(part_years),
                             'denial_rate': float(sum(r['denial_rate'] * r['output_rows']
                                                      for r in part) / rows),
                             'bytes': destination.stat().st_size, 'sha256': sha256(destination)}
        reports.sort(key=lambda r: r['year'])
        manifest = _manifest(hashes, reports)
        manifest['clean'] = dict(written)
        manifest['engine'] = {'duckdb': duckdb.__version__, 'memory_limit': memory_limit,
                              'temp_directory': temp_dir}
        return manifest
    finally:
        connection.close()


def write_manifest(path, manifest):
    Path(path).write_text(json.dumps(manifest, indent=2, default=str))
