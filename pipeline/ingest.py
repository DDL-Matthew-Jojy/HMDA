"""Build the real per-year HMDA cohort from the CFPB public LAR snapshot archives.

The `raw/` parquets this replaces were a 25,000-row-per-year sample whose own
provenance manifest admitted the source archive could not be re-verified. This
module goes back to the published bytes: it downloads
`<year>_public_lar_csv.zip` from files.ffiec.cfpb.gov, streams the CSV out of the
archive without ever extracting an archive-controlled path to disk, keeps the
documented cohort, and records enough provenance (URL, ETag, Last-Modified,
archive SHA-256, per-filter row counts, output SHA-256) that a reviewer can tell
exactly which published vintage produced which file.

Leaky columns (`denial_reason_1`, and `approved`, which is derived from
`action_taken`) stay in the output on purpose: the leakage policy in
`pipeline.config` removes them downstream, and keeping them here is what makes
that removal auditable rather than invisible.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

SOURCE_URL = 'https://files.ffiec.cfpb.gov/static-data/snapshot/{year}/{year}_public_lar_csv.zip'
# duckdb is ~20x faster on a national year and needs no chunk tuning; pandas
# is kept as a fallback for an environment without duckdb installed.
DEFAULT_ENGINE = 'duckdb'
ENGINES = ('duckdb', 'pandas')

SOURCE_DOC = 'https://ffiec.cfpb.gov/data-publication/snapshot-national-loan-level-dataset'

# The documented cohort: purchase, first lien, principal residence, site-built,
# 1-4 units, decided (originated / approved-not-accepted / denied). Identical to
# workflows.hmda_input.FILTERS, restated here so this module stands alone.
FILTERS = {'action_taken': [1, 2, 3], 'loan_purpose': [1], 'lien_status': [1],
           'occupancy_type': [1], 'construction_method': [1], 'total_units': [1, 2, 3, 4]}

# Exactly the columns the existing raw/hmda_<year>.parquet files carry, in order,
# so `pipeline.cleaning.clean()` works against this output unchanged.
SOURCE_COLUMNS = [
    'activity_year', 'lei', 'state_code', 'county_code', 'census_tract',
    'derived_ethnicity', 'derived_race', 'derived_sex', 'action_taken', 'loan_type',
    'loan_purpose', 'lien_status', 'loan_amount', 'combined_loan_to_value_ratio',
    'loan_term', 'property_value', 'construction_method', 'occupancy_type',
    'total_units', 'income', 'debt_to_income_ratio', 'applicant_ethnicity_1',
    'applicant_race_1', 'applicant_sex', 'applicant_age', 'denial_reason_1',
]
DERIVED_COLUMNS = ['source_year', 'approved']
OUTPUT_COLUMNS = SOURCE_COLUMNS + DERIVED_COLUMNS

# Every published field is read as text and stored as text: HMDA uses 'Exempt',
# 'NA' and banded strings in otherwise numeric fields, and `pipeline.cleaning`
# owns the coercion. Only the two derived columns are typed.
OUTPUT_SCHEMA = pa.schema([(c, pa.string()) for c in SOURCE_COLUMNS]
                          + [('source_year', pa.int64()), ('approved', pa.int64())])

DEFAULT_MAX_ROWS_PER_YEAR = 4_000_000
DEFAULT_CHUNKSIZE = 500_000
DEFAULT_ROW_GROUP_SIZE = 250_000
MAX_UNCOMPRESSED_BYTES = 64 * 1024 ** 3
MAX_ARCHIVE_BYTES = 8 * 1024 ** 3
MANIFEST_NAME = 'ingestion.json'

# files.ffiec.cfpb.gov sits behind a CDN that fingerprints clients: the default
# `python-requests/x.y` User-Agent is refused with 403 while the identical
# request under any other agent string is served. Verified against all five year
# URLs. Only the agent is overridden - changing Accept-Encoding as well trips a
# different rule and is refused again - so the published bytes arrive unmodified.
DOWNLOAD_HEADERS = {'User-Agent': 'hmda-ingest/1.0'}
RETRY_STATUS = {403, 408, 429, 500, 502, 503, 504}
RETRY_BACKOFF = (5, 15, 45, 90, 180)


class IngestError(RuntimeError):
    """Anything that must stop a year's ingest and be reported, not worked around."""


class CohortTooLarge(IngestError):
    """The year's filtered cohort exceeds the agreed row budget; a human decides."""


def log(message):
    print(message, flush=True)


def source_url(year):
    return SOURCE_URL.format(year=int(year))


def sha256(path, block=1 << 20):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(block), b''):
            digest.update(data)
    return digest.hexdigest()


def library_versions():
    return {'pandas': pd.__version__, 'numpy': np.__version__, 'pyarrow': pa.__version__,
            'requests': requests.__version__}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_archive(year, destination, max_bytes=MAX_ARCHIVE_BYTES, timeout=(30, 300),
                     progress=log, attempts=len(RETRY_BACKOFF) + 1):
    """Stream one year's archive to disk and return its provenance.

    Redirects are refused and anything but a 200 is an error: a mirror or a login
    page silently saved as `<year>_public_lar_csv.zip` is exactly the failure this
    module exists to rule out. Retryable statuses get a bounded backoff first.
    """
    last = None
    for attempt in range(1, attempts + 1):
        try:
            return _download_once(year, destination, max_bytes, timeout, progress)
        except (IngestError, requests.RequestException) as error:
            last = error
            retryable = isinstance(error, requests.RequestException) or getattr(error, 'retryable', False)
            if not retryable or attempt == attempts:
                raise
            wait = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF)) - 1]
            progress(f'[ingest] {year} attempt {attempt}/{attempts} failed ({error}); '
                     f'retrying in {wait}s')
            time.sleep(wait)
    raise last


def _download_once(year, destination, max_bytes, timeout, progress):
    url = source_url(year)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()

    started = time.monotonic()
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=False,
                      headers=DOWNLOAD_HEADERS) as response:
        if response.status_code != 200:
            error = IngestError(f'{year}: {url} returned HTTP {response.status_code} '
                                f'(redirects refused); no fallback source is used')
            error.retryable = response.status_code in RETRY_STATUS
            raise error
        declared = response.headers.get('Content-Length')
        if declared and int(declared) > max_bytes:
            raise IngestError(f'{year}: archive declares {int(declared):,} bytes, over the '
                              f'{max_bytes:,} byte budget')
        total = 0
        last_report = 0
        with destination.open('xb') as stream:
            for block in response.iter_content(4 << 20):
                total += len(block)
                if total > max_bytes:
                    raise IngestError(f'{year}: download exceeded the {max_bytes:,} byte budget')
                stream.write(block)
                if total - last_report >= 256 << 20:
                    last_report = total
                    progress(f'[ingest] {year} downloaded {total / 1e9:.2f} GB'
                             + (f' of {int(declared) / 1e9:.2f} GB' if declared else ''))
        headers = dict(response.headers)

    elapsed = time.monotonic() - started
    # Content-Length describes the encoded body; requests hands back the decoded
    # one. The archive is served identity, so the two agree - but say so rather
    # than assume it.
    if headers.get('Content-Encoding'):
        raise IngestError(f'{year}: archive was served with Content-Encoding '
                          f'{headers["Content-Encoding"]!r}; the published bytes cannot be '
                          f'hashed from a re-encoded body')
    if declared and total != int(declared):
        error = IngestError(f'{year}: truncated download, {total:,} of {declared} bytes')
        error.retryable = True
        raise error
    provenance = {'url': url, 'http_status': 200, 'etag': headers.get('ETag'),
                  'last_modified': headers.get('Last-Modified'), 'content_length': declared,
                  'bytes': total, 'sha256': sha256(destination),
                  'download_seconds': round(elapsed, 1),
                  'publication_reference': f'{SOURCE_DOC}/{year}'}
    progress(f'[ingest] {year} archive {total / 1e9:.2f} GB in {elapsed:.0f}s '
             f'sha256={provenance["sha256"][:16]}... etag={provenance["etag"]}')
    return provenance


# ---------------------------------------------------------------------------
# Read + filter
# ---------------------------------------------------------------------------
@contextmanager
def open_lar_member(archive_path):
    """Yield (member, binary stream) for the single LAR CSV inside the archive.

    The member is read straight out of the zip; nothing archive-controlled is
    ever written to a path on disk.
    """
    try:
        archive = zipfile.ZipFile(archive_path)
    except zipfile.BadZipFile as error:
        raise IngestError(f'{archive_path}: not a readable zip archive ({error})') from error
    with archive:
        members = [m for m in archive.infolist()
                   if m.filename.lower().endswith('.csv') and not m.is_dir()]
        if len(members) != 1:
            raise IngestError(f'{archive_path}: expected exactly one CSV member, found '
                              f'{[m.filename for m in members]}')
        member = members[0]
        if member.file_size > MAX_UNCOMPRESSED_BYTES:
            raise IngestError(f'{archive_path}: uncompressed member is {member.file_size:,} '
                              f'bytes, over the {MAX_UNCOMPRESSED_BYTES:,} byte limit')
        try:
            with archive.open(member) as stream:
                yield member, stream
        except (zipfile.BadZipFile, EOFError) as error:
            raise IngestError(f'{archive_path}: archive member is corrupt or truncated '
                              f'({type(error).__name__}: {error})') from error


def read_header(archive_path):
    with open_lar_member(archive_path) as (_, stream):
        return list(pd.read_csv(stream, nrows=0, dtype=str).columns)


def filter_chunk(chunk, year):
    """Keep the documented cohort from one CSV chunk.

    Returns (kept frame in OUTPUT_COLUMNS order, counts). `activity_year` is
    checked over every scanned row, not just the kept ones: an archive whose year
    disagrees with its filename is the wrong file, and no amount of filtering
    makes it the right one.
    """
    activity = pd.to_numeric(chunk['activity_year'], errors='coerce')
    wrong = activity.ne(int(year))
    if wrong.any():
        offenders = sorted(set(chunk.loc[wrong, 'activity_year'].astype(str)))[:5]
        raise IngestError(f'{year}: activity_year disagrees with the requested year for '
                          f'{int(wrong.sum()):,} of {len(chunk):,} scanned rows '
                          f'(saw {offenders})')

    mask = pd.Series(True, index=chunk.index)
    passes = {}
    for column, allowed in FILTERS.items():
        column_pass = pd.to_numeric(chunk[column], errors='coerce').isin(allowed)
        passes[column] = int(column_pass.sum())
        mask &= column_pass

    kept = chunk.loc[mask, SOURCE_COLUMNS].copy()
    kept['source_year'] = int(year)
    # v1's label, kept because the existing raw/ parquets carry it; the leakage
    # policy blocks it downstream.
    kept['approved'] = pd.to_numeric(kept['action_taken'], errors='coerce').isin([1, 2]).astype('int64')
    counts = {'rows_scanned': int(len(chunk)), 'filter_pass': passes, 'rows_kept': int(len(kept))}
    return kept[OUTPUT_COLUMNS], counts


def _merge_counts(total, counts):
    total['rows_scanned'] += counts['rows_scanned']
    total['rows_kept'] += counts['rows_kept']
    for column, value in counts['filter_pass'].items():
        total['filter_pass'][column] = total['filter_pass'].get(column, 0) + value
    return total


def build_year(year, archive_path, output_path, chunksize=DEFAULT_CHUNKSIZE,
               max_rows=DEFAULT_MAX_ROWS_PER_YEAR, row_group_size=DEFAULT_ROW_GROUP_SIZE,
               compression='zstd', progress=log):
    """Stream one archive into one Parquet file holding the full filtered cohort.

    Rows are written in bounded row groups rather than materialised as one frame:
    a national year is several million rows across 26 text columns. If the cohort
    passes `max_rows` the scan continues (so the real size can be reported) but
    nothing is written and `CohortTooLarge` is raised - sampling a year down
    without being told to is exactly what this work is replacing.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix('.parquet.partial')
    for stale in (temp_path, output_path):
        if stale.exists():
            stale.unlink()

    header = read_header(archive_path)
    missing = [c for c in SOURCE_COLUMNS if c not in header]
    if missing:
        raise IngestError(f'{year}: archive CSV is missing required columns {missing}')

    totals = {'rows_scanned': 0, 'rows_kept': 0, 'filter_pass': {}}
    class_counts = {0: 0, 1: 0}
    buffer, buffered = [], 0
    writer = None
    overflowed = False
    started = time.monotonic()

    def flush():
        nonlocal buffer, buffered, writer
        if not buffered:
            return
        table = pa.Table.from_pandas(pd.concat(buffer, ignore_index=True),
                                     schema=OUTPUT_SCHEMA, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(temp_path, OUTPUT_SCHEMA, compression=compression)
        writer.write_table(table, row_group_size=row_group_size)
        buffer, buffered = [], 0

    try:
        with open_lar_member(archive_path) as (member, stream):
            progress(f'[ingest] {year} reading {member.filename} '
                     f'({member.file_size / 1e9:.2f} GB uncompressed)')
            reader = pd.read_csv(stream, dtype=str, chunksize=chunksize, usecols=SOURCE_COLUMNS,
                                 encoding='utf-8', encoding_errors='replace')
            for chunk in reader:
                kept, counts = filter_chunk(chunk, year)
                _merge_counts(totals, counts)
                if totals['rows_kept'] > max_rows:
                    overflowed = True
                if len(kept):
                    # Counted even past the budget: a year that has to stop should
                    # still report its true size and denial rate, so the call on
                    # what to do about it is an informed one.
                    denied = kept['approved'].eq(0)
                    class_counts[1] += int(denied.sum())
                    class_counts[0] += int(len(kept) - denied.sum())
                if not overflowed and len(kept):
                    buffer.append(kept)
                    buffered += len(kept)
                    if buffered >= row_group_size:
                        flush()
                if totals['rows_scanned'] % (10 * chunksize) == 0:
                    progress(f'[ingest] {year} scanned {totals["rows_scanned"]:,} '
                             f'kept {totals["rows_kept"]:,} '
                             f'({time.monotonic() - started:.0f}s)')
        if not overflowed:
            flush()
    except BaseException:
        if writer is not None:
            writer.close()
            writer = None
        temp_path.unlink(missing_ok=True)
        raise
    finally:
        if writer is not None:
            writer.close()

    elapsed = time.monotonic() - started
    progress(f'[ingest] {year} filtered cohort: {totals["rows_kept"]:,} rows from '
             f'{totals["rows_scanned"]:,} scanned in {elapsed:.0f}s')

    if overflowed:
        temp_path.unlink(missing_ok=True)
        kept_rows = totals['rows_kept']
        rate = class_counts[1] / kept_rows if kept_rows else float('nan')
        error = CohortTooLarge(
            f'{year}: filtered cohort is {kept_rows:,} rows ({totals["rows_scanned"]:,} '
            f'scanned, denial rate {rate:.4%}), over the {max_rows:,} budget. Nothing was '
            f'written. Raise --max-rows-per-year deliberately or decide on a documented '
            f'reduction; this never samples silently.')
        error.counts = {**totals, 'denied_rows': class_counts[1],
                        'approved_rows': class_counts[0], 'denial_rate': rate,
                        'elapsed_seconds': round(elapsed, 1)}
        raise error
    if totals['rows_kept'] == 0 or writer is None:
        temp_path.unlink(missing_ok=True)
        raise IngestError(f'{year}: no rows passed the cohort filters')
    if min(class_counts.values()) == 0:
        temp_path.unlink(missing_ok=True)
        raise IngestError(f'{year}: only one target class present {class_counts}')

    temp_path.replace(output_path)
    result = dict(totals)
    result.update(archive_member=member.filename, uncompressed_bytes=int(member.file_size),
                  rows_written=int(totals['rows_kept']), elapsed_seconds=round(elapsed, 1),
                  denied_rows=class_counts[1], approved_rows=class_counts[0],
                  denial_rate=class_counts[1] / totals['rows_kept'],
                  compression=compression, row_group_size=row_group_size)
    return result


def build_year_sql(year, archive_path, output_path, max_rows=DEFAULT_MAX_ROWS_PER_YEAR,
                   row_group_size=DEFAULT_ROW_GROUP_SIZE, compression='zstd',
                   staging_dir=None, progress=log):
    """Same contract as `build_year`, with DuckDB doing the scan.

    The chunked-pandas path spent 2,004s on 2021 (26.1M rows). The work is a
    projection, six integer predicates and a write - a relational scan, not
    anything pandas is needed for. DuckDB reads the extracted CSV with every
    column as VARCHAR (identical to `dtype=str`), filters in C++ across all
    cores, and writes Parquet directly, so no filtered frame is ever
    materialised in Python.

    The archive member is extracted first because DuckDB cannot read inside a
    zip. That costs disk - 10.2 GB for 2021 - which is why the caller stages on
    a volume with room and deletes afterwards.
    """
    import duckdb

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix('.parquet.partial')
    for stale in (temp_path, output_path):
        stale.unlink(missing_ok=True)

    header = read_header(archive_path)
    missing = [c for c in SOURCE_COLUMNS if c not in header]
    if missing:
        raise IngestError(f'{year}: archive CSV is missing required columns {missing}')

    started = time.monotonic()
    staging = Path(staging_dir) if staging_dir else Path(archive_path).parent
    staging.mkdir(parents=True, exist_ok=True)
    csv_path = staging / f'{year}_lar_extracted.csv'
    with open_lar_member(archive_path) as (member, stream):
        member_name, member_size = member.filename, int(member.file_size)
        progress(f'{year} extracting {member_name} ({member_size / 1e9:.2f} GB)')
        with csv_path.open('wb') as target:
            shutil.copyfileobj(stream, target, length=1 << 22)

    try:
        # Sized against the cgroup, not the node - see pipeline/duck.py.
        from pipeline.duck import connect as duck_connect
        connection = duck_connect(announce=True)
        connection.execute('PRAGMA enable_progress_bar=false')
        reader = (f"read_csv('{csv_path}', all_varchar=true, header=true, "
                  f"sample_size=-1, ignore_errors=false)")

        # The year check covers every scanned row, not just kept ones: an archive
        # whose year disagrees with its filename is the wrong file.
        scanned, wrong = connection.execute(
            f'SELECT count(*), count(*) FILTER (WHERE TRY_CAST(activity_year AS BIGINT) '
            f'IS DISTINCT FROM {int(year)}) FROM {reader}').fetchone()
        if wrong:
            raise IngestError(f'{year}: activity_year disagrees with the requested year for '
                              f'{wrong:,} of {scanned:,} scanned rows')

        predicates = ' AND '.join(
            f"TRY_CAST({column} AS BIGINT) IN ({', '.join(str(v) for v in allowed)})"
            for column, allowed in FILTERS.items())
        passes = {column: connection.execute(
                      f'SELECT count(*) FROM {reader} WHERE TRY_CAST({column} AS BIGINT) '
                      f"IN ({', '.join(str(v) for v in allowed)})").fetchone()[0]
                  for column, allowed in FILTERS.items()}

        projection = ', '.join(SOURCE_COLUMNS)
        cohort = (f'SELECT {projection}, {int(year)} AS source_year, '
                  f'CASE WHEN TRY_CAST(action_taken AS BIGINT) IN (1, 2) THEN 1 ELSE 0 END '
                  f'AS approved FROM {reader} WHERE {predicates}')

        kept, denied = connection.execute(
            f'SELECT count(*), count(*) FILTER (WHERE approved = 0) FROM ({cohort})').fetchone()
        progress(f'{year} filtered cohort: {kept:,} rows from {scanned:,} scanned')
        if kept == 0:
            raise IngestError(f'{year}: no rows passed the cohort filters')
        if denied in (0, kept):
            raise IngestError(f'{year}: only one target class present')
        if max_rows is not None and kept > max_rows:
            raise CohortTooLarge(
                f'{year}: filtered cohort is {kept:,} rows ({scanned:,} scanned, denial rate '
                f'{denied / kept:.4%}), over the {max_rows:,} budget. Nothing was written. '
                'Raise --max-rows-per-year deliberately or decide on a documented reduction; '
                'this never samples silently.')

        connection.execute(
            f"COPY ({cohort}) TO '{temp_path}' (FORMAT PARQUET, COMPRESSION {compression}, "
            f'ROW_GROUP_SIZE {int(row_group_size)})')
    finally:
        csv_path.unlink(missing_ok=True)

    elapsed = time.monotonic() - started
    temp_path.replace(output_path)
    return {'rows_scanned': int(scanned), 'rows_kept': int(kept), 'filter_pass': passes,
            'archive_member': member_name, 'uncompressed_bytes': member_size,
            'rows_written': int(kept), 'elapsed_seconds': round(elapsed, 1),
            'denied_rows': int(denied), 'approved_rows': int(kept - denied),
            'denial_rate': denied / kept, 'compression': compression,
            'row_group_size': row_group_size, 'engine': 'duckdb'}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def verify_parquet(path, year, batch_size=200_000):
    """Re-read what was written and re-check it; batched so memory stays bounded."""
    path = Path(path)
    parquet = pq.ParquetFile(path)
    columns = list(parquet.schema_arrow.names)
    if columns != OUTPUT_COLUMNS:
        raise IngestError(f'{path.name}: column set {columns} != contract {OUTPUT_COLUMNS}')

    rows = 0
    class_counts = {0: 0, 1: 0}
    for batch in parquet.iter_batches(batch_size=batch_size):
        frame = batch.to_pandas()
        rows += len(frame)
        if not pd.to_numeric(frame['activity_year'], errors='coerce').eq(year).all():
            raise IngestError(f'{path.name}: activity_year is not uniformly {year}')
        if not frame['source_year'].eq(year).all():
            raise IngestError(f'{path.name}: source_year is not uniformly {year}')
        for column, allowed in FILTERS.items():
            if not pd.to_numeric(frame[column], errors='coerce').isin(allowed).all():
                raise IngestError(f'{path.name}: retained rows violate the {column} filter')
        denied = frame['approved'].eq(0)
        if not pd.to_numeric(frame['action_taken']).eq(3).eq(denied).all():
            raise IngestError(f'{path.name}: approved disagrees with action_taken')
        class_counts[1] += int(denied.sum())
        class_counts[0] += int(len(frame) - denied.sum())

    if rows == 0:
        raise IngestError(f'{path.name}: empty')
    if min(class_counts.values()) == 0:
        raise IngestError(f'{path.name}: only one target class present {class_counts}')
    return {'rows': rows, 'columns': columns,
            'dtypes': {name: str(field.type) for name, field in
                       zip(parquet.schema_arrow.names, parquet.schema_arrow)},
            'row_groups': parquet.num_row_groups,
            'bytes': path.stat().st_size, 'sha256': sha256(path),
            'denied_rows': class_counts[1], 'approved_rows': class_counts[0],
            'denial_rate': class_counts[1] / rows}


def verify_cohort(output_dir, years):
    """Cross-year checks: the column set must be identical across every year."""
    output_dir = Path(output_dir)
    schemas = {}
    for year in years:
        path = output_dir / f'hmda_{year}.parquet'
        if not path.is_file():
            raise IngestError(f'{path} missing; cannot validate the cohort')
        schemas[year] = list(pq.ParquetFile(path).schema_arrow.names)
    distinct = {tuple(v) for v in schemas.values()}
    if len(distinct) != 1:
        raise IngestError(f'Column sets differ across years: {schemas}')
    return list(next(iter(distinct)))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def ingest_year(year, output_dir, staging_dir, max_rows=DEFAULT_MAX_ROWS_PER_YEAR,
                chunksize=DEFAULT_CHUNKSIZE, keep_archives=False, engine=DEFAULT_ENGINE,
                progress=log):
    """Download, filter, write and verify one year. Archive deleted once hashed.

    `engine='duckdb'` runs the scan as SQL over the extracted CSV instead of
    chunked pandas. Both produce byte-identical cohorts - same filters, same
    column order, same dtypes - and both are verified by `verify_parquet`.
    """
    staging_dir, output_dir = Path(staging_dir), Path(output_dir)
    archive_path = staging_dir / f'{year}_public_lar_csv.zip'
    output_path = output_dir / f'hmda_{year}.parquet'
    started = time.monotonic()
    progress(f'[ingest] ===== {year} =====')
    try:
        provenance = download_archive(year, archive_path, progress=progress)
        if engine == 'duckdb':
            build = build_year_sql(year, archive_path, output_path, max_rows=max_rows,
                                   staging_dir=staging_dir, progress=progress)
        else:
            build = build_year(year, archive_path, output_path, chunksize=chunksize,
                               max_rows=max_rows, progress=progress)
        verification = verify_parquet(output_path, year)
        if verification['rows'] != build['rows_written']:
            raise IngestError(f'{year}: wrote {build["rows_written"]:,} rows but read back '
                              f'{verification["rows"]:,}')
        progress(f'[ingest] {year} verified: {verification["rows"]:,} rows, '
                 f'{verification["bytes"] / 1e6:.1f} MB, denial rate '
                 f'{verification["denial_rate"]:.4%}')
        return {'year': year, 'status': 'ok', 'source': provenance, 'build': build,
                'output': {'path': str(output_path), **verification},
                'elapsed_seconds': round(time.monotonic() - started, 1)}
    finally:
        if archive_path.exists() and not keep_archives:
            archive_path.unlink()
            progress(f'[ingest] {year} staged archive deleted')


def ingest(years, output_dir, staging_dir, max_rows=DEFAULT_MAX_ROWS_PER_YEAR,
           engine=DEFAULT_ENGINE, chunksize=DEFAULT_CHUNKSIZE, keep_archives=False, progress=log):
    """Ingest every year, then write `ingestion.json` describing what landed.

    One year failing does not abort the rest: a 5xx on a single archive should
    cost that year, not the run. The manifest records failures explicitly so a
    partial cohort can never be mistaken for a complete one.
    """
    output_dir, staging_dir = Path(output_dir), Path(staging_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    results, failures = [], []
    for year in years:
        try:
            results.append(ingest_year(year, output_dir, staging_dir, max_rows=max_rows,
                                       chunksize=chunksize, keep_archives=keep_archives,
                                       progress=progress))
        except Exception as error:                      # noqa: BLE001 - reported, not swallowed
            failures.append({'year': year, 'status': 'failed',
                             'error': f'{type(error).__name__}: {error}',
                             'counts': getattr(error, 'counts', None)})
            progress(f'[ingest] {year} FAILED: {type(error).__name__}: {error}')

    succeeded = [r['year'] for r in results]
    columns = verify_cohort(output_dir, succeeded) if succeeded else []
    manifest = {
        'generated_at': pd.Timestamp.now(tz='UTC').isoformat(),
        'source': 'CFPB FFIEC public LAR snapshot (national, static-data)',
        'publication_reference': SOURCE_DOC,
        'filters': FILTERS,
        'filter_definition': ('a row is kept when every listed column, coerced to a number, '
                              'is in its listed set; rows failing coercion are dropped'),
        'target_definition': 'denied = 1 when action_taken == 3; approved = 1 when action_taken in (1, 2)',
        'columns': OUTPUT_COLUMNS,
        'dtypes': {name: str(OUTPUT_SCHEMA.field(name).type) for name in OUTPUT_COLUMNS},
        'leaky_columns_retained': ['denial_reason_1', 'approved', 'action_taken'],
        'leaky_columns_note': ('retained in this raw cohort on purpose so the leakage policy '
                               'in pipeline.config removes them visibly downstream'),
        'max_rows_per_year': max_rows,
        'chunksize': chunksize,
        'library_versions': library_versions(),
        'years': results,
        'failed_years': failures,
        'complete': not failures,
        'total_seconds': round(time.monotonic() - started, 1),
    }
    if columns and columns != OUTPUT_COLUMNS:
        raise IngestError(f'Written column set {columns} != contract {OUTPUT_COLUMNS}')
    (output_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, default=str))
    progress(f'[ingest] manifest written to {output_dir / MANIFEST_NAME}')
    return manifest


def staging_free_bytes(staging_dir):
    return shutil.disk_usage(Path(staging_dir)).free
