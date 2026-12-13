"""Tests for the CFPB source ingest: cohort filter, chunking, schema, bad archives.

Nothing here touches the network. Every test builds a tiny synthetic
CSV-inside-a-zip that mimics the published LAR layout - extra published columns
included, so `usecols` is actually exercised - and runs the real code over it.
"""
import io
import zipfile

import pandas as pd
import pyarrow.parquet as pq
import pytest

from pipeline import ingest as I
from pipeline.ingest import (FILTERS, OUTPUT_COLUMNS, SOURCE_COLUMNS, CohortTooLarge,
                             IngestError, build_year, filter_chunk, verify_parquet)

# Published columns we deliberately do not keep; present in the fixture so the
# column selection has something to ignore.
EXTRA_COLUMNS = ['derived_msa_md', 'interest_rate', 'rate_spread', 'aus_1', 'purchaser_type']
PASSING = {'action_taken': '1', 'loan_purpose': '1', 'lien_status': '1',
           'occupancy_type': '1', 'construction_method': '1', 'total_units': '1'}


def row(year=2023, tag='r0', **overrides):
    """One LAR row that passes every cohort filter unless an override breaks it."""
    values = {c: '' for c in SOURCE_COLUMNS + EXTRA_COLUMNS}
    values.update(activity_year=str(year), lei=tag, state_code='GA', county_code='13135',
                  census_tract='13135050612', derived_ethnicity='Not Hispanic or Latino',
                  derived_race='White', derived_sex='Male', loan_type='1',
                  loan_amount='205000', combined_loan_to_value_ratio='80', loan_term='360',
                  property_value='255000', income='90', debt_to_income_ratio='43',
                  applicant_ethnicity_1='2', applicant_race_1='5', applicant_sex='1',
                  applicant_age='35-44', denial_reason_1='10', interest_rate='6.5',
                  derived_msa_md='12060', rate_spread='NA', aus_1='1', purchaser_type='0')
    values.update(PASSING)
    values.update({k: str(v) for k, v in overrides.items()})
    return values


def write_archive(path, rows, member='lar.csv'):
    frame = pd.DataFrame(rows, columns=SOURCE_COLUMNS + EXTRA_COLUMNS)
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, buffer.getvalue())
    return path


@pytest.fixture
def archive(tmp_path):
    """Nine rows: four in cohort (one of them denied), five excluded one filter each."""
    rows = [
        row(tag='keep-originated', action_taken='1'),
        row(tag='keep-approved-not-accepted', action_taken='2'),
        row(tag='keep-denied', action_taken='3', denial_reason_1='1'),
        row(tag='keep-fourplex', total_units='4'),
        row(tag='drop-action', action_taken='6'),
        row(tag='drop-purpose', loan_purpose='2'),
        row(tag='drop-lien', lien_status='2'),
        row(tag='drop-occupancy', occupancy_type='2'),
        row(tag='drop-units', total_units='5'),
    ]
    return write_archive(tmp_path / '2023.zip', rows)


def kept_tags(path):
    return sorted(pd.read_parquet(path)['lei'])


# --- cohort filter ---------------------------------------------------------
def test_filter_keeps_and_drops_the_documented_cohort(archive, tmp_path):
    out = tmp_path / 'hmda_2023.parquet'
    result = build_year(2023, archive, out, chunksize=4)
    assert result['rows_scanned'] == 9
    assert result['rows_kept'] == 4
    assert kept_tags(out) == ['keep-approved-not-accepted', 'keep-denied',
                              'keep-fourplex', 'keep-originated']


@pytest.mark.parametrize('column,bad_value', [('action_taken', '6'), ('loan_purpose', '2'),
                                              ('lien_status', '2'), ('occupancy_type', '2'),
                                              ('construction_method', '2'), ('total_units', '5')])
def test_each_filter_drops_its_own_violation(column, bad_value):
    chunk = pd.DataFrame([row(tag='good'), row(tag='bad', **{column: bad_value})])
    kept, counts = filter_chunk(chunk, 2023)
    assert list(kept['lei']) == ['good']
    assert counts['filter_pass'][column] == 1
    assert counts['rows_scanned'] == 2 and counts['rows_kept'] == 1


def test_unparseable_filter_values_are_dropped_not_coerced():
    chunk = pd.DataFrame([row(tag='good'), row(tag='blank', total_units=''),
                          row(tag='text', action_taken='Exempt')])
    kept, _ = filter_chunk(chunk, 2023)
    assert list(kept['lei']) == ['good']


def test_approved_label_follows_action_taken():
    chunk = pd.DataFrame([row(tag='a', action_taken='1'), row(tag='b', action_taken='2'),
                          row(tag='d', action_taken='3')])
    kept, _ = filter_chunk(chunk, 2023)
    assert dict(zip(kept['lei'], kept['approved'])) == {'a': 1, 'b': 1, 'd': 0}


# --- chunking --------------------------------------------------------------
@pytest.mark.parametrize('chunksize', [1, 2, 3, 4, 5, 8, 9, 100])
def test_chunk_boundaries_neither_drop_nor_duplicate_rows(archive, tmp_path, chunksize):
    out = tmp_path / f'hmda_2023_{chunksize}.parquet'
    result = build_year(2023, archive, out, chunksize=chunksize, row_group_size=2)
    frame = pd.read_parquet(out)
    assert result['rows_scanned'] == 9
    assert len(frame) == 4 and frame['lei'].is_unique
    assert kept_tags(out) == ['keep-approved-not-accepted', 'keep-denied',
                              'keep-fourplex', 'keep-originated']


def test_filter_pass_counts_accumulate_across_chunks(archive, tmp_path):
    whole = build_year(2023, archive, tmp_path / 'a.parquet', chunksize=100)
    pieces = build_year(2023, archive, tmp_path / 'b.parquet', chunksize=2)
    assert whole['filter_pass'] == pieces['filter_pass']
    assert set(whole['filter_pass']) == set(FILTERS)


# --- year agreement --------------------------------------------------------
def test_year_mismatch_is_rejected(tmp_path):
    path = write_archive(tmp_path / '2023.zip', [row(tag='ok'), row(tag='wrong', activity_year=2022)])
    with pytest.raises(IngestError, match='activity_year disagrees'):
        build_year(2023, path, tmp_path / 'hmda_2023.parquet', chunksize=100)
    assert not (tmp_path / 'hmda_2023.parquet').exists()
    assert not list(tmp_path.glob('*.partial'))


def test_whole_archive_for_the_wrong_year_is_rejected(tmp_path):
    path = write_archive(tmp_path / 'lar.zip', [row(year=2022, tag=f'r{i}') for i in range(4)])
    with pytest.raises(IngestError, match='activity_year disagrees'):
        build_year(2023, path, tmp_path / 'hmda_2023.parquet', chunksize=2)


# --- output contract -------------------------------------------------------
def test_output_columns_match_the_contract(archive, tmp_path):
    out = tmp_path / 'hmda_2023.parquet'
    build_year(2023, archive, out, chunksize=3)
    schema = pq.ParquetFile(out).schema_arrow
    assert list(schema.names) == OUTPUT_COLUMNS
    assert [str(schema.field(n).type) for n in OUTPUT_COLUMNS[:len(SOURCE_COLUMNS)]] == ['string'] * len(SOURCE_COLUMNS)
    assert str(schema.field('source_year').type) == 'int64'
    assert str(schema.field('approved').type) == 'int64'
    assert pd.read_parquet(out)['source_year'].eq(2023).all()


def test_output_matches_the_mounted_sample_column_set(archive, tmp_path):
    """The replacement must be drop-in for pipeline.cleaning; same columns, same order."""
    sample = '/mnt/data/HMDA-Loan-Analysis/raw/hmda_2025.parquet'
    try:
        existing = list(pq.ParquetFile(sample).schema_arrow.names)
    except (OSError, FileNotFoundError):
        pytest.skip('mounted sample not available')
    assert existing == OUTPUT_COLUMNS


def test_retained_leaky_columns_are_present_for_auditability(archive, tmp_path):
    out = tmp_path / 'hmda_2023.parquet'
    build_year(2023, archive, out, chunksize=9)
    frame = pd.read_parquet(out)
    assert {'denial_reason_1', 'action_taken', 'approved'} <= set(frame.columns)
    assert frame.loc[frame.lei == 'keep-denied', 'denial_reason_1'].iloc[0] == '1'


def test_excluded_published_columns_are_not_carried(archive, tmp_path):
    out = tmp_path / 'hmda_2023.parquet'
    build_year(2023, archive, out, chunksize=9)
    assert set(EXTRA_COLUMNS).isdisjoint(pd.read_parquet(out).columns)


def test_cleaning_pipeline_consumes_the_output(archive, tmp_path):
    from pipeline.cleaning import clean
    out = tmp_path / 'hmda_2023.parquet'
    build_year(2023, archive, out, chunksize=4)
    cleaned, report = clean(pd.read_parquet(out), year=2023)
    assert len(cleaned) == 4
    assert report['denial_rate'] == pytest.approx(0.25)


# --- refusals --------------------------------------------------------------
def test_garbage_archive_fails_loudly(tmp_path):
    path = tmp_path / 'broken.zip'
    path.write_bytes(b'this is not a zip file, it is an HTML error page')
    with pytest.raises(IngestError, match='not a readable zip archive'):
        build_year(2023, path, tmp_path / 'hmda_2023.parquet')


def test_truncated_archive_fails_loudly(tmp_path, archive):
    truncated = tmp_path / 'truncated.zip'
    truncated.write_bytes(archive.read_bytes()[: len(archive.read_bytes()) // 2])
    with pytest.raises(IngestError):
        build_year(2023, truncated, tmp_path / 'hmda_2023.parquet')
    assert not (tmp_path / 'hmda_2023.parquet').exists()


def test_archive_without_a_single_csv_member_is_rejected(tmp_path):
    path = tmp_path / 'two.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('a.csv', 'activity_year\n2023\n')
        archive.writestr('b.csv', 'activity_year\n2023\n')
    with pytest.raises(IngestError, match='exactly one CSV member'):
        build_year(2023, path, tmp_path / 'hmda_2023.parquet')


def test_missing_required_column_is_rejected(tmp_path):
    frame = pd.DataFrame([row()]).drop(columns=['debt_to_income_ratio'])
    path = tmp_path / 'short.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('lar.csv', frame.to_csv(index=False))
    with pytest.raises(IngestError, match='missing required columns'):
        build_year(2023, path, tmp_path / 'hmda_2023.parquet')


def test_single_class_year_is_rejected(tmp_path):
    path = write_archive(tmp_path / 'approved_only.zip',
                         [row(tag=f'r{i}', action_taken='1') for i in range(5)])
    with pytest.raises(IngestError, match='one target class'):
        build_year(2023, path, tmp_path / 'hmda_2023.parquet')


def test_empty_cohort_is_rejected(tmp_path):
    path = write_archive(tmp_path / 'none.zip',
                         [row(tag=f'r{i}', loan_purpose='2') for i in range(5)])
    with pytest.raises(IngestError, match='no rows passed'):
        build_year(2023, path, tmp_path / 'hmda_2023.parquet')


def test_oversized_cohort_stops_instead_of_sampling(archive, tmp_path):
    out = tmp_path / 'hmda_2023.parquet'
    with pytest.raises(CohortTooLarge, match='never samples silently'):
        build_year(2023, archive, out, chunksize=1, max_rows=2)
    assert not out.exists() and not list(tmp_path.glob('*.partial'))


# --- read-back validation --------------------------------------------------
def test_verify_parquet_reports_the_cohort(archive, tmp_path):
    out = tmp_path / 'hmda_2023.parquet'
    build_year(2023, archive, out, chunksize=4)
    checked = verify_parquet(out, 2023, batch_size=2)
    assert checked['rows'] == 4 and checked['columns'] == OUTPUT_COLUMNS
    assert checked['denial_rate'] == pytest.approx(0.25)
    assert len(checked['sha256']) == 64


def test_verify_parquet_rejects_a_violating_file(tmp_path):
    frame = pd.DataFrame([row(tag='x')])[SOURCE_COLUMNS]
    frame['source_year'] = 2023
    frame['approved'] = 1
    frame.loc[0, 'loan_purpose'] = '2'                      # not in the cohort
    path = tmp_path / 'hmda_2023.parquet'
    frame.to_parquet(path, index=False)
    with pytest.raises(IngestError, match='loan_purpose filter'):
        verify_parquet(path, 2023)


def test_verify_cohort_rejects_mismatched_column_sets(tmp_path, archive):
    build_year(2023, archive, tmp_path / 'hmda_2023.parquet', chunksize=9)
    pd.DataFrame({'activity_year': ['2024']}).to_parquet(tmp_path / 'hmda_2024.parquet', index=False)
    with pytest.raises(IngestError, match='Column sets differ'):
        I.verify_cohort(tmp_path, [2023, 2024])


# --- no network ------------------------------------------------------------
def test_download_refuses_a_redirect(tmp_path, monkeypatch):
    class Response:
        status_code = 302
        headers = {'Location': 'https://example.invalid/'}

        def __enter__(self): return self

        def __exit__(self, *exc): return False

    monkeypatch.setattr(I.requests, 'get', lambda *a, **k: Response())
    with pytest.raises(IngestError, match='HTTP 302'):
        I.download_archive(2023, tmp_path / 'x.zip')
    assert not (tmp_path / 'x.zip').exists()


def test_download_retries_a_throttled_403_then_succeeds(tmp_path, monkeypatch):
    """The CDN answers 403 to automated clients at random; that is a throttle."""
    payload = b'zip-bytes'
    calls = []

    class Response:
        def __init__(self, status):
            self.status_code = status
            self.headers = {'Content-Length': str(len(payload)), 'ETag': '"abc"',
                            'Last-Modified': 'Tue, 23 Jun 2026 13:29:33 GMT'}

        def iter_content(self, _size): yield payload

        def __enter__(self): return self

        def __exit__(self, *exc): return False

    def fake_get(*args, **kwargs):
        calls.append(kwargs.get('headers'))
        return Response(403 if len(calls) < 3 else 200)

    monkeypatch.setattr(I.requests, 'get', fake_get)
    monkeypatch.setattr(I.time, 'sleep', lambda _s: None)
    provenance = I.download_archive(2023, tmp_path / 'x.zip')
    assert len(calls) == 3 and calls[0]['User-Agent'] == 'hmda-ingest/1.0'
    assert provenance['bytes'] == len(payload) and provenance['etag'] == '"abc"'
    assert (tmp_path / 'x.zip').read_bytes() == payload


def test_download_gives_up_after_the_retry_budget(tmp_path, monkeypatch):
    class Response:
        status_code = 503
        headers = {}

        def __enter__(self): return self

        def __exit__(self, *exc): return False

    monkeypatch.setattr(I.requests, 'get', lambda *a, **k: Response())
    monkeypatch.setattr(I.time, 'sleep', lambda _s: None)
    with pytest.raises(IngestError, match='HTTP 503'):
        I.download_archive(2023, tmp_path / 'x.zip', attempts=2)


def test_source_url_is_the_published_snapshot_path():
    assert I.source_url(2024) == ('https://files.ffiec.cfpb.gov/static-data/snapshot/2024/'
                                  '2024_public_lar_csv.zip')
