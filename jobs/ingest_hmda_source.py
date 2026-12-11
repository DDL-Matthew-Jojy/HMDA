"""Build the real HMDA cohort from the published CFPB archives and publish it.

Run as a Domino Job with the project Dataset attached read-write:

    python jobs/ingest_hmda_source.py --output-dir /mnt/data/HMDA-Loan-Analysis/source-2021-2025

Writes `hmda_<year>.parquet` plus `ingestion.json` into a *new* directory. It
never touches the existing `raw/` or `clean/`: the cutover from the 25,000-row
sample to the real cohort is a deliberate, reviewed step, not a side effect of
this Job running.

Staging defaults to /var/tmp because /tmp, /mnt/code and /mnt/artifacts share one
small volume; one national archive is larger than that volume.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq

from pipeline.cleaning import clean, clean_all, feature_frame, split
from pipeline.config import (DATASET_DIR, HOLDOUT_YEAR, TRAIN_YEARS, VALIDATION_YEAR, YEARS,
                             assert_no_leakage)
from pipeline.ingest import (DEFAULT_CHUNKSIZE, DEFAULT_MAX_ROWS_PER_YEAR, MANIFEST_NAME,
                             SOURCE_COLUMNS, ingest, staging_free_bytes)

DEFAULT_OUTPUT_DIR = DATASET_DIR / 'source-2021-2025'
DEFAULT_STAGING_DIR = Path('/var/tmp/hmda-source')
REPORT_NAME = 'hmda_ingest_report.json'


def banner(message, detail=''):
    """A failure nobody can miss in a Job log, with the next action spelled out."""
    line = '!' * 78
    print(f'\n{line}\nHMDA SOURCE INGEST FAILED\n{line}\n{message}\n'
          + (f'\n{detail}\n' if detail else '') + f'{line}\n', file=sys.stderr, flush=True)


def artifacts_dir():
    path = Path(os.getenv('DOMINO_ARTIFACTS_DIR', '/mnt/artifacts'))
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return path if os.access(path, os.W_OK) else None


def write_report(report):
    target = artifacts_dir()
    if target is None:
        print('[ingest] no writable DOMINO_ARTIFACTS_DIR; report not written', flush=True)
        return None
    path = target / REPORT_NAME
    path.write_text(json.dumps(report, indent=2, default=str))
    print(f'[ingest] report written to {path}', flush=True)
    return path


def estimate_clean_all_bytes(output_dir, years):
    """Rough peak memory for `clean_all()`, which holds every raw year at once.

    `load_raw()` reads all years before cleaning any of them, and a raw HMDA row
    is 26 Python strings. That is nothing for a 25,000-row sample and tens of GB
    for the national cohort, so the estimate decides whether attempting it is
    sensible or just an invitation to the OOM killer.
    """
    rows = sum(pq.ParquetFile(Path(output_dir) / f'hmda_{y}.parquet').metadata.num_rows
               for y in years)
    return rows * len(SOURCE_COLUMNS) * 60


def available_bytes():
    return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')


def check_cleaning(output_dir, years):
    """Run the real cleaning pipeline over the new cohort before calling it good.

    `clean()` and `split()` are the shipped functions, called on the real output.
    The years are cleaned one at a time rather than through `clean_all()`: the
    cleaned frames are small (floats, indicators, four categoricals) while the
    raw ones are not, so this is the same computation without holding five raw
    national years in memory simultaneously. `clean_all()` itself is attempted
    afterwards, and its result recorded, when there is room for it.
    """
    print('[ingest] cleaning the new cohort with pipeline.cleaning.clean()', flush=True)
    cleaned, per_year = [], {}
    for year in years:
        raw = pd.read_parquet(Path(output_dir) / f'hmda_{year}.parquet')
        part, report = clean(raw, year)
        del raw
        cleaned.append(part)
        per_year[int(year)] = {'input_rows': report['input_rows'],
                               'output_rows': report['output_rows'],
                               'denial_rate': report['denial_rate'],
                               'dropped': report['dropped']}
        print(f'[ingest] cleaned {year}: {report["input_rows"]:,} -> '
              f'{report["output_rows"]:,} rows, denial rate {report["denial_rate"]:.4%}',
              flush=True)
    frame = pd.concat(cleaned, ignore_index=True)
    del cleaned
    assert_no_leakage(feature_frame(frame).columns, 'ingest cleaning check')
    summary = {'rows': int(len(frame)), 'denial_rate': float(frame.denied.mean()),
               'per_year': per_year}
    if set(years) >= set(TRAIN_YEARS) | {VALIDATION_YEAR, HOLDOUT_YEAR}:
        parts = split(frame, TRAIN_YEARS, VALIDATION_YEAR, HOLDOUT_YEAR)
        summary['splits'] = {name: {'rows': int(len(part)),
                                    'years': sorted(int(y) for y in part.source_year.unique()),
                                    'denial_rate': float(part.denied.mean()),
                                    'classes': sorted(int(c) for c in part.denied.unique())}
                             for name, part in parts.items()}
        for name, part in summary['splits'].items():
            print(f'[ingest] split {name}: {part["rows"]:,} rows, years {part["years"]}, '
                  f'denial rate {part["denial_rate"]:.4%}', flush=True)
    else:
        summary['splits'] = 'not built: --years did not cover the full 2021-2025 contract'
        print(f'[ingest] {summary["splits"]}', flush=True)

    del frame
    needed, free = estimate_clean_all_bytes(output_dir, years), available_bytes()
    if needed > free * 0.6:
        summary['clean_all'] = {
            'attempted': False,
            'reason': f'load_raw() would hold ~{needed / 1e9:.0f} GB of raw rows at once and '
                      f'only {free / 1e9:.0f} GB is free; the per-year path above ran the same '
                      f'clean() and split() without that peak'}
        print(f'[ingest] clean_all() not attempted: {summary["clean_all"]["reason"]}', flush=True)
    else:
        print('[ingest] running pipeline.cleaning.clean_all() over the new cohort', flush=True)
        try:
            combined, manifest = clean_all(output_dir, years=years)
            summary['clean_all'] = {'attempted': True, 'ok': True, 'rows': int(len(combined)),
                                    'denial_rate': float(combined.denied.mean())}
            del combined
        except MemoryError as error:
            summary['clean_all'] = {'attempted': True, 'ok': False,
                                    'error': f'{type(error).__name__}: {error}'}
            print(f'[ingest] clean_all() ran out of memory: {error}', flush=True)
    return summary


def execute(args):
    years = sorted(int(y) for y in args.years)
    output_dir, staging_dir = Path(args.output_dir), Path(args.staging_dir)

    if output_dir.exists() and not os.access(output_dir, os.W_OK):
        raise PermissionError(f'{output_dir} is not writable. Attach the Dataset read-write; '
                              f'a read-only snapshot cannot be built into.')
    if not output_dir.parent.exists():
        raise FileNotFoundError(f'{output_dir.parent} does not exist. Attach the project Dataset '
                                f'(Domino mounts it at {DATASET_DIR}) or pass --output-dir.')
    staging_dir.mkdir(parents=True, exist_ok=True)
    free_gb = staging_free_bytes(staging_dir) / 1e9
    print(f'[ingest] years {years}', flush=True)
    print(f'[ingest] output  {output_dir}', flush=True)
    print(f'[ingest] staging {staging_dir} ({free_gb:.1f} GB free)', flush=True)
    if free_gb < 20:
        raise RuntimeError(f'{staging_dir} has only {free_gb:.1f} GB free; one national archive '
                           f'plus its output needs ~20 GB. Point --staging-dir at a large volume '
                           f'(/var/tmp on this deployment).')

    started = datetime.now(timezone.utc)
    manifest = ingest(years, output_dir, staging_dir, max_rows=args.max_rows_per_year,
                      engine=args.engine, chunksize=args.chunksize,
                      keep_archives=args.keep_archives)

    for entry in manifest['years']:
        build, out = entry['build'], entry['output']
        print(f'[ingest] {entry["year"]}: scanned {build["rows_scanned"]:,} -> kept '
              f'{out["rows"]:,} ({out["bytes"] / 1e6:.1f} MB, denial rate '
              f'{out["denial_rate"]:.4%})', flush=True)
    # Validate whatever landed before failing on what did not: a year that blew
    # the row budget should not also cost the report on the years that worked.
    done = [e['year'] for e in manifest['years']]
    cleaning = check_cleaning(output_dir, done) if done else 'not run: no year was written'
    report = {'started_at': started.isoformat(),
              'finished_at': datetime.now(timezone.utc).isoformat(),
              'domino_run_id': os.getenv('DOMINO_RUN_ID'),
              'output_dir': str(output_dir), 'manifest': str(output_dir / MANIFEST_NAME),
              'years': years, 'written_years': done, 'ingestion': manifest,
              'cleaning_check': cleaning}
    write_report(report)
    if manifest['failed_years']:
        raise RuntimeError(
            'years failed: ' + '; '.join(f'{f["year"]} ({f["error"]})'
                                         for f in manifest['failed_years'])
            + f'. Years that did land: {done}')
    print(f'[ingest] HMDA source ingest SUCCEEDED: {output_dir}', flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--years', nargs='+', type=int, default=YEARS,
                   help='Activity years to ingest (default: 2021-2025)')
    p.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR),
                   help='Where the per-year parquets and ingestion.json land')
    p.add_argument('--staging-dir', default=str(DEFAULT_STAGING_DIR),
                   help='Large scratch volume for the downloaded archives')
    p.add_argument('--max-rows-per-year', type=int, default=DEFAULT_MAX_ROWS_PER_YEAR,
                   help='Stop and report rather than sample if a year exceeds this (default 4,000,000)')
    p.add_argument('--chunksize', type=int, default=DEFAULT_CHUNKSIZE,
                   help='CSV rows read per chunk')
    p.add_argument('--engine', choices=['duckdb', 'pandas'], default='duckdb',
                   help='duckdb runs the scan as SQL (~20x faster on a national year); '
                        'pandas is the chunked fallback')
    p.add_argument('--keep-archives', action='store_true',
                   help='Keep the downloaded zips in the staging directory instead of deleting '
                        'each one once its parquet is written and hashed')
    return p


if __name__ == '__main__':
    try:
        execute(parser().parse_args())
    except Exception as error:
        banner(f'{type(error).__name__}: {error}',
               'Nothing in raw/ or clean/ was modified. Check the staging volume has room, '
               'that files.ffiec.cfpb.gov answered 200, and that the Dataset is attached '
               'read-write, then re-run. Full traceback:\n' + traceback.format_exc())
        raise SystemExit(1)
