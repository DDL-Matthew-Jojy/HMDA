"""Build the cleaned modelling splits from the real cohort, in SQL, as a Domino Job.

Run with the project Dataset attached:

    python jobs/build_clean_splits.py --output-dir /mnt/data/HMDA-Loan-Analysis/clean-2021-2025

Reads `source-2021-2025/hmda_<year>.parquet` and writes `train.parquet`,
`validation.parquet`, `holdout.parquet` plus `cleaning_manifest.json` into a
directory the caller names. The split is the documented temporal one - train
2021-2023, validation 2024, holdout 2025 - with no year in two partitions.

Why this exists alongside `jobs/build_hmda_dataset.py`: that Job calls
`pipeline.cleaning.clean_all()`, which loads every raw year into pandas at once.
That is fine for the 25,000-row-per-year sample and impossible for the 18.7M-row
national cohort, which needs tens of GB of Python strings before cleaning starts.
`pipeline.clean_sql` runs the identical cleaning rules inside DuckDB under an
explicit memory ceiling and streams the result to Parquet, so the same splits can
be built in a container that has a couple of gigabytes to spare.

`--output-dir` has no default that points at the live `clean/`. Replacing the
splits the current model was trained on is a reviewed cutover, not a side effect
of this Job running.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.clean_sql import DEFAULT_SPLITS, OUTPUT_COLUMNS, write_clean_splits_sql
from pipeline.config import (DATASET_DIR, FEATURES, HOLDOUT_YEAR, LEAKY_COLUMNS, PROTECTED_COLUMNS,
                             TARGET_NOTE, TRAIN_YEARS, VALIDATION_YEAR)

DEFAULT_SOURCE_DIR = DATASET_DIR / 'source-2021-2025'
DEFAULT_STAGING_DIR = Path('/var/tmp/hmda-clean-sql')
MANIFEST_NAME = 'cleaning_manifest.json'
REPORT_NAME = 'hmda_clean_splits_report.json'


def banner(message, detail=''):
    """A failure nobody can miss in a Job log, with the next action spelled out."""
    line = '!' * 78
    print(f'\n{line}\nHMDA CLEAN SPLIT BUILD FAILED\n{line}\n{message}\n'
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
        print('[clean] no writable DOMINO_ARTIFACTS_DIR; report not written', flush=True)
        return None
    path = target / REPORT_NAME
    path.write_text(json.dumps(report, indent=2, default=str))
    print(f'[clean] report written to {path}', flush=True)
    return path


def resolve_splits(args):
    """The split contract, overridable only as a whole so it stays auditable."""
    if not args.years:
        return DEFAULT_SPLITS
    chosen = {name: [y for y in years if y in set(args.years)]
              for name, years in DEFAULT_SPLITS.items()}
    empty = [name for name, years in chosen.items() if not years]
    if empty:
        raise ValueError(f'--years {args.years} leaves {empty} empty. The contract is train '
                         f'{TRAIN_YEARS}, validation {VALIDATION_YEAR}, holdout {HOLDOUT_YEAR}; '
                         f'restrict it or drop --years, but do not build a split with no rows.')
    return chosen


def execute(args):
    source_dir, output_dir = Path(args.source_dir), Path(args.output_dir)
    staging_dir = Path(args.staging_dir)

    if not source_dir.is_dir():
        raise FileNotFoundError(f'{source_dir} does not exist. Attach the project Dataset '
                                f'(Domino mounts it at {DATASET_DIR}) or pass --source-dir.')
    if output_dir.exists() and not os.access(output_dir, os.W_OK):
        raise PermissionError(f'{output_dir} is not writable. Attach the Dataset read-write; '
                              f'a read-only snapshot cannot be built into.')
    if not output_dir.parent.exists():
        raise FileNotFoundError(f'{output_dir.parent} does not exist. Create it or point '
                                f'--output-dir somewhere that does.')
    existing = [name for name in DEFAULT_SPLITS if (output_dir / f'{name}.parquet').is_file()]
    if existing and not args.overwrite:
        raise FileExistsError(f'{output_dir} already holds {existing}. Pass --overwrite to '
                              f'replace them, or point --output-dir at a new directory. '
                              f'Overwriting the splits a released model was trained on is a '
                              f'reviewed cutover, not a Job default.')
    staging_dir.mkdir(parents=True, exist_ok=True)

    splits = resolve_splits(args)
    print(f'[clean] source   {source_dir}', flush=True)
    print(f'[clean] output   {output_dir}', flush=True)
    print(f'[clean] staging  {staging_dir} (DuckDB spills here)', flush=True)
    # DuckDB sizes its buffer pool from the node, not the container cgroup, so the
    # ceiling is deliberate and worth printing next to the run it governs.
    print(f'[clean] memory   {args.memory_limit} ceiling'
          + (f', {args.threads} threads' if args.threads else ''), flush=True)
    for name, years in splits.items():
        print(f'[clean] split    {name}: {years}', flush=True)

    started = datetime.now(timezone.utc)
    clock = time.time()
    manifest = write_clean_splits_sql(source_dir, output_dir, splits=splits,
                                      memory_limit=args.memory_limit, threads=args.threads,
                                      temp_dir=str(staging_dir))
    elapsed = time.time() - clock
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

    for report in manifest['per_year']:
        dropped = report['dropped']
        print(f'[clean] {report["year"]}: {report["input_rows"]:,} -> '
              f'{report["output_rows"]:,} rows (dropped {dropped["exact_duplicate_rows"]:,} dupes, '
              f'{dropped["invalid_action_taken"]:,} bad action_taken, '
              f'{dropped["missing_loan_amount"]:,} no loan_amount), denial rate '
              f'{report["denial_rate"]:.4%}', flush=True)
    for name, part in manifest['clean'].items():
        print(f'[clean] wrote {part["path"]} - {part["rows"]:,} rows x {part["columns"]} cols, '
              f'years {part["years"]}, denial rate {part["denial_rate"]:.4%}, '
              f'{part["bytes"] / 1e6:.1f} MB', flush=True)
    print(f'[clean] {manifest["rows"]:,} rows cleaned in {elapsed:.1f}s, '
          f'peak RSS {peak_gb:.2f} GB', flush=True)

    manifest.update({'built_at': started.isoformat(),
                     'finished_at': datetime.now(timezone.utc).isoformat(),
                     'domino_run_id': os.getenv('DOMINO_RUN_ID'),
                     'source_dir': str(source_dir), 'output_dir': str(output_dir),
                     'target_note': TARGET_NOTE, 'columns': OUTPUT_COLUMNS,
                     'split_contract': {'train': TRAIN_YEARS, 'validation': VALIDATION_YEAR,
                                        'holdout': HOLDOUT_YEAR},
                     'wall_seconds': round(elapsed, 1), 'peak_rss_gb': round(peak_gb, 3),
                     'cleaned_by': 'pipeline.clean_sql (DuckDB); rules identical to '
                                   'pipeline.cleaning.clean(), asserted by '
                                   'tests/test_clean_sql.py'})
    (output_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, default=str))
    print(f'[clean] manifest written to {output_dir / MANIFEST_NAME}', flush=True)

    report = {'started_at': started.isoformat(),
              'finished_at': manifest['finished_at'],
              'domino_run_id': os.getenv('DOMINO_RUN_ID'),
              'source_dir': str(source_dir), 'output_dir': str(output_dir),
              'manifest': str(output_dir / MANIFEST_NAME),
              'wall_seconds': round(elapsed, 1), 'peak_rss_gb': round(peak_gb, 3),
              'rows': manifest['rows'], 'denial_rate': manifest['denial_rate'],
              'features': FEATURES, 'protected_attributes': list(PROTECTED_COLUMNS),
              'leakage_policy': LEAKY_COLUMNS,
              'splits': manifest['clean'], 'per_year': manifest['per_year']}
    write_report(report)
    print(f'[clean] HMDA clean split build SUCCEEDED: {output_dir}', flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source-dir', default=str(DEFAULT_SOURCE_DIR),
                   help='Directory holding the raw hmda_<year>.parquet cohort')
    p.add_argument('--output-dir', required=True,
                   help='Where train/validation/holdout.parquet and the manifest land. '
                        'Required on purpose: there is no default that overwrites clean/.')
    p.add_argument('--staging-dir', default=str(DEFAULT_STAGING_DIR),
                   help='Large scratch volume DuckDB spills to (/var/tmp on this deployment)')
    p.add_argument('--memory-limit', default='2GB',
                   help='DuckDB buffer pool ceiling; keep it well under the container cgroup')
    p.add_argument('--threads', type=int, default=None,
                   help='DuckDB thread count (default: DuckDB picks). Lower it to cut peak memory.')
    p.add_argument('--years', nargs='+', type=int, default=None,
                   help='Restrict to these activity years; each split must keep at least one')
    p.add_argument('--overwrite', action='store_true',
                   help='Replace split parquets already present in --output-dir')
    return p


if __name__ == '__main__':
    try:
        execute(parser().parse_args())
    except Exception as error:
        banner(f'{type(error).__name__}: {error}',
               'No existing split was replaced unless --overwrite was passed. Check that '
               '--source-dir holds hmda_<year>.parquet for every year in the split, that '
               '--staging-dir has room for DuckDB to spill, and that --output-dir is writable, '
               'then re-run. Full traceback:\n' + traceback.format_exc())
        raise SystemExit(1)
