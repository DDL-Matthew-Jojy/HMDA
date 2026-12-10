"""Publish the raw cohort and the cleaned, leakage-free splits to the Domino Dataset.

Run as a Domino Job with the project Dataset attached read-write:

    python jobs/build_hmda_dataset.py

The Dataset becomes the single source of truth the training pipeline, the Jobs and
the model endpoint all read from, so what the Dataset tab shows is exactly what
was modelled.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.cleaning import clean_all, sha256, split
from pipeline.config import (DATASET_DIR, FEATURES, HOLDOUT_YEAR, LEAKY_COLUMNS, PROTECTED_COLUMNS,
                             STAGING_DIR, TARGET_NOTE, TRAIN_YEARS, VALIDATION_YEAR, YEARS)

README = """# HMDA-Loan-Analysis Dataset

Public CFPB HMDA snapshot records, sampled to 25,000 rows per activity year
(2021-2025) under the cohort filters in `raw/ingestion_notes.json`.

```
raw/      hmda_<year>.parquet   as-published columns, nothing removed
clean/    train|validation|holdout.parquet   modelling splits produced by pipeline.cleaning
clean/cleaning_manifest.json    per-year cleaning counts and input hashes
```

`raw/` keeps every column, including the leaky ones, so the removal is auditable
rather than invisible. `clean/` is what models are allowed to see: the leakage
policy in `pipeline/config.py` strips `denial_reason_*`, `interest_rate`,
`rate_spread`, loan-cost fields, purchaser type and AUS results, and holds the
protected attributes out of the feature matrix while retaining them for the
fairness audit.

Target: {target}

Splits are temporal - train {train}, validation {validation}, holdout {holdout} -
so no future year informs a model evaluated on an earlier one.
"""


def copy_raw(source, destination, years=YEARS):
    """Mirror the raw cohort into the Dataset, hashing what lands there.

    Re-running against a Dataset that is already its own source is the normal
    case (refresh `clean/` from `raw/`), so an identical source and destination
    is a no-op rather than an error.
    """
    destination.mkdir(parents=True, exist_ok=True)
    copied = {}
    for year in years:
        name = f'hmda_{year}.parquet'
        origin, target = (source / name).resolve(), (destination / name).resolve()
        if origin == target:
            copied[name] = {'sha256': sha256(target), 'bytes': target.stat().st_size,
                            'action': 'already in place'}
            continue
        shutil.copyfile(origin, target)
        copied[name] = {'sha256': sha256(target), 'bytes': target.stat().st_size, 'action': 'copied'}
    return copied


def extract_archive(archive_path, years=YEARS):
    """Pull the yearly Parquet cohort out of the repo's project archive.

    Keeps the Job self-contained: a fresh Domino Job has the Git checkout but no
    staged data, so the cohort is read straight out of `HMDA-project.zip`.
    """
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f'{archive_path} not found')
    destination = Path(tempfile.mkdtemp(prefix='hmda-archive-'))
    with zipfile.ZipFile(archive_path) as archive:
        members = [m for m in archive.namelist() if m.endswith('.parquet') and '/data/' in m]
        for year in years:
            matches = sorted(m for m in members if m.endswith(f'hmda_{year}.parquet'))
            if not matches:
                raise FileNotFoundError(f'{archive_path} has no hmda_{year}.parquet')
            with archive.open(matches[-1]) as source, (destination / f'hmda_{year}.parquet').open('wb') as target:
                shutil.copyfileobj(source, target)
    print(f'[dataset] extracted {len(years)} year files from {archive_path} -> {destination}', flush=True)
    return destination


def _is_dataset_mount(path):
    """True when the path sits under the directory Domino mounts Datasets into."""
    roots = {Path(os.getenv('DOMINO_DATASETS_DIR', '/mnt/data')).resolve(),
             Path(DATASET_DIR).resolve().parent}
    resolved = Path(path).resolve()
    return any(root == resolved or root in resolved.parents for root in roots)


def resolve_source(explicit=None):
    candidates = [Path(explicit)] if explicit else []
    candidates += [STAGING_DIR / 'raw', DATASET_DIR / 'raw', Path('/mnt/data/HMDA_Project')]
    for candidate in candidates:
        if (candidate / f'hmda_{HOLDOUT_YEAR}.parquet').is_file():
            return candidate
    raise FileNotFoundError('No raw HMDA parquet cohort found in: '
                            + ', '.join(str(c) for c in candidates))


def execute(args):
    source = extract_archive(args.archive) if args.archive else resolve_source(args.source)
    target = Path(args.dataset_dir)
    if not target.exists():
        # A missing Dataset mount must fail loudly: `mkdir` cannot conjure one,
        # and silently writing to a local directory that looks like the mount
        # would produce a run whose output nobody can find. Any other target is
        # an ordinary output directory the caller chose, so create it. A Flow
        # node mounts the Dataset read-only - it pins an immutable snapshot -
        # and writes its cleaned splits into the execution's artifacts instead.
        if _is_dataset_mount(target):
            raise FileNotFoundError(
                f'{target} does not exist. Attach the project Dataset to this execution '
                f'(Domino mounts it at {DATASET_DIR}) or pass --dataset-dir.')
        target.mkdir(parents=True, exist_ok=True)
        print(f'[dataset] created output directory {target}', flush=True)
    if not os.access(target, os.W_OK):
        raise PermissionError(
            f'{target} is not writable. ' + ('Attach the Dataset read-write; a read-only '
            'snapshot cannot be built into, so point --dataset-dir at a writable location.'
            if _is_dataset_mount(target) else 'Check the permissions on this path.'))

    print(f'[dataset] source {source} -> {target}', flush=True)
    manifest = {'built_at': datetime.now(timezone.utc).isoformat(),
                'domino_run_id': os.getenv('DOMINO_RUN_ID'),
                'source': str(source), 'target': str(target),
                'target_note': TARGET_NOTE,
                'leakage_policy': LEAKY_COLUMNS,
                'features': FEATURES,
                'protected_attributes': list(PROTECTED_COLUMNS)}

    manifest['raw'] = copy_raw(source, target / 'raw')
    frame, cleaning = clean_all(source)
    manifest['cleaning'] = cleaning

    clean_dir = target / 'clean'
    clean_dir.mkdir(parents=True, exist_ok=True)
    parts = split(frame, TRAIN_YEARS, VALIDATION_YEAR, HOLDOUT_YEAR)
    manifest['clean'] = {}
    for name, part in parts.items():
        path = clean_dir / f'{name}.parquet'
        part.to_parquet(path, index=False)
        manifest['clean'][name] = {'rows': int(len(part)), 'columns': int(part.shape[1]),
                                   'sha256': sha256(path), 'denial_rate': float(part.denied.mean())}
        print(f'[dataset] wrote {path} ({len(part):,} rows)', flush=True)

    (clean_dir / 'cleaning_manifest.json').write_text(json.dumps(manifest, indent=2, default=str))
    (target / 'README.md').write_text(README.format(
        target=TARGET_NOTE, train=TRAIN_YEARS, validation=VALIDATION_YEAR, holdout=HOLDOUT_YEAR))
    print(f'[dataset] HMDA dataset build SUCCEEDED: {target}', flush=True)
    return manifest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default=None, help='Directory holding the raw hmda_<year>.parquet files')
    p.add_argument('--dataset-dir', default=str(DATASET_DIR), help='Mounted Domino Dataset path')
    p.add_argument('--archive', default=None,
                   help='Read the cohort out of a project archive zip instead of a directory '
                        '(for example HMDA-project.zip, so a fresh Job needs no staged data)')
    return p


if __name__ == '__main__':
    try:
        execute(parser().parse_args())
    except Exception as error:
        print(f'HMDA dataset build FAILED: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        raise SystemExit(1)
