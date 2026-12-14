"""Refresh the committed evidence snapshot the agent Model API reads.

A Domino Model API is built from project files at a commit; it cannot mount the
Domino Dataset the App and Workspaces read. So the agent endpoint ships a frozen
copy of the published reports. Every file whose digest appears in `run.json` is
verified on the way in, so a snapshot that silently drifts from the run that
produced it cannot be committed.

    python scripts/snapshot_reports.py
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path('/mnt/data/HMDA-Loan-Analysis/reports-v2')
DST = ROOT / 'reports-v2-snapshot'


def main():
    if not (SRC / 'run.json').is_file():
        print(f'FAILED: no published reports at {SRC}. Mount the Dataset first.')
        return 1
    run = json.loads((SRC / 'run.json').read_text())
    expected = run.get('artifact_sha256', {})
    DST.mkdir(exist_ok=True)
    copied, verified, unlisted = [], 0, []
    for path in sorted(SRC.iterdir()):
        if path.suffix not in {'.json', '.csv'}:
            continue
        shutil.copy2(path, DST / path.name)
        digest = hashlib.sha256((DST / path.name).read_bytes()).hexdigest()
        key = f'reports/{path.name}'
        if key in expected:
            if expected[key] != digest:
                print(f'FAILED: {path.name} does not match its digest in run.json.')
                return 1
            verified += 1
        else:
            unlisted.append(path.name)
        copied.append(path.name)
    (DST / 'SNAPSHOT.json').write_text(json.dumps({
        'source_run_id': run.get('tracking', {}).get('parent_run_id'),
        'domino_run_id': run.get('domino', {}).get('DOMINO_RUN_ID'),
        'registry_source': 'reports-v2 published by the v2 pipeline',
        'files': copied,
        'sha256_verified_against_run_json': verified,
        'not_listed_in_run_json': unlisted,
        'note': ('Frozen copy of the published evidence, committed so the agent Model API '
                 'can read it. Regenerate with scripts/snapshot_reports.py; never edit by hand.'),
    }, indent=2))
    print(f'VERIFIED: {len(copied)} files, {verified} matched run.json, '
          f'{len(unlisted)} not listed ({", ".join(unlisted) or "none"}).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
