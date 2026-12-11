"""Report the memory this execution actually has, and what DuckDB will be given.

Run it in any workspace, Job or Flow node before scheduling heavy work:

    python scripts/check_memory.py

`free` reports the *node*; the cgroup is what kills you. On this deployment the
Small workspace tier is 4 GB while the node shows 30 GB, which is how an
unsized DuckDB connection took the workspace down repeatedly.
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.duck import container_memory, settings, temp_directory  # noqa: E402


def gb(value):
    return f'{value / 1024 ** 3:.2f} GB'


def main():
    limit, current = container_memory()
    print(f'tier            : {os.getenv("DOMINO_HARDWARE_TIER_ID", "unknown")}')
    print(f'cpus            : {os.cpu_count()}')
    if limit:
        print(f'cgroup limit    : {gb(limit)}')
        print(f'cgroup in use   : {gb(current)}  ({gb(max(limit - current, 0))} free)')
    else:
        print('cgroup limit    : uncapped (DuckDB will size against the node)')
    try:
        node = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines()
                        if l.startswith('MemTotal'))) * 1024
        print(f'node MemTotal   : {gb(node)}   <- what `free` shows; not your budget')
    except Exception:
        pass
    spill = temp_directory()
    if spill:
        print(f'spill directory : {spill} ({gb(shutil.disk_usage(spill).free)} free)')
    print(f'duckdb settings : {settings()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
