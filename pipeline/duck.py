"""The one place DuckDB connections are made, sized against the container.

DuckDB sizes its memory budget from the *host*, not the cgroup. On this
deployment `free` reports 30 GB while `/sys/fs/cgroup/memory.max` is 4 GB, so a
default connection will happily plan a query that gets the container killed -
which is what kept taking this workspace down. Nothing here should ever call
`duckdb.connect()` directly; call `connect()` below and the limit is derived
from the cgroup every time.

Two settings matter beyond the limit itself. `temp_directory` has to sit on a
volume with real room, because the whole point of a budget is that DuckDB spills
rather than fails - on this deployment `/tmp`, `/mnt/code` and `/mnt/artifacts`
share one 4.9 GB volume, while `/var/tmp` has 400+ GB. And `threads` multiplies
per-thread buffers, so a tight container wants fewer of them.
"""
import os
import shutil
from pathlib import Path

# Fraction of the container's *remaining* memory a query may use. The rest is
# headroom for the Python process, Arrow conversion and the OS.
DEFAULT_FRACTION = 0.5
FLOOR_BYTES = 256 * 1024 ** 2
# Preferred spill locations, largest-volume-first; the first writable one wins.
TEMP_CANDIDATES = ('/var/tmp', '/mnt/data', '/tmp')
MIN_TEMP_FREE_BYTES = 20 * 1024 ** 3

CGROUP_V2 = Path('/sys/fs/cgroup/memory.max')
CGROUP_V2_CURRENT = Path('/sys/fs/cgroup/memory.current')
CGROUP_V1 = Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')
CGROUP_V1_CURRENT = Path('/sys/fs/cgroup/memory/memory.usage_in_bytes')


def _read_int(path):
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == 'max':
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    # cgroup v1 writes a sentinel near 2**63 to mean "unlimited".
    return None if value > 1 << 50 else value


def container_memory():
    """(limit, current) bytes for this container, or (None, None) if uncapped."""
    for limit_path, current_path in ((CGROUP_V2, CGROUP_V2_CURRENT),
                                     (CGROUP_V1, CGROUP_V1_CURRENT)):
        limit = _read_int(limit_path)
        if limit:
            return limit, (_read_int(current_path) or 0)
    return None, None


def safe_memory_bytes(fraction=DEFAULT_FRACTION, reserve=None):
    """How much a query may use without risking the container.

    Measured against what is *left* rather than the total, because the Python
    process holding the connection is already inside the same limit.
    """
    limit, current = container_memory()
    if not limit:
        return None                      # uncapped: let DuckDB decide
    available = max(limit - current, 0)
    if reserve:
        available = max(available - reserve, 0)
    return max(int(available * fraction), FLOOR_BYTES)


def temp_directory(preferred=None):
    """A writable spill directory with room, so a budget means spill not failure."""
    candidates = ([preferred] if preferred else []) + list(TEMP_CANDIDATES)
    best, best_free = None, -1
    for candidate in candidates:
        path = Path(candidate)
        if not path.is_dir() or not os.access(path, os.W_OK):
            continue
        free = shutil.disk_usage(path).free
        if preferred and candidate == preferred:
            return str(path)
        if free > best_free:
            best, best_free = path, free
    if best is None:
        return None
    if best_free < MIN_TEMP_FREE_BYTES:
        print(f'[duck] warning: spill directory {best} has only '
              f'{best_free / 1024 ** 3:.1f} GB free')
    return str(best)


def safe_threads(limit_bytes=None, cap=8):
    """Fewer threads in a tight container: each one carries its own buffers."""
    cpus = os.cpu_count() or 2
    if not limit_bytes:
        return min(cpus, cap)
    # Measured, not guessed: the full 18.7M-row clean peaked at 2.06 GB RSS on
    # 4 threads with a 2 GB limit, so the marginal cost of a thread is well
    # under 200 MB. Budgeting ~192 MB each keeps some slack.
    per_thread = 192 * 1024 ** 2
    return max(1, min(cpus, cap, int(limit_bytes // per_thread) or 1))


def settings(memory_limit=None, threads=None, temp_dir=None, fraction=DEFAULT_FRACTION):
    """Resolve the config a connection will use, without opening one."""
    budget = safe_memory_bytes(fraction)
    if memory_limit is None and budget:
        memory_limit = f'{budget // 1024 ** 2}MB'
    resolved = {}
    if memory_limit:
        resolved['memory_limit'] = memory_limit
    resolved['threads'] = threads or safe_threads(budget)
    spill = temp_directory(temp_dir)
    if spill:
        resolved['temp_directory'] = spill
    return resolved


def connect(database=':memory:', memory_limit=None, threads=None, temp_dir=None,
            read_only=False, fraction=DEFAULT_FRACTION, announce=False):
    """Open a DuckDB connection sized for this container."""
    import duckdb

    config = settings(memory_limit, threads, temp_dir, fraction)
    spill = config.pop('temp_directory', None)
    connection = duckdb.connect(database=database, read_only=read_only, config=config)
    if spill:
        connection.execute(f"SET temp_directory='{spill}'")
        # Bound the spill too, so a runaway query fails on disk instead of
        # filling a volume other things depend on.
        free = shutil.disk_usage(spill).free
        connection.execute(f"SET max_temp_directory_size='{int(free * 0.8) // 1024 ** 3}GiB'")
    if announce:
        limit, current = container_memory()
        where = f'{limit / 1024 ** 3:.1f} GB cgroup, {current / 1024 ** 3:.1f} GB in use' \
            if limit else 'uncapped'
        print(f'[duck] {config.get("memory_limit", "default")} limit, '
              f'{config["threads"]} threads, spill={spill} ({where})', flush=True)
    return connection
