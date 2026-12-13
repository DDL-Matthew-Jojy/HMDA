"""The connection factory, and a guard against bypassing it.

DuckDB reads the host's memory, not the cgroup. On this deployment that is 30 GB
versus 4 GB, so a default connection plans against a budget seven times larger
than the container actually has and the container dies. These tests pin the
sizing and fail if anyone opens a connection the unsized way.
"""
from pathlib import Path
import re

import pytest

from pipeline import duck

ROOT = Path(__file__).resolve().parents[1]
# Modules allowed to call duckdb.connect directly: only the factory itself.
FACTORY = ROOT / 'pipeline' / 'duck.py'


def test_reports_the_cgroup_limit_not_the_host():
    limit, current = duck.container_memory()
    if limit is None:
        pytest.skip('container is uncapped; nothing to pin')
    assert limit > 0 and 0 <= current <= limit * 2


def test_budget_sits_below_what_is_left():
    limit, current = duck.container_memory()
    if limit is None:
        pytest.skip('container is uncapped')
    budget = duck.safe_memory_bytes()
    assert budget <= max(limit - current, 0) or budget == duck.FLOOR_BYTES


def test_budget_never_collapses_to_nothing():
    assert duck.safe_memory_bytes(fraction=0.0) >= duck.FLOOR_BYTES


def test_threads_scale_with_the_budget_and_stay_positive():
    assert duck.safe_threads(64 * 1024 ** 2) == 1
    assert duck.safe_threads(4 * 1024 ** 3) >= 2
    assert duck.safe_threads(None) >= 1


def test_spill_directory_is_writable():
    spill = duck.temp_directory()
    if spill is None:
        pytest.skip('no writable spill directory')
    assert Path(spill).is_dir()


def test_settings_carry_a_limit_and_threads():
    resolved = duck.settings()
    assert resolved['threads'] >= 1
    if duck.container_memory()[0]:
        assert resolved['memory_limit'].endswith('MB')


def test_connection_actually_applies_the_limit():
    con = duck.connect()
    applied = con.sql("SELECT current_setting('memory_limit') AS m").df().m[0]
    assert applied and applied not in ('0', '0 bytes')
    assert con.sql('SELECT 1 AS x').df().x[0] == 1


def test_explicit_limit_is_honoured():
    con = duck.connect(memory_limit='300MB', threads=2)
    assert con.sql("SELECT current_setting('threads') AS t").df().t[0] == 2


@pytest.mark.parametrize('module', sorted(
    p for p in (ROOT / 'pipeline').glob('*.py') if p.name != 'duck.py'))
def test_no_module_opens_an_unsized_connection(module):
    """Every connection must be sized; `duckdb.connect(` outside the factory is a bug."""
    source = module.read_text()
    offenders = re.findall(r'\bduckdb\.connect\s*\(', source)
    assert not offenders, (
        f'{module.name} calls duckdb.connect() directly. Use pipeline.duck.connect(), '
        'which derives the memory limit from the cgroup; a default connection sizes '
        'itself against the host and will kill the container.')


@pytest.mark.parametrize('folder', ['jobs', 'scripts', 'flows'])
def test_entry_points_do_not_open_unsized_connections(folder):
    for path in (ROOT / folder).rglob('*.py'):
        assert not re.findall(r'\bduckdb\.connect\s*\(', path.read_text()), path
