"""NORNIR_TEMP_DIR must redirect TEMP/TMP/TMPDIR for single pipelines and ``--then`` chains alike.

``build.Execute`` used to hand ``--then`` runs to ``ExecuteChain`` before applying the override, so chained runs
(TEMBuild, TEMAlign) wrote their temp files to the default disk (nornir-review#267).
"""

from __future__ import annotations

import os

import pytest

from nornir_buildmanager import build

_TEMP_VARS = ('TEMP', 'TMP', 'TMPDIR')


class _StopAfterOverride(Exception):
    """Raised by a stub to end ``Execute`` once the override has had its chance to run."""


@pytest.fixture
def temp_env(monkeypatch, tmp_path):
    """Set the three temp variables to a known value (restored on teardown) and clear the override."""
    for name in _TEMP_VARS:
        monkeypatch.setenv(name, 'original')
    monkeypatch.delenv('NORNIR_TEMP_DIR', raising=False)
    return tmp_path


def _stub_pipeline_entry(monkeypatch):
    def stop(*_args, **_kwargs):
        raise _StopAfterOverride

    monkeypatch.setattr(build, 'ExecuteChain', stop)
    monkeypatch.setattr(build, 'InitLogging', stop)


def _read_temp_env() -> dict[str, str]:
    return {name: os.environ[name] for name in _TEMP_VARS}


@pytest.mark.parametrize('argv', [['Pipeline', 'volume', '--then', 'Other'], ['Pipeline', 'volume']],
                         ids=['chain', 'single'])
def test_temp_dir_override_applies_before_pipeline_runs(monkeypatch, temp_env, argv):
    target = temp_env / 'nornir_temp'
    monkeypatch.setenv('NORNIR_TEMP_DIR', str(target))
    _stub_pipeline_entry(monkeypatch)

    with pytest.raises(_StopAfterOverride):
        build.Execute(argv)

    assert _read_temp_env() == {name: str(target) for name in _TEMP_VARS}
    assert target.is_dir()


@pytest.mark.parametrize('argv', [['Pipeline', 'volume', '--then', 'Other'], ['Pipeline', 'volume']],
                         ids=['chain', 'single'])
def test_without_override_temp_variables_are_untouched(monkeypatch, temp_env, argv):
    _stub_pipeline_entry(monkeypatch)

    with pytest.raises(_StopAfterOverride):
        build.Execute(argv)

    assert _read_temp_env() == {name: 'original' for name in _TEMP_VARS}
