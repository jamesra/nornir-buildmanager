"""A relative volume path still puts nornir-build's logs in ``<volume>/logs``.

``SetupLogging`` joins a relative ``OutputPath`` under ``TESTOUTPUTPATH`` or the temp dir, so ``nornir-build
Mosaic vol`` wrote its logs to ``<temp>/vol/logs`` instead of the volume (Docs RC on 1.7.35).
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import textwrap
from pathlib import Path

_SCRIPT = textwrap.dedent(
    """
    import logging, sys
    from nornir_buildmanager import build
    build.InitLogging(['RecoverLinks', sys.argv[1]])
    logging.getLogger('nornir_test.relative').warning('relative-volume-line')
    """
)


def test_relative_volume_path_logs_into_volume(tmp_path: Path) -> None:
    (tmp_path / 'vol').mkdir()
    test_output = tmp_path / 'testoutput'
    env = dict(os.environ)
    env['TESTOUTPUTPATH'] = str(test_output)
    env['NORNIR_HEADLESS'] = '1'
    env.pop('NORNIR_LOG_ROOT', None)
    env.pop('NORNIR_LOG_SESSION_ID', None)

    completed = subprocess.run([sys.executable, '-c', _SCRIPT, 'vol'], cwd=tmp_path, capture_output=True,
                               text=True, env=env, check=False, timeout=300)
    assert completed.returncode == 0, completed.stderr

    volume_logs = glob.glob(str(tmp_path / 'vol' / 'logs' / 'log-*[0-9].txt'))
    assert len(volume_logs) == 1, volume_logs
    assert 'relative-volume-line' in Path(volume_logs[0]).read_text(encoding='utf-8')
    assert not (test_output / 'vol').exists()
