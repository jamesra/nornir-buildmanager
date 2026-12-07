"""An uncaught exception in nornir-build is logged with its traceback before the process exits.

With ``-debug`` (every TEM script passes it) stages are not wrapped, and a fatal traceback reached only stderr,
never the volume log or the session log (Docs RC on 1.7.35).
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
    import sys
    import nornir_buildmanager.volumemanager.volumemanager as vm
    from nornir_buildmanager import build

    def fail(*_args, **_kwargs):
        raise RuntimeError('boom-fatal-exception')

    vm.VolumeManager.Load = staticmethod(fail)
    build.Execute(['-debug', 'RecoverLinks', sys.argv[1]])
    """
)


def _read_one(pattern: str) -> str:
    """Return the text of the single file matching *pattern*."""
    matches = glob.glob(pattern)
    assert len(matches) == 1, matches
    return Path(matches[0]).read_text(encoding='utf-8')


def test_uncaught_exception_logged_to_volume_and_session_logs(tmp_path: Path) -> None:
    volume = tmp_path / 'volume'
    volume.mkdir()
    log_root = tmp_path / 'logroot'
    env = dict(os.environ)
    env['NORNIR_LOG_ROOT'] = str(log_root)
    env['TESTOUTPUTPATH'] = str(tmp_path / 'testoutput')
    env['NORNIR_HEADLESS'] = '1'
    env.pop('NORNIR_LOG_SESSION_ID', None)
    env.pop('ECLIPSE', None)

    completed = subprocess.run([sys.executable, '-c', _SCRIPT, str(volume)], capture_output=True, text=True,
                               env=env, check=False, timeout=300)

    # stderr and the exit status are unchanged.
    assert completed.returncode == 1, completed.stderr
    assert 'Traceback' in completed.stderr
    assert 'RuntimeError: boom-fatal-exception' in completed.stderr

    for pattern in (str(volume / 'logs' / 'log-*[0-9].txt'),
                    str(volume / 'logs' / 'log-*-Errors.txt'),
                    str(log_root / '*' / 'nornir-session-*[0-9].log'),
                    str(log_root / '*' / 'nornir-session-*-errors.log')):
        text = _read_one(pattern)
        assert 'ERROR - nornir_buildmanager.build' in text, pattern
        assert 'Traceback' in text, pattern
        assert 'RuntimeError: boom-fatal-exception' in text, pattern
