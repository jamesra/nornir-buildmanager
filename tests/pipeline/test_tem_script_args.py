"""The TEM shell scripts (``scripts/*.sh``) answer -h / --help and accept -computational-library.

James, q001275: every script prints its usage (its header comment) for -h or --help, wherever it appears in the
arguments, and exits 0 without a volume folder and without running anything. q001276: -computational-library is an
alias of -computational_library.

The scripts run in bash (Git Bash on Windows); a fake python (``NORNIR_BUILD_PYTHON``) records the arguments the
scripts would pass to nornir-build.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / 'scripts'
ENTRY_SCRIPTS = sorted(p for p in SCRIPTS_DIR.glob('*.sh') if not p.name.startswith('_'))
GIT_BASH = Path(r'C:\Program Files\Git\bin\bash.exe')

FAKE_PYTHON = '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$FAKE_PYTHON_ARGS"\n'


def find_bash() -> str | None:
    """Git Bash on Windows (System32\\bash.exe is WSL, which cannot read these paths), else bash on PATH."""
    if os.name == 'nt':
        return str(GIT_BASH) if GIT_BASH.is_file() else None
    return shutil.which('bash')


def posix_path(path: Path) -> str:
    """A path bash accepts on every platform (forward slashes; Git Bash reads C:/...)."""
    return path.as_posix()


@unittest.skipIf(find_bash() is None, 'bash not available')
class TemScriptArgsTest(unittest.TestCase):
    bash: str
    tmp: Path
    volume: Path
    args_file: Path
    env: dict[str, str]

    def setUp(self) -> None:
        self.bash = find_bash()  # type: ignore[assignment]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.volume = self.tmp / 'volume'
        self.volume.mkdir()
        fake_python = self.tmp / 'fake_python'
        fake_python.write_bytes(FAKE_PYTHON.encode('ascii'))
        fake_python.chmod(0o755)
        self.args_file = self.tmp / 'args.txt'
        self.env = dict(os.environ,
                        NORNIR_BUILD_PYTHON=posix_path(fake_python),
                        NORNIR_COMPUTATIONAL_LIBRARY='numpy',
                        FAKE_PYTHON_ARGS=posix_path(self.args_file))
        self.env.pop('VOLUME_DIR', None)
        self.env.pop('IMPORT_DIR', None)

    def run_script(self, script: Path, *args: str) -> subprocess.CompletedProcess[str]:
        """Run *script* in bash with no stdin, so a prompt fails instead of waiting."""
        return subprocess.run([self.bash, posix_path(script), *args], env=self.env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=60)

    def passed_args(self) -> list[str]:
        """The arguments the fake python received."""
        return self.args_file.read_text(encoding='utf-8').splitlines()

    def test_help_anywhere_prints_usage_and_exits_0(self) -> None:
        missing = posix_path(self.tmp / 'does-not-exist')
        for script in ENTRY_SCRIPTS:
            for args in (['-h'], ['--help'], [missing, '-start-at', '2', '-h'], [missing, missing, '--help']):
                with self.subTest(script=script.name, args=args):
                    result = self.run_script(script, *args)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.splitlines()[0], script.name)
                    self.assertIn('Usage:', result.stdout)
                    self.assertIn('-computational-library', result.stdout)
                    self.assertNotIn('#', result.stdout.splitlines()[0])
                    self.assertFalse(self.args_file.exists(), 'nornir-build was run')
                    self.assertFalse(Path(missing).exists(), 'a folder was created')

    def test_computational_library_alias_reaches_nornir_build_as_underscore(self) -> None:
        result = self.run_script(SCRIPTS_DIR / 'TEMAlign.sh', posix_path(self.volume),
                                 '-computational-library', 'cupy', '-start-at', '2')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self.passed_args()
        self.assertNotIn('-computational-library', args)
        # The script's default comes first; the caller's value follows it and wins in argparse.
        self.assertEqual(args[-args[::-1].index('-computational_library')], 'cupy')
        self.assertLess(args.index('-start-at'), args.index(posix_path(self.volume)))

    def test_temimport_alias_is_a_global_option(self) -> None:
        capture = self.tmp / 'capture'
        capture.mkdir()
        result = self.run_script(SCRIPTS_DIR / 'TEMImport.sh', posix_path(self.volume), posix_path(capture),
                                 '-NoCrush', '-computational-library', 'cupy')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self.passed_args()
        volume_index = args.index(posix_path(self.volume))
        self.assertEqual(args[volume_index - 2:volume_index], ['-computational_library', 'cupy'])
        self.assertEqual(args[volume_index + 1:], ['ImportIDoc', posix_path(capture), '-NoCrush'])


if __name__ == '__main__':
    unittest.main()
