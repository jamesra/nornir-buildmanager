"""The TEM shell scripts (``scripts/*.sh``) answer -h / --help, accept -computational-library, and pass -Sections.

James, q001275: every script prints its usage (its header comment) for -h or --help, wherever it appears in the
arguments, and exits 0 without a volume folder and without running anything. q001276: -computational-library is an
alias of -computational_library. q001274: the build scripts take ``-Sections <list>`` and pass it to every step of
their chain; CreateVikingXML and MosaicReport accept it and ignore it, so one flag scopes the whole build.

The scripts run in bash (Git Bash on Windows); a fake python (``NORNIR_BUILD_PYTHON``) records the arguments the
scripts would pass to nornir-build.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as etree
from pathlib import Path
from typing import Any
from unittest import mock

import nornir_buildmanager.config
from nornir_buildmanager import build

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / 'scripts'
ENTRY_SCRIPTS = sorted(p for p in SCRIPTS_DIR.glob('*.sh') if not p.name.startswith('_'))
GIT_BASH = Path(r'C:\Program Files\Git\bin\bash.exe')
PIPELINES_XML = Path(nornir_buildmanager.config.__file__).parent / 'Pipelines.xml'

FAKE_PYTHON = '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$FAKE_PYTHON_ARGS"\n'
# Appends every invocation, each ended by INVOCATION_END, for scripts that run python more than once.
INVOCATION_END = '--end-of-invocation--'
FAKE_PYTHON_APPEND = ('#!/usr/bin/env bash\n{ printf "%s\\n" "$@"; printf "%s\\n" "' + INVOCATION_END + '"; } '
                      '>> "$FAKE_PYTHON_ARGS"\n')
# The arguments before nornir-build's own: -Xfrozen_modules=off -m nornir_buildmanager.
PYTHON_PREFIX_LENGTH = 3
# The build scripts whose chain gets -Sections, and the step names of their chain.
SECTION_BUILD_SCRIPTS: dict[str, list[str]] = {
    'TEMBuildQuantized.sh': ['Prune', 'Mosaic', 'Assemble', 'AdjustAssembledContrast', 'AssembleTiles',
                             'MosaicReport', 'BuildTilePyramids', 'CreateVikingXML'],
    'TEMBuildLegacy.sh': ['Prune', 'Histogram', 'AdjustContrast', 'Mosaic', 'Assemble', 'MosaicReport',
                          'CreateVikingXML'],
}
SECTION_BUILD_SCRIPTS['TEMBuild.sh'] = SECTION_BUILD_SCRIPTS['TEMBuildQuantized.sh']
# Steps that cover the whole volume: they accept -Sections and do not use it.
WHOLE_VOLUME_STEPS = ('CreateVikingXML', 'MosaicReport')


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


def chain_segments(argv: list[str]) -> list[list[str]]:
    """Split a nornir-build command line at ``--then``."""
    segments: list[list[str]] = [[]]
    for arg in argv:
        if arg == '--then':
            segments.append([])
        else:
            segments[-1].append(arg)
    return segments


@unittest.skipIf(find_bash() is None, 'bash not available')
class TemScriptSectionsTest(unittest.TestCase):
    """q001274: one -Sections on a build script reaches every step of its chain, and every step parses it."""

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
        fake_python.write_bytes(FAKE_PYTHON_APPEND.encode('ascii'))
        fake_python.chmod(0o755)
        self.args_file = self.tmp / 'args.txt'
        self.env = dict(os.environ,
                        NORNIR_BUILD_PYTHON=posix_path(fake_python),
                        NORNIR_COMPUTATIONAL_LIBRARY='numpy',
                        FAKE_PYTHON_ARGS=posix_path(self.args_file))
        self.env.pop('VOLUME_DIR', None)
        self.env.pop('IMPORT_DIR', None)

    def run_script(self, name: str, *args: str) -> list[list[str]]:
        """Run scripts/*name* in bash; return the nornir-build arguments of each python invocation."""
        result = subprocess.run([self.bash, posix_path(SCRIPTS_DIR / name), *args], check=False, env=self.env,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        invocations: list[list[str]] = [[]]
        for line in self.args_file.read_text(encoding='utf-8').splitlines():
            if line == INVOCATION_END:
                invocations.append([])
            else:
                invocations[-1].append(line)
        return [invocation[PYTHON_PREFIX_LENGTH:] for invocation in invocations if invocation]

    def parsed_steps(self, argv: list[str]) -> list[tuple[str, Any]]:
        """Parse and "run" *argv* with build.Execute, pipelines mocked; return (pipeline, Sections) per step run."""
        ran: list[tuple[str, Any]] = []

        def fake_run(args: argparse.Namespace, volume_tree: Any = None, flush_at_boundary: bool = False) -> Any:
            ran.append((args.PipelineName, getattr(args, 'Sections', 'no Sections argument')))
            return volume_tree

        with mock.patch.object(build, '_run_pipeline_segment', side_effect=fake_run), \
                mock.patch.object(build, 'InitLogging'), \
                mock.patch.object(build, 'init_computational_library'), \
                mock.patch.object(build, '_AppendTimingOutput'), \
                mock.patch.object(build.prettyoutput, 'publish_run_event'), \
                mock.patch.object(build.prettyoutput, 'publish_run_meta'), \
                mock.patch.object(build.prettyoutput, 'publish_early_run_meta'), \
                mock.patch.object(build.prettyoutput, 'Log'):
            build.Execute(argv)
        return ran

    def test_sections_reach_every_step(self) -> None:
        for script, steps in SECTION_BUILD_SCRIPTS.items():
            with self.subTest(script=script):
                self.args_file.unlink(missing_ok=True)
                (argv,) = self.run_script(script, posix_path(self.volume), '-Sections', '1240,1242-1243',
                                          '-start-at', '1')
                segments = chain_segments(argv)
                # -start-at stays a global option, before the volume; -Sections ends every step.
                self.assertLess(argv.index('-start-at'), argv.index(posix_path(self.volume)))
                self.assertEqual([s[-2:] for s in segments], [['-Sections', '1240,1242-1243']] * len(steps))
                self.assertEqual(self.parsed_steps(argv), [(step, [1240, 1242, 1243]) for step in steps])

    def test_sections_equals_form(self) -> None:
        (argv,) = self.run_script('TEMBuildQuantized.sh', posix_path(self.volume), '-Sections=696')
        self.assertEqual([s[-1] for s in chain_segments(argv)],
                         ['-Sections=696'] * len(SECTION_BUILD_SCRIPTS['TEMBuildQuantized.sh']))

    def test_no_sections_means_every_section(self) -> None:
        for script, steps in SECTION_BUILD_SCRIPTS.items():
            with self.subTest(script=script):
                self.args_file.unlink(missing_ok=True)
                (argv,) = self.run_script(script, posix_path(self.volume), '-start-at', '1')
                self.assertFalse([arg for arg in argv if arg.startswith('-Sections')])
                self.assertEqual(self.parsed_steps(argv), [(step, None) for step in steps])

    def test_tembuild_import_passes_sections_to_import_and_build(self) -> None:
        capture = self.tmp / 'capture'
        capture.mkdir()
        import_argv, build_argv = self.run_script('TEMBuild-import.sh', posix_path(self.volume), posix_path(capture),
                                                  '-Sections', '696', '-start-at', '1')
        self.assertEqual(import_argv[import_argv.index('ImportIDoc'):],
                         ['ImportIDoc', posix_path(capture), '-Sections', '696'])
        self.assertNotIn('-start-at', import_argv)
        self.assertEqual([s[-2:] for s in chain_segments(build_argv)],
                         [['-Sections', '696']] * len(SECTION_BUILD_SCRIPTS['TEMBuild.sh']))

    def test_whole_volume_steps_ignore_sections(self) -> None:
        """CreateVikingXML and MosaicReport declare -Sections but nothing in their pipeline reads it."""
        root = etree.parse(PIPELINES_XML).getroot()
        for name in WHOLE_VOLUME_STEPS:
            with self.subTest(pipeline=name):
                (pipeline,) = [p for p in root.findall('Pipeline') if p.get('Name') == name]
                self.assertIn('-Sections', [a.get('flag') for a in pipeline.findall('Arguments/Argument')])
                self.assertNotIn('#Sections', etree.tostring(pipeline, encoding='unicode'))

    def test_cmd_scripts_pass_sections_to_every_step(self) -> None:
        for name in ('TEMBuildQuantized.cmd', 'TEMBuildLegacy.cmd'):
            with self.subTest(script=name):
                lines = (SCRIPTS_DIR / name).read_text(encoding='utf-8').splitlines()
                self.assertIn('if /I "%~2"=="-Sections" set "SECTIONS_ARG=-Sections %~3"', lines)
                steps = [line for line in lines if line.startswith('nornir-build %1 ')]
                self.assertEqual(len(steps), len(SECTION_BUILD_SCRIPTS[name.replace('.cmd', '.sh')]))
                for line in steps:
                    self.assertTrue(line.endswith(' %SECTIONS_ARG%'), line)


if __name__ == '__main__':
    unittest.main()
