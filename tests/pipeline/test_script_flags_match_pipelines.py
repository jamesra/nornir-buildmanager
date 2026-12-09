"""Drift test: the nornir-build commands in ``scripts/*.cmd`` and ``scripts/*.sh`` use real pipelines and flags.

The scripts are hand-maintained copies of pipeline command lines. When a pipeline or an ``-Argument`` in
``Pipelines.xml`` is renamed or removed, the scripts keep the old spelling and fail only when someone runs them.
This parses every command and checks each pipeline name and ``-Flag`` against ``Pipelines.xml``.

- ``.cmd``: every line ``nornir-build %1 <Pipeline> <args>`` (an optional leading ``@`` is allowed).
- ``.sh``: the backslash-continued ``-m nornir_buildmanager ... "$VOLUME_DIR" <Pipeline> <args>
  --then <Pipeline> <args> ...`` command.

Comment lines (``REM``, ``::``, ``#``) are skipped. Positional args (``%2``, paths) and shell variables are not
checked by name; for the parse check they become ``1``.

Each command must also parse with its pipeline's own argument parser (required flags, value types, stray
positionals), and the scripts in ``PAIRED_SCRIPTS`` must run the same steps in their .cmd and .sh forms.
"""

from __future__ import annotations

import contextlib
import io
import re
import shlex
import unittest
import xml.etree.ElementTree as etree
from pathlib import Path
from typing import NamedTuple

import nornir_buildmanager.config
from nornir_buildmanager.build import (
    _ROOT_FLAGS_NO_VALUE,
    _ROOT_FLAGS_WITH_VALUE,
    BuildParserRoot,
)

PIPELINES_XML = Path(nornir_buildmanager.config.__file__).parent / 'Pipelines.xml'
SCRIPTS_DIR = Path(__file__).resolve().parents[2] / 'scripts'

# The root nornir-build flags; argparse accepts them before the pipeline name only, but listing them here keeps a
# script that passes one after the pipeline from being flagged twice for the same mistake.
GLOBAL_FLAGS = _ROOT_FLAGS_NO_VALUE | _ROOT_FLAGS_WITH_VALUE

FLAG_RE = re.compile(r'^-[A-Za-z]')
RETIRED_HELP_RE = re.compile(r'^\s*(deprecated|ignored)\b', re.IGNORECASE)
CMD_COMMENT_RE = re.compile(r'^\s*(rem\b|::|#)', re.IGNORECASE)
CMD_COMMAND_RE = re.compile(r'^\s*@?nornir-build\s+%1\s+(?P<rest>.*)$')
# A script's own arguments: %1 in .cmd, $VOLUME_DIR or ${VOLUME_DIR} in .sh.
SCRIPT_VARIABLE_RE = re.compile(r'%\d|\$\{?[A-Za-z_][A-Za-z0-9_]*\}?')
# Optional arguments a script adds when its caller gives them (-Sections): a shell array (${SECTIONS_ARGS[@]...})
# in .sh, a variable (%SECTIONS_ARG%) in .cmd. They may be empty, so they are left out of the checks.
CMD_OPTIONAL_ARGS_RE = re.compile(r'^%[A-Za-z_][A-Za-z0-9_]*%$')
# Scripts kept as a .cmd and .sh pair with the same steps.
PAIRED_SCRIPTS = ('TEMAlign', 'TEMBuildQuantized', 'TEMBuildLegacy', 'CMPBuild', 'CMPAlign', 'CMPIntoTEMAlign')


class ScriptCommand(NamedTuple):
    """One pipeline invocation found in a script."""

    script: str
    pipeline: str
    args: list[str]


def load_pipeline_flags() -> dict[str, set[str]]:
    """Map each pipeline name to its Argument flags plus the flags shared by all pipelines."""
    root = etree.parse(PIPELINES_XML).getroot()

    def flags_of(node: etree.Element) -> set[str]:
        return {name.strip() for arg in node.findall('Arguments/Argument') for name in arg.get('flag', '').split(',')}

    shared = flags_of(root) | GLOBAL_FLAGS
    return {p.get('Name', ''): flags_of(p) | shared for p in root.findall('Pipeline')}


def load_retired_flags() -> dict[str, set[str]]:
    """Map each pipeline name to its flags whose help starts with "Deprecated" or "Ignored".

    Pipelines.xml keeps such flags so old command lines still parse; the scripts must use the current flag.
    """
    root = etree.parse(PIPELINES_XML).getroot()
    retired: dict[str, set[str]] = {}
    for pipeline in root.findall('Pipeline'):
        retired[pipeline.get('Name', '')] = {
            name.strip()
            for arg in pipeline.findall('Arguments/Argument') if RETIRED_HELP_RE.match(arg.get('help', ''))
            for name in arg.get('flag', '').split(',')}
    return retired


def cmd_commands(path: Path) -> list[ScriptCommand]:
    """Return the ``nornir-build %1 <Pipeline> ...`` commands in a .cmd file."""
    commands: list[ScriptCommand] = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if CMD_COMMENT_RE.match(line):
            continue
        match = CMD_COMMAND_RE.match(line)
        if match is None:
            continue
        tokens = shlex.split(match['rest'], posix=False)
        commands.append(ScriptCommand(path.name, tokens[0], tokens[1:]))
    return commands


def sh_commands(path: Path) -> list[ScriptCommand]:
    """Return the pipelines in a .sh file's ``-m nornir_buildmanager ... --then ...`` command."""
    lines = [line for line in path.read_text(encoding='utf-8').splitlines() if not line.lstrip().startswith('#')]
    joined = re.sub(r'\\\r?\n', ' ', '\n'.join(lines))
    commands: list[ScriptCommand] = []
    for line in joined.splitlines():
        if '-m nornir_buildmanager' not in line:
            continue
        tokens = shlex.split(line)
        # The volume folder is the last positional before the pipeline name.
        start = tokens.index('$VOLUME_DIR') + 1
        segment: list[str] = []
        for token in tokens[start:] + ['--then']:
            if token == '--then':
                commands.append(ScriptCommand(path.name, segment[0], segment[1:]))
                segment = []
            else:
                segment.append(token)
    return commands


def is_optional_arguments(arg: str) -> bool:
    """True for a token that holds optional arguments: a shell array (``[@]``) or a .cmd ``%VARIABLE%``."""
    return '[@]' in arg or CMD_OPTIONAL_ARGS_RE.match(arg) is not None


def script_argument_value(arg: str) -> str:
    """The value a script argument reaches nornir-build with: script arguments (%1, $VOLUME_DIR) become 1, cmd quotes
    are dropped."""
    arg = SCRIPT_VARIABLE_RE.sub('1', arg)
    if len(arg) >= 2 and arg[0] == arg[-1] == '"':
        arg = arg[1:-1]
    return arg


def comparable_steps(commands: list[ScriptCommand]) -> list[str]:
    """One line per step, with batch arguments (%1) and shell variables ($VOLUME_DIR) both written <arg>.

    Optional arguments (``${ALIGN_EXTRA[@]...}``, ``%SECTIONS_ARG%``) are dropped; ALIGN_EXTRA holds options the
    .cmd scripts do not have.
    """
    steps: list[str] = []
    for command in commands:
        args = [script_argument_value(SCRIPT_VARIABLE_RE.sub('<arg>', arg)).replace('\\', '/')
                for arg in command.args if not is_optional_arguments(arg)]
        steps.append(' '.join([command.pipeline, *args]))
    return steps


def all_script_commands() -> list[ScriptCommand]:
    """Every pipeline command in scripts/*.cmd and scripts/*.sh."""
    commands: list[ScriptCommand] = []
    for path in sorted(SCRIPTS_DIR.glob('*.cmd')):
        commands.extend(cmd_commands(path))
    for path in sorted(SCRIPTS_DIR.glob('*.sh')):
        commands.extend(sh_commands(path))
    return commands


class TestScriptFlagsMatchPipelines(unittest.TestCase):
    maxDiff = None

    def test_scripts_found(self) -> None:
        """The parser finds commands in the scripts that hold them (guards against a parser that finds nothing)."""
        scripts = {c.script for c in all_script_commands()}
        for name in ('TEMAlign.cmd', 'TEMAlign.sh', 'TEMBuildQuantized.sh', 'CMPBuild.cmd', 'CMPBuild.sh'):
            self.assertIn(name, scripts)

    def test_pipelines_and_flags_exist(self) -> None:
        """Every script command names a pipeline in Pipelines.xml and uses only that pipeline's flags."""
        pipeline_flags = load_pipeline_flags()
        problems: list[str] = []
        for command in all_script_commands():
            flags = pipeline_flags.get(command.pipeline)
            if flags is None:
                problems.append(f'{command.script}: unknown pipeline {command.pipeline}')
                continue
            for arg in command.args:
                if FLAG_RE.match(arg) and arg not in flags:
                    problems.append(f'{command.script}: {command.pipeline} has no flag {arg}')
        self.assertEqual([], problems, '\n'.join(problems))

    def test_commands_parse(self) -> None:
        """Every script command parses with its pipeline's own argument parser.

        Docs RC (2026-12-07): CMPBuild.cmd's ImportPMG lacked the required -Scale, CMPIntoTEMAlign.cmd passed
        CreateStosGroup positional arguments, and "-min_blend 0.05-travel_limit 512" gave -min_blend a value
        that is not a float. Every flag existed, so the flag check above passed.
        """
        parser = BuildParserRoot()
        problems: list[str] = []
        for command in all_script_commands():
            args = [command.pipeline, 'volume'] + [script_argument_value(arg) for arg in command.args
                                                   if not is_optional_arguments(arg)]
            stderr = io.StringIO()
            try:
                with contextlib.redirect_stderr(stderr):
                    parser.parse_args(args)
            except SystemExit:
                error = stderr.getvalue().strip().splitlines()
                problems.append(f'{command.script}: {command.pipeline}: {error[-1] if error else "parse failed"}')
        self.assertEqual([], problems, '\n'.join(problems))

    def test_cmd_and_sh_pairs_have_the_same_steps(self) -> None:
        """Each paired .cmd and .sh script runs the same pipelines with the same arguments, in the same order."""
        for name in PAIRED_SCRIPTS:
            with self.subTest(script=name):
                cmd_steps = comparable_steps(cmd_commands(SCRIPTS_DIR / f'{name}.cmd'))
                sh_steps = comparable_steps(sh_commands(SCRIPTS_DIR / f'{name}.sh'))
                self.assertTrue(cmd_steps, f'{name}.cmd has no commands')
                self.assertEqual(cmd_steps, sh_steps)

    def test_no_deprecated_or_ignored_flags(self) -> None:
        """No script passes a flag Pipelines.xml keeps only for old command lines (help "Deprecated..."/"Ignored...")."""
        retired = load_retired_flags()
        problems = [f'{command.script}: {command.pipeline} {arg} is deprecated or ignored'
                    for command in all_script_commands()
                    for arg in command.args if arg in retired.get(command.pipeline, set())]
        self.assertEqual([], problems, '\n'.join(problems))


if __name__ == '__main__':
    unittest.main()
