"""Drift test: the nornir-build commands in ``scripts/*.cmd`` and ``scripts/*.sh`` use real pipelines and flags.

The scripts are hand-maintained copies of pipeline command lines. When a pipeline or an ``-Argument`` in
``Pipelines.xml`` is renamed or removed, the scripts keep the old spelling and fail only when someone runs them.
This parses every command and checks each pipeline name and ``-Flag`` against ``Pipelines.xml``.

- ``.cmd``: every line ``nornir-build %1 <Pipeline> <args>`` (an optional leading ``@`` is allowed).
- ``.sh``: the backslash-continued ``-m nornir_buildmanager ... "$VOLUME_DIR" <Pipeline> <args>
  --then <Pipeline> <args> ...`` command.

Comment lines (``REM``, ``::``, ``#``) are skipped. Positional args (``%2``, paths) and shell variables are not
checked.
"""

from __future__ import annotations

import re
import shlex
import unittest
import xml.etree.ElementTree as etree
from pathlib import Path
from typing import NamedTuple

import nornir_buildmanager.config
from nornir_buildmanager.build import _ROOT_FLAGS_NO_VALUE, _ROOT_FLAGS_WITH_VALUE

PIPELINES_XML = Path(nornir_buildmanager.config.__file__).parent / 'Pipelines.xml'
SCRIPTS_DIR = Path(__file__).resolve().parents[2] / 'scripts'

# The root nornir-build flags; argparse accepts them before the pipeline name only, but listing them here keeps a
# script that passes one after the pipeline from being flagged twice for the same mistake.
GLOBAL_FLAGS = _ROOT_FLAGS_NO_VALUE | _ROOT_FLAGS_WITH_VALUE

FLAG_RE = re.compile(r'^-[A-Za-z]')
RETIRED_HELP_RE = re.compile(r'^\s*(deprecated|ignored)\b', re.IGNORECASE)
CMD_COMMENT_RE = re.compile(r'^\s*(rem\b|::|#)', re.IGNORECASE)
CMD_COMMAND_RE = re.compile(r'^\s*@?nornir-build\s+%1\s+(?P<rest>.*)$')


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
        for name in ('TEMAlign.cmd', 'TEMAlign.sh', 'TEMBuildQuantized.sh', 'CMPBuild.cmd'):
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

    def test_no_deprecated_or_ignored_flags(self) -> None:
        """No script passes a flag Pipelines.xml keeps only for old command lines (help "Deprecated..."/"Ignored...")."""
        retired = load_retired_flags()
        problems = [f'{command.script}: {command.pipeline} {arg} is deprecated or ignored'
                    for command in all_script_commands()
                    for arg in command.args if arg in retired.get(command.pipeline, set())]
        self.assertEqual([], problems, '\n'.join(problems))


if __name__ == '__main__':
    unittest.main()
