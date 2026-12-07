"""One TEMBuild + TEMAlign writes the final VikingXML: a second run of an unchanged volume does not change it.

Docs RC, prod-1.7.37: TEMAlign.sh ran CreateVikingXML before MosaicToVolume and the registered Assemble, so the first
run's Grid32 and SliceToVolume VikingXML lacked the ChannelToVolume transforms and the Quantized TilePyramid level 032
that Assemble -Downsample 32 builds; a second run added them.

Mosaic.VikingXML is not checked: TEMBuild writes it before TEMAlign makes either, so it still gains them on the next
TEMBuild. No reorder within one script can fix that.

The test runs the chains as the scripts list them (parsed from TEMBuildQuantized.sh and TEMAlign.sh) on three
crushed sections of the IDOC RC2_4Square test volume.
"""

from __future__ import annotations

import difflib
import os
import re
import shlex
import shutil
import tempfile
from collections.abc import Iterator

import pytest
from nornir_buildmanager import build

pytestmark = pytest.mark.needs_data

_SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'scripts')
_SECTIONS = '691,693,694'
#: The VikingXML files TEMAlign writes.
_OUTPUTS = ('Grid32.VikingXML', 'SliceToVolume.VikingXML')


def _script_chain(script_name: str, volume_dir: str) -> list[str]:
    """The nornir-build pipeline chain a TEM script runs: the arguments after its volume folder."""
    with open(os.path.join(_SCRIPTS_DIR, script_name), encoding='utf-8') as script:
        text = script.read()
    command = text[text.index('\nexec '):]
    command = command.replace('\\\n', ' ')
    command = command.split('\n', 2)[1]  # the exec line, joined across its continuations
    command = re.sub(r'\$\{ALIGN_EXTRA\[@\]\+"\$\{ALIGN_EXTRA\[@\]\}"\}', '', command)  # empty unless overridden
    words = shlex.split(command)
    chain = words[words.index('$VOLUME_DIR') + 1:]
    return [word.replace('$VOLUME_DIR', volume_dir) for word in chain]


def _run(volume_dir: str, chain: list[str]) -> None:
    build.Execute([volume_dir, '-debug', '-computational_library', 'numpy', *chain])


def _read_outputs(volume_dir: str) -> dict[str, str]:
    outputs = {}
    for name in _OUTPUTS:
        with open(os.path.join(volume_dir, name), encoding='utf-8') as xml:
            outputs[name] = xml.read()
    return outputs


@pytest.fixture
def volume_dir() -> Iterator[str]:
    """An empty folder under TESTOUTPUTPATH (or the system temp folder) for the volume."""
    parent = os.environ.get('TESTOUTPUTPATH') or None
    if parent is not None:
        os.makedirs(parent, exist_ok=True)
    path = tempfile.mkdtemp(prefix='nornir-temalign-rerun-', dir=parent)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_script_chain_parses() -> None:
    """The parser finds each script's whole chain (guards the parsing the volume test relies on)."""
    chain = _script_chain('TEMAlign.sh', 'V')
    stages = [chain[0]] + [chain[i + 1] for (i, word) in enumerate(chain) if word == '--then']
    assert stages[0] == 'CreateBlobFilter'
    assert stages[-1] == 'ExportImages'
    assert stages.count('CreateVikingXML') == 2
    assert chain[-1] == 'V/Registered'


@pytest.mark.slow  # measured 140-186 s on the workstation (import, TEMBuild, two TEMAlign runs)
def test_one_temalign_run_writes_final_vikingxml(volume_dir: str) -> None:
    input_dir = os.environ.get('TESTINPUTPATH')
    if not input_dir:
        pytest.skip('needs_data: TESTINPUTPATH is not set')
    idoc_dir = os.path.join(input_dir, 'PlatformRaw', 'IDOC', 'RC2_4Square')
    if not os.path.isdir(idoc_dir):
        pytest.skip(f'needs_data: {idoc_dir} does not exist')

    build.Execute([volume_dir, '-debug', 'ImportIDoc', idoc_dir, '-Sections', _SECTIONS])

    _run(volume_dir, _script_chain('TEMBuildQuantized.sh', volume_dir))
    _run(volume_dir, _script_chain('TEMAlign.sh', volume_dir))
    first = _read_outputs(volume_dir)

    _run(volume_dir, _script_chain('TEMBuildQuantized.sh', volume_dir))
    _run(volume_dir, _script_chain('TEMAlign.sh', volume_dir))
    second = _read_outputs(volume_dir)

    for name in _OUTPUTS:
        assert 'ChannelToVolume' in first[name], name
        diff = '\n'.join(difflib.unified_diff(first[name].splitlines(), second[name].splitlines(), 'first run',
                                              'second run', lineterm='', n=1))
        assert not diff, f'{name} changed on a second TEMBuild + TEMAlign run:\n{diff}'
