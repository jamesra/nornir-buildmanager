"""One TEMBuild + TEMAlign writes the final VikingXML; TEMAlign -stop-after RefineSectionAlignment#2 writes Grid32.

James's decision #216 (b), 2026-12-07:

- TEMAlign writes Grid32.VikingXML right after the grid pass (AssembleStosOverlays -StosGroup Grid), so
  ``-stop-after RefineSectionAlignment#2`` leaves it for reviewing the pairs in Viking before the volume is built.
  54349fd had moved it to the end of the chain. SliceToVolume.VikingXML is still written at the end, after
  MosaicToVolume and the registered Assemble.
- TEMBuild leaves the Quantized tile pyramid level 032 in place before it writes Mosaic.VikingXML: TEMAlign's
  registered Assemble -Downsample 32 reads that level, and when TEMBuild did not build it, the next export listed a new
  Level (Docs RC, prod-1.7.37).
- The ChannelToVolume transforms MosaicToVolume writes appear in Mosaic.VikingXML and Grid32.VikingXML only after the
  next TEMBuild / TEMAlign; that is by design and the only difference a second run may make.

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
from xml.etree import ElementTree

import pytest
from nornir_buildmanager import build
from nornir_buildmanager.exceptions import AllBrutePosesAmbiguousError

pytestmark = pytest.mark.needs_data

_SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'scripts')
_SECTIONS = '691,693,694'
#: The VikingXML files TEMBuild and TEMAlign write.
_OUTPUTS = ('Mosaic.VikingXML', 'Grid32.VikingXML', 'SliceToVolume.VikingXML')
#: Outputs that may gain the ChannelToVolume transforms on the second run (written before MosaicToVolume).
_GAIN_CHANNEL_TO_VOLUME = ('Mosaic.VikingXML', 'Grid32.VikingXML')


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


def _chain_stages(chain: list[str]) -> list[str]:
    return [chain[0]] + [chain[i + 1] for (i, word) in enumerate(chain) if word == '--then']


def _run(volume_dir: str, chain: list[str], *options: str) -> None:
    build.Execute([volume_dir, '-debug', '-computational_library', 'numpy', *options, *chain])


def _run_temalign(volume_dir: str, stop_after: str | None = None) -> None:
    """Run TEMAlign, going on past AlignSections' all-ambiguous stop from the .stos files it wrote.

    Both brute pairs of these three crushed sections are ambiguous (weight < 3) at downsample 64 (2.03, 2.07) and at
    the finer downsample 16 that q001270 picks for their 121 px sections (1.71, 1.94), so AlignSections stops the
    run after writing them (James, q001269), on every run, since the kept pairs' weights are recorded. The test
    checks the VikingXML exports, so it goes on from AssembleStosOverlays, as test_pmg does.
    """
    chain = _script_chain('TEMAlign.sh', volume_dir)
    with pytest.raises(AllBrutePosesAmbiguousError):
        _run(volume_dir, chain, '-stop-after', 'AlignSections')
    _run(volume_dir, chain, '-start-at', 'AssembleStosOverlays#1',
         *(('-stop-after', stop_after) if stop_after is not None else ()))


def _read_outputs(volume_dir: str) -> dict[str, str]:
    outputs = {}
    for name in _OUTPUTS:
        with open(os.path.join(volume_dir, name), encoding='utf-8') as xml:
            outputs[name] = xml.read()
    return outputs


def _without_channel_to_volume(xml_text: str) -> str:
    """The VikingXML with its ChannelToVolume* Transform entries removed, one element per line."""
    root = ElementTree.fromstring(xml_text)
    for parent in root.iter():
        for child in [c for c in parent
                      if c.tag == 'Transform' and c.get('Name', '').startswith('ChannelToVolume')]:
            parent.remove(child)
    ElementTree.indent(root)
    return ElementTree.tostring(root, encoding='unicode')


def _diff(first: str, second: str) -> str:
    return '\n'.join(difflib.unified_diff(first.splitlines(), second.splitlines(), 'first run', 'second run',
                                          lineterm='', n=1))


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
    stages = _chain_stages(chain)
    assert stages[0] == 'CreateBlobFilter'
    assert stages[-1] == 'ExportImages'
    assert stages.count('CreateVikingXML') == 2
    assert chain[-1] == 'V/Registered'


def test_temalign_writes_grid32_after_the_grid_pass() -> None:
    """Grid32's export runs before the second RefineSectionAlignment; SliceToVolume's after the registered Assemble."""
    chain = _script_chain('TEMAlign.sh', 'V')
    stages = _chain_stages(chain)
    exports = [i for (i, stage) in enumerate(stages) if stage == 'CreateVikingXML']
    refines = [i for (i, stage) in enumerate(stages) if stage == 'RefineSectionAlignment']
    assert exports[0] == stages.index('AssembleStosOverlays', refines[0]) + 1
    assert exports[0] < refines[1]
    assert exports[1] > stages.index('AdjustAssembledContrast')


@pytest.mark.slow  # measured 185-245 s on the workstation (import, two TEMBuild and two TEMAlign runs)
def test_one_build_and_align_writes_final_vikingxml(volume_dir: str) -> None:
    input_dir = os.environ.get('TESTINPUTPATH')
    if not input_dir:
        pytest.skip('needs_data: TESTINPUTPATH is not set')
    idoc_dir = os.path.join(input_dir, 'PlatformRaw', 'IDOC', 'RC2_4Square')
    if not os.path.isdir(idoc_dir):
        pytest.skip(f'needs_data: {idoc_dir} does not exist')

    build.Execute([volume_dir, '-debug', 'ImportIDoc', idoc_dir, '-Sections', _SECTIONS])

    _run(volume_dir, _script_chain('TEMBuildQuantized.sh', volume_dir))

    # Reviewing the pairs in Viking before building the volume.
    _run_temalign(volume_dir, stop_after='RefineSectionAlignment#2')
    assert os.path.exists(os.path.join(volume_dir, 'Grid32.VikingXML')), \
        'TEMAlign -stop-after RefineSectionAlignment#2 did not write Grid32.VikingXML'
    assert not os.path.exists(os.path.join(volume_dir, 'SliceToVolume.VikingXML'))

    _run(volume_dir, _script_chain('TEMAlign.sh', volume_dir), '-start-at', 'RefineSectionAlignment#2')
    first = _read_outputs(volume_dir)

    _run(volume_dir, _script_chain('TEMBuildQuantized.sh', volume_dir))
    _run_temalign(volume_dir)
    second = _read_outputs(volume_dir)

    assert 'ChannelToVolume' in first['SliceToVolume.VikingXML']
    for name in _OUTPUTS:
        if name in _GAIN_CHANNEL_TO_VOLUME:
            assert 'ChannelToVolume' in second[name], name
            diff = _diff(_without_channel_to_volume(first[name]), _without_channel_to_volume(second[name]))
        else:
            diff = _diff(first[name], second[name])
        assert not diff, f'{name} changed on a second TEMBuild + TEMAlign run:\n{diff}'
