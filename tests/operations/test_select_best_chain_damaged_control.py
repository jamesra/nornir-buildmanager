"""SelectBestRegistrationChain chooses between candidate controls by contrasted masked NCC, not overlay brightness.

Docs RC (2026-12-07, synthetic 690-698, center 694, fake damage on 692, 693 and 697, -NumAdjacentSections 2):
691 chose the damaged 693 as its control. The stage compared the ImageMagick mean of each candidate's overlay
PNG and took the lowest, so the darker control won whatever the registration. On RC2-mirror 1227 chose the torn
1226 the same way. Candidates are now scored as score_stos.py scores them (Stos-overlay-contrast rule): the
sections' Leveled images at ds32 with their Assemble masks, high-passed and stretched over the masked tissue.
"""
from __future__ import annotations

import importlib.util
import logging
import os
from typing import cast

import nornir_imageregistration
import numpy as np
import pytest
from nornir_imageregistration import assemble, stos_quality
from numpy.typing import NDArray
from PIL import Image

from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    FilterNode,
    VolumeManager,
    XContainerElementWrapper,
)

_spec = importlib.util.spec_from_file_location(
    '_copy_stos_group_fixture', os.path.join(os.path.dirname(__file__), 'test_copy_stos_group.py'))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

SIZE = 128
MAPPED, SOUND, OTHER = 691, 692, 693
#: A second mapped section, for the tests of re-runs.
SECOND = 690
#: Columns of the torn section's mask that hold tissue.
TORN_STRIP = 24


def _texture(rng: np.random.Generator) -> NDArray[np.float32]:
    """Blocky random texture in [0.3, 0.9], standing in for tissue."""
    noise = rng.random((SIZE // 8, SIZE // 8)).astype(np.float32)
    return 0.3 + 0.6 * np.kron(noise, np.ones((8, 8), dtype=np.float32))


def _images(damage: str) -> dict[int, tuple[NDArray[np.floating], NDArray[np.bool_]]]:
    """691 and 692 show the same tissue with full masks; 693 is ``dark`` (dim, unrelated) or ``torn`` (unrelated
    tissue in a narrow strip, the rest masked out)."""
    rng = np.random.default_rng(1)
    tissue = _texture(rng)
    full = np.ones((SIZE, SIZE), dtype=bool)
    out = {MAPPED: (tissue + 0.02 * rng.random(tissue.shape, dtype=np.float32), full),
           SOUND: (tissue + 0.02 * rng.random(tissue.shape, dtype=np.float32), full)}
    if damage == 'dark':
        out[OTHER] = (0.15 * rng.random(tissue.shape, dtype=np.float32), full)
    else:
        strip = np.zeros((SIZE, SIZE), dtype=bool)
        strip[:, :TORN_STRIP] = True
        out[OTHER] = (np.where(strip, _texture(rng), 0).astype(np.float32), strip)
    return out


def _add_image(filter_node: FilterNode, number: int, image: NDArray[np.floating]) -> str:
    """Register ``image`` as the filter's 8-bit ds32 level, write it where the node expects it, return its path."""
    node = filter_node.Imageset.GetOrCreateImage(32, Path=f'{number:04d}_TEM_{filter_node.Name}.png',
                                                 GenerateData=False)
    Image.fromarray((255 * np.clip(image, 0, 1)).astype(np.uint8)).save(node.FullPath)
    return node.FullPath


def _stos_text(control_png: str, mapped_png: str) -> str:
    """Identity registration of two SIZE x SIZE images."""
    return (f"{control_png}\n{mapped_png}\n0\n0\n1 1 {SIZE} {SIZE}\n1 1 {SIZE} {SIZE}\n"
            f"Rigid2DTransform_double_2_2 vp 3 0 0 0 fp 2 {SIZE / 2:g} {SIZE / 2:g}\n")


def _make_volume(base: str, damage: str, without_leveled: tuple[int, ...] = (), second_mapped: bool = False) -> str:
    """Sections 690-694 with Leveled and Mask images at ds32; 691 may register to 692 (sound) or 693 (damaged).

    With ``second_mapped``, 690 (the same tissue) may also register to 691 or 692. Sections in ``without_leveled``
    get no Leveled image. Each transform's Checksum is set, as the stage that writes a .stos sets it. FinalStosMap is
    empty.
    """
    path = os.path.join(base, 'vol')
    images = _images(damage)
    if second_mapped:
        images[SECOND] = (images[MAPPED][0], images[MAPPED][1])
    pairs = [(MAPPED, SOUND), (MAPPED, OTHER)] + ([(SECOND, MAPPED), (SECOND, SOUND)] if second_mapped else [])
    leveled_paths: dict[int, str] = {}
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in range(690, 695):
        _fixture._section(block, number)
        if number not in images:
            continue
        channel = block.GetSection(number).GetChannel('TEM')
        leveled = channel.GetFilter('Leveled')
        _, mask = leveled.GetOrCreateMaskFilter()
        image, tissue = images[number]
        leveled_paths[number] = _add_image(leveled, number, image)
        _add_image(mask, number, tissue.astype(np.float32))
    _, group = block.GetOrCreateStosGroup('StosBrute32', 32)
    potential = block.GetOrCreateStosMap('PotentialRegistrationChain')
    potential.CenterSection = 694
    for mapped, control in pairs:
        _fixture._transform(group, mapped, control)
        (transform,) = group.TransformsForMapping(mapped, control)
        with open(transform.FullPath, 'w') as f:
            f.write(_stos_text(leveled_paths[control], leveled_paths[mapped]))
        transform.ResetChecksum()
        potential.AddMapping(control, mapped)
    VolumeManager.Save(volume)
    for number in without_leveled:
        os.remove(leveled_paths[number])
    return path


def _select(volume_dir: str) -> dict[int, set[int]]:
    build.Execute([volume_dir, '-debug', 'SelectBestRegistrationChain', '-StosGroup', 'StosBrute',
                   '-Downsample', '32', '-InputStosMap', 'PotentialRegistrationChain',
                   '-OutputStosMap', 'FinalStosMap'])
    stos_map = VolumeManager.Load(volume_dir).find("Block/StosMap[@Name='FinalStosMap']")
    return {int(m.Control): set(m.Mapped) for m in stos_map.Mappings}


class _ListHandler(logging.Handler):
    """Keeps every record it is handed."""

    records: list[logging.LogRecord]

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.records = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def stage_log():
    """Records the pipeline stages log, captured on the PipelineManager logger itself.

    caplog listens on the root logger, but build.Execute's logging setup can replace the root handlers
    (it did after the segmentation-training tests), so the records never reached caplog.
    """
    logger = logging.getLogger('PipelineManager')
    handler, old_level = _ListHandler(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


@pytest.mark.parametrize('damage', ['dark', 'torn'])
def test_sound_control_wins_over_a_damaged_one(tmp_path, stage_log, damage: str) -> None:
    """A dark or torn (low overlap, low NCC) candidate loses to the sound one, and one INFO line scores both."""
    volume_dir = _make_volume(str(tmp_path), damage)

    assert _select(volume_dir) == {SOUND: {MAPPED}}

    lines = [r.getMessage() for r in stage_log if 'contrasted NCC by control' in r.getMessage()]
    assert len(lines) == 1 and f"chose {SOUND}" in lines[0]
    assert f"{SOUND}=" in lines[0] and f"{OTHER}=" in lines[0]
    assert not os.path.exists(os.path.join(str(tmp_path), 'vol', 'TEM', 'StosBrute32', 'stos_quality.json'))


def test_unscorable_candidate_is_not_chosen_over_a_scored_one(tmp_path, stage_log) -> None:
    """The sound control has no Leveled image: WARNING naming it, and the scorable (damaged) one is chosen."""
    volume_dir = _make_volume(str(tmp_path), 'dark', without_leveled=(SOUND,))

    assert _select(volume_dir) == {OTHER: {MAPPED}}

    warnings = [r.getMessage() for r in stage_log if r.levelno == logging.WARNING]
    assert any(f"{MAPPED} -> {SOUND}: not scored" in w and 'no Leveled or Quantized image' in w for w in warnings)


def test_no_scorable_candidate_falls_back_to_overlay_mean(tmp_path, stage_log) -> None:
    """With no Leveled image for 691 neither candidate can be scored: WARNING, then the old overlay-mean rule."""
    volume_dir = _make_volume(str(tmp_path), 'dark', without_leveled=(MAPPED,))

    _select(volume_dir)

    assert any('no candidate control could be scored' in r.getMessage() and r.levelno == logging.WARNING
               for r in stage_log)


@pytest.fixture
def scored_stos(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The .stos path of every contrasted-NCC scoring call, from any thread."""
    calls: list[str] = []
    real = stos_quality.score_stos_contrasted

    def counting(stos_path: str, *args, **kwargs):
        calls.append(stos_path)
        return real(stos_path, *args, **kwargs)

    monkeypatch.setattr(stos_quality, 'score_stos_contrasted', counting)
    return calls


def _stos_path(volume_dir: str, mapped: int, control: int) -> str:
    group = VolumeManager.Load(volume_dir).find("Block/StosGroup[@Name='StosBrute32']")
    (transform,) = group.TransformsForMapping(mapped, control)
    return transform.FullPath


def test_an_unchanged_rerun_scores_nothing(tmp_path, scored_stos: list[str]) -> None:
    """A re-run whose candidates' .stos checksums are unchanged reads no images (James, q001012 'cache')."""
    volume_dir = _make_volume(str(tmp_path), 'dark', second_mapped=True)

    first = _select(volume_dir)
    assert len(scored_stos) == 4
    assert MAPPED in first[SOUND]

    scored_stos.clear()
    assert _select(volume_dir) == first
    assert scored_stos == []


def test_a_changed_candidate_rescores_only_its_section(tmp_path, scored_stos: list[str]) -> None:
    """A new .stos (new checksum in the metadata) for one candidate re-scores that section's candidates only."""
    volume_dir = _make_volume(str(tmp_path), 'dark', second_mapped=True)
    first = _select(volume_dir)

    volume = VolumeManager.Load(volume_dir)
    group = volume.find("Block/StosGroup[@Name='StosBrute32']")
    (changed,) = group.TransformsForMapping(SECOND, SOUND)
    with open(changed.FullPath) as f:
        text = f.read()
    with open(changed.FullPath, 'w') as f:
        f.write(text.replace('vp 3 0 0 0', 'vp 3 0 1 0'))
    changed.ResetChecksum()
    VolumeManager.Save(volume)

    scored_stos.clear()
    assert _select(volume_dir) == first
    assert sorted(scored_stos) == sorted([_stos_path(volume_dir, SECOND, MAPPED), _stos_path(volume_dir, SECOND, SOUND)])


def test_an_edited_output_map_rescores_the_section(tmp_path, scored_stos: list[str]) -> None:
    """When the output map's row is no longer the recorded winner's, the section is scored again."""
    volume_dir = _make_volume(str(tmp_path), 'dark')
    assert _select(volume_dir) == {SOUND: {MAPPED}}

    volume = VolumeManager.Load(volume_dir)
    stos_map = volume.find("Block/StosMap[@Name='FinalStosMap']")
    stos_map.RemoveMapping(control=SOUND, mapped=MAPPED)
    stos_map.AddMapping(OTHER, MAPPED)
    VolumeManager.Save(volume)

    scored_stos.clear()
    assert _select(volume_dir) == {SOUND: {MAPPED}}
    assert len(scored_stos) == 2


def test_overlay_mean_prefers_the_darker_damaged_control(tmp_path) -> None:
    """The cause: the old rule (lowest overlay mean) picks the damaged control."""
    volume_dir = _make_volume(str(tmp_path), 'dark')
    group = VolumeManager.Load(volume_dir).find("Block/StosGroup[@Name='StosBrute32']")
    means: dict[int, float] = {}
    for control in (SOUND, OTHER):
        (transform,) = group.TransformsForMapping(MAPPED, control)
        overlay = os.path.join(str(tmp_path), f'overlay_{control}.png')
        assemble.WriteStosPreviewImages(transform.FullPath, overlay_path=overlay)
        means[control] = float(np.mean(nornir_imageregistration.LoadImage(overlay)))
    assert means[OTHER] < means[SOUND]
