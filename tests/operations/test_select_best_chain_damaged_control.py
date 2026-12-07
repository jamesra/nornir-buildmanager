"""SelectBestRegistrationChain chooses between candidate controls by pair ZNCC, not by overlay brightness.

Docs RC (2026-12-07, synthetic 690-698, center 694, fake damage on 692, 693 and 697, -NumAdjacentSections 2):
691 chose the damaged 693 as its control. The stage compared the ImageMagick mean of each candidate's overlay
PNG and took the lowest, so the darker control won whatever the registration.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
from typing import cast

import nornir_imageregistration
import numpy as np
from nornir_imageregistration import assemble
from numpy.typing import NDArray

from nornir_buildmanager import build
from nornir_buildmanager.volumemanager import (
    BlockNode,
    VolumeManager,
    XContainerElementWrapper,
)

_spec = importlib.util.spec_from_file_location(
    '_copy_stos_group_fixture', os.path.join(os.path.dirname(__file__), 'test_copy_stos_group.py'))
assert _spec is not None and _spec.loader is not None
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)

SIZE = 96
SOUND, DAMAGED = 692, 693


def _texture(rng: np.random.Generator) -> NDArray[np.float32]:
    """Smooth random texture in [0.3, 0.9], standing in for tissue."""
    noise = rng.random((SIZE // 8, SIZE // 8)).astype(np.float32)
    texture = np.kron(noise, np.ones((8, 8), dtype=np.float32))
    return 0.3 + 0.6 * texture


def _write_images(folder: str) -> dict[int, str]:
    """691 and 692 show the same tissue; 693 is damaged: dark and unrelated."""
    rng = np.random.default_rng(1)
    tissue = _texture(rng)
    images = {691: tissue + 0.02 * rng.random(tissue.shape, dtype=np.float32),
              SOUND: tissue + 0.02 * rng.random(tissue.shape, dtype=np.float32),
              DAMAGED: 0.15 * rng.random(tissue.shape, dtype=np.float32)}
    paths: dict[int, str] = {}
    for number, image in images.items():
        paths[number] = os.path.join(folder, f'{number}.png')
        nornir_imageregistration.SaveImage(paths[number], np.clip(image, 0, 1))
    return paths


def _stos_text(control_png: str, mapped_png: str) -> str:
    """Identity registration of two SIZE x SIZE images."""
    return (f"{control_png}\n{mapped_png}\n0\n0\n1 1 {SIZE} {SIZE}\n1 1 {SIZE} {SIZE}\n"
            f"Rigid2DTransform_double_2_2 vp 3 0 0 0 fp 2 {SIZE / 2:g} {SIZE / 2:g}\n")


def _make_volume(base: str) -> str:
    """Sections 690-694; 691 may register to 692 (sound) or 693 (damaged); FinalStosMap is empty."""
    path = os.path.join(base, 'vol')
    images = _write_images(base)
    volume = cast(XContainerElementWrapper, VolumeManager.Load(path, Create=True))
    _, block = volume.UpdateOrAddChildByAttrib(BlockNode.Create('TEM'), 'Name')
    for number in range(690, 695):
        _fixture._section(block, number)
    _, group = block.GetOrCreateStosGroup('StosBrute32', 32)
    potential = block.GetOrCreateStosMap('PotentialRegistrationChain')
    potential.CenterSection = 694
    for control in (SOUND, DAMAGED):
        _fixture._transform(group, 691, control)
        (transform,) = group.TransformsForMapping(691, control)
        with open(transform.FullPath, 'w') as f:
            f.write(_stos_text(images[control], images[691]))
        potential.AddMapping(control, 691)
    VolumeManager.Save(volume)
    return path


def test_sound_control_wins_over_a_darker_damaged_one(tmp_path, caplog) -> None:
    volume_dir = _make_volume(str(tmp_path))

    with caplog.at_level(logging.INFO):
        build.Execute([volume_dir, '-debug', 'SelectBestRegistrationChain', '-StosGroup', 'StosBrute',
                       '-Downsample', '32', '-InputStosMap', 'PotentialRegistrationChain',
                       '-OutputStosMap', 'FinalStosMap'])

    volume = VolumeManager.Load(volume_dir)
    stos_map = volume.find("Block/StosMap[@Name='FinalStosMap']")
    assert {int(m.Control): set(m.Mapped) for m in stos_map.Mappings} == {SOUND: {691}}
    scores = [r.getMessage() for r in caplog.records if 'pair ZNCC by control' in r.getMessage()]
    assert scores and f"chose {SOUND}" in scores[0]
    group_folder = volume.find("Block/StosGroup[@Name='StosBrute32']").FullPath
    with open(os.path.join(group_folder, 'stos_quality.json')) as f:
        assert len(json.load(f)['entries']) == 2


def test_overlay_mean_prefers_the_darker_damaged_control(tmp_path) -> None:
    """The cause: the old rule (lowest overlay mean) picks the damaged control."""
    volume_dir = _make_volume(str(tmp_path))
    volume = VolumeManager.Load(volume_dir)
    group = volume.find("Block/StosGroup[@Name='StosBrute32']")
    means: dict[int, float] = {}
    for control in (SOUND, DAMAGED):
        (transform,) = group.TransformsForMapping(691, control)
        overlay = os.path.join(str(tmp_path), f'overlay_{control}.png')
        assemble.WriteStosPreviewImages(transform.FullPath, overlay_path=overlay)
        means[control] = float(np.mean(nornir_imageregistration.LoadImage(overlay)))
    assert means[DAMAGED] < means[SOUND]
