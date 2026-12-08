"""A pyramid level that was never validated is verified, not regenerated and cleaned.

Older volumes have levels without ``TilesValidated``. Reporting such a level invalid sent it through
``TryToMakeLevelValid``: level 1 cannot be regenerated, so it stayed invalid and loading it deleted the
source tiles (6259_Registered fixture, 2026-11-05).
"""
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from nornir_buildmanager.volumemanager.volumemanager import VolumeManager

_TILES = 3


def _write_volume(root_dir: str) -> str:
    """A volume whose TilePyramid links to a level 001 with tiles and no TilesValidated, like 6259_Registered."""
    level_dir = os.path.join(root_dir, 'TilePyramid', '001')
    os.makedirs(level_dir)
    for i in range(_TILES):
        Image.fromarray(np.full((8, 8), i, dtype=np.uint8)).save(os.path.join(level_dir, f'{i:03d}.png'))
    with open(os.path.join(level_dir, 'VolumeData.xml'), 'w', encoding='utf-8') as f:
        f.write('<Level Path="001" Downsample="1" Version="1.0" />')
    with open(os.path.join(root_dir, 'TilePyramid', 'VolumeData.xml'), 'w', encoding='utf-8') as f:
        f.write(f'<TilePyramid Path="TilePyramid" NumberOfTiles="{_TILES}" ImageFormatExt=".png" LevelFormat="%03d">'
                '<Level_Link Path="001" Downsample="1" Version="1.0" /></TilePyramid>')
    with open(os.path.join(root_dir, 'VolumeData.xml'), 'w', encoding='utf-8') as f:
        f.write('<Volume Name="Test" Path=""><TilePyramid_Link Path="TilePyramid" /></Volume>')
    return level_dir


class TestUnvalidatedLevel(unittest.TestCase):

    def test_loading_an_unvalidated_level_keeps_its_tiles(self) -> None:
        with tempfile.TemporaryDirectory() as root_dir:
            level_dir = _write_volume(root_dir)
            volume = VolumeManager.Load(root_dir)

            level = volume.find('TilePyramid').GetLevel(1)

            self.assertIsNotNone(level)
            self.assertEqual(level.TilesValidated, _TILES)
            self.assertEqual(len([n for n in os.listdir(level_dir) if n.endswith('.png')]), _TILES)


if __name__ == '__main__':
    unittest.main()
