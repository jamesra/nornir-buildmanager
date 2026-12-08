"""Replacing a link stub that a nested call already replaced is not an error.

Volumes from 2014 (RC2_4Square_Aligned) have ``Level`` nodes without ``TilesValidated``. Validating such a level
regenerates it, and the regeneration reads ``TilePyramid.Levels`` again while the first ``findall('Level')`` is still
replacing its ``Level_Link`` stubs. The nested call replaces the remaining stubs, so the outer call no longer finds them:
``MissingElementError``. Its message then recursed in ``__str__`` and CreateVikingXML exited with RecursionError
(Docs RC, nornir 1.7.41 rehearsal, 2026-12-07). The nesting runs on a validation thread, so the test replays its end
state directly: the stubs are replaced, then the outer call reaches a stale one.
"""
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from nornir_buildmanager.volumemanager.volumemanager import VolumeManager

_TILES = 3
_DOWNSAMPLES = (1, 2, 4, 8, 16)


def _write_volume(root_dir: str) -> None:
    """A volume whose TilePyramid links to several levels with tiles and no TilesValidated, like the 2014 metadata."""
    pyramid_dir = os.path.join(root_dir, 'TilePyramid')
    links = []
    for downsample in _DOWNSAMPLES:
        level_path = f'{downsample:03d}'
        level_dir = os.path.join(pyramid_dir, level_path)
        os.makedirs(level_dir)
        size = max(1, 64 // downsample)
        for i in range(_TILES):
            Image.fromarray(np.full((size, size), i, dtype=np.uint8)).save(os.path.join(level_dir, f'{i:03d}.png'))
        with open(os.path.join(level_dir, 'VolumeData.xml'), 'w', encoding='utf-8') as f:
            f.write(f'<Level Path="{level_path}" Downsample="{downsample}" TilesValidated="{_TILES}" Version="1.0" />')
        links.append(f'<Level_Link Path="{level_path}" Downsample="{downsample}" Version="1.0" />')
    with open(os.path.join(pyramid_dir, 'VolumeData.xml'), 'w', encoding='utf-8') as f:
        f.write(f'<TilePyramid Path="TilePyramid" NumberOfTiles="{_TILES}" ImageFormatExt=".png" LevelFormat="%03d">'
                + ''.join(links) + '</TilePyramid>')
    with open(os.path.join(root_dir, 'VolumeData.xml'), 'w', encoding='utf-8') as f:
        f.write('<Volume Name="Test" Path=""><TilePyramid_Link Path="TilePyramid" /></Volume>')


class TestNestedLinkReplacement(unittest.TestCase):

    def test_replacing_a_link_a_nested_call_already_replaced_is_not_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as root_dir:
            _write_volume(root_dir)
            volume = VolumeManager.Load(root_dir)
            pyramid = volume.find('TilePyramid')
            stale_link = next(child for child in pyramid if child.tag == 'Level_Link')

            list(pyramid.findall('Level'))  # The nested call: replaces every Level_Link, stale_link included

            self.assertIsNone(pyramid._replace_link(stale_link))
            self.assertEqual([], [child for child in pyramid if child.tag == 'Level_Link'])


if __name__ == '__main__':
    unittest.main()
