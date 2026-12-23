"""A section imported short is recorded on its filter, and an assemble that fails for want of tiles names them."""
import os

import pytest

from nornir_buildmanager.importers import shared
from nornir_buildmanager.operations import tile as tile_ops
from nornir_imageregistration.files import mosaicfile


class _Filter:
    """Stands in for a FilterNode: an attribute dictionary the wrapper would mark changed."""

    def __init__(self) -> None:
        object.__setattr__(self, 'attrib', {})

    def __setattr__(self, name: str, value: str) -> None:
        self.attrib[name] = value  # as XElementWrapper does for its attributes


def test_record_dropped_tiles_sets_then_clears_the_attributes():
    node = _Filter()
    assert shared.RecordDroppedTiles(node, 900, 899, ['000292.tif'])
    assert node.attrib == {shared.TILES_NAMED_ATTRIB: '900', shared.TILES_IMPORTED_ATTRIB: '899',
                           shared.TILES_DROPPED_ATTRIB: '000292.tif'}
    assert not shared.RecordDroppedTiles(node, 900, 899, ['000292.tif'])  # unchanged
    assert shared.RecordDroppedTiles(node, 900, 900, [])
    assert node.attrib == {}


def _write_mosaic(path: str, names: list[str]) -> None:
    entries = {name: (float(i * 10), 0.0) for i, name in enumerate(names)}
    mosaicfile.MosaicFile.Write(path, Entries=entries, Flip=False, ImageSize=(10, 10), Downsample=1)


def test_missing_mosaic_tiles_message_names_the_tiles_and_the_recorded_drop(tmp_path):
    names = [f"{i:06d}.png" for i in range(1, 5)]
    _write_mosaic(str(tmp_path / 'a.mosaic'), names)
    folder = tmp_path / 'tiles'
    folder.mkdir()
    for name in names[:-1] + []:
        if name != names[1]:
            (folder / name).write_bytes(b'x')
    node = _Filter()
    node.attrib[shared.TILES_DROPPED_ATTRIB] = names[1]
    message = tile_ops.missing_mosaic_tiles_message(str(tmp_path / 'a.mosaic'), str(folder), node)
    assert message is not None
    assert names[1] in message and names[3] in message and '2 of 4' in message
    assert 'import the section again' in message


def test_missing_mosaic_tiles_message_is_none_when_every_tile_is_there(tmp_path):
    names = ['000001.png', '000002.png']
    _write_mosaic(str(tmp_path / 'a.mosaic'), names)
    folder = tmp_path / 'tiles'
    folder.mkdir()
    for name in names:
        (folder / name).write_bytes(b'x')
    assert tile_ops.missing_mosaic_tiles_message(str(tmp_path / 'a.mosaic'), str(folder)) is None
