"""Tests for tileset stitch loaders, including recursive finer-level recovery."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import hypothesis.extra.numpy as hnp
import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings
from numpy.typing import NDArray
from PIL import Image

import nornir_imageregistration
import nornir_pools
from nornir_imageregistration.type_info import Shape
from nornir_buildmanager.operations.segmentationtraining import stitch as stitch_mod
from nornir_buildmanager.operations.segmentationtraining.geometry import TileRect
from nornir_buildmanager.operations.segmentationtraining.stitch import (
    StitchJob,
    TileLayout,
    _publish_shared_tiles,
    _schedule_band_stage_cleanup,
    _unlink_handles,
    default_column_band,
    default_io_workers,
    disk_tile_loader,
    finer_dirs_for_downsample,
    load_tiles_threaded,
    missing_tiles_for_window,
    schedule_remove_stage_tree,
    schedule_remove_staged_tiles,
    stage_tile_file,
    sweep_stitch_jobs,
    tile_filename,
    wait_stage_cleanup,
    write_png,
)

_TILE = 8
_PREFIX = "t_"
_POSTFIX = ".png"
_LAYOUT = TileLayout(_PREFIX, _POSTFIX, _TILE, _TILE)
_STITCH_LOGGER = "nornir_buildmanager.operations.segmentationtraining.stitch"


def _tile_path(level_dir: Path, ix: int, iy: int) -> Path:
    return level_dir / tile_filename(_PREFIX, _POSTFIX, ix, iy)


def _constant_tile(value: int) -> NDArray[np.uint8]:
    return np.full((_TILE, _TILE), value, dtype=np.uint8)


def _write_tile(level_dir: Path, ix: int, iy: int, value: int) -> None:
    level_dir.mkdir(parents=True, exist_ok=True)
    write_png(_constant_tile(value), str(_tile_path(level_dir, ix, iy)))


def _corrupt_tile(level_dir: Path, ix: int, iy: int) -> None:
    level_dir.mkdir(parents=True, exist_ok=True)
    _tile_path(level_dir, ix, iy).write_bytes(b"not a png")


def _downsample_quad(quads: tuple[NDArray[np.uint8], ...]) -> NDArray[np.uint8]:
    """Oracle: stitch four (iy, ix) tiles in row-major order and bilinear-halve."""
    canvas = np.zeros((_TILE * 2, _TILE * 2), dtype=np.uint8)
    for index, tile in enumerate(quads):
        dy, dx = divmod(index, 2)
        py = dy * _TILE
        px = dx * _TILE
        canvas[py:py + _TILE, px:px + _TILE] = tile
    with Image.fromarray(canvas, mode="L") as image:
        result = image.resize((_TILE, _TILE), resample=Image.Resampling.BILINEAR)
    return np.array(result, dtype=np.uint8)


def _loader(level_dir: Path, finer_dirs: list[Path] | None = None):
    return disk_tile_loader(
        str(level_dir),
        _LAYOUT,
        finer_dirs=[str(path) for path in finer_dirs] if finer_dirs else None,
    )


def test_finer_dirs_for_downsample_successive_halves() -> None:
    level_dirs = {1: "/d1", 2: "/d2", 4: "/d4", 8: "/d8", 16: "/d16"}
    assert finer_dirs_for_downsample(8, level_dirs) == ["/d4", "/d2", "/d1"]
    assert finer_dirs_for_downsample(1, level_dirs) == []
    assert finer_dirs_for_downsample(16, {16: "/d16", 8: "/d8", 2: "/d2"}) == ["/d8"]


def test_single_level_recovery_overwrites_corrupt_tile(tmp_path: Path) -> None:
    coarser = tmp_path / "4"
    finer = tmp_path / "2"
    values = (10, 80, 160, 240)
    for index, value in enumerate(values):
        dy, dx = divmod(index, 2)
        _write_tile(finer, dx, dy, value)
    _corrupt_tile(coarser, 0, 0)

    loaded = _loader(coarser, [finer])(0, 0)
    expected = _downsample_quad(tuple(_constant_tile(value) for value in values))
    assert loaded is not None
    np.testing.assert_array_equal(loaded, expected)
    repaired = np.array(Image.open(_tile_path(coarser, 0, 0)), dtype=np.uint8)
    np.testing.assert_array_equal(repaired, expected)


def test_recovery_also_repairs_source_dir_when_loading_staged_copy(tmp_path: Path) -> None:
    """A tile recovered from a staged copy is written back to *repair_dir* (the source level)."""
    staged = tmp_path / "stage"
    source = tmp_path / "4"
    finer = tmp_path / "2"
    values = (10, 80, 160, 240)
    for index, value in enumerate(values):
        dy, dx = divmod(index, 2)
        _write_tile(finer, dx, dy, value)
    _corrupt_tile(staged, 0, 0)
    _corrupt_tile(source, 0, 0)

    loader = disk_tile_loader(
        str(staged),
        _LAYOUT,
        finer_dirs=[str(finer)],
        repair_dir=str(source),
    )
    loaded = loader(0, 0)
    expected = _downsample_quad(tuple(_constant_tile(value) for value in values))
    assert loaded is not None
    repaired = np.array(Image.open(_tile_path(source, 0, 0)), dtype=np.uint8)
    np.testing.assert_array_equal(repaired, expected)


def test_two_level_recursive_recovery(tmp_path: Path) -> None:
    level_4 = tmp_path / "4"
    level_2 = tmp_path / "2"
    level_1 = tmp_path / "1"
    finest = (10, 20, 30, 40)
    for index, value in enumerate(finest):
        dy, dx = divmod(index, 2)
        _write_tile(level_1, dx, dy, value)
    _corrupt_tile(level_2, 0, 0)
    _write_tile(level_2, 1, 0, 50)
    _write_tile(level_2, 0, 1, 60)
    _write_tile(level_2, 1, 1, 70)
    _corrupt_tile(level_4, 0, 0)

    loaded = _loader(level_4, [level_2, level_1])(0, 0)
    recovered_d2 = _downsample_quad(tuple(_constant_tile(value) for value in finest))
    expected = _downsample_quad(
        (recovered_d2, _constant_tile(50), _constant_tile(60), _constant_tile(70))
    )
    assert loaded is not None
    np.testing.assert_array_equal(loaded, expected)
    repaired_d2 = np.array(Image.open(_tile_path(level_2, 0, 0)), dtype=np.uint8)
    np.testing.assert_array_equal(repaired_d2, recovered_d2)
    repaired_d4 = np.array(Image.open(_tile_path(level_4, 0, 0)), dtype=np.uint8)
    np.testing.assert_array_equal(repaired_d4, expected)


def test_full_exhaustion_returns_none_and_leaves_corrupt_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    coarser = tmp_path / "4"
    finer = tmp_path / "2"
    finest = tmp_path / "1"
    _corrupt_tile(coarser, 0, 0)
    _corrupt_tile(finer, 0, 0)
    _write_tile(finer, 1, 0, 50)
    _write_tile(finer, 0, 1, 60)
    _write_tile(finer, 1, 1, 70)
    for dx in range(2):
        for dy in range(2):
            _corrupt_tile(finest, dx, dy)
    corrupt_bytes = _tile_path(coarser, 0, 0).read_bytes()

    with caplog.at_level(logging.WARNING, logger=_STITCH_LOGGER):
        loaded = _loader(coarser, [finer, finest])(0, 0)

    assert loaded is None
    assert _tile_path(coarser, 0, 0).read_bytes() == corrupt_bytes
    assert "Skipping unreadable tile" in caplog.text


def test_missing_subtile_skips_entire_tile(tmp_path: Path) -> None:
    coarser = tmp_path / "4"
    finer = tmp_path / "2"
    _corrupt_tile(coarser, 0, 0)
    _write_tile(finer, 0, 0, 10)
    _write_tile(finer, 0, 1, 30)
    _write_tile(finer, 1, 1, 40)
    corrupt_bytes = _tile_path(coarser, 0, 0).read_bytes()

    loaded = _loader(coarser, [finer])(0, 0)

    assert loaded is None
    assert _tile_path(coarser, 0, 0).read_bytes() == corrupt_bytes


def _job(ix0: int, ix1: int, iy0: int, iy1: int, key: str, image_path: str = "") -> StitchJob:
    return StitchJob(
        image_key=key,
        snap=TileRect(ix0, ix1, iy0, iy1),
        downsample=1,
        tile_shape=Shape(y=_TILE, x=_TILE),
        image_path=image_path,
    )


def test_default_io_workers_scales_with_cpu_count() -> None:
    assert default_io_workers(cpu_count=1) == 4
    assert default_io_workers(cpu_count=8) == 16
    assert default_io_workers(cpu_count=32) == 32


def test_default_column_band_full_span_when_tiles_fit() -> None:
    jobs = [_job(0, 2, 0, 2, "a"), _job(10, 12, 0, 2, "b")]
    band = default_column_band(
        16, jobs, tile_x_dim=_TILE, tile_y_dim=_TILE, cpu_count=32, available_bytes=1 << 30
    )
    assert band == 12


def test_default_column_band_memory_cap() -> None:
    jobs = [_job(index, index + 1, 0, 20, f"c{index}") for index in range(20)]
    band = default_column_band(
        16, jobs, tile_x_dim=_TILE, tile_y_dim=_TILE, cpu_count=32, available_bytes=256
    )
    assert band == 1


def test_default_column_band_empty_jobs_uses_hardware() -> None:
    assert default_column_band(4, [], cpu_count=8) == 8


def test_load_tiles_threaded_skips_missing_and_loads_present(tmp_path: Path) -> None:
    level = tmp_path / "1"
    _write_tile(level, 0, 0, 11)
    _write_tile(level, 1, 0, 22)
    loader = _loader(level)
    try:
        loaded = load_tiles_threaded([(0, 0), (1, 0), (2, 0)], loader, num_threads=4)
    finally:
        nornir_pools.ClosePools(timeout=10)
    assert set(loaded) == {(0, 0), (1, 0)}
    np.testing.assert_array_equal(loaded[(0, 0)], _constant_tile(11))
    np.testing.assert_array_equal(loaded[(1, 0)], _constant_tile(22))


_tile_arrays = st.dictionaries(
    st.tuples(st.integers(0, 50), st.integers(0, 50)),
    hnp.arrays(
        dtype=st.sampled_from([np.uint8, np.uint16, np.float32]),
        shape=hnp.array_shapes(min_dims=2, max_dims=2, min_side=1, max_side=12),
    ),
    max_size=8,
)


@settings(max_examples=40, deadline=None)
@given(arrays=_tile_arrays, transpose=st.booleans())
def test_publish_shared_tiles_preserves_content_and_order(
    arrays: dict[tuple[int, int], NDArray], transpose: bool
) -> None:
    """Published tiles keep input order and bytes; the input dict is drained."""
    if transpose:
        arrays = {coord: array.T for coord, array in arrays.items()}
    expected = {coord: np.array(array, copy=True) for coord, array in arrays.items()}
    tiles, handles = _publish_shared_tiles(arrays)
    try:
        assert list(tiles) == list(expected)
        assert handles == list(tiles.values())
        for coord, meta in tiles.items():
            shared = nornir_imageregistration.ImageParamToNumpyImageArray(meta)
            assert shared.dtype == expected[coord].dtype
            np.testing.assert_array_equal(shared, expected[coord])
            assert not shared.flags.writeable
        assert arrays == {}
    finally:
        _unlink_handles(handles)


def test_publish_shared_tiles_unlinks_published_tiles_when_a_later_publish_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed allocation mid-band releases the segments already published, then re-raises."""
    real_publish = nornir_imageregistration.npArrayToSharedArray
    published: list[Any] = []
    unlinked: list[Any] = []

    def publish_then_fail(array: NDArray, read_only: bool = True):
        if published:
            raise OSError("no space left for shared memory")
        meta, view = real_publish(array, read_only=read_only)
        published.append(meta)
        return meta, view

    real_unlink = nornir_imageregistration.unlink_shared_memory

    def record_unlink(meta: Any) -> None:
        unlinked.append(meta)
        real_unlink(meta)

    monkeypatch.setattr(nornir_imageregistration, "npArrayToSharedArray", publish_then_fail)
    monkeypatch.setattr(nornir_imageregistration, "unlink_shared_memory", record_unlink)
    arrays = {(0, 0): _constant_tile(1), (1, 0): _constant_tile(2), (2, 0): _constant_tile(3)}
    try:
        with pytest.raises(OSError, match="no space left"):
            _publish_shared_tiles(arrays)
        assert len(published) == 1
        assert unlinked == published
    finally:
        for meta in published:
            if meta not in unlinked:
                real_unlink(meta)


def test_sweep_stitch_jobs_writes_crops_across_columns(tmp_path: Path) -> None:
    level = tmp_path / "tiles"
    out = tmp_path / "out"
    out.mkdir()
    _write_tile(level, 0, 0, 10)
    _write_tile(level, 4, 0, 40)
    jobs = [
        _job(0, 1, 0, 1, "left", str(out / "left.png")),
        _job(4, 5, 0, 1, "right", str(out / "right.png")),
    ]
    try:
        written = sweep_stitch_jobs(
            jobs,
            source_dir=str(level),
            layout=_LAYOUT,
            workers=1,
            column_band=1,
            io_workers=4,
        )
    finally:
        nornir_pools.ClosePools(timeout=10)
    assert set(written) == {jobs[0].image_path, jobs[1].image_path}
    left = np.array(Image.open(jobs[0].image_path), dtype=np.uint8)
    right = np.array(Image.open(jobs[1].image_path), dtype=np.uint8)
    np.testing.assert_array_equal(left, _constant_tile(10))
    np.testing.assert_array_equal(right, _constant_tile(40))


def test_sweep_stitch_jobs_process_pool_shared_tiles(tmp_path: Path) -> None:
    level = tmp_path / "tiles"
    out = tmp_path / "out"
    out.mkdir()
    _write_tile(level, 0, 0, 7)
    _write_tile(level, 2, 0, 9)
    jobs = [
        _job(0, 1, 0, 1, "a", str(out / "a.png")),
        _job(2, 3, 0, 1, "b", str(out / "b.png")),
    ]
    try:
        written = sweep_stitch_jobs(
            jobs,
            source_dir=str(level),
            layout=_LAYOUT,
            workers=2,
            column_band=1,
            io_workers=2,
        )
    finally:
        nornir_pools.ClosePools(timeout=10)
    assert set(written) == {jobs[0].image_path, jobs[1].image_path}
    np.testing.assert_array_equal(
        np.array(Image.open(jobs[0].image_path), dtype=np.uint8), _constant_tile(7)
    )
    np.testing.assert_array_equal(
        np.array(Image.open(jobs[1].image_path), dtype=np.uint8), _constant_tile(9)
    )


def test_missing_tiles_for_window_needs_both_tile_dims(tmp_path: Path) -> None:
    """An unknown tile size skips the check; a known size reports the first gap."""
    gone = str(tmp_path / "absent")
    for unknown in (TileLayout(_PREFIX, _POSTFIX, 0, _TILE), TileLayout(_PREFIX, _POSTFIX, _TILE, 0)):
        assert missing_tiles_for_window(0, 0, _TILE, _TILE, layout=unknown, level_dir=gone) == []
    assert missing_tiles_for_window(0, 0, _TILE, _TILE, layout=_LAYOUT, level_dir=gone) == [(0, 0)]


def test_stage_tile_file_copies_the_named_tile(tmp_path: Path) -> None:
    """Staging copies tile (ix, iy), not its transpose, and returns the staged path."""
    source = tmp_path / "source"
    stage = tmp_path / "stage"
    _write_tile(source, 2, 1, 50)
    staged = stage_tile_file(str(source), str(stage), layout=_LAYOUT, ix=2, iy=1)
    assert staged == str(_tile_path(stage, 2, 1))
    assert _tile_path(stage, 2, 1).read_bytes() == _tile_path(source, 2, 1).read_bytes()
    assert stage_tile_file(str(source), None, layout=_LAYOUT, ix=2, iy=1) == str(_tile_path(source, 2, 1))
    assert stage_tile_file(str(source), str(stage), layout=_LAYOUT, ix=1, iy=2) is None


def test_band_stage_cleanup_removes_only_unreferenced_tiles(tmp_path: Path) -> None:
    """Staged tiles that a remaining job still needs stay; the rest are deleted."""
    stage = tmp_path / "stage"
    for ix in (0, 1, 2):
        _write_tile(stage, ix, 0, 10 + ix)
    finished = [_job(0, 2, 0, 1, "done")]
    remaining = [_job(1, 3, 0, 1, "next")]
    _schedule_band_stage_cleanup(str(stage), finished, remaining, _LAYOUT)
    wait_stage_cleanup()
    assert not _tile_path(stage, 0, 0).exists()
    assert _tile_path(stage, 1, 0).is_file()
    assert _tile_path(stage, 2, 0).is_file()


def _schedule_finished_cleanups(missing: str, count: int) -> None:
    """Schedule *count* no-op cleanups of both kinds, waiting for each to finish."""
    for _ in range(count):
        tree = schedule_remove_stage_tree(missing)
        tiles = schedule_remove_staged_tiles(missing, [(0, 0)], prefix=_PREFIX, postfix=_POSTFIX)
        assert tree is not None and tiles is not None
        tree.result()
        tiles.result()


def test_stage_cleanup_pending_drops_finished_futures(tmp_path: Path) -> None:
    """Production never calls wait_stage_cleanup, so succeeded futures must not pile up."""
    wait_stage_cleanup()
    _schedule_finished_cleanups(str(tmp_path / "missing"), 500)
    assert len(stitch_mod._stage_cleanup_pending) < stitch_mod._STAGE_CLEANUP_PRUNE_MIN
    wait_stage_cleanup()
    assert stitch_mod._stage_cleanup_pending == []


def test_stage_cleanup_keeps_failed_cancelled_and_unfinished_futures(tmp_path: Path) -> None:
    """wait_stage_cleanup still waits on unfinished work and re-raises a failed cleanup."""
    wait_stage_cleanup()
    failed: Future[Any] = Future()
    failed.set_exception(RuntimeError("cleanup failed"))
    cancelled: Future[Any] = Future()
    cancelled.cancel()
    unfinished: Future[Any] = Future()
    for future in (failed, cancelled, unfinished):
        stitch_mod._track_stage_cleanup(future)
    _schedule_finished_cleanups(str(tmp_path / "missing"), 200)
    pending = stitch_mod._stage_cleanup_pending
    assert pending[:3] == [failed, cancelled, unfinished]
    assert len(pending) < stitch_mod._STAGE_CLEANUP_PRUNE_MIN
    unfinished.set_result(None)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        wait_stage_cleanup()
    assert stitch_mod._stage_cleanup_pending == []


def test_sweep_stitch_jobs_recovers_corrupt_tile_from_finer_dirs(tmp_path: Path) -> None:
    """*finer_dirs* reaches the loader: a corrupt source tile is rebuilt from the finer level."""
    coarser = tmp_path / "4"
    finer = tmp_path / "2"
    out = tmp_path / "out"
    out.mkdir()
    values = (10, 80, 160, 240)
    for index, value in enumerate(values):
        dy, dx = divmod(index, 2)
        _write_tile(finer, dx, dy, value)
    _corrupt_tile(coarser, 0, 0)
    job = _job(0, 1, 0, 1, "c", str(out / "c.png"))
    try:
        sweep_stitch_jobs(
            [job],
            source_dir=str(coarser),
            layout=_LAYOUT,
            workers=1,
            column_band=1,
            io_workers=1,
            finer_dirs=[str(finer)],
        )
    finally:
        nornir_pools.ClosePools(timeout=10)
    expected = _downsample_quad(tuple(_constant_tile(value) for value in values))
    np.testing.assert_array_equal(np.array(Image.open(job.image_path), dtype=np.uint8), expected)


def test_loader_shows_quantized_codes_as_display_gray_but_recovery_keeps_codes(tmp_path: Path) -> None:
    """A quantized tileset's tiles hold codes; the stitch loads them through the shared display table, and a tile
    rebuilt from finer levels is still written back as codes."""
    from annotation_crops.crush_display import CrushInfo, display_lut

    crush = CrushInfo(40, 0, 6, (10.0, 30.0), None)
    lut = display_lut(crush)
    layout = TileLayout(_PREFIX, _POSTFIX, _TILE, _TILE, lut)
    coarser, finer = tmp_path / "4", tmp_path / "2"
    for index, value in enumerate((10, 20, 30, 20)):
        dy, dx = divmod(index, 2)
        _write_tile(finer, dx, dy, value)
    _write_tile(coarser, 1, 0, 20)
    _corrupt_tile(coarser, 0, 0)

    load = disk_tile_loader(str(coarser), layout, finer_dirs=[str(finer)])
    assert int(load(1, 0)[0, 0]) == int(lut[20]) == 128
    rebuilt = load(0, 0)
    assert rebuilt is not None
    # The repair on disk is the stored codes; what the loader returned is those codes through the table.
    on_disk = np.array(Image.open(_tile_path(coarser, 0, 0)), dtype=np.uint8)
    assert on_disk.max() <= 30 and on_disk.min() >= 10
    np.testing.assert_array_equal(rebuilt, lut[on_disk])


def test_a_layout_without_a_table_loads_tiles_as_stored(tmp_path: Path) -> None:
    _write_tile(tmp_path, 0, 0, 77)
    assert int(_loader(tmp_path)(0, 0)[0, 0]) == 77


def test_crush_display_matches_the_gallery_copy() -> None:
    """``annotation_crops/crush_display.py`` is kept identical here and in Sam2Trainer (like ``ignore.py``), so a card, a
    crop and Viking show the same gray for a code. Sam2Trainer moved its copy to ``prompt_encoders/crush_display.py``
    (2026-11-20; its ``annotation_crops`` name is now a forwarding stub). Skipped when the Sam2Trainer checkout is not
    beside this repo."""
    here = Path(__file__).resolve()
    ours = here.parents[2] / "annotation_crops" / "crush_display.py"
    theirs = here.parents[4] / "Sam2Trainer" / "prompt_encoders" / "crush_display.py"
    if not theirs.is_file():
        pytest.skip("no Sam2Trainer checkout beside nornir")
    assert ours.read_bytes().replace(b"\r\n", b"\n") == theirs.read_bytes().replace(b"\r\n", b"\n")
