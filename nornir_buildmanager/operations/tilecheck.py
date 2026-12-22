"""
Post-stage tile check of a crushed filter: the production routine of "pixels are right" (James, 2026-12-22, rule
``pixels-are-right``, section "Production: a small routine after the stage finishes").

AssembleTiles (the optimized tileset: level 1, then its coarser levels) and BuildTilePyramids end each section by
reading a fixed sample of the tiles they wrote at every level they built. The first failing tile raises
:class:`TileCheckError`, naming the file and the metadata values it was compared with, so the section's stage fails.
For each sampled tile:

1. the file exists under the names the metadata gives (a tileset's ``FilePrefix``, ``CoordFormat`` and
   ``FilePostfix``; the level-1 tile names of a tile pyramid), with an mtime at or after the stage started;
2. the PNG decodes at the expected size (a tileset's last column and row may be smaller);
3. its ``nornir_crush`` chunk holds the step and offset the metadata records for the level
   (``crushlevels.held_params``: the ``<Level>``'s ``CrushStep``/``CrushOffset``, the filter's at level 1);
4. above level 1: decoded with its own step and offset, its mean agrees with the mean of the finer-level tiles it was
   built from (each decoded with its own chunk) within one step of the coarse level, and it is not constant where
   those tiles have content.

A tile-pyramid job only reads level 1; the check confirms that level 1 holds NumberOfTiles tiles (one listing).

Only the levels a stage wrote in this run are checked, so a rerun that builds nothing reads nothing. Uncrushed filters
are not checked: without a step there is no tolerance and no chunk to compare, which leaves only what the stages'
own lineage checks already cover.
"""

from __future__ import annotations

import io
import logging
import math
import os
import random
import statistics
from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

import numpy as np
from nornir_imageregistration import noise_crush, tileset_functions
from nornir_imageregistration.noise_crush import CrushParams
from numpy.typing import NDArray
from PIL import Image

import nornir_buildmanager.templates
from nornir_buildmanager.operations import crushlevels

#: Fixed sample per level: the four corner tiles, the four edge-midpoint tiles and the centre tile (rule
#: ``pixels-are-right``, production routine). A tile pyramid has no grid; it takes this many tiles evenly spaced
#: through its sorted names instead.
FIXED_SAMPLE_COUNT = 9
#: Random tiles per level on top of the fixed ones, drawn fresh each run (rule ``pixels-are-right``).
RANDOM_SAMPLE_COUNT = 10
#: A coarse tile's mean may differ from its children's by at most this many steps of the coarse level (rule
#: ``pixels-are-right``, check 5: "within one quantization step of the coarse level").
AGREEMENT_TOLERANCE_STEPS = 1.0
#: Children have content when their mean code exceeds this and more than ``CONTENT_PIXEL_FRACTION`` of their pixels
#: exceed ``CONTENT_PIXEL_CODE`` (rule ``pixels-are-right``, check 6, source-conditioned constant tiles).
CONTENT_MEAN_CODE = 5
CONTENT_PIXEL_CODE = 2
CONTENT_PIXEL_FRACTION = 0.25
#: A constant tile whose file is smaller than this fraction of its neighbours' median size is logged as suspicious
#: (rule ``pixels-are-right``, check 6). It is a warning, not a failure: the decoded children decide check 6, and
#: every empty tile beside tissue is small.
SUSPICIOUS_SIZE_FRACTION = 0.6
#: Seconds a tile's mtime may precede the stage's start. PROVISIONAL: the share's server stamps the mtime with its own
#: clock; 2 s covers the coarsest common mtime resolution (FAT, 2 s) and NTP-synced clocks. Settle it by touching a
#: file on each build share and comparing its mtime with the build host's ``time.time()``.
MTIME_CLOCK_SKEW_SECONDS = 2.0


class TileCheckError(RuntimeError):
    """A sampled tile failed the post-stage tile check."""


@dataclass(frozen=True)
class PyramidLevelWrite:
    """The tiles a BuildTilePyramids run wrote into one level, and the level they were shrunk from."""
    directory: str
    downsample: float
    source_directory: str
    source_downsample: float
    names: frozenset[str]


@dataclass
class _Tally:
    """What one section's check read, for its log line."""
    levels: list[float]
    tiles: int = 0
    empty: int = 0


def _grid_tile_name(tile_set_node: Any, x: int, y: int) -> str:
    """A grid tile's file name from the tileset's own FilePrefix, CoordFormat and FilePostfix."""
    coord_format = '%' + (tile_set_node.CoordFormat or nornir_buildmanager.templates.Current.GridTileCoordFormat)
    return f"{tile_set_node.FilePrefix}X{coord_format % x}_Y{coord_format % y}{tile_set_node.FilePostfix}"


def _fixed_grid_positions(columns: int, rows: int) -> list[tuple[int, int]]:
    """The corner, edge-midpoint and centre positions (x, y) of a grid, without repeats on small grids."""
    (last_x, last_y) = (columns - 1, rows - 1)
    (mid_x, mid_y) = (last_x // 2, last_y // 2)
    return list(dict.fromkeys([(0, 0), (last_x, 0), (0, last_y), (last_x, last_y),
                               (mid_x, 0), (mid_x, last_y), (0, mid_y), (last_x, mid_y), (mid_x, mid_y)]))


def grid_sample(columns: int, rows: int, rng: random.Random,
                written: AbstractSet[tuple[int, int]] | None = None) -> list[tuple[int, int]]:
    """
    The positions (x, y) to check in a *columns* x *rows* grid: the fixed positions, then the random ones.

    With *written* (the positions a stage wrote), fixed positions it did not write are left out (empty space) and the
    random ones are drawn from it.
    """
    fixed = _fixed_grid_positions(columns, rows)
    if written is not None:
        fixed = [p for p in fixed if p in written]
        pool = sorted(set(written) - set(fixed))
    else:
        taken = set(fixed)
        pool = [(x, y) for y in range(rows) for x in range(columns) if (x, y) not in taken]
    return fixed + rng.sample(pool, min(RANDOM_SAMPLE_COUNT, len(pool)))


def name_sample(names: Iterable[str], rng: random.Random) -> list[str]:
    """The tile names to check in a level without a grid: evenly spaced through the sorted names, then random ones."""
    ordered = sorted(names)
    if not ordered:
        return []
    last = len(ordered) - 1
    fixed = [ordered[i] for i in dict.fromkeys(round(k * last / (FIXED_SAMPLE_COUNT - 1))
                                               for k in range(FIXED_SAMPLE_COUNT))]
    taken = set(fixed)
    pool = [name for name in ordered if name not in taken]
    return fixed + rng.sample(pool, min(RANDOM_SAMPLE_COUNT, len(pool)))


def _read(path: str) -> bytes | None:
    """A tile's bytes, or None when there is no file (transient share errors are retried, then raised)."""
    return tileset_functions._read_tile_bytes(path)


def _decode(path: str, data: bytes) -> tuple[NDArray, CrushParams | None]:
    """A tile's codes and the parameters in its ``nornir_crush`` chunk (None without one)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            text = getattr(im, 'text', {}).get(noise_crush.PNG_TEXT_KEY)
            codes = np.asarray(im)
    except (OSError, ValueError, SyntaxError) as e:
        raise TileCheckError(f"Tile check: {path} does not decode as a PNG: {e}") from e
    return codes, (CrushParams.from_json(text) if text else None)


def _level_text(container: Any, downsample: float, expected: CrushParams) -> str:
    """The metadata values a tile's chunk is compared with, and where they come from."""
    where = os.path.join(container.FullPath, 'VolumeData.xml')
    if float(downsample) <= 1:
        return f"filter CrushStep={expected.step} CrushOffset={expected.offset} (level 1 of {where})"
    return (f"<Level Downsample={float(downsample):g}> {crushlevels.LEVEL_STEP_ATTRIB}={expected.step} "
            f"{crushlevels.LEVEL_OFFSET_ATTRIB}={expected.offset} in {where}")


def _check_mtime(path: str, job_start: float) -> None:
    mtime = os.stat(path).st_mtime
    if mtime < job_start - MTIME_CLOCK_SKEW_SECONDS:
        raise TileCheckError(f"Tile check: {path} was not written by this stage: mtime {mtime:.3f} is before the "
                             f"stage started ({job_start:.3f})")


def _check_chunk(path: str, held: CrushParams | None, expected: CrushParams, level_text: str) -> None:
    if held is None:
        raise TileCheckError(f"Tile check: {path} has no {noise_crush.PNG_TEXT_KEY} chunk; expected {level_text}")
    if float(held.step) != float(expected.step) or float(held.offset) != float(expected.offset):
        raise TileCheckError(f"Tile check: {path} {noise_crush.PNG_TEXT_KEY} chunk step={held.step} "
                             f"offset={held.offset} does not equal {level_text}")


def _code_range_counts(params: CrushParams) -> tuple[float, float]:
    """The lowest and highest counts a level's codes decode to; finer counts outside them clip at this level."""
    (low, high) = noise_crush.counts_for_resampling(np.array([0, params.max_code]), params)
    return float(low), float(high)


def _has_content(child_codes: Sequence[NDArray]) -> bool:
    """True when the finer tiles hold content (rule ``pixels-are-right``, check 6)."""
    if not child_codes:
        return False
    values = np.concatenate([np.asarray(c, dtype=np.float64).ravel() for c in child_codes])
    return float(values.mean()) > CONTENT_MEAN_CODE and \
        float((values > CONTENT_PIXEL_CODE).mean()) > CONTENT_PIXEL_FRACTION


def _check_children(path: str, codes: NDArray, params: CrushParams, child_mean: float | None,
                    child_codes: Sequence[NDArray], child_text: str, level_text: str) -> None:
    """Checks 5 and 6: agreement with the finer tiles and no constant tile over content."""
    if codes.size and int(codes.min()) == int(codes.max()) and _has_content(child_codes):
        raise TileCheckError(f"Tile check: {path} is constant (code {int(codes.min())}) but the tiles it was built "
                             f"from have content: {child_text}")
    if child_mean is None:
        return
    mean = float(noise_crush.counts_for_resampling(codes, params).mean())
    if abs(mean - child_mean) > AGREEMENT_TOLERANCE_STEPS * float(params.step):
        raise TileCheckError(f"Tile check: {path} mean {mean:.3f} counts differs from the mean {child_mean:.3f} of "
                             f"the tiles it was built from by more than {AGREEMENT_TOLERANCE_STEPS:g} step "
                             f"({level_text}); finer tiles: {child_text}")


def _warn_if_small_constant(path: str, codes: NDArray, neighbour_paths: Iterable[str], logger: logging.Logger) -> None:
    """Log a constant non-empty tile whose file is much smaller than its neighbours' (check 6's size proxy)."""
    if not codes.size or int(codes.min()) != int(codes.max()) or int(codes.max()) == 0:
        return
    sizes = []
    for neighbour in neighbour_paths:
        try:
            sizes.append(os.stat(neighbour).st_size)
        except OSError:
            continue
    if sizes and os.stat(path).st_size < SUSPICIOUS_SIZE_FRACTION * statistics.median(sizes):
        logger.warning("Tile check: %s is constant and smaller than %g x the median size of its %d neighbours",
                       path, SUSPICIOUS_SIZE_FRACTION, len(sizes))


def _check_grid_tile(tile_set_node: Any, level: Any, source: Any | None, filter_node: Any, x: int, y: int,
                     expected: CrushParams, level_text: str, job_start: float, tally: _Tally,
                     logger: logging.Logger) -> None:
    """Every check on one sampled tile of a tileset level; *source* is the finer level it was built from."""
    (tile_w, tile_h) = (int(tile_set_node.TileXDim), int(tile_set_node.TileYDim))
    (columns, rows) = (int(level.GridDimX), int(level.GridDimY))
    path = os.path.join(level.FullPath, _grid_tile_name(tile_set_node, x, y))

    children: list[tuple[str, int, int, bytes]] = []
    ratio = 1.0
    if source is not None:
        ratio = float(level.Downsample) / float(source.Downsample)
        (src_columns, src_rows) = (int(source.GridDimX), int(source.GridDimY))
        for cy in range(int(y * ratio), min(src_rows, math.ceil((y + 1) * ratio))):
            for cx in range(int(x * ratio), min(src_columns, math.ceil((x + 1) * ratio))):
                child_path = os.path.join(source.FullPath, _grid_tile_name(tile_set_node, cx, cy))
                child_data = _read(child_path)
                if child_data is not None:
                    children.append((child_path, cx, cy, child_data))

    data = _read(path)
    if data is None:
        if source is not None and not children:
            tally.empty += 1  # Empty space: nothing in the finer level to build it from
            return
        raise TileCheckError(f"Tile check: {path} is missing (tileset FilePrefix={tile_set_node.FilePrefix!r} "
                             f"CoordFormat={tile_set_node.CoordFormat!r} FilePostfix={tile_set_node.FilePostfix!r}, "
                             f"level {float(level.Downsample):g} grid {columns}x{rows})")
    tally.tiles += 1
    _check_mtime(path, job_start)
    (codes, held) = _decode(path, data)
    (height, width) = codes.shape[:2]
    width_ok = width == tile_w or (x == columns - 1 and width < tile_w)
    height_ok = height == tile_h or (y == rows - 1 and height < tile_h)
    if not (width_ok and height_ok):
        raise TileCheckError(f"Tile check: {path} is {width}x{height}; the tileset's TileXDim x TileYDim is "
                             f"{tile_w}x{tile_h}")
    _check_chunk(path, held, expected, level_text)
    if source is None:
        return

    child_codes = []
    child_mean: float | None = None
    if children:
        (low, high) = _code_range_counts(expected)
        x0 = int(x * ratio) * tile_w
        y0 = int(y * ratio) * tile_h
        region = np.full((math.ceil(height * ratio) + tile_h, math.ceil(width * ratio) + tile_w), low,
                         dtype=np.float32)
        # The region the tile covers, in finer-level pixels relative to the first child
        (top, left) = (round(y * tile_h * ratio) - y0, round(x * tile_w * ratio) - x0)
        (bottom, right) = (top + round(height * ratio), left + round(width * ratio))
        fallback = crushlevels.held_params(filter_node, tile_set_node, source.Downsample)
        for (child_path, cx, cy, child_data) in children:
            (c_codes, c_held) = _decode(child_path, child_data)
            child_codes.append(c_codes)
            params = c_held if c_held is not None else fallback
            if params is None:
                continue
            counts = noise_crush.counts_for_resampling(c_codes, params)
            (py, px) = (cy * tile_h - y0, cx * tile_w - x0)
            (ch, cw) = (min(counts.shape[0], region.shape[0] - py), min(counts.shape[1], region.shape[1] - px))
            if ch > 0 and cw > 0:
                region[py:py + ch, px:px + cw] = counts[:ch, :cw]
        child_mean = float(np.clip(region[top:bottom, left:right], low, high).mean())
    child_text = ', '.join(c[0] for c in children) or 'none'
    _check_children(path, codes, expected, child_mean, child_codes, child_text, level_text)
    neighbours = (os.path.join(level.FullPath, _grid_tile_name(tile_set_node, x + dx, y + dy))
                  for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                  if (dx or dy) and 0 <= x + dx < columns and 0 <= y + dy < rows)
    _warn_if_small_constant(path, codes, neighbours, logger)


def is_checked(filter_node: Any, what: str, logger: logging.Logger) -> bool:
    """True when *filter_node* is crushed; else log at debug level that the check skips *what*."""
    if crushlevels.filter_crush_params(filter_node) is None:
        logger.debug("Tile check skipped for %s: the filter is not crushed (no step to compare or tolerate)", what)
        return False
    return True


def check_tileset_levels(tile_set_node: Any, filter_node: Any, levels: Sequence[tuple[Any, Any | None]],
                         job_start: float, logger: logging.Logger,
                         level_one_written: AbstractSet[tuple[int, int]] | None = None,
                         rng: random.Random | None = None) -> None:
    """
    Check a sample of the tiles a stage wrote into tileset *levels*: (level, the finer level it was built from).

    Level 1 has no finer level (None); *level_one_written* holds the grid positions (x, y) the stage wrote there, as
    an empty cell of the mosaic writes no tile. Raises :class:`TileCheckError` on the first failing tile.
    """
    if not levels or not is_checked(filter_node, tile_set_node.FullPath, logger):
        return
    rng = rng if rng is not None else random.Random()
    tally = _Tally(levels=[])
    for (level, source) in levels:
        expected = crushlevels.held_params(filter_node, tile_set_node, level.Downsample)
        assert expected is not None  # The filter is crushed
        level_text = _level_text(tile_set_node, level.Downsample, expected)
        written = level_one_written if source is None else None
        for (x, y) in grid_sample(int(level.GridDimX), int(level.GridDimY), rng, written):
            _check_grid_tile(tile_set_node, level, source, filter_node, x, y, expected, level_text, job_start,
                             tally, logger)
        tally.levels.append(float(level.Downsample))
    _log_pass(logger, tile_set_node.FullPath, tally)


def check_tile_pyramid_levels(pyramid_node: Any, filter_node: Any, writes: Sequence[PyramidLevelWrite],
                              level_one_count: int, job_start: float, logger: logging.Logger,
                              rng: random.Random | None = None) -> None:
    """
    Check a sample of the tiles BuildTilePyramids wrote (*writes*) and that level 1 holds NumberOfTiles tiles.

    *level_one_count* is the number of tile images in level 1's folder. Raises :class:`TileCheckError` on the first
    failure.
    """
    if not writes or not is_checked(filter_node, pyramid_node.FullPath, logger):
        return
    if level_one_count != int(pyramid_node.NumberOfTiles):
        raise TileCheckError(f"Tile check: level 1 of {pyramid_node.FullPath} holds {level_one_count} tiles; its "
                             f"NumberOfTiles is {pyramid_node.NumberOfTiles}")
    rng = rng if rng is not None else random.Random()
    tally = _Tally(levels=[])
    for write in writes:
        expected = crushlevels.held_params(filter_node, pyramid_node, write.downsample)
        assert expected is not None  # The filter is crushed
        level_text = _level_text(pyramid_node, write.downsample, expected)
        child_fallback = crushlevels.held_params(filter_node, pyramid_node, write.source_downsample)
        scale = float(write.source_downsample) / float(write.downsample)
        (low, high) = _code_range_counts(expected)
        for name in name_sample(write.names, rng):
            path = os.path.join(write.directory, name)
            child_path = os.path.join(write.source_directory, name)
            data = _read(path)
            if data is None:
                raise TileCheckError(f"Tile check: {path} is missing; this run wrote it from {child_path}")
            tally.tiles += 1
            _check_mtime(path, job_start)
            (codes, held) = _decode(path, data)
            child_data = _read(child_path)
            if child_data is None:
                raise TileCheckError(f"Tile check: {child_path}, the source of {path}, is missing")
            (child_codes, child_held) = _decode(child_path, child_data)
            expected_size = tuple(max(1, round(n * scale)) for n in child_codes.shape[:2])
            if codes.shape[:2] != expected_size:
                raise TileCheckError(f"Tile check: {path} is {codes.shape[1]}x{codes.shape[0]}; shrinking "
                                     f"{child_path} ({child_codes.shape[1]}x{child_codes.shape[0]}) by {scale:g} "
                                     f"gives {expected_size[1]}x{expected_size[0]}")
            _check_chunk(path, held, expected, level_text)
            params = child_held if child_held is not None else child_fallback
            child_mean = None if params is None else \
                float(np.clip(noise_crush.counts_for_resampling(child_codes, params), low, high).mean())
            _check_children(path, codes, expected, child_mean, [child_codes], child_path, level_text)
        tally.levels.append(float(write.downsample))
    _log_pass(logger, pyramid_node.FullPath, tally)


def _log_pass(logger: logging.Logger, where: str, tally: _Tally) -> None:
    logger.info("Tile check passed for %s: %d tiles sampled at levels %s%s", where, tally.tiles,
                ', '.join(f'{d:g}' for d in tally.levels),
                f" ({tally.empty} sampled positions are empty space)" if tally.empty else '')
