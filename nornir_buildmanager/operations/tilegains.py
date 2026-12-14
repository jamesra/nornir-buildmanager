"""
TileGains: per-tile brightness gains for a channel's filter from the overlaps of a mosaic (beam drift, RC2's white
stripe). Design: ``.cursor/plans/crush_optimized_pipeline.plan.md`` (brightness-drift); the solve is
``nornir_imageregistration.tile_gains``.

Runs against any ``.mosaic`` (``Stage`` after import, ``Translated_*`` / ``Grid_*`` after alignment). A tile's gain
lives in its own image metadata, next to the crush step:

- each crushed tile's ``nornir_crush`` chunk at every pyramid level (``gain``, ``effective_step``,
  ``effective_offset``), rewritten without decoding pixels; a rerun keeps the stored gains unless some gain moved by
  more than the tolerance;
- ``TileGainsSource`` (transform name and checksum) and ``TileGainsChecksum`` (digest of the stamped gains) on the
  filter node, set only after every tile is stamped, so derived images can tell when the gains change.

Legacy (uncrushed) tiles have no chunk to hold a gain: the solve is logged and nothing is recorded.

The same reads measure the section's within-tile shading (``nornir_imageregistration.tile_shading``; plan
``.cursor/plans/tile_shading_correction.plan.md``, method q001335): each tile is reduced to a small block-mean image
while it is in hand, and after the solve the clipped mean of the gain-corrected reductions is fitted with a degree-2
surface. The field and its check are logged for every section and recorded on crushed filters (:func:`RecordShading`).
Gain-first filters are measured at import instead (``importers.shared.SolveImportTileGains``). Assemble and
AssembleTiles divide a flagged section's tiles by the field (``tile_shading.applied_coefficients``).

Every visit also makes each crushed tile at every level carry the recorded field in its own ``nornir_shade`` chunk
(James, q001411: the field travels with the image; format ``tile_shading.SHADE_PNG_TEXT_KEY``), spliced in with the
gain or on its own without re-encoding pixels (:func:`StampShadeChunks`). The filter attributes stay the source of
truth; the chunk is a copy for readers outside nornir.
"""
from __future__ import annotations

import functools
import logging
import os
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

import nornir_imageregistration
import numpy as np
from nornir_imageregistration import io_retry, noise_crush, tile_gains, tile_shading
from nornir_shared import files, prettyoutput
from PIL import Image

from nornir_buildmanager.operations import crushlevels

#: A rerun rewrites tile chunks only when some gain changed by more than this fraction (plan: ~0.5%).
GAIN_REWRITE_TOLERANCE = 0.005
#: A rerun keeps the recorded shade field when the new one differs from it nowhere by more than this (relative to a
#: mean of 1; RC3-v2's quantum is about 1.5% of the mean, so this is under 0.01 q).
SHADING_KEEP_TOLERANCE = 1e-4
#: A kept field's recorded range (a diagnostic) is rewritten when it differs from the new one by more than this many
#: quanta: it was measured in another quantum (before 2026-12-10, the level rule's level-4 step, a quarter of today's).
SHADING_REJUDGE_QUANTA = 0.05
#: Gain-first backfill measures the field on the finest pyramid level at this downsample or coarser (q001335 measured
#: at level 4); when none has the tiles, this level is built from a finer one.
SHADING_BACKFILL_DOWNSAMPLE = 4
#: Filter attributes of the recorded shade field (see :func:`RecordShading`).
SHADING_ATTRIBS = ('TileShading', 'TileShadingTiles', 'TileShadingRangeQ', 'TileShadingMeanCode', 'TileShadingFlagged',
                   'TileShadingSource', 'TileShadingChecksum')
#: Filter attribute set once every tile of the filter's pyramid carries the filter's ``nornir_shade`` chunk: the
#: chunk's digest (``tile_shading.shade_chunk_checksum``). While it matches the recorded field, a visit reads no tile
#: for the chunk (:func:`StampShadeChunks`).
SHADE_CHUNK_ATTRIB = 'TileShadingChunkChecksum'
#: Concurrent tile reads and chunk rewrites over the NAS.
_GAIN_IO_WORKERS = 16
#: Legacy 8-bit tiles: values at or beyond these are clipped (black background, saturation), not measurements.
_LEGACY_CLIP_LOW, _LEGACY_CLIP_HIGH = 2, 253


def _existing_names(folder: str) -> set[str]:
    """File names in ``folder`` from one directory listing (one round trip, not one stat per tile over the NAS)."""
    try:
        with os.scandir(folder) as entries:
            return {entry.name for entry in entries}
    except OSError:
        return set()


def _placements(mosaic: nornir_imageregistration.Mosaic, tile_height: float,
                tile_width: float) -> dict[int, tile_gains.TilePlacement]:
    """Tile number to its mosaic-space box: the transform's bounding box when it has one, else origin plus tile size."""
    out = {}
    for name, transform in mosaic.ImageToTransform.items():
        number = int(os.path.splitext(name)[0])
        try:
            box = transform.FixedBoundingBox
        except (AttributeError, NotImplementedError, ValueError):
            box = None
        if box is not None and box.Height > 0 and box.Width > 0:
            out[number] = tile_gains.TilePlacement(float(box.MinY), float(box.MinX), float(box.Height), float(box.Width))
            continue
        origin = transform.Transform(np.array([[0.0, 0.0]]))[0]
        origin = np.asarray(origin.get() if hasattr(origin, 'get') else origin, dtype=np.float64)
        out[number] = tile_gains.TilePlacement(float(origin[0]), float(origin[1]), tile_height, tile_width)
    return out


def mosaic_placements(mosaic: nornir_imageregistration.Mosaic, tile_height: float,
                      tile_width: float) -> dict[int, tile_gains.TilePlacement]:
    """Tile number to its mosaic-space box (see :func:`_placements`); used by importers solving gains before the crush."""
    return _placements(mosaic, tile_height, tile_width)


def _counts_reader(level_path: str, names: dict[int, str], crush: noise_crush.CrushParams | None,
                   cutoffs: tuple[float, float] | None, shading: tile_shading.ShadeAccumulator | None = None):
    """Reader returning a tile in counts (clipped pixels 0). Crushed: inflate codes; legacy: undo the contrast stretch.

    A crushed tile is decoded with the parameters in its own ``nornir_crush`` chunk when it has one: levels coarser
    than 1 have their own step and offset (``crushlevels``), not the filter's. With ``shading``, each tile is also
    reduced into it while it is in hand (no-data pixels left out), so the shade field needs no second read.
    """

    def load(path: str) -> tuple[np.ndarray, str | None]:
        with Image.open(path) as im:
            chunk_text = getattr(im, 'text', {}).get(noise_crush.PNG_TEXT_KEY) if crush is not None else None
            return np.asarray(im), chunk_text

    def read(tile: int) -> np.ndarray:
        path = os.path.join(level_path, names[tile])
        # storage2 answers EAGAIN under load (RC2 0088, 2026-12-11): retry it like the tile writes do.
        values, chunk_text = io_retry.call_with_io_retry(lambda: load(path), io_retry.WRITE_ATTEMPTS,
                                                         io_retry.WRITE_BASE_DELAY, path)
        if crush is not None:
            held = noise_crush.CrushParams.from_json(chunk_text) if chunk_text else crush
            counts = noise_crush.uncrush(values, held, dtype=np.float32)
            no_data = (values == 0) | (values >= held.max_code)
        else:
            values = values.astype(np.float32)
            lo, hi = cutoffs if cutoffs is not None else (0.0, 255.0)
            counts = lo + values * ((hi - lo) / 255.0)
            no_data = (values <= _LEGACY_CLIP_LOW) | (values >= _LEGACY_CLIP_HIGH)
        counts[no_data] = 0.0
        if shading is not None:
            shading.add(tile, counts, ~no_data)
        return counts

    return read


def shading_quantum(filter_node) -> float | None:
    """
    The crush quantum (counts) a shade field's range is judged in: the filter's level-1 step
    (``noise_crush.shading_quantum``), whatever level the field was measured on and whether or not the filter's
    pyramid follows the level rule. None for an uncrushed filter (no quantum: logged, not flagged).

    Every path that records a field (TileGains, gain-first imports, the gain-first backfill) goes through
    :func:`RecordShading`, which judges it with this quantum.
    """
    return noise_crush.shading_quantum(crushlevels.filter_crush_params(filter_node))


def RecordShading(filter_node, field: tile_shading.ShadeField | None, tiles: int, source: str,
                  logger: logging.Logger) -> bool:
    """
    Log a section's shade field and record it on the filter; True when the filter's attributes changed.

    Recorded on crushed filters only (an uncrushed filter has no quantum to judge the field in: logged only):

    - ``TileShading``: the normalized degree-2 coefficients (``tile_shading.TERMS`` order; the surface over the tile
      with x, y in [-1, 1], mean 1). No image is written: six numbers define the field exactly at any tile size and
      level, a reader needs no extra file, and ShadeCorrect's ``Correction.png`` stays the LM pipelines' own;
    - ``TileShadingTiles``, ``TileShadingRangeQ`` (range in quanta of :func:`shading_quantum`, a diagnostic) and
      ``TileShadingMeanCode`` (the section's mean as a code position in those quanta, what the flag is judged at);
    - ``TileShadingFlagged``: the flag rule, judged from the recorded attributes alone (:func:`RejudgeShading`);
    - ``TileShadingSource`` (what it was measured from) and ``TileShadingChecksum`` (digest of the coefficients and
      tile count), the field's TileGainsChecksum: readers that apply it can tell when it changed. A flag that changes
      changes the applied checksum (``tile_shading.applied_checksum``), so assembled images rebuild either way.

    A new field within ``SHADING_KEEP_TOLERANCE`` of the recorded one keeps the record (a rerun on the same tiles
    changes nothing): its coefficients, checksum and mean code stay, so the flag does not flip between reruns. A kept
    record without a mean code (recorded before 2026-12-10) takes the new field's; a recorded range more than
    ``SHADING_REJUDGE_QUANTA`` off the new one (measured in another quantum) is rewritten. Either way the flag is
    re-judged under today's rule. A section with too few tiles is logged, records nothing and loses any field it had.
    """
    name = getattr(filter_node, 'FullPath', '')
    params = crushlevels.filter_crush_params(filter_node)
    quantum = noise_crush.shading_quantum(params)
    offset = float(params.offset) if params is not None else 0.0
    if field is None:
        logger.info(f"TileShading {name}: {tiles} tiles, fewer than {tile_shading.MIN_TILES} with data: not measured")
        return _set_attributes(filter_node, {}, remove=SHADING_ATTRIBS)  # a field of other tiles no longer holds
    message = f"TileShading {name} ({source}): {field.describe(quantum, offset)}"
    logger.info(message)
    prettyoutput.Log(message)
    if quantum is None:
        return False
    range_q = f"{field.range_quanta(quantum):.2f}"
    mean_code = tile_shading.format_mean_code(field.mean_code(quantum, offset))
    recorded = filter_node.attrib.get('TileShading')
    if recorded and filter_node.attrib.get('TileShadingTiles') == str(field.tiles) and \
            'TileShadingChecksum' in filter_node.attrib:
        try:
            kept = tile_shading.max_difference(tile_shading.parse_coefficients(recorded), field.coefficients) <= \
                SHADING_KEEP_TOLERANCE
        except ValueError:
            kept = False
        if kept:
            updates = {}
            if 'TileShadingMeanCode' not in filter_node.attrib:
                updates['TileShadingMeanCode'] = mean_code
            if _range_measured_elsewhere(filter_node, field, quantum):
                updates['TileShadingRangeQ'] = range_q
            if not _field_checksum_current(filter_node.attrib):
                # Today's method found the same field: mark it current, so it is not re-measured on every run.
                updates['TileShadingChecksum'] = tile_shading.coefficients_checksum(recorded, field.tiles)
            return _set_judged(filter_node, recorded, filter_node.attrib.get('TileShadingMeanCode', mean_code),
                               updates, logger)
    text = field.coefficients_text()
    return _set_judged(filter_node, text, mean_code, {
        'TileShading': text,
        'TileShadingTiles': str(field.tiles),
        'TileShadingRangeQ': range_q,
        'TileShadingMeanCode': mean_code,
        'TileShadingSource': source,
        'TileShadingChecksum': tile_shading.coefficients_checksum(text, field.tiles)}, logger)


def RejudgeShading(filter_node, logger: logging.Logger) -> bool:
    """
    Set ``TileShadingFlagged`` from the recorded field under the flag rule (:func:`_judge`); True when the flag changed.
    Reads no tile, so it runs on every TileGains visit, and a record is judged the same way however often it is.

    A record without a mean code (recorded before 2026-12-10, judged by the old 2 q range threshold) or on an uncrushed
    filter is left alone: False. Its caller re-measures the mean code (:func:`TileGains`, :func:`BackfillGainFirstShading`).
    """
    text = filter_node.attrib.get('TileShading')
    mean_code = filter_node.attrib.get('TileShadingMeanCode')
    if not text or mean_code is None:
        return False
    return _set_judged(filter_node, text, mean_code, {}, logger)


def _judge(filter_node, text: str, mean_code: str, logger: logging.Logger) -> bool | None:
    """
    The flag rule (``tile_shading.flagged``, James 2026-12-10): the correction of a uniform tile at the recorded mean
    code takes more than one code over the tile. Judged from the recorded strings (coefficients ``text``, ``mean_code``)
    and the filter's level-1 crush step and offset. None for an uncrushed filter; False, with a warning, for a field
    that is not positive over the tile.
    """
    params = crushlevels.filter_crush_params(filter_node)
    quantum = noise_crush.shading_quantum(params)
    if params is None or quantum is None:
        return None
    try:
        return tile_shading.flagged(tile_shading.parse_coefficients(text), float(mean_code),
                                    tile_shading.code_half(quantum, float(params.offset)))
    except ValueError as error:
        logger.warning(f"TileShading {getattr(filter_node, 'FullPath', '')}: {error}; not flagged")
        return False


def _set_judged(filter_node, text: str, mean_code: str, values: dict[str, str], logger: logging.Logger) -> bool:
    """Set ``values`` and the flag :func:`_judge` gives the field (``text``, ``mean_code``); True when anything changed."""
    flag = _judge(filter_node, text, mean_code, logger)
    if flag is None:
        return _set_attributes(filter_node, values)
    before = filter_node.attrib.get('TileShadingFlagged')
    if before is not None and before != str(flag) and 'TileShading' not in values:
        logger.info(f"TileShading {getattr(filter_node, 'FullPath', '')}: re-judged at mean code {mean_code}: "
                    f"flagged {before} -> {flag}")
    return _set_attributes(filter_node, {**values, 'TileShadingFlagged': str(flag)})


def _has_mean_code(filter_node) -> bool:
    """
    True when the filter has no recorded field, or one with its mean code (judged under today's rule) fitted by
    today's method (its ``TileShadingChecksum`` carries ``tile_shading.FIELD_VERSION``). A field from an older method
    is re-measured: since 2026-12-14 every field is applied, and version 1 let tissue/resin edge tiles shape it.
    """
    attrib = filter_node.attrib
    if 'TileShading' not in attrib:
        return True
    return 'TileShadingMeanCode' in attrib and _field_checksum_current(attrib)


def _field_checksum_current(attrib) -> bool:
    """True when the recorded ``TileShadingChecksum`` is today's checksum of the recorded field (same method version)."""
    try:
        return attrib.get('TileShadingChecksum') == tile_shading.coefficients_checksum(
            attrib['TileShading'], int(attrib.get('TileShadingTiles', '')))
    except (KeyError, ValueError):
        return False


def _range_measured_elsewhere(filter_node, field: tile_shading.ShadeField, quantum: float) -> bool:
    """
    True when a kept field's recorded range was measured in another quantum (off by more than
    ``SHADING_REJUDGE_QUANTA``; see :func:`RecordShading`). A range within it is kept, so a rerun changes nothing.
    """
    try:
        recorded = float(filter_node.attrib.get('TileShadingRangeQ', 'nan'))
    except ValueError:
        return True
    return not abs(recorded - field.range_quanta(quantum)) <= SHADING_REJUDGE_QUANTA


def _set_attributes(node, values: dict[str, str], remove: Iterable[str] = ()) -> bool:
    """Set ``values`` on ``node`` and drop the other ``remove`` attributes; True when anything changed."""
    changed = False
    for key in remove:
        if key not in values and key in node.attrib:
            del node.attrib[key]
            changed = True
    for key, value in values.items():
        if node.attrib.get(key) != value:
            # Attribute assignment (not .attrib[...]) marks the node changed, so the pipeline's save writes it.
            setattr(node, key, value)
            changed = True
    return changed


def _stored_gains(level_path: str, names: dict[int, str]) -> dict[int, float] | None:
    """The gains already in the tiles' ``nornir_crush`` chunks at one level, or None when any tile has none."""
    with ThreadPoolExecutor(max_workers=_GAIN_IO_WORKERS) as executor:
        stored = dict(zip(names, executor.map(
            lambda name: tile_gains.read_gain_png(os.path.join(level_path, name)), names.values())))
    if any(gain is None for gain in stored.values()):
        return None
    return stored  # type: ignore[return-value]


def _as_bool(value) -> bool:
    """Pipeline XML passes literal attribute values as strings."""
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes')
    return bool(value)


@functools.lru_cache(maxsize=4)
def _import_section_numbers(import_dir: str, extension: str) -> frozenset[int]:
    """Section numbers of the files an import of ``import_dir`` reads (one scan per import, not one per filter)."""
    from nornir_buildmanager.importers import shared  # imported here: the importers import this module's siblings
    numbers: set[int] = set()
    for (path, found) in files.RecurseSubdirectoriesGenerator(import_dir, RequiredFiles="*." + extension,
                                                              ExcludeNames=[], ExcludedDownsampleLevels=[]):
        for name in found or []:
            try:
                numbers.add(int(shared.GetSectionInfo(os.path.join(path, name)).number))
            except Exception:  # noqa: BLE001 - a name that does not parse is reported by the importer itself
                continue
    return frozenset(numbers)


def _section_number(FilterNode) -> int | None:
    """Number of the section holding ``FilterNode`` (filter -> channel -> section), or None if it cannot be found."""
    section = getattr(getattr(FilterNode, 'Parent', None), 'Parent', None)
    number = getattr(section, 'Number', None)
    return None if number is None else int(number)


def BackfillGainFirstShading(TransformNode, FilterNode, Logger: logging.Logger):
    """
    Measure and record the shade field of a gain-first filter imported before the field was measured; returns the
    filter node when its attributes changed, else None.

    Gain-first imports measure the field while they solve the gains (``importers.shared.SolveImportTileGains``), but
    gains caches written before that have no field, and a cache is not re-solved (that would reread every raw tile).
    Such a filter has no ``TileShading*`` attributes; it is measured once here from the tiles of its finest pyramid
    level at downsample 4 or coarser (RC3: 4-10 s a section at level 4), and recorded like any other field
    (:func:`RecordShading`). When no such level has the tiles (RC2-v2: only level 1; or a level left on disk without
    its node by an interrupted BuildTilePyramids), level 4 is generated from the finest finer level as any stage does
    with a missing level (``TilePyramid.GetOrCreateLevel``, BuildTilePyramids). The codes already carry the import
    gain, so each tile is divided by gain 1.

    A filter with a record is re-judged from it without a read (:func:`RejudgeShading`), except a record from before
    2026-12-10 without its mean code: the tiles are read once for the mean code, and the recorded coefficients and
    checksum are kept (an import measured them from the raw tiles; a level-4 re-measure differs in the last digits
    and would rebuild every flagged section). A record from an older method (its checksum is not today's, see
    :func:`_field_checksum_current`) is re-measured the same way and replaced by the new field (:func:`RecordShading`;
    RC2-v2 0011 kept its version-1 field through 1.7.64). A filter with too few tiles to measure
    (``tile_shading.MIN_TILES``) is left alone without a read.
    """
    recorded = 'TileShading' in FilterNode.attrib
    if recorded and _has_mean_code(FilterNode):
        return FilterNode if RejudgeShading(FilterNode, Logger) else None
    if not recorded and any(name in FilterNode.attrib for name in SHADING_ATTRIBS):
        return None
    crush = noise_crush.CrushParams.from_attributes(FilterNode.attrib)
    if crush is None or not FilterNode.HasTilePyramid:
        return None
    mosaic = nornir_imageregistration.Mosaic.LoadFromMosaicFile(TransformNode.FullPath)
    names = {int(os.path.splitext(n)[0]): n for n in mosaic.ImageToTransform}
    if len(names) < tile_shading.MIN_TILES:
        return None
    level, found = _backfill_level(FilterNode, names)
    if level is None:
        Logger.error(f"TileShading {FilterNode.FullPath}: level {SHADING_BACKFILL_DOWNSAMPLE} could not be built with "
                     f"{tile_shading.MIN_TILES} or more of the mosaic's {len(names)} tiles; the field is not measured")
        return None

    start = time.perf_counter()
    shading = tile_shading.ShadeAccumulator(found)
    read = _counts_reader(level.FullPath, found, crush, None, shading)
    with ThreadPoolExecutor(max_workers=_GAIN_IO_WORKERS) as executor:
        for _ in executor.map(read, found):
            pass  # each tile is reduced into the accumulator as it is read; the counts are not kept
    field = shading.field({})  # the codes already carry the import gain
    Logger.info(f"TileShading {FilterNode.FullPath}: measured from {len(found)} tiles at downsample "
                f"{int(level.Downsample)} in {time.perf_counter() - start:.1f} s (gain-first, "
                f"{'record without a mean code' if recorded else 'imported without a field'})")
    if recorded and _field_checksum_current(FilterNode.attrib):
        return FilterNode if _RecordMeanCode(FilterNode, field, Logger) else None
    # No record, or one from an older method (FIELD_VERSION 1 let tissue/resin edge tiles shape it): record the new
    # field (RecordShading keeps the old coefficients when they agree within SHADING_KEEP_TOLERANCE).
    return FilterNode if RecordShading(FilterNode, field, len(found),
                                       f"Backfill:{TransformNode.Name}:{int(level.Downsample)}", Logger) else None


def _backfill_level(FilterNode, names: dict[int, str]):
    """
    The finest pyramid level at ``SHADING_BACKFILL_DOWNSAMPLE`` or coarser holding at least ``tile_shading.MIN_TILES``
    of ``names``, and those tiles; when none does, that level generated from a finer one (``GetOrCreateLevel``). None
    and an empty dict when even the generated level is short.
    """
    pyramid = FilterNode.TilePyramid
    levels = sorted((level for level in pyramid.Levels if level.Downsample >= SHADING_BACKFILL_DOWNSAMPLE),
                    key=lambda level: level.Downsample)
    for level in levels:
        present = _existing_names(level.FullPath)
        found = {t: n for t, n in names.items() if n in present}
        if len(found) >= tile_shading.MIN_TILES:
            return level, found
    _, level = pyramid.GetOrCreateLevel(SHADING_BACKFILL_DOWNSAMPLE)
    if level is None:
        return None, {}
    present = _existing_names(level.FullPath)
    found = {t: n for t, n in names.items() if n in present}
    return (level, found) if len(found) >= tile_shading.MIN_TILES else (None, {})


def _RecordMeanCode(filter_node, field: tile_shading.ShadeField | None, logger: logging.Logger) -> bool:
    """
    Give a record from before 2026-12-10 the mean code of a re-measured ``field`` and re-judge it; the recorded
    coefficients, range and checksum are kept. True when the filter changed.
    """
    params = crushlevels.filter_crush_params(filter_node)
    quantum = noise_crush.shading_quantum(params)
    if field is None or params is None or quantum is None:
        return False
    mean_code = tile_shading.format_mean_code(field.mean_code(quantum, float(params.offset)))
    return _set_judged(filter_node, filter_node.attrib['TileShading'], mean_code,
                       {'TileShadingMeanCode': mean_code}, logger)


def _level_tile_paths(pyramid, names: dict[int, str]) -> Iterator[tuple[str, int]]:
    """(path, tile) of each of ``names`` present at each level of ``pyramid`` (one directory listing per level)."""
    for pyramid_level in pyramid.Levels:
        present = _existing_names(pyramid_level.FullPath)
        for tile, name in names.items():
            if name in present:
                yield os.path.join(pyramid_level.FullPath, name), tile


def _set_shade_chunk_marker(filter_node, digest: str | None) -> bool:
    """Record (or, for no chunk, remove) :data:`SHADE_CHUNK_ATTRIB`; True when the filter changed."""
    if digest is None:
        return _set_attributes(filter_node, {}, remove=(SHADE_CHUNK_ATTRIB,))
    return _set_attributes(filter_node, {SHADE_CHUNK_ATTRIB: digest})


def StampShadeChunks(TransformNode, FilterNode, Logger: logging.Logger) -> bool:
    """
    Make every tile of a crushed filter's pyramid that ``TransformNode``'s mosaic names carry the filter's recorded
    shade field in its ``nornir_shade`` chunk (``tile_shading.shade_chunk_text_from_attributes``), at every level; a
    filter without a recorded field loses the chunk. True when the filter's attributes changed.

    For volumes imported before tiles carried the chunk, and for a field recorded or re-judged without a tile read.
    Nothing is read while :data:`SHADE_CHUNK_ATTRIB` matches the field (a filter that never had a field and has no
    marker reads nothing either). Otherwise each tile's chunks before its image data are read, and a tile without the
    right chunk gets it spliced in (``tile_gains.stamp_tile_chunks``): image data copied byte for byte, the file
    replaced atomically with its modification time kept, transient share errors retried. A tile that already has it
    is not written. The marker is set once every tile carries the chunk, so an interrupted run starts again. Uncrushed
    filters are left alone (their tiles have no ``nornir_crush`` chunk for a reader to apply the field with).
    """
    if noise_crush.CrushParams.from_attributes(FilterNode.attrib) is None:
        return False
    text = tile_shading.shade_chunk_text_from_attributes(FilterNode.attrib)
    digest = tile_shading.shade_chunk_checksum(text)
    if FilterNode.attrib.get(SHADE_CHUNK_ATTRIB) == digest or not FilterNode.HasTilePyramid:
        return False
    mosaic = nornir_imageregistration.Mosaic.LoadFromMosaicFile(TransformNode.FullPath)
    names = {int(os.path.splitext(n)[0]): n for n in mosaic.ImageToTransform}
    start = time.perf_counter()
    paths = [path for path, _ in _level_tile_paths(FilterNode.TilePyramid, names)]
    with ThreadPoolExecutor(max_workers=_GAIN_IO_WORKERS) as executor:
        stamped = sum(executor.map(lambda path: tile_gains.stamp_tile_chunks(path, None, text), paths))
    Logger.info(f"TileShading {FilterNode.FullPath}: {'wrote' if text else 'removed'} the nornir_shade chunk "
                f"{'into' if text else 'from'} {stamped} of {len(paths)} tiles in {time.perf_counter() - start:.1f} s")
    return _set_shade_chunk_marker(FilterNode, digest)


def TileGains(TransformNode, FilterNode, Downsample: int = 4, Logger: logging.Logger | None = None,
              CrushedOnly: bool | str = False, SkipIfCurrent: bool | str = False, ImportDir: str | None = None,
              ImportExtension: str | None = None, KeepOtherSource: bool | str = False, **kwargs):
    """
    Compute per-tile gains for ``FilterNode`` from the overlaps of ``TransformNode``'s mosaic and record them.

    ``Downsample`` picks the pyramid level read (gains at downsample 8 matched level 1 on RC3; RC2 at 4: ~5 s per
    813-tile section). ``CrushedOnly`` skips legacy (uncrushed) filters; ``SkipIfCurrent`` skips a filter whose
    gains were already computed from this transform at its current checksum. ImportIDoc and ImportMRC call it with
    both, on ``Stage`` at level 1 (the only level an import writes; its tiles are still in the OS cache). Returns the
    filter node when its metadata changed, so the pipeline saves it.

    ``ImportDir`` / ``ImportExtension`` limit the step to the sections that import reads: ImportMRC walks every section
    of the volume, and the ones outside the batch must not be touched (RC1_Crush: a full pass restamped sections
    already registered, at about 80 s each). ``KeepOtherSource`` leaves a filter alone whose gains were stamped from a
    different transform (``Translated_Stage``: the layout registered after the import); an import must not move them
    back onto ``Stage``.
    """
    if Logger is None:
        Logger = logging.getLogger(__name__)
    Downsample = int(Downsample)
    if TransformNode is None or FilterNode is None:
        return None
    if ImportDir:
        number = _section_number(FilterNode)
        if number is None or number not in _import_section_numbers(str(ImportDir), str(ImportExtension or 'mrc')):
            return None
    if _as_bool(CrushedOnly) and noise_crush.CrushParams.from_attributes(FilterNode.attrib) is None:
        return None
    if FilterNode.attrib.get(noise_crush.GAIN_FIRST_ATTRIB) == '1' or FilterNode.attrib.get('GainFirst') == '1':
        Logger.info(f"TileGains: {FilterNode.FullPath} was gain-corrected at import; its gains are "
                    f"diagnostic and are not applied again")
        changed = BackfillGainFirstShading(TransformNode, FilterNode, Logger) is not None
        # Non-short-circuit: the chunks follow whatever the backfill recorded.
        return FilterNode if StampShadeChunks(TransformNode, FilterNode, Logger) | changed else None
    source = f"{TransformNode.Name}:{TransformNode.attrib.get('Checksum', '')}"
    stamped_from = FilterNode.attrib.get('TileGainsSource')
    if _as_bool(KeepOtherSource) and stamped_from and stamped_from.split(':')[0] != TransformNode.Name:
        Logger.info(f"TileGains: {FilterNode.FullPath} has gains from {stamped_from.split(':')[0]}; kept")
        return FilterNode if StampShadeChunks(TransformNode, FilterNode, Logger) else None
    if _as_bool(SkipIfCurrent) and FilterNode.attrib.get('TileGainsSource') == source and \
            'TileGainsChecksum' in FilterNode.attrib and _has_mean_code(FilterNode):
        # Current gains: the recorded shade field is only re-judged (no read). A record without its mean code
        # (before 2026-12-10) is re-measured below, once. The tiles' nornir_shade chunks follow the judgement.
        rejudged = RejudgeShading(FilterNode, Logger)
        return FilterNode if StampShadeChunks(TransformNode, FilterNode, Logger) | rejudged else None
    if not FilterNode.HasTilePyramid:
        Logger.warning(f"TileGains: {FilterNode.FullPath} has no tile pyramid")
        return None

    pyramid = FilterNode.TilePyramid
    level = pyramid.GetLevel(Downsample)
    if level is None:
        # A missing level is generated from the finest finer level, as every stage does (BuildTilePyramids); also a
        # level whose tiles are on disk without its node (an interrupted BuildTilePyramids).
        Logger.info(f"TileGains: {pyramid.FullPath} has no level {Downsample}; building it from a finer level")
        _, level = pyramid.GetOrCreateLevel(Downsample)
        if level is None:
            Logger.error(f"TileGains: {pyramid.FullPath} has no level {Downsample} and it could not be built")
            return None
    level_path = level.FullPath

    crush = noise_crush.CrushParams.from_attributes(FilterNode.attrib)
    cutoffs = None
    if crush is None and 'MinIntensityCutoff' in FilterNode.attrib and 'MaxIntensityCutoff' in FilterNode.attrib:
        cutoffs = (float(FilterNode.attrib['MinIntensityCutoff']), float(FilterNode.attrib['MaxIntensityCutoff']))

    mosaic = nornir_imageregistration.Mosaic.LoadFromMosaicFile(TransformNode.FullPath)
    names = {int(os.path.splitext(n)[0]): n for n in mosaic.ImageToTransform}
    present = _existing_names(level_path)
    names = {t: n for t, n in names.items() if n in present}
    if not names:
        Logger.warning(f"TileGains: no tiles of {TransformNode.FullPath} found in {level_path}")
        return None
    with Image.open(os.path.join(level_path, names[min(names)])) as im:
        tile_width, tile_height = im.size[0] * Downsample, im.size[1] * Downsample
    placements = {t: p for t, p in _placements(mosaic, tile_height, tile_width).items() if t in names}

    start = time.perf_counter()
    # Full-resolution tiles are 16x the pixels of level 4: fewer readers in flight keep memory near 1 GB.
    workers = _GAIN_IO_WORKERS if Downsample >= 2 else _GAIN_IO_WORKERS // 2
    # The shade field is measured from the same reads (tile_shading): each tile is reduced while it is in hand.
    shading = tile_shading.ShadeAccumulator(placements) if len(placements) >= tile_shading.MIN_TILES else None
    result = tile_gains.compute_tile_gains(placements, _counts_reader(level_path, names, crush, cutoffs, shading),
                                           Downsample, low=0.5, high=float('inf'), max_workers=workers)
    elapsed = time.perf_counter() - start

    values = np.array(list(result.gains.values()))
    p5, p95 = (float(np.percentile(values, q)) for q in (5, 95))
    message = (f"TileGains {FilterNode.FullPath} on {TransformNode.Name}: {len(values)} tiles, "
               f"{result.pairs_used} overlaps ({result.pairs_rejected} rejected, {result.pairs_skipped} without tissue), "
               f"residual MAD {result.residual_mad:.4f}, {len(result.tiles_without_pairs)} tiles without pairs, "
               f"gain p5-p95 {p5:.3f}-{p95:.3f}, {elapsed:.1f} s")
    Logger.info(message)
    prettyoutput.Log(message)

    if crush is None:
        # Legacy tiles have no chunk to hold a gain, and no quantum to judge a shade field in: both are only logged.
        RecordShading(FilterNode, shading.field(result.gains) if shading is not None else None, len(placements),
                      f"TileGains:{source}", Logger)
        return None

    # Keep the gains the tiles already carry when none moved by more than the tolerance (no rewrite of every PNG).
    stored = _stored_gains(level_path, names)
    keep_stored = stored is not None and set(stored) == set(result.gains) and all(
        abs(result.gains[t] / stored[t] - 1.0) <= GAIN_REWRITE_TOLERANCE for t in result.gains)
    gains = stored if keep_stored and stored is not None else result.gains
    # Kept gains keep the recorded checksum: the chunks hold them rounded to 1e-6, and a digest of the rounded values
    # could differ from the one recorded when they were stamped, which would make every derived tileset stale.
    previous_checksum = FilterNode.attrib.get('TileGainsChecksum')
    checksum = previous_checksum if keep_stored and previous_checksum else tile_gains.gains_checksum(gains)

    # The shade field with the gains the tiles will carry (the kept ones on a rerun, so the same tiles give the same
    # field). Recorded on the node before the tiles are stamped, so each tile gets its gain and its nornir_shade chunk
    # in one rewrite; the pipeline saves the node only after this returns, like TileGainsChecksum.
    shading_changed = RecordShading(FilterNode, shading.field(gains) if shading is not None else None,
                                    len(placements), f"TileGains:{source}", Logger)
    shade_text = tile_shading.shade_chunk_text_from_attributes(FilterNode.attrib)

    # Stamp every level, also when the gains are kept: an interrupted run may have stamped only some levels. Tiles
    # that already carry their gain and chunk cost a header read (RC1: about 5 s a section).
    jobs = [(path, gains[tile]) for path, tile in _level_tile_paths(pyramid, names)]
    with ThreadPoolExecutor(max_workers=_GAIN_IO_WORKERS) as executor:
        stamped = sum(executor.map(lambda job: tile_gains.stamp_tile_chunks(job[0], job[1], shade_text), jobs))
    Logger.info(f"TileGains: wrote gains and shade chunks into {stamped} of {len(jobs)} tiles")
    shading_changed = _set_shade_chunk_marker(FilterNode, tile_shading.shade_chunk_checksum(shade_text)) or \
        shading_changed
    if previous_checksum == checksum and FilterNode.attrib.get('TileGainsSource') == source:
        return FilterNode if shading_changed else None

    # Attribute assignment (not .attrib[...]) marks the node changed, so the pipeline's save writes it.
    FilterNode.TileGainsSource = source
    FilterNode.TileGainsChecksum = checksum
    return FilterNode
