"""
Created on May 22, 2012

@author: Jamesan
"""
import collections
import contextlib
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED, ALL_COMPLETED, FIRST_EXCEPTION, as_completed
import glob
import io
import logging
import math
import os
import queue
import re
import shutil
import subprocess
import time
import multiprocessing
import numpy
import datetime
import concurrent.futures
import tempfile
import signal
import threading
import warnings
import os
from functools import partial
from dataclasses import dataclass

from numpy.typing import NDArray
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from collections.abc import Set as AbstractSet
from collections.abc import Callable, Iterator
from typing import Any, Iterable, NoReturn, Sequence, TypeVar, cast

from nornir_imageregistration.pillow_helpers import load_image_array

import nornir_shared.misc
import nornir_shared.images
import nornir_shared.plot
import nornir_shared.files

import nornir_imageregistration
from nornir_imageregistration import noise_crush, tile_shading
from nornir_imageregistration.files import mosaicfile
from nornir_imageregistration.transforms import *
from nornir_imageregistration.transforms.base import IDiscreteTransform, ITransformScaling
import nornir_buildmanager
from nornir_buildmanager.volumemanager import *
from nornir_buildmanager.exceptions import NornirUserException, UnreadableLinkedMetadataError
import nornir_buildmanager.templates
from nornir_buildmanager.volumemanager import fs_checks
from nornir_buildmanager.operations import histogram_cleanup
from nornir_buildmanager.operations import crushlevels
from nornir_buildmanager.operations import tilecheck
from nornir_buildmanager.validation import transforms, image
from nornir_shared.files import RemoveOutdatedFile, OutdatedFile, RemoveInvalidImageFile, ensure_directory, pin_directory_for_worker
from nornir_shared.histogram import Histogram
import nornir_shared.checksum

import nornir_buildmanager as nb
import nornir_imageregistration.spatial as spatial
import nornir_imageregistration.tileset as tiles
import nornir_pools
from nornir_imageregistration import tileset_functions

import nornir_imageregistration.tileset_functions
from nornir_shared import prettyoutput
from nornir_buildmanager.progress import report_iterate

HistogramTagStr = "HistogramData"

ContrastMinCutoffDefault = 0.1
ContrastMaxCutoffDefault = 0.5

DefaultImageExtension = '.png'

'''
The maximum size of a temporary image we should be comfortable allocating if 
all computer cores are allocating temporary images.
'''
estimated_max_temp_image_area = None


# Soft cap: assembling near-full-mosaic strips spikes RAM and rarely helps latency
# (RPC3 section 601: uncapped Estimate ≈ 2.5e9 px collapsed to one strip).
_MAX_TEMP_IMAGE_AREA_PIXELS = 512 * 1024 * 1024  # 512 megapixels

# Host-RAM budget per strip pixel in EstimateMaxTempImageArea. Throughput only: tiles do not depend on strip width.
_ESTIMATE_BYTES_PER_PIXEL = 2  # float16 per pixel
_ESTIMATE_IMAGES_PER_TILE = 2  # the assembled image and the distance image
# The raw tile, the assembled individual tile and the full composite image are in memory at once.
_ESTIMATE_COPIES_IN_MEMORY = 3
# Headroom on the estimate. PROVISIONAL: never measured; peak RSS per strip pixel on one large section would settle it.
_ESTIMATE_SAFETY_FACTOR = 2
# Area used when psutil is missing and available memory cannot be read: 1 Gpx.
_ESTIMATE_FALLBACK_AREA_PIXELS = 1 << 30


def _format_pixel_area_log(area_px: int | float) -> str:
    """Format a pixel-area limit for logs (px and Mpx, not memory MB)."""
    area = float(area_px)
    return f"{area:.0f} px ({area / float(1 << 20):.0f} Mpx)"


def EstimateMaxTempImageArea() -> int:
    global estimated_max_temp_image_area

    if estimated_max_temp_image_area is None:
        try:
            import psutil  # type: ignore[reportMissingModuleSource]
        except ImportError:
            prettyoutput.LogErr(
                "Could not import psutil to estimate available memory.  Set -MaxWorkingImageArea manually or run 'pip install psutil'")
            return _ESTIMATE_FALLBACK_AREA_PIXELS

        memory_data = psutil.virtual_memory()
        estimated_max_temp_image_area = int(memory_data.available / (
                _ESTIMATE_BYTES_PER_PIXEL * _ESTIMATE_IMAGES_PER_TILE * _ESTIMATE_COPIES_IN_MEMORY
                * _ESTIMATE_SAFETY_FACTOR))
        if estimated_max_temp_image_area > _MAX_TEMP_IMAGE_AREA_PIXELS:
            prettyoutput.Log(
                "Maximum temporary image area capped from {0} to {1} for strip assembly.".format(
                    _format_pixel_area_log(estimated_max_temp_image_area),
                    _format_pixel_area_log(_MAX_TEMP_IMAGE_AREA_PIXELS)))
            estimated_max_temp_image_area = _MAX_TEMP_IMAGE_AREA_PIXELS
        prettyoutput.Log(
            "Maximum per-core temporary image area: {0}.".format(
                _format_pixel_area_log(estimated_max_temp_image_area)))

    return estimated_max_temp_image_area


# The CuPy pool limit this process last set for tile assembly; a limit set by anything else is left alone.
_assembly_pool_limit: int | None = None

# Smallest CuPy pool limit a tile-assembly process gets. PROVISIONAL: one section measured (67 Mpx strip, 1.0 GiB); a
# second section of a different tile size would settle it.
# The share of free device memory can be tiny when other lanes
# peak as a section starts (StosBrute's 0.5 GiB floor applied): then no strip fits and the section fell back to NumPy
# at once with 0 tiles on the GPU. build2, RC3-v2 on 1.7.71: 6 of 8 fallbacks had a 0.5-0.8 GiB cap and failed
# allocating 7-34 MB with the pool at its limit. A strip of 67 Mpx holds about 1.0 GiB plus the decoded tiles it warps
# (section 11, 400 tiles; 134 Mpx held 2 GiB, and 8 lanes at a 3 GiB floor oversubscribed the 24 GB card). A 1.8 GiB cap
# ran 2,401 tiles at 134 Mpx before it ran out. At this floor a
# genuinely full card fails the allocation and the strip retries after waiting (5 + 30 + 120 s) for memory to free.
_ASSEMBLY_MIN_POOL_BYTES = 2 * 2 ** 30


def _assembly_pool_limit_bytes(share_bytes: int) -> int:
    """The CuPy pool limit for tile assembly: the share of free device memory, but not below the floor."""
    return max(int(share_bytes), _ASSEMBLY_MIN_POOL_BYTES)


def _cap_cupy_pool_for_assembly(Logger: logging.Logger) -> None:
    """Cap this process's CuPy pool at the device memory free now, before a section's level 001 is assembled.

    Each CuPy pool keeps its peak, so on a GPU shared by several AssembleTiles processes the first one to
    peak holds the memory the others need. With a limit, the pool returns its cached blocks before it would
    grow past what was free when the section started. The share is the one StosBrute GPU workers use for one
    worker: free memory less a reserve and one CUDA context. Recomputed for every section, after this
    process's own cache is returned, so a lane that finished elsewhere is counted.
    """
    global _assembly_pool_limit
    if not nornir_imageregistration.UsingCupy():
        return
    pool = nornir_imageregistration.cp.get_default_memory_pool()  # pyright: ignore[reportAttributeAccessIssue]
    current = int(pool.get_limit())
    if current != 0 and current != _assembly_pool_limit:
        return
    # Imported here: stos_brute_pairs imports stos_brute, which is slow to load.
    from nornir_buildmanager.operations.stos_brute_pairs import gpu_worker_pool_limit
    nornir_imageregistration.ReleaseCupyMemoryPools()
    limit = gpu_worker_pool_limit(1)
    if limit is None:
        return
    limit = _assembly_pool_limit_bytes(limit)
    pool.set_limit(size=limit)
    _assembly_pool_limit = int(pool.get_limit())
    Logger.info("CuPy pool for tile assembly capped at %.1f GiB (device memory free at the start of the section, "
                "at least %.1f GiB)", limit / 2 ** 30, _ASSEMBLY_MIN_POOL_BYTES / 2 ** 30)


T = TypeVar('T')


def missing_mosaic_tiles_message(mosaic_path: str, image_dir: str, filter_node: Any = None) -> str | None:
    """Why an assemble that failed may have failed for want of tiles: the mosaic's tiles with no image in *image_dir*.

    None when every tile the mosaic names is in the folder (or the mosaic cannot be read). Names the first ten missing
    files and, when the import recorded them (``TilesDropped`` on the filter), the tiles it left out, so a section
    imported short is found at its first assemble and not by reading a stack trace (RC3-v2 441 and 1321, 2026-12).
    """
    try:
        mosaic_file = mosaicfile.MosaicFile.Load(mosaic_path)
        named = sorted(mosaic_file.ImageToTransformString.keys())
        present = frozenset(os.listdir(image_dir))
    except (OSError, AttributeError, ValueError):
        return None
    missing = [name for name in named if name not in present]
    if not missing:
        return None
    shown = ', '.join(missing[:10]) + (f', and {len(missing) - 10} more' if len(missing) > 10 else '')
    from nornir_buildmanager.importers import shared as importers_shared  # not at the top: the importers load slowly
    recorded = '' if filter_node is None else filter_node.attrib.get(importers_shared.TILES_DROPPED_ATTRIB, '')
    reason = (f" The import left out {len(recorded.split(','))} tile(s) the idoc names ({recorded[:200]}); import the "
              "section again once its raw tiles are readable." if recorded else
              " Nothing records them as dropped by the import; check the tile folder.")
    return (f"{len(missing)} of {len(named)} tiles in {mosaic_path} have no image in {image_dir}: {shown}.{reason}")


@contextlib.contextmanager
def _numpy_backend() -> Iterator[None]:
    """Run the block on the NumPy backend, then restore the backend that was active."""
    previous = nornir_imageregistration.GetActiveComputationLib()
    nornir_imageregistration.SetActiveComputationLib(nornir_imageregistration.ComputationLib.numpy)
    try:
        yield
    finally:
        nornir_imageregistration.SetActiveComputationLib(previous)


def _run_with_numpy_fallback(work: Callable[[], T], what: str, Logger: logging.Logger) -> T:
    """Run *work*; if the GPU is out of memory, return this process's GPU cache and run it again on NumPy.

    For whole-image steps with no strip retry of their own (Assemble, CreateBlobFilter). Another pipeline on the
    same GPU can hold its memory for hours (RC3 srv-2f, 2026-12-11: 36 sections failed in Assemble and blob
    while RC2 TileGains, a Translate and RC1 pyramids shared the card). *work* must build its own inputs, so the
    retry loads them on NumPy.
    """
    try:
        return work()
    except Exception as e:
        if not (nornir_imageregistration.UsingCupy()
                and nornir_imageregistration.mosaic_tileset._is_gpu_out_of_memory(e)):
            raise
        Logger.warning("%s: GPU out of memory (%s); running it on NumPy", what, e)
    nornir_imageregistration.ReleaseCupyMemoryPools()
    with _numpy_backend():
        return work()


def _optimized_tiles_with_numpy_fallback(
        mosaic_tileset: nornir_imageregistration.mosaic_tileset.MosaicTileset,
        load_mosaic_tileset: Callable[[], nornir_imageregistration.mosaic_tileset.MosaicTileset],
        *, target_space_scale: float, tile_dims: NDArray, max_temp_image_area: int | None,
        section_label: str, Logger: logging.Logger) -> Iterator[tuple[int, int, NDArray]]:
    """Yield a section's optimized tiles; if the GPU stays out of memory, finish the section on NumPy.

    GenerateOptimizedTiles already retries a strip after returning cached GPU memory and waiting (about 2.5 min
    in all). Another pipeline on the same GPU can hold its memory far longer (RC1's masked StosBrute next to
    RC3's AssembleTiles on srv, 2026-11-21: 12.8 GB allocated, 403 MB more failed, and the whole batch stopped).
    Then this process's GPU cache is returned, the tileset is reloaded on NumPy, and the tiles not yet yielded
    are assembled there. Tiles already yielded are final and are not yielded again.
    """
    done: set[tuple[int, int]] = set()
    try:
        for iRow, iCol, tile_image in mosaic_tileset.GenerateOptimizedTiles(
                target_space_scale=target_space_scale, tile_dims=tile_dims,
                max_temp_image_area=max_temp_image_area):
            done.add((iRow, iCol))
            yield iRow, iCol, tile_image
        return
    except Exception as e:
        if not (nornir_imageregistration.UsingCupy()
                and nornir_imageregistration.mosaic_tileset._is_gpu_out_of_memory(e)):
            raise
        Logger.warning("Section %s: GPU still out of memory after the strip retries (%s); assembling the "
                       "section's remaining tiles on NumPy (%d done on the GPU)", section_label, e, len(done))
    for tile in mosaic_tileset.values():  # the caller still holds the tileset; drop its GPU images
        tile.ReleaseLoadedImage()
    nornir_imageregistration.ReleaseCupyMemoryPools()
    with _numpy_backend():
        for iRow, iCol, tile_image in load_mosaic_tileset().GenerateOptimizedTiles(
                target_space_scale=target_space_scale, tile_dims=tile_dims,
                max_temp_image_area=max_temp_image_area):
            if (iRow, iCol) in done:
                continue
            yield iRow, iCol, tile_image


def VerifyImages(tile_pyramid_node: TilePyramidNode, **kwargs) -> TilePyramidNode | None:
    """Eliminate any image files which cannot be parsed by Image Magick's identify command"""
    PyramidLevels = nornir_shared.misc.SortedListFromDelimited(kwargs.get('Levels', [1, 2, 4, 8, 16, 32, 64, 128, 256]))

    levels = tile_pyramid_node.Levels
    LNodeSaveList = []
    for LNode in levels:
        downsample = int(LNode.attrib.get('Downsample', 0) or 0)
        if downsample not in PyramidLevels:
            continue

        has_images, invalid_images = VerifyTiles(level_node=LNode)
        if len(invalid_images) > 0:
            LNodeSaveList.append(LNode)

    # Save the channelNode if a level node was changed
    if len(LNodeSaveList) > 0:
        return tile_pyramid_node

    return None


def VerifyTiles(level_node: LevelNode | None = None, **kwargs) -> tuple[bool, list[str]]:
    """
    Eliminate any image files which cannot be parsed by Image Magick's identify command.
    This function is going to do the work regardless of whether meta-data in the
    tile pyramid indicates it should and will update the level node with the results

    :return: A tuple indicating:
             1. bool - Does the level contains images?
             2. list - Which tiles were found to be invalid?
    :rtype: (bool, list)

    """
    logger = logging.getLogger(__name__ + '.VerifyTiles')

    if level_node is None:
        logger.info('No level node provided, skipping validation')
        return False, []

    input_pyramid_node = level_node.FindParent('TilePyramid')
    if input_pyramid_node is None:
        logger.info('No pyramid node provided, skipping validation')
        return False, []
    TileExt = input_pyramid_node.attrib.get('ImageFormatExt', '.png')

    TileImageDir = level_node.FullPath
    level_image_files = glob.glob(os.path.join(TileImageDir, '*' + TileExt))

    if len(level_image_files) == 0:
        level_node.TilesValidated = 0
        try:
            level_node.ValidationTime = datetime.datetime.fromtimestamp(
                os.stat(level_node.FullPath).st_mtime,
                datetime.UTC,
            )
        except FileNotFoundError:
            level_node.ValidationTime = None

        logger.info('No tiles found in level {0}'.format(level_node.FullPath))
        return False, []
    #
    #     if TilesValidated == len(LevelFiles):
    #         logger.warning('Tiles in level {0} already validated, but we had to check because # validated tiles is not equal to the expected number'.format(LevelNode.FullPath))
    #         return None

    InvalidTiles = nornir_shared.images.AreValidImages(level_image_files, TileImageDir)

    for InvalidTile in InvalidTiles:
        InvalidTilePath = os.path.join(TileImageDir, InvalidTile)
        try:
            prettyoutput.LogErr('*** Deleting invalid tile: ' + InvalidTilePath)
            logger.warning('*** Deleting invalid tile: ' + InvalidTilePath)
            os.remove(InvalidTilePath)
        except FileNotFoundError:  # It is OK if the file is missing, that was our goal
            pass

    if len(InvalidTiles) == 0:
        logger.info('Tiles all valid {0}'.format(level_node.FullPath))

    # We can't just save the directory modified time because it will change when the VolumeData.xml is saved

    level_node.ValidationTime = level_node.LastFileSystemModificationTime
    level_node.TilesValidated = len(level_image_files) - len(InvalidTiles)

    if level_node.ElementHasChangesToSave:
        level_node.Save()

    return True, InvalidTiles


def FilterIsPopulated(InputFilterNode: FilterNode, Downsample: int | float, MosaicFullPath: str, OutputFilterName: str) -> bool:
    """
    :return: True if the filter has all the tiles the mosaic file indicates it should have at the provided downsample level
    """
    channel_node = InputFilterNode.Parent  # type: ChannelNode # type: ignore
    input_pyramid_node = InputFilterNode.TilePyramid
    if input_pyramid_node is None:
        return False

    InputLevelNode = input_pyramid_node.GetLevel(Downsample)
    OutputFilterNode = channel_node.GetFilter(OutputFilterName)
    if OutputFilterNode is None:
        return False

    OutputPyramidNode = OutputFilterNode.find('TilePyramid')
    if OutputPyramidNode is None:
        return False

    mFile = mosaicfile.MosaicFile.Load(MosaicFullPath)
    if mFile is None:
        raise Exception("Unable to load mosaic file: %s" % MosaicFullPath)

    if OutputPyramidNode.NumberOfTiles < mFile.NumberOfImages:
        return False

    OutputLevelNode = OutputFilterNode.TilePyramid.GetLevel(Downsample)
    if OutputLevelNode is None:
        return False

    # No need to check if OutputLevelNode.FullPath exists, because glob will return
    # empty list if it does not
    # if not os.path.exists(OutputLevelNode.FullPath):
    #    return False

    # Find out if the number of predicted images matches the number of actual images
    ImageFiles = glob.iglob(OutputLevelNode.FullPath + os.sep + '*' + input_pyramid_node.ImageFormatExt)
    fileSystemImageFiles = frozenset(map(os.path.basename, ImageFiles))
    transformImageFiles = frozenset(mFile.ImageToTransformString.keys())

    missingTransformFiles = transformImageFiles - fileSystemImageFiles
    for i in missingTransformFiles:
        # Don't return false unless the input exists
        if os.path.exists(os.path.join(InputLevelNode.FullPath, i)):
            return False

    #    FileCountEqual = len(ImageFiles) == OutputPyramidNode.NumberOfTiles
    #    return   FileCountEqual
    return True


def Evaluate(Parameters, filter_node: FilterNode, OutputImageName: str | None = None, Level: int = 1,
             PreEvaluateSequenceArg=None,
             EvaluateSequenceArg=None, PostEvaluateSequenceArg=None, **kwargs):
    PyramidNode = filter_node.find('TilePyramid')
    assert (PyramidNode is not None)
    levelNode = PyramidNode.GetChildByAttrib('Level', 'Downsample', Level)
    assert (levelNode is not None)

    if PreEvaluateSequenceArg is None:
        PreEvaluateSequenceArg = ''

    if EvaluateSequenceArg is None:
        EvaluateSequenceArg = ''

    if OutputImageName is None:
        OutputImageName = EvaluateSequenceArg

    assert (OutputImageName is not None)

    FinalTargetPath = OutputImageName + PyramidNode.ImageFormatExt
    PreFinalTargetPath = 'Pre-' + OutputImageName + PyramidNode.ImageFormatExt

    PreFinalTargetFullPath = os.path.join(filter_node.FullPath, PreFinalTargetPath)

    OutputImageNode = filter_node.GetChildByAttrib('Image', 'Name', OutputImageName)
    if OutputImageNode is not None:
        cleaned, reason = OutputImageNode.CleanIfInvalid()
        if cleaned:
            OutputImageNode = None

    # Find out if the output image node exists already
    OutputImageNode = nornir_buildmanager.volumemanager.ImageNode.Create(Path=FinalTargetPath,
                                                                         attrib={'Name': OutputImageName})
    (ImageNodeCreated, OutputImageNode) = filter_node.UpdateOrAddChildByAttrib(OutputImageNode, 'Name')

    prettyoutput.CurseString('Stage', filter_node.Name + " ImageMagick -Evaluate-Sequence " + EvaluateSequenceArg)

    CmdTemplate = "convert %(Images)s %(PreEvaluateSequenceArg)s -evaluate-sequence %(EvaluateSequenceArg)s %(OutputFile)s"

    TileFullPath = os.path.join(levelNode.FullPath, '*' + PyramidNode.ImageFormatExt)

    Cmd = CmdTemplate % {'Images': TileFullPath,
                         'PreEvaluateSequenceArg': PreEvaluateSequenceArg,
                         'EvaluateSequenceArg': EvaluateSequenceArg,
                         'OutputFile': PreFinalTargetFullPath}

    prettyoutput.Log(Cmd)
    subprocess.call(Cmd + " && exit", shell=True)

    if PostEvaluateSequenceArg is not None:
        PostCmd = 'convert ' + PreFinalTargetFullPath + ' ' + PostEvaluateSequenceArg + ' ' + OutputImageNode.FullPath
        prettyoutput.Log(PostCmd)
        proc = subprocess.call(PostCmd + " && exit", shell=True)
        os.remove(PreFinalTargetFullPath)
    else:
        shutil.move(PreFinalTargetFullPath, OutputImageNode.FullPath)

    if ImageNodeCreated:
        return filter_node

    return None


def _imagemagick_gray_fraction(min_intensity: float | None, bits_per_pixel: int | None) -> float:
    """Map a pixel min to ImageMagick ``gray(fraction)`` in ``[0, 1]``.

    Uses ``1 << bpp`` as the denominator so 8-bit keeps the historical ``/256``
    scaling and 16-bit uses ``/65536``.
    """
    bpp = int(bits_per_pixel) if bits_per_pixel else 8
    if bpp < 1:
        bpp = 8
    return float((min_intensity or 0.0) / float(1 << bpp))


def _CreateMinCorrectionImage(image_node: ImageNode, OutputImageName: str, **kwargs) -> ImageNode:
    """Creates an image from the source image whose min pixel value is zero"""

    ParentNode = image_node.Parent
    assert ParentNode is not None
    OutputFile = OutputImageName + ".png"

    # Find out if the output image node exists already
    OutputImageNode = nornir_buildmanager.volumemanager.ImageNode.Create(Path=OutputFile,
                                                                         attrib={'Name': OutputImageName})
    (ImageNodeCreated, OutputImageNode) = ParentNode.UpdateOrAddChildByAttrib(OutputImageNode, 'Name')

    nornir_shared.files.RemoveOutdatedFile(image_node.FullPath, OutputImageNode.FullPath)

    if os.path.exists(OutputImageNode.FullPath):
        return OutputImageNode

    [Min, Mean, Max, StdDev] = nornir_shared.images.GetImageStats(image_node.FullPath)
    bits_per_pixel = getattr(ParentNode, 'BitsPerPixel', None)

    # Temp file with a uniform value set to the minimum pixel value of ImageNode
    OutputFileUniformFullPath = os.path.join(ParentNode.FullPath, 'UniformMinBackground_' + OutputFile)
    CreateBackgroundCmdTemplate = 'convert %(OperatorImage)s  +matte -background "gray(%(BackgroundIntensity)f)" -compose Dst -flatten %(OutputFile)s'
    CreateBackgroundCmd = CreateBackgroundCmdTemplate % {'OperatorImage': image_node.FullPath,
                                                         'BackgroundIntensity': _imagemagick_gray_fraction(
                                                             Min, bits_per_pixel),
                                                         'OutputFile': OutputFileUniformFullPath}
    prettyoutput.Log(CreateBackgroundCmd)
    subprocess.call(CreateBackgroundCmd + " && exit", shell=True)

    # Create the zerod image
    CmdBase = "convert %(OperatorImage)s %(InputFile)s %(InvertOperator)s -compose %(ComposeOperator)s -composite %(OutputFile)s"
    CreateZeroedImageCmd = CmdBase % {'OperatorImage': OutputFileUniformFullPath,
                                      'InputFile': image_node.FullPath,
                                      'InvertOperator': '',
                                      'ComposeOperator': 'minus_Dst',
                                      'OutputFile': OutputImageNode.FullPath}

    prettyoutput.Log(CreateZeroedImageCmd)
    subprocess.call(CreateZeroedImageCmd + " && exit", shell=True)

    return OutputImageNode


def CorrectTiles(Parameters, CorrectionType: str, filter_node: FilterNode, OutputFilterName: str,
                 **kwargs) -> XElementWrapper:
    """Create a corrected version of a filter by applying the operation/image to all tiles"""

    correctionType = None
    if CorrectionType.lower() == 'brightfield':
        correctionType = tiles.ShadeCorrectionTypes.BRIGHTFIELD
    elif CorrectionType.lower() == 'darkfield':
        correctionType = tiles.ShadeCorrectionTypes.DARKFIELD

    assert (filter_node is not None)
    InputPyramidNode = filter_node.find('TilePyramid')  # type: TilePyramidNode # type: ignore
    assert (InputPyramidNode is not None)

    InputLevelNode = InputPyramidNode.MaxResLevel
    assert (InputLevelNode is not None)

    FilterParent = filter_node.Parent
    assert FilterParent is not None

    SaveFilterParent = False

    # Find out if the output filter already exists
    [SaveFilterParent, OutputFilterNode] = FilterParent.UpdateOrAddChildByAttrib(
        nornir_buildmanager.volumemanager.FilterNode.Create(OutputFilterName, OutputFilterName))

    if SaveFilterParent:
        OutputFilterNode.BitsPerPixel = filter_node.BitsPerPixel

    # Check if the output node exists
    OutputPyramidNode = nornir_buildmanager.volumemanager.TilePyramidNode.Create(Type=InputPyramidNode.Type,
                                                                                 NumberOfTiles=InputPyramidNode.NumberOfTiles,
                                                                                 LevelFormat=InputPyramidNode.LevelFormat,
                                                                                 ImageFormatExt=InputPyramidNode.ImageFormatExt)

    [added, OutputPyramidNode] = OutputFilterNode.UpdateOrAddChildByAttrib(OutputPyramidNode, 'Path')

    OutputLevelNode = nornir_buildmanager.volumemanager.LevelNode.Create(Level=InputLevelNode.Downsample)
    [OutputLevelAdded, OutputLevelNode] = OutputPyramidNode.UpdateOrAddChildByAttrib(OutputLevelNode, 'Downsample')

    # Make sure the destination directory exists
    # correctionImage = None
    os.makedirs(OutputLevelNode.FullPath, exist_ok=True)

    OutputImageNode = nornir_buildmanager.volumemanager.ImageNode.Create(Path='Correction.png',
                                                                         attrib={'Name': 'ShadeCorrection'})
    (ImageNodeCreated, OutputImageNode) = filter_node.UpdateOrAddChildByAttrib(OutputImageNode, 'Name')

    InputTiles = glob.glob(os.path.join(InputLevelNode.FullPath, '*' + InputPyramidNode.ImageFormatExt))

    if not os.path.exists(OutputImageNode.FullPath):
        correctionImage = tiles.CalculateShadeImage(InputTiles, correction_type=correctionType)
        nornir_imageregistration.SaveImage(OutputImageNode.FullPath, correctionImage, bpp=OutputFilterNode.BitsPerPixel)  # type: ignore[arg-type]
    else:
        correctionImage = nornir_imageregistration.LoadImage(OutputImageNode.FullPath)

    tiles.ShadeCorrect(InputTiles, correctionImage, OutputLevelNode.FullPath, correction_type=correctionType,
                       bpp=OutputFilterNode.BitsPerPixel)
    if SaveFilterParent:
        return FilterParent

    return filter_node


def _tile_task_max_in_flight(pool) -> int:
    """Queue depth for per-tile work on *pool*, sized to the pool rather than the machine.

    Queueing deeper than the pool can run buys nothing, so this follows the same shape as
    the MRC histogram and tile-composition windows.
    """
    return max(1, getattr(pool, 'max_workers', None) or (os.cpu_count() or 1))


def _CorrectTilesDeprecated(Parameters, filter_node=None, image_node=None, OutputFilterName=None, InvertSource=False,
                            ComposeOperator=None, **kwargs):
    """Create a corrected version of a filter by applying the operation/image to all tiles"""

    assert (filter_node is not None)
    InputPyramidNode = filter_node.find('TilePyramid')
    assert (InputPyramidNode is not None)

    InputLevelNode = InputPyramidNode.MaxResLevel
    assert (InputLevelNode is not None)

    assert (image_node is not None)
    assert (OutputFilterName is not None)

    if ComposeOperator is None:
        ComposeOperator = 'minus'

    InvertOperator = ''
    if InvertSource is not None:
        InvertOperator = '-negate'

    FilterParent = filter_node.Parent
    assert FilterParent is not None

    SaveFilterParent = False

    # Find out if the output filter already exists
    [SaveFilterParent, OutputFilterNode] = FilterParent.UpdateOrAddChildByAttrib(
        nornir_buildmanager.volumemanager.FilterNode.Create(OutputFilterName, OutputFilterName))
    OutputFilterNode.BitsPerPixel = filter_node.BitsPerPixel

    # Check if the output node exists
    OutputPyramidNode = nornir_buildmanager.volumemanager.TilePyramidNode.Create(Type=InputPyramidNode.Type,
                                                                                 NumberOfTiles=InputPyramidNode.NumberOfTiles,
                                                                                 LevelFormat=InputPyramidNode.LevelFormat,
                                                                                 ImageFormatExt=InputPyramidNode.ImageFormatExt)

    [added, OutputPyramidNode] = OutputFilterNode.UpdateOrAddChildByAttrib(OutputPyramidNode, 'Path')

    OutputLevelNode = nornir_buildmanager.volumemanager.LevelNode.Create(Level=InputLevelNode.Downsample)
    [OutputLevelAdded, OutputLevelNode] = OutputPyramidNode.UpdateOrAddChildByAttrib(OutputLevelNode, 'Downsample')

    # Make sure the destination directory exists
    os.makedirs(OutputLevelNode.FullPath, exist_ok=True)

    CmdTemplate = "convert %(OperatorImage)s %(InputFile)s %(InvertOperator)s -compose %(ComposeOperator)s -composite %(OutputFile)s"

    InputTiles = glob.glob(os.path.join(InputLevelNode.FullPath, '*' + InputPyramidNode.ImageFormatExt))

    ZeroedImageNode = _CreateMinCorrectionImage(image_node, 'Zeroed' + image_node.Name)

    pool = nornir_pools.GetGlobalProcessPool()

    def tiles_needing_correction():
        """Yield tiles whose output is missing, so the window only counts real work."""
        for InputTileFullPath in InputTiles:
            inputTile = os.path.basename(InputTileFullPath)
            OutputTileFullPath = os.path.join(OutputLevelNode.FullPath, inputTile)

            RemoveOutdatedFile(InputTileFullPath, OutputTileFullPath)

            if os.path.exists(OutputTileFullPath):
                continue

            yield inputTile, OutputTileFullPath, InputTileFullPath

    def submit_correction(tile):
        inputTile, OutputTileFullPath, InputTileFullPath = tile
        Cmd = CmdTemplate % {'OperatorImage': ZeroedImageNode.FullPath,
                             'InputFile': InputTileFullPath,
                             'InvertOperator': InvertOperator,
                             'ComposeOperator': ComposeOperator,
                             'OutputFile': OutputTileFullPath}
        prettyoutput.Log(Cmd)
        return pool.add_process(inputTile, Cmd + " && exit", shell=True)

    # Same unbounded-queue shape as InvertFilter, but each task is a `convert` subprocess.
    # (#149)
    for t in nornir_pools.submit_bounded(submit_correction, tiles_needing_correction(),
                                         max_in_flight=_tile_task_max_in_flight(pool)):
        t.wait()

    pool.wait_completion()

    if SaveFilterParent:
        return FilterParent

    return filter_node


def TranslateToZeroOrigin(channel_node: ChannelNode, transform_node: TransformNode, OutputTransform: str,
                          Logger: logging.Logger, **kwargs) -> ChannelNode | None:
    """ @ChannelNode  """

    outputFilename = OutputTransform + ".mosaic"
    outputFileFullPath = os.path.join(os.path.dirname(transform_node.FullPath), outputFilename)

    assert transform_node.Parent is not None
    OutputTransformNode = transform_node.Parent.GetChildByAttrib('Transform', 'Path', outputFilename)
    if OutputTransformNode is None or not OutputTransformNode.CleanIfInputTransformMismatched(transform_node):
        return None

    if os.path.exists(outputFileFullPath) and (OutputTransformNode is not None):
        return None

    prettyoutput.Log("Moving origin to 0,0 - " + transform_node.FullPath)

    mosaic = mosaicfile.MosaicFile.Load(transform_node.FullPath)

    # Find the min,max values from all the transforms
    minX = float('Inf')
    minY = float('Inf')
    maxX = -float('Inf')
    maxY = -float('Inf')

    Transforms = {}
    for imagename, transform in list(mosaic.ImageToTransformString.items()):
        MosaicToSectionTransform = factory.LoadTransform(transform)
        Transforms[imagename] = MosaicToSectionTransform
        assert isinstance(MosaicToSectionTransform, IDiscreteTransform)
        bbox = MosaicToSectionTransform.FixedBoundingBox.ToArray()

        minX = min(minX, bbox[spatial.iRect.MinX])
        minY = min(minY, bbox[spatial.iRect.MinY])
        maxX = max(maxX, bbox[spatial.iRect.MaxX])
        maxY = max(maxY, bbox[spatial.iRect.MaxY])

    if OutputTransformNode is None:
        # OutputTransformNode = copy.deepcopy(TransformNode)
        OutputTransformNode = transform_node.Copy()
        OutputTransformNode.Path = outputFilename
        OutputTransformNode.Name = OutputTransform
        OutputTransformNode.InputTransform = transform_node.Name
        [SaveRequired, OutputTransformNode] = transform_node.Parent.UpdateOrAddChildByAttrib(OutputTransformNode,
                                                                                             'Path')
    else:
        OutputTransformNode.Path = outputFilename
        OutputTransformNode.Name = OutputTransform
        OutputTransformNode.InputTransform = transform_node.Name

    OutputTransformNode.InputTransformChecksum = transform_node.Checksum

    Logger.info("Translating mosaic: " + str(minX) + ", " + str(minY) + "\t\t" + transform_node.FullPath)

    # Adjust all the control points such that the origin is at 0,0
    for imagename in list(Transforms.keys()):
        transform = Transforms[imagename]
        transform.TranslateFixed((-minY, -minX))
        mosaic.ImageToTransformString[imagename] = factory.TransformToIRToolsString(transform)

    mosaic.Save(OutputTransformNode.FullPath)
    # This is a minor optimization to save the trouble of reloading the transform
    # from disk... I left it but it could be replaced by ResetChecksum.
    OutputTransformNode.attrib['Checksum'] = mosaic.Checksum
    OutputTransformNode._AttributesChanged = True

    return channel_node


def CutoffValuesForHistogram(HistogramElement: HistogramNode, MinCutoffPercent: float, MaxCutoffPercent: float,
                             Gamma: float | None, Bpp: int = 8):
    """Returns the (Min, Max, Gamma) values for a histogram.  If an AutoLevelHint node is available those values are used.

    :param HistogramElement HistogramElement: Histogram data node
    :param float MinCutoffPercent: Percent of low intensity pixels to remove
    :param float MaxCutoffPercent: Percent of high intensity pixels to remove
    :param float Gamma: Desired Gamma value
    :param int Bpp: Bits per pixel
    :return: (Min, Max, Gamma) Contrast values based on passed values and user overrides in HistogramElement
    :rtype: tuple
    """

    AutoLevelDataNode = HistogramElement.GetOrCreateAutoLevelHint()
    MinIntensityCutoff = AutoLevelDataNode.UserRequestedMinIntensityCutoff
    MaxIntensityCutoff = AutoLevelDataNode.UserRequestedMaxIntensityCutoff
    UserRequestedGamma = AutoLevelDataNode.UserRequestedGamma

    if UserRequestedGamma is not None:
        Gamma = UserRequestedGamma

    if isinstance(Gamma, str):
        if Gamma == 'None':
            Gamma = None

    if Gamma is not None:
        try:
            Gamma = float(Gamma)
        except (TypeError, ValueError):
            prettyoutput.LogErr("Invalid gamma value passed to AutoLevel function: " + str(Gamma))
            Gamma = None

    # Calculate min or max pixel values if they are needed
    # The bummer here is we always load the histogram file to check that the filter levels are correct
    if MinIntensityCutoff is None or MaxIntensityCutoff is None or Gamma is None:

        # Check if we've already created the filter before loading files.  It saves a lot of time
        histogram = Histogram.Load(HistogramElement.DataFullPath)

        if histogram is None:
            prettyoutput.LogErr(
                "*** No histogram data found to create filter with: " + HistogramElement.DataFullPath + "***")
            raise Exception(
                "*** No histogram data found to create filter with: " + HistogramElement.DataFullPath + "***")

        if MinIntensityCutoff is None or MaxIntensityCutoff is None:
            [CalculatedMinCutoff, CalculatedMaxCutoff] = histogram.AutoLevel(MinCutoffPercent, MaxCutoffPercent)

            if MinIntensityCutoff is None:
                MinIntensityCutoff = int(math.floor(CalculatedMinCutoff))
            if MaxIntensityCutoff is None:
                MaxIntensityCutoff = int(math.ceil(CalculatedMaxCutoff))

        if MinIntensityCutoff > MaxIntensityCutoff:
            raise nb.NornirUserException(
                "%g > %g Max intensity is less than min intensity for histogram correction. %s" % (
                    MinIntensityCutoff, MaxIntensityCutoff, HistogramElement.DataFullPath))

        if Gamma is None:
            # We look for the largest peak that is not at either extrema
            # peakVal = histogram.PeakValue(MinIntensityCutoff + 1, MaxIntensityCutoff - 1)
            peakVal = histogram.Mean(MinIntensityCutoff + 1, MaxIntensityCutoff - 1)
            if peakVal is None:
                Gamma = 1.0
            else:
                Gamma = histogram.GammaAtValue(peakVal, minVal=MinIntensityCutoff, maxVal=MaxIntensityCutoff)

    return MinIntensityCutoff, MaxIntensityCutoff, Gamma


def _ClearInvalidHistogramElements(filterObj: FilterNode, transform_node: TransformNode, checksum: str) -> tuple[bool, HistogramNode | None]:
    """I believe this is complicated due to legacy.  In the past multiple
       histogram nodes would accumulate.  This function deletes the excess nodes
       and returns the valid one."""
    histogram_element = None
    histogram_element_removed = False
    check_type = 'Thr' in transform_node.Type  # If a threshold value is encoded in the transform type, ensure it matches
    selected_histogram = None
    for histogram_element in filterObj.findall(
            "Histogram[@InputTransformChecksum='" + checksum + "']"):
        if histogram_element is None:
            raise NornirUserException(
                "Missing input histogram in %s.  Did you run the histogram pipeline?" % filterObj.FullPath)
        cleaned, reason = histogram_element.CleanIfInvalid()
        # Check that the type matches in input transform node type so we don't use the wrong histogram
        if cleaned or (check_type and histogram_element.Type != transform_node.Type):
            histogram_element = None
            histogram_element_removed = histogram_element_removed or cleaned
            continue
        elif check_type and histogram_element.Type == transform_node.Type:
            selected_histogram = histogram_element
        elif selected_histogram is None:
            selected_histogram = histogram_element

        # We continune the loop even if we find a match to ensure extra histogram nodes are removed if found

    return histogram_element_removed, cast(HistogramNode | None, selected_histogram)


def AutolevelTiles(Parameters, InputFilter: FilterNode, transform_node: TransformNode, Downsample: float = 1,
                   OutputFilterName: str | None = None, **kwargs):
    """Create a new filter using the histogram of the input filter (crushed filters are read as their stored codes)."""

    [added_level, InputLevelNode] = InputFilter.TilePyramid.GetOrCreateLevel(Downsample)
    assert InputLevelNode is not None, "InputLevelNode must exist for AutolevelTiles"
    InputTransformNode = transform_node
    InputPyramidNode = InputFilter.TilePyramid

    channel_node = cast(ChannelNode, InputFilter.Parent)

    if OutputFilterName is None:
        OutputFilterName = 'Leveled'

    (HistogramElementRemoved, HistogramElement) = _ClearInvalidHistogramElements(InputFilter,
                                                                                 transform_node,
                                                                                 InputTransformNode.Checksum)
    if HistogramElementRemoved:
        (yield InputFilter)

    if HistogramElement is None:
        raise nb.NornirUserException("No histograms available for auto-leveling of section: %s" % InputFilter.FullPath)

    MinCutoffPercent = float(Parameters.get('MinCutoff', ContrastMinCutoffDefault)) / 100.0
    MaxCutoffPercent = float(Parameters.get('MaxCutoff', ContrastMaxCutoffDefault)) / 100.0
    Gamma = Parameters.get('Gamma', None)
    OutputBpp = kwargs.get(
        'OutputBpp')  # None is passed if the user does not specify a value, a default value will never be read

    InputBpp = ContrastStageBpp(InputFilter)
    if OutputBpp is None:
        OutputBpp = InputBpp

    (MinIntensityCutoff, MaxIntensityCutoff, Gamma) = CutoffValuesForHistogram(HistogramElement, MinCutoffPercent,
                                                                               MaxCutoffPercent, Gamma,
                                                                               Bpp=InputBpp or 8)

    # If the output filter already exists, find out if the user has specified the min and max pixel values explicitely.
    (saveFilter, OutputFilterNode) = channel_node.GetOrCreateFilter(OutputFilterName)
    if saveFilter:
        OutputFilterNode.BitsPerPixel = OutputBpp
        yield channel_node

    EntireTilePyramidNeedsBuilding = OutputFilterNode is None

    if OutputFilterNode is not None:

        FilterPopulated = FilterIsPopulated(InputFilter, InputLevelNode.Downsample, InputTransformNode.FullPath,
                                            OutputFilterName)
        # Check that the existing filter is valid
        if OutputFilterNode.Locked and FilterPopulated:
            prettyoutput.Log("Skipping contrast on existing locked filter %s" % OutputFilterNode.FullPath)
            return

        (yield GenerateHistogramImage(HistogramElement, MinIntensityCutoff, MaxIntensityCutoff, Gamma=Gamma,
                                      Async=True))

        if channel_node.RemoveFilterOnContrastMismatch(OutputFilterName, MinIntensityCutoff, MaxIntensityCutoff,
                                                       Gamma) or \
                channel_node.RemoveFilterOnBppMismatch(OutputFilterName, OutputBpp):

            EntireTilePyramidNeedsBuilding = True
            (yield channel_node.Parent)

            (added_filter, OutputFilterNode) = channel_node.GetOrCreateFilter(OutputFilterName)
            OutputFilterNode.SetContrastValues(MinIntensityCutoff, MaxIntensityCutoff, Gamma)
            OutputFilterNode.BitsPerPixel = OutputBpp
            (yield channel_node)
        elif FilterPopulated:
            # Ensure that the filter is populated with current images
            if nornir_buildmanager.operations.filter.RemoveTilePyramidIfOutdated(InputFilter, OutputFilterNode):
                EntireTilePyramidNeedsBuilding = True
                (yield OutputFilterNode)
            else:
                return
    else:
        (yield GenerateHistogramImage(HistogramElement, MinIntensityCutoff, MaxIntensityCutoff, Gamma=Gamma,
                                      Async=True))

    # Contrast is written onto OutputFilterNode below via SetContrastValues;
    # HistogramChecksum also gates rebuilds when the histogram changes.

    (filter_created, OutputFilterNode) = channel_node.GetOrCreateFilter(OutputFilterName)
    os.makedirs(OutputFilterNode.FullPath, exist_ok=True)

    OutputFilterNode.BitsPerPixel = OutputBpp
    OutputFilterNode.HistogramChecksum = str(HistogramElement.Checksum)
    OutputFilterNode.SetContrastValues(MinIntensityCutoff, MaxIntensityCutoff, Gamma)

    Input = mosaicfile.MosaicFile.Load(InputTransformNode.FullPath)
    ImageFiles = sorted(Input.ImageToTransformString.keys())

    InputImagePath = InputLevelNode.FullPath

    OutputPyramidNode = nornir_buildmanager.volumemanager.TilePyramidNode.Create(
        NumberOfTiles=InputPyramidNode.NumberOfTiles,
        LevelFormat=InputPyramidNode.LevelFormat,
        ImageFormatExt=InputPyramidNode.ImageFormatExt)
    [pyramid_created, OutputPyramidNode] = OutputFilterNode.UpdateOrAddChildByAttrib(OutputPyramidNode, 'Path')

    OutputLevelNode = nornir_buildmanager.volumemanager.LevelNode.Create(Level=InputLevelNode.Downsample)
    [level_created, OutputLevelNode] = OutputPyramidNode.UpdateOrAddChildByAttrib(OutputLevelNode, 'Downsample')

    OutputImageDir = OutputLevelNode.FullPath

    TilesToBuild = list()

    # Make sure output isn't outdated.

    try:
        # Try to create the output directory.  If we succeed we need to rebuild the entire pyramid. 
        # If the path does exist make sure it is a directory 
        os.makedirs(OutputImageDir, exist_ok=True)
        EntireTilePyramidNeedsBuilding = True
    except (OSError, FileExistsError):
        if not os.path.isdir(OutputImageDir):
            raise

    for tile in ImageFiles:
        InputTile = os.path.join(InputImagePath, tile)
        if EntireTilePyramidNeedsBuilding:
            TilesToBuild.append(InputTile)
            continue
        else:
            PredictedOutput = os.path.join(OutputImageDir, os.path.basename(tile))
            RemoveOutdatedFile(InputTile, PredictedOutput)
            if not os.path.exists(PredictedOutput):
                TilesToBuild.append(InputTile)

    # Pool = None
    # if len(TilesToBuild) > 0:
    #    Pool = nornir_pools.GetGlobalClusterPool()

    MinIntensityCutoff16bpp = MinIntensityCutoff
    MaxIntensityCutoff16bpp = MaxIntensityCutoff

    # In case the user swaps min/max cutoffs swap these values if needed
    if MaxIntensityCutoff16bpp < MinIntensityCutoff16bpp:
        temp = MaxIntensityCutoff16bpp
        MaxIntensityCutoff16bpp = MinIntensityCutoff16bpp
        MinIntensityCutoff16bpp = temp

    SampleCmdPrinted = False
    TilesToConvert = {}
    for imageFile in TilesToBuild:
        InputImageFullPath = os.path.join(InputLevelNode.FullPath, imageFile)
        ImageSaveFilename = os.path.join(OutputImageDir, os.path.basename(imageFile))

        TilesToConvert[InputImageFullPath] = ImageSaveFilename

    nornir_imageregistration.ConvertImagesInDictGpu(TilesToConvert,
                                                 MinMax=(MinIntensityCutoff16bpp, MaxIntensityCutoff16bpp),
                                                 Gamma=Gamma,
                                                 InputBpp=InputBpp,
                                                 OutputBpp=OutputBpp)
    #
    # #         cmd = 'convert \"' + InputImageFullPath + '\" ' + \
    # #                '-level ' + str(MinIntensityCutoff16bpp) + \
    # #                ',' + str(MaxIntensityCutoff16bpp) + \
    # #                ' -gamma ' + str(Gamma) + \
    # #                ' -colorspace Gray -depth 8 -type optimize ' + \
    # #                ' \"' + ImageSaveFilename + '\"'
    #
    #         cmd_template = 'magick convert %(InputFile)s -level %(min)d,%(max)d -gamma %(gamma)f -colorspace Gray -depth 8 -type optimize %(OutputFile)s'
    #         cmd = cmd_template % {'InputFile': InputImageFullPath,
    #                               'min': MinIntensityCutoff16bpp,
    #                               'max': MaxIntensityCutoff16bpp,
    #                               'gamma': Gamma,
    #                               'OutputFile': ImageSaveFilename};
    #
    #         if not SampleCmdPrinted:
    #             SampleCmdPrinted = True
    #             prettyoutput.CurseString('Cmd', cmd)
    #         Pool.add_process('AutoLevel: ' + cmd, cmd)
    #
    #     if not Pool is None:
    #         Pool.wait_completion()

    OutputPyramidNode.NumberOfTiles = len(ImageFiles)

    # Save the channel node so the new filter is recorded
    (yield channel_node)


def _recount_existing_tiles(pyramid_node, output_tile_paths, exists=os.path.exists) -> None:
    """Set ``NumberOfTiles`` to how many output paths currently exist.

    A get-or-create invert re-run must replace the previous count, not accumulate
    with ``+= 1`` (#145).
    """
    pyramid_node.NumberOfTiles = sum(1 for path in output_tile_paths if exists(path))


def InvertFilter(Parameters: dict, InputFilterNode: FilterNode, OutputFilterName: str, **kwargs):
    """Create a new filter by inverting the input filter
       @ChannelNode"""

    # Find out if the output filter already exists
    assert InputFilterNode.Parent is not None
    [addedOutputFilter, OutputFilterNode] = InputFilterNode.Parent.GetOrCreateFilter(OutputFilterName)
    OutputFilterNode.BitsPerPixel = InputFilterNode.BitsPerPixel
    InputPyramidNode = InputFilterNode.TilePyramid
    InputLevelNode = InputPyramidNode.MaxResLevel

    # Use the highest resolution of the input pyramid as our downsample level
    Downsample = InputLevelNode.Downsample

    if addedOutputFilter:
        yield InputFilterNode.Parent

    [addedOutputTilePyramid, OutputPyramidNode] = OutputFilterNode.GetOrCreateTilePyramid()
    if addedOutputTilePyramid:
        OutputPyramidNode.Type = InputPyramidNode.Type
        OutputPyramidNode.NumberOfTiles = 0
        OutputPyramidNode.LevelFormat = InputPyramidNode.LevelFormat
        OutputPyramidNode.ImageFormatExt = InputPyramidNode.ImageFormatExt
        yield OutputFilterNode

    [addedLevel, OutputLevelNode] = OutputPyramidNode.GetOrCreateLevel(1, False)
    if addedLevel:
        yield OutputPyramidNode

    # Make sure the destination directory exists 
    os.makedirs(OutputLevelNode.FullPath, exist_ok=True)

    InputTiles = glob.glob(os.path.join(InputLevelNode.FullPath, '*' + InputPyramidNode.ImageFormatExt))
    OutputLevelFullPath = OutputLevelNode.FullPath

    pool = nornir_pools.GetGlobalThreadPool()

    def submit_invert(InputTileFullPath: str):
        Basename = os.path.basename(InputTileFullPath)
        OutputTileFullPath = os.path.join(OutputLevelFullPath, Basename)
        return pool.add_task("Invert {0}".format(InputTileFullPath),
                             nornir_shared.images.InvertImage, InputTileFullPath,
                             OutputTileFullPath)

    # A level's worth of tiles used to be queued before the first wait, holding one task
    # per tile as well as that much pool queue depth. The window bounds both. (#149)
    tilesConverted = len(InputTiles) > 0
    for t in nornir_pools.submit_bounded(submit_invert, InputTiles,
                                         max_in_flight=_tile_task_max_in_flight(pool)):
        try:
            t.wait()
        except OSError as e:
            prettyoutput.LogErr("Unable to invert {0}\n{1}".format(t.name, e))

    if tilesConverted:
        output_paths = [
            os.path.join(OutputLevelFullPath, os.path.basename(p))
            for p in InputTiles
        ]
        _recount_existing_tiles(OutputPyramidNode, output_paths)
        yield InputFilterNode.Parent

    return


def IsCrushedFilter(filter_node) -> bool:
    """True when the filter holds noise-crushed codes (it carries the Crush* attributes, e.g. ``CrushVersion``)."""
    return filter_node is not None and noise_crush.CrushParams.from_attributes(filter_node.attrib) is not None


def ContrastStageBpp(filter_node) -> int | None:
    """Bits per pixel of the tile images a contrast stage reads from *filter_node*.

    A crushed filter's ``BitsPerPixel`` is the width of its noise-step codes (e.g. 6), but the PNGs store them as
    8-bit (or 16-bit when the codes need more), so histograms and conversions must use the stored depth.  The cutoffs
    are then in code units, and Leveled is written as ordinary 8-bit pixels for registration.
    """
    params = noise_crush.CrushParams.from_attributes(filter_node.attrib)
    if params is None:
        return None if filter_node.BitsPerPixel is None else int(filter_node.BitsPerPixel)
    return 8 if params.bits <= 8 else 16


#: Image attribute holding the filesize checksum of the assembled crushed image a leveled image was made from.
#: Not ``InputImageChecksum``: BuildImagePyramid reads that as "shrunk from the next finer level".
LeveledSourceChecksumAttrib = 'SourceImageChecksum'


def display_range_lut(display_range: tuple[float, float], max_code: int) -> NDArray:
    """8-bit lookup table mapping codes 0..max_code linearly from ``display_range`` (min, max) to 0..255."""
    (low, high) = display_range
    codes = numpy.arange(max_code + 1, dtype=numpy.float64)
    scaled = (codes - low) * (255.0 / max(high - low, 1e-6))
    return numpy.clip(numpy.round(scaled), 0, 255).astype(numpy.uint8)


#: Image attribute holding the display range (min,max) a leveled image was mapped with.
LeveledDisplayRangeAttrib = 'SourceDisplayRange'


def _display_range_text(display_range: tuple[float, float]) -> str:
    return '%g,%g' % display_range


def PrepareAssembledContrastFilter(InputFilter: FilterNode, OutputFilterName: str, **kwargs):
    """Create or update the output filter AdjustAssembledContrast writes for a crushed filter.

    The output (normally Leveled) gets 8-bit depth, the input's display range (``CrushDisplayMin/Max``) as its
    contrast, its mask name and the input ImageSet's transform attributes. AutolevelAssembledImage then writes one
    level at a time. A filter that is not crushed or has no display range is skipped.
    """
    params = noise_crush.CrushParams.from_attributes(InputFilter.attrib)
    display_range = InputFilter.CrushDisplayRange
    if params is None or display_range is None:
        prettyoutput.LogErr(
            f"AdjustAssembledContrast: skipping {InputFilter.FullPath}; it needs a crushed filter with a display "
            f"range (CrushDisplayMin/Max)")
        return

    channel_node = cast(ChannelNode, InputFilter.Parent)
    (added_filter, OutputFilterNode) = channel_node.GetOrCreateFilter(OutputFilterName)
    if added_filter:
        yield channel_node

    OutputFilterNode.BitsPerPixel = 8
    OutputFilterNode.SetContrastValues(display_range[0], display_range[1], 1.0)
    if InputFilter.MaskName is not None:
        OutputFilterNode.MaskName = InputFilter.MaskName

    input_set = InputFilter.Imageset
    output_set = OutputFilterNode.Imageset
    for name in ('InputTransform', 'InputTransformChecksum', 'InputTransformType', 'InputTransformCropBox'):
        value = input_set.attrib.get(name)
        if value is None:
            output_set.attrib.pop(name, None)
        else:
            output_set.attrib[name] = value

    yield OutputFilterNode


def AutolevelAssembledImage(level_node: LevelNode, OutputFilterName: str, Logger: logging.Logger | None = None,
                            **kwargs):
    """Write one level of the output filter from the same level of a crushed filter's assembled images.

    The codes are mapped linearly from the input filter's ``CrushDisplayMin/Max`` to 8 bits, so the registration
    stages that read Leveled images work on crushed sections; the output has no tile pyramid. The image is rewritten
    only when its assembled source or the display range changed. The pipeline chooses the levels
    (AdjustAssembledContrast ``-Downsample``) and runs PrepareAssembledContrastFilter first; without the output
    filter it made, the level is skipped.
    """
    if Logger is None:
        Logger = logging.getLogger(__name__ + '.AutolevelAssembledImage')

    InputFilter = cast(FilterNode, level_node.FindParent('Filter'))
    params = noise_crush.CrushParams.from_attributes(InputFilter.attrib)
    display_range = InputFilter.CrushDisplayRange
    channel_node = cast(ChannelNode, InputFilter.Parent)
    OutputFilterNode = channel_node.GetFilter(OutputFilterName)
    if params is None or display_range is None or OutputFilterNode is None:
        return None

    downsample = float(level_node.Downsample)
    input_image = InputFilter.Imageset.GetImage(downsample)
    if input_image is None:
        return None

    source_checksum = nornir_shared.checksum.FilesizeChecksum(input_image.FullPath)
    range_text = _display_range_text(display_range)
    output_set = OutputFilterNode.Imageset
    output_image = output_set.GetImage(downsample)
    if (output_image is not None and os.path.exists(output_image.FullPath)
            and output_image.attrib.get(LeveledSourceChecksumAttrib) == source_checksum
            and output_image.attrib.get(LeveledDisplayRangeAttrib) == range_text):
        return None

    output_image = output_set.GetOrCreateImage(downsample, OutputFilterNode.DefaultImageName(DefaultImageExtension),
                                               GenerateData=False)
    os.makedirs(os.path.dirname(output_image.FullPath), exist_ok=True)
    temp_path = output_image.FullPath + '.tmp.png'
    with Image.open(input_image.FullPath) as im:
        chunk_text = getattr(im, 'text', {}).get(noise_crush.PNG_TEXT_KEY)
        codes = numpy.asarray(im)
    # The display range is in level-1 codes; a coarser level holds its own quantization (crushlevels).
    image_params = noise_crush.CrushParams.from_json(chunk_text) if chunk_text else params
    level_range = display_range if image_params.same_quantization(params) else \
        tuple(float(v) for v in noise_crush.convert_codes(display_range, params, image_params))
    lut = display_range_lut(cast(tuple[float, float], level_range), image_params.max_code)
    leveled = lut[numpy.minimum(codes, image_params.max_code)]
    del codes
    with Image.fromarray(leveled) as out_im:
        out_im.save(temp_path, format='PNG')
    del leveled
    os.replace(temp_path, output_image.FullPath)

    output_image.attrib[LeveledSourceChecksumAttrib] = source_checksum
    output_image.attrib[LeveledDisplayRangeAttrib] = range_text
    output_image.attrib['Checksum'] = nornir_shared.checksum.FilesizeChecksum(output_image.FullPath)
    output_image.AttributesChanged = True
    Logger.info("Leveled %s from %s", output_image.FullPath, input_image.FullPath)
    return OutputFilterNode


def HistogramFilter(Parameters: dict, filter_node: FilterNode, Downsample: int, transform_node: TransformNode,
                    **kwargs):
    """Construct the intensity histogram for a filter.

    When no input tile can be read, publish an MQTT error and return so the
    pipeline continues with the next element. A crushed filter's histogram is of its stored codes.
    """
    NodeToSave = None

    [added_level, level_node] = filter_node.TilePyramid.GetOrCreateLevel(Downsample)
    assert level_node is not None

    if transform_node is None:
        prettyoutput.LogErr("Missing TransformNode attribute on PruneTiles")
        return

    InputMosaicFullPath = transform_node.FullPath

    MangledName = nornir_shared.misc.GenNameFromDict(Parameters) + transform_node.Type
    HistogramBaseName = "Histogram" + MangledName
    OutputHistogramXmlFilename = HistogramBaseName + ".xml"

    HistogramElement = nornir_buildmanager.volumemanager.HistogramNode.Create(transform_node, Type=MangledName,
                                                                              attrib=Parameters)
    [HistogramElementCreated, HistogramElement] = filter_node.UpdateOrAddChildByAttrib(HistogramElement, "Type")

    ElementCleaned = False

    if not HistogramElementCreated:
        cleaned = HistogramElement.CleanIfInputTransformMismatched(transform_node)
        if not cleaned:
            cleaned, _ = HistogramElement.CleanIfInvalid()
        if cleaned:
            HistogramElement = None
            ElementCleaned = True

    if HistogramElement is None:
        HistogramElement = nornir_buildmanager.volumemanager.HistogramNode.Create(transform_node, Type=MangledName,
                                                                                  attrib=Parameters)
        [HistogramElementCreated, HistogramElement] = filter_node.UpdateOrAddChildByAttrib(HistogramElement, "Type")

    # Histograms for other input-transform types (an earlier prune threshold) stay unless
    # both their files are gone; then the element is dead metadata and is dropped.
    stale = histogram_cleanup.stale_histograms(filter_node, keep_type=MangledName, transform_derived_only=True)
    if stale:
        histogram_cleanup.remove_histograms(filter_node, stale, logging.getLogger(__name__ + '.HistogramFilter'))
        yield filter_node

    data_node = nornir_buildmanager.volumemanager.DataNode.Create(OutputHistogramXmlFilename)
    [DataElementCreated, data_node] = HistogramElement.UpdateOrAddChild(data_node)

    AutoLevelDataNode = HistogramElement.GetOrCreateAutoLevelHint()

    if os.path.exists(HistogramElement.DataFullPath) and os.path.exists(
            HistogramElement.ImageFullPath) and HistogramElement.InputTransformChecksum == transform_node.Checksum:
        if HistogramElementCreated or ElementCleaned or DataElementCreated:
            yield filter_node

    # Check the folder for changes, not the .mosaic file
    # RemoveOutdatedFile(TransformNode.FullPath, OutputHistogramXmlFullPath)
    # RemoveOutdatedFile(TransformNode.FullPath, OutputHistogramPngFilename)

    Bpp = ContrastStageBpp(filter_node) or 16

    NumBins = 2 << Bpp
    if NumBins > 2048:
        NumBins = 2048

    ImageCreated = False
    if not os.path.exists(data_node.FullPath):
        mosaic = mosaicfile.MosaicFile.Load(InputMosaicFullPath)

        FullTilePath = level_node.FullPath
        fulltilepaths = list()
        for k in list(mosaic.ImageToTransformString.keys()):
            fulltilepaths.append(os.path.join(FullTilePath, k))

        try:
            histogramObj = nornir_imageregistration.Histogram(fulltilepaths, Bpp=Bpp, numBins=NumBins)
        except ValueError as e:
            prettyoutput.LogErr(
                f"HistogramFilter: {e} (filter {filter_node.Name}, downsample {Downsample})")
            return

        histogramObj.Save(data_node.FullPath)

        # Create a data node for the histogram
        # DataObj = VolumeManager.DataNode.Create(Path=)

        ImageCreated = (GenerateHistogramImageFromPercentage(HistogramElement) is not None)

    HistogramElement.InputTransformChecksum = transform_node.Checksum

    if ElementCleaned or HistogramElementCreated or DataElementCreated or ImageCreated or added_level:
        yield filter_node
    else:
        return


def GenerateHistogramImageFromPercentage(HistogramElement, MinCutoffPercent=None, MaxCutoffPercent=None, Gamma=1):
    if MinCutoffPercent is None:
        MinCutoffPercent = ContrastMinCutoffDefault / 100.0
    if MaxCutoffPercent is None:
        MaxCutoffPercent = ContrastMaxCutoffDefault / 100.0

    LineColors = ['green', 'green']
    AutoLevelDataNode = HistogramElement.GetOrCreateAutoLevelHint()

    if AutoLevelDataNode.UserRequestedMinIntensityCutoff is not None:
        MinCutoffLine = float(AutoLevelDataNode.UserRequestedMinIntensityCutoff)
        MinValue = MinCutoffLine
        LineColors[0] = 'red'

    if AutoLevelDataNode.UserRequestedMaxIntensityCutoff is not None:
        MaxCutoffLine = float(AutoLevelDataNode.UserRequestedMaxIntensityCutoff)
        MaxValue = MaxCutoffLine
        LineColors[1] = 'red'

    (MinValue, MaxValue, Gamma) = CutoffValuesForHistogram(HistogramElement, MinCutoffPercent, MaxCutoffPercent, Gamma)
    return GenerateHistogramImage(HistogramElement, MinValue, MaxValue, Gamma, LineColors=LineColors)


def GenerateHistogramImage(HistogramElement: HistogramNode,
                           MinValue: float, MaxValue: float, Gamma: float, LineColors=None,
                           Async: bool = True):
    """
    :param MaxValue:
    :param Async:
    :param object HistogramElement: Histogram element to pull histogram data from
    :param float MinValue: Minimum value line
    :param float MinValue: Maximum value line
    :param float Gamma: Gamma value for use in title
    :param list LineColors: List of color strings to assign to MinValue and MaxValue lines
    """
    added = False
    HistogramImage = HistogramElement.find('Image')

    if HistogramImage is not None:
        HistogramImage = transforms.RemoveOnMismatch(HistogramImage, 'MinIntensityCutoff', MinValue)
        HistogramImage = transforms.RemoveOnMismatch(HistogramImage, 'MaxIntensityCutoff', MaxValue)
        HistogramImage = transforms.RemoveOnMismatch(HistogramImage, 'Gamma', Gamma, Precision=3)

    if HistogramImage is None:
        OutputHistogramPngFilename = "Histogram" + HistogramElement.Type + ".png"
        HistogramImage = nornir_buildmanager.volumemanager.ImageNode.Create(OutputHistogramPngFilename)
        [added, HistogramImage] = HistogramElement.UpdateOrAddChild(HistogramImage)

    if not os.path.exists(HistogramImage.FullPath):
        added = True
        LinePositions = []
        if LineColors is None:
            LineColors = ['blue', 'blue']

        MinCutoffPercent = None
        MaxCutoffPercent = None

        LinePositions.append(MinValue)
        LinePositions.append(MaxValue)

        filter_node = HistogramElement.FindParent('Filter')
        channel_node = HistogramElement.FindParent('Channel')
        section_node = channel_node.FindParent('Section') if channel_node is not None else None
        data_node = HistogramElement.find('Data')

        filter_name = filter_node.Name if filter_node is not None else ''
        channel_name = channel_node.Name if channel_node is not None else ''
        section_number = section_node.Number if section_node is not None else ''
        TitleStr = str(section_number) + " " + channel_name + " " + filter_name + " histogram"

        assert data_node is not None, "Histogram data node not found"
        prettyoutput.Log("Creating Section Autoleveled Histogram Image: " + data_node.FullPath)

        # if Async:
        # pool = nornir_pools.GetThreadPool("Histograms")
        # pool.add_task("Create Histogram %s" % DataNode.FullPath, nornir_shared.plot.Histogram, DataNode.FullPath, HistogramImage.FullPath, MinCutoffPercent, MaxCutoffPercent, LinePosList=LinePositions, LineColorList=LineColors, Title=TitleStr)
        # else:
        nornir_shared.plot.Histogram(data_node.FullPath, HistogramImage.FullPath, MinCutoffPercent, MaxCutoffPercent,
                                     LinePosList=LinePositions, LineColorList=LineColors, Title=TitleStr)

        HistogramImage.MinIntensityCutoff = str(MinValue)
        HistogramImage.MaxIntensityCutoff = str(MaxValue)
        HistogramImage.Gamma = str(Gamma)

        prettyoutput.Log("Done!")

    if added:
        return HistogramElement
    else:
        return None


def RequireAssembleTiles(channel_node: ChannelNode, FilterRegEx: str, OutputChannelPrefix: str | None = None,
                         **kwargs) -> None:
    """Stop Assemble into a new channel when the filters asked for have no tiles but another filter of the channel has.

    Crushed sections keep their tiles in Quantized; their Leveled filter holds only the assembled images
    AdjustAssembledContrast made, so TEMAlign's ``Assemble -Filters Leveled -ChannelPrefix Registered_`` assembled
    nothing there and the registered export was silently missing (docs tutorial on RC2_4Square, 2026-12-06).
    Only a -ChannelPrefix run fails: there the skipped filter leaves the new channel without its images, while
    without one the filter keeps the assembled images it has (TEMBuildLegacy passing over built crushed sections).
    A channel with no tiles at all (a Registered_ channel) and a request that matches no filter are left to the
    pipeline's usual skipping.
    """
    if not OutputChannelPrefix or FilterRegEx is None or FilterRegEx == '*':
        return
    filters = list(channel_node.Filters)  # findall may return an iterator; it is read twice
    requested = [f for f in filters if re.match(FilterRegEx, f.Name) is not None]
    if not requested or any(f.HasTilePyramid for f in requested):
        return
    tiled = [f.Name for f in filters if f.HasTilePyramid]
    if not tiled:
        return
    section_node = channel_node.FindParent('Section')
    section = section_node.Number if section_node is not None else '?'
    raise NornirUserException(
        f"Assemble: section {section} channel {channel_node.Name}: filter(s) "
        f"{', '.join(f.Name for f in requested)} have no tiles to assemble; this channel's tiles are in "
        f"{', '.join(tiled)}. A crushed section's Leveled filter holds only assembled images: assemble -Filters "
        f"Quantized, then run AdjustAssembledContrast -InputFilter Quantized -OutputFilter Leveled.")


def AssembleTransform(Parameters, Logger, filter_node, transform_node, OutputChannelPrefix=None, UseCluster=True,
                      ThumbnailSize=256, Interlace=True, CropBox=None, **kwargs):
    return AssembleTransformScipy(Parameters, Logger, filter_node, transform_node, OutputChannelPrefix,
                                  UseCluster, ThumbnailSize, Interlace, CropBox=CropBox, **kwargs)


def __GetOrCreateOutputChannelForPrefix(prefix: str | None, InputChannelNode: ChannelNode):
    """If prefix is empty return the input channel.  Otherwise create a new channel with the prefix"""

    output_name = InputChannelNode.Name

    if prefix is not None and len(prefix) > 0:
        output_name = prefix + output_name
    else:
        return False, InputChannelNode

    assert InputChannelNode.Parent is not None
    return InputChannelNode.Parent.UpdateOrAddChildByAttrib(
        nornir_buildmanager.volumemanager.ChannelNode.Create(output_name, output_name))


def GetOrCreateCleanedImageNode(imageset_node: ImageSetNode, transform_node: TransformNode, level: float,
                                image_name: str):
    [added_level, image_level_node] = imageset_node.GetOrCreateLevel(level, GenerateData=False)
    assert image_level_node is not None

    os.makedirs(image_level_node.FullPath, exist_ok=True)

    image_node = image_level_node.find('Image')
    if image_node is not None:
        if image_node.CleanIfInputTransformMismatched(transform_node):
            image_node = nornir_buildmanager.volumemanager.ImageNode.Create(image_name)
            image_level_node.append(image_node)
    else:
        image_node = nornir_buildmanager.volumemanager.ImageNode.Create(image_name)
        image_level_node.append(image_node)

    return image_node


def UpdateImageName(imageNode: ImageNode, ExpectedImageName: str) -> bool:
    """Rename the image file on disk to match our expected image file name
    """

    if imageNode.Path == ExpectedImageName:
        return False

    if not os.path.exists(imageNode.FullPath):
        return False

    (root, ext) = os.path.splitext(imageNode.Path)
    (root, new_ext) = os.path.splitext(ExpectedImageName)
    # We can't change image types with a simple rename'
    if ext != new_ext:
        return False

    dirname = os.path.dirname(imageNode.FullPath)

    SourceImageFullPath = imageNode.FullPath
    DestImageFullPath = os.path.join(dirname, ExpectedImageName)

    shutil.move(SourceImageFullPath, DestImageFullPath)
    imageNode.Path = ExpectedImageName

    return True


def AddDotToExtension(Extension: str | None = None) -> str | None:
    """Ensure that the extension has a . prefix"""
    if Extension is None:
        return None
    if not Extension[0] == '.':
        return '.' + Extension

    return Extension


def GetImageName(SectionNumber: int | str, ChannelName: str, FilterName: str, Extension: str | None = None) -> str:
    Extension = AddDotToExtension(Extension) or ''
    return (nornir_buildmanager.templates.Current.SectionTemplate % int(
        SectionNumber)) + "_" + ChannelName + "_" + FilterName + Extension


def VerifyAssembledImagePathIsCorrect(Parameters: dict, Logger: logging.Logger, filter_node: FilterNode,
                                      extension: str | None = None, **kwargs) -> Generator[ImageSetNode, None, None]:
    """Updates the names of image files, these can be incorrect if the sections are re-ordered"""

    if not filter_node.HasImageset:
        return

    if extension is None:
        extension = DefaultImageExtension

    ExpectedImageName = filter_node.DefaultImageName(extension)

    imageSet = filter_node.Imageset
    for imageNode in imageSet.Images:
        original_image_name = imageNode.Path
        if UpdateImageName(imageNode, ExpectedImageName):
            Logger.warn("Renamed image file: %s -> %s " % (original_image_name, ExpectedImageName))
            yield imageSet


#: Negative origin, in full-resolution pixels, beyond which Assemble reports that it is cropping.
#: Refined Grid mosaics can sit slightly below zero; ir-tools mosaics are centred (RABBIT:
#: about -60,000 px), and Assemble keeps only the part at non-negative coordinates.
_NEGATIVE_ORIGIN_WARN_PX: float = 64.0


def _warn_if_mosaic_origin_is_negative(mosaic_tileset: Any, mosaic_path: str, logger: logging.Logger) -> None:
    """Report when Assemble will crop a mosaic whose bounding box starts below the origin.

    Assemble draws the canvas from (0, 0), the convention for nornir mosaics, which the
    pipeline translates to a zero origin. A centred mosaic (e.g. ir-tools, RC1 RABBIT copies
    in 2026-11) silently came out as its positive quadrant. Translating it first with
    ``registration.TransformNodeToZeroOrigin`` reproduces the ir-tools image frame.
    """
    bbox = mosaic_tileset.TargetBoundingBox
    if min(float(bbox.MinX), float(bbox.MinY)) >= -_NEGATIVE_ORIGIN_WARN_PX:
        return
    width = float(bbox.MaxX) - float(bbox.MinX)
    height = float(bbox.MaxY) - float(bbox.MinY)
    kept = (max(0.0, float(bbox.MaxX)) * max(0.0, float(bbox.MaxY))) / max(1.0, width * height)
    msg = (f"{mosaic_path} has a negative origin (MinX {float(bbox.MinX):.1f}, MinY {float(bbox.MinY):.1f}); "
           f"Assemble draws from (0, 0) and keeps only {kept:.0%} of the mosaic. Translate it to a zero "
           f"origin first (registration.TransformNodeToZeroOrigin).")
    logger.error(msg)
    prettyoutput.LogErr(msg)


def _ensure_tile_level_on_disk(tile_pyramid: Any, level: int, logger: logging.Logger) -> None:
    """Build a missing tile-pyramid level from the existing pyramid before assembling it.

    19817b8 made Assemble look the level up with ``GenerateData=False`` so that a level whose
    tiles are on disk but whose metadata is missing is not rebuilt. That also meant a level
    with no tiles at all was never built (RC1_Crush, 2026-11: only ``001`` existed, so every
    ``016`` tile was reported missing and assembly failed with "No transforms in
    MosaicTileset"). Tiles on disk are still never rebuilt here. Raises ``ValueError``
    before any Level node is added when the level cannot be produced.
    """
    image_ext = tile_pyramid.attrib.get('ImageFormatExt', DefaultImageExtension)
    level_format = tile_pyramid.attrib.get('LevelFormat', nornir_buildmanager.templates.Current.LevelFormat)
    level_dir = os.path.join(tile_pyramid.FullPath, level_format % level)
    source = tile_pyramid.MoreDetailedLevel(level) if tile_pyramid.HasLevels else None
    expected = _count_tile_images(source.FullPath, image_ext) if source is not None else 0
    # The source level can be short too (a tile deleted as corrupt, Docs RC prod-1.7.38): the pyramid's tile count
    # is the floor, so a level missing a tile in both is not taken as complete.
    expected = max(expected, int(tile_pyramid.attrib.get('NumberOfTiles', 0)))
    found = _count_tile_images(level_dir, image_ext)
    # A level with fewer tiles than its source is partial (e.g. another process still building
    # it, or an interrupted build); BuildTilePyramids fills in only the missing tiles.
    if found > 0 and found >= expected:
        RefreshCrushedTilePyramidLevel(tile_pyramid, level, logger)
        return
    logger.info("Tile pyramid level %s has %d of %d tiles; building it from the existing levels",
                level_dir, found, expected)
    tile_pyramid.GenerateLevels([level])
    if _count_tile_images(level_dir, image_ext) == 0:
        raise ValueError(f"Tile pyramid level {level_dir} has no tiles and could not be built from "
                         f"the existing levels of {tile_pyramid.FullPath}")


def RefreshCrushedTilePyramidLevel(tile_pyramid: Any, level: float, logger: logging.Logger) -> bool:
    """Rebuild a crushed tile pyramid's stale coarse levels when *level* is one of them; True when it rebuilt.

    A level coarser than 1 built before the level rule (``crushlevels``) holds level-1 codes. Readers of that level
    (Assemble, Prune) call this first, so the pipeline replaces such levels on its own. BuildTilePyramids rebuilds
    every stale level, from the level above, and records the rule.
    """
    level_node = tile_pyramid.GetLevel(level) if tile_pyramid.HasLevels else None
    if level_node is None or crushlevels.level_is_current(level_node, tile_pyramid.FindParent('Filter')):
        return False
    logger.info("Tile pyramid level %s of %s was quantized before the level rule; rebuilding its coarse levels",
                level, tile_pyramid.FullPath)
    tile_pyramid.GenerateLevels([level])
    return True


def _raise_finest_level_short(pyramid: Any, level_dir: str, tile_names: frozenset[str]) -> NoReturn:
    """Raise a ``RuntimeError`` saying the pyramid's finest level lacks tiles that only a re-import can restore.

    Tiles found in any other level but not in *level_dir* are named. Listing the other levels costs I/O only here,
    on the way to failing.
    """
    number_of_tiles = pyramid.NumberOfTiles
    other_names: set[str] = set()
    for level in pyramid.Levels:
        if os.path.normcase(os.path.normpath(level.FullPath)) != os.path.normcase(os.path.normpath(level_dir)):
            other_names.update(_image_basenames_in_dir(level.FullPath, pyramid.ImageFormatExt))
    missing = sorted(other_names - tile_names)
    named = f": {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}" if missing else ""
    raise RuntimeError(f"{level_dir} has {len(tile_names)} of the pyramid's {number_of_tiles} tiles{named}. "
                       "No finer level can rebuild a missing tile here; re-import the section's missing tiles, "
                       "then run the stage again.")


def _count_tile_images(level_dir: str, image_ext: str) -> int:
    """Number of tile images in a pyramid level directory, ignoring assemble temp files; 0 if missing."""
    ext_lower = (image_ext if image_ext.startswith('.') else '.' + image_ext).lower()
    try:
        with os.scandir(level_dir) as entries:
            return sum(1 for e in entries
                       if e.name.lower().endswith(ext_lower) and not e.name.lower().startswith('temp'))
    except OSError:
        return 0


def _newest_tile_image_path(level_dir: str, image_ext: str) -> str | None:
    """Return the newest tile image in a pyramid level, ignoring assemble temp files."""
    if not image_ext.startswith('.'):
        image_ext = '.' + image_ext
    ext_lower = image_ext.lower()
    newest_path: str | None = None
    newest_mtime = -1
    try:
        names = os.listdir(level_dir)
    except OSError:
        return None
    for name in names:
        lower = name.lower()
        if lower.startswith('temp'):
            continue
        if not lower.endswith(ext_lower):
            continue
        path = os.path.join(level_dir, name)
        try:
            mtime = os.stat(path).st_mtime_ns
        except OSError:
            continue
        if mtime >= newest_mtime:
            newest_mtime = mtime
            newest_path = path
    return newest_path


def AssembleTransformScipy(Parameters, Logger, filter_node: FilterNode, transform_node: TransformNode,
                           OutputChannelPrefix: str | None = None, UseCluster=True,
                           ThumbnailSize=256, Interlace=True, CropBox=None, image_ext=None, **kwargs):
    """@ChannelNode - TransformNode lives under ChannelNode"""

    if CropBox is not None:
        RequestedBoundingBox: nornir_imageregistration.Rectangle | None = nornir_imageregistration.Rectangle.PrimitiveToRectangle([CropBox[1], CropBox[0], CropBox[3], CropBox[2]])
    else:
        RequestedBoundingBox = None

    image_ext = image_ext if image_ext is not None else DefaultImageExtension
    if image_ext[0] != '.':
        image_ext = '.' + image_ext

    InputChannelNode = cast(ChannelNode, filter_node.FindParent('Channel'))
    InputFilterMaskName = filter_node.GetOrCreateMaskName()

    if not filter_node.HasTilePyramid:
        # Expected for assembled-only filters (a crushed section's Leveled, Blob) matched by -Filters;
        # RequireAssembleTiles stops the pipeline when no requested filter of the channel has tiles.
        Logger.info("Skipping %s: it has no tile pyramid", filter_node.FullPath)
        return

    [AddedChannel, OutputChannelNode] = __GetOrCreateOutputChannelForPrefix(OutputChannelPrefix, InputChannelNode)
    if AddedChannel:
        yield OutputChannelNode.Parent

    AddedFilters = not (
            OutputChannelNode.HasFilter(filter_node.Name) and OutputChannelNode.HasFilter(InputFilterMaskName))
    (added_input_mask_filter, InputMaskFilterNode) = filter_node.GetOrCreateMaskFilter()
    (added_output_filter, OutputFilterNode) = OutputChannelNode.GetOrCreateFilter(filter_node.Name)
    (added_output_mask_filter, OutputMaskFilterNode) = OutputChannelNode.GetOrCreateFilter(InputFilterMaskName)

    if added_output_filter:
        OutputFilterNode.BitsPerPixel = filter_node.BitsPerPixel

    if added_output_mask_filter:
        OutputMaskFilterNode.BitsPerPixel = 1

    # Crushed filters assemble to crushed images; an output filter in another channel
    # (-ChannelPrefix) records the same parameters.
    crush_params = noise_crush.CrushParams.from_attributes(filter_node.attrib)
    if crush_params is not None:
        for name, value in crush_params.to_attributes().items():
            if OutputFilterNode.attrib.get(name) != value:
                OutputFilterNode.attrib[name] = value
        # And the histogram: BuildImagePyramid quantizes the coarser images from it (crushlevels).
        input_histogram = filter_node.CodeHistogram
        if OutputFilterNode is not filter_node and input_histogram is not None:
            OutputFilterNode.SetCodeHistogram(input_histogram)
        # And the display range: AdjustAssembledContrast maps the output's assembled codes with it (TEMAlign's
        # Registered_ channels).
        if OutputFilterNode is not filter_node and OutputFilterNode.CrushDisplayRange != filter_node.CrushDisplayRange:
            OutputFilterNode.CrushDisplayRange = filter_node.CrushDisplayRange

    PyramidLevels = nornir_shared.misc.SortedListFromDelimited(kwargs.get('Levels', [1, 2, 4, 8, 16, 32, 64, 128, 256]))

    OutputImageNameTemplate = filter_node.DefaultImageName(image_ext)
    OutputImageMaskNameTemplate = InputMaskFilterNode.DefaultImageName(image_ext)

    section_node = filter_node.FindParent('Section')
    section_number = section_node.Number if section_node is not None else None

    if OutputFilterNode.HasImageset:
        if OutputFilterNode.Imageset.CleanIfInputTransformMismatched(
                transform_node) or (section_number is not None and OutputFilterNode.Imageset.CleanIfNameHasSectionNumberMismatch(section_number)):
            yield OutputFilterNode

    if OutputMaskFilterNode.HasImageset:
        if OutputMaskFilterNode.Imageset.CleanIfInputTransformMismatched(
                transform_node) or (section_number is not None and OutputMaskFilterNode.Imageset.CleanIfNameHasSectionNumberMismatch(
            section_number)):
            yield OutputMaskFilterNode

    OutputFilterNode.Imageset.SetTransform(transform_node)
    OutputMaskFilterNode.Imageset.SetTransform(transform_node)

    thisLevel = PyramidLevels[0]

    # Create a node for this level
    [added_level, ImageLevelNode] = OutputFilterNode.Imageset.GetOrCreateLevel(thisLevel, GenerateData=False)
    [added_mask_level, ImageMaskLevelNode] = OutputMaskFilterNode.Imageset.GetOrCreateLevel(thisLevel,
                                                                                            GenerateData=False)
    assert ImageLevelNode is not None
    assert ImageMaskLevelNode is not None

    os.makedirs(ImageLevelNode.FullPath, exist_ok=True)
    os.makedirs(ImageMaskLevelNode.FullPath, exist_ok=True)

    image_node = GetOrCreateCleanedImageNode(OutputFilterNode.Imageset, transform_node, thisLevel,
                                             OutputImageNameTemplate)
    MaskImageNode = GetOrCreateCleanedImageNode(OutputMaskFilterNode.Imageset, transform_node, thisLevel,
                                                OutputImageMaskNameTemplate)

    # We no longer use MaskPath, it is set at the filter level now.
    # ImageNode.MaskPath = MaskImageNode.FullPath

    # ===========================================================================
    # if hasattr(ImageNode, 'InputTransformChecksum'):
    #     if not transforms.IsValueMatched(ImageNode, 'InputTransformChecksum', TransformNode.Checksum):
    #         if os.path.exists(ImageNode.FullPath):
    #             os.remove(ImageNode.FullPath)
    # else:
    #     if os.path.exists(ImageNode.FullPath):
    #         os.remove(ImageNode.FullPath)
    # ===========================================================================

    # image.RemoveOnTransformCropboxMismatched(TransformNode, ImageNode, thisLevel)
    # image.RemoveOnTransformCropboxMismatched(TransformNode, MaskImageNode, thisLevel)

    if os.path.exists(image_node.FullPath):
        image.RemoveOnDimensionMismatch(MaskImageNode.FullPath,
                                        nornir_imageregistration.GetImageSize(image_node.FullPath))

    # LevelFormatStr = LevelFormatTemplate % thisLevel
    # Build the level only when its directory has no tiles; never from missing metadata alone,
    # so Assemble does not rebuild tiles that exist (see _ensure_tile_level_on_disk).
    _ensure_tile_level_on_disk(filter_node.TilePyramid, thisLevel, Logger)
    [added_input_level, InputLevelNode] = filter_node.TilePyramid.GetOrCreateLevel(thisLevel, GenerateData=False)
    assert InputLevelNode is not None
    if added_input_level:
        yield filter_node.TilePyramid

    try:
        newest_tile = _newest_tile_image_path(
            InputLevelNode.FullPath,
            filter_node.TilePyramid.attrib.get('ImageFormatExt', DefaultImageExtension))
        if newest_tile is not None:
            RemoveOutdatedFile(
                newest_tile, image_node.FullPath, nornir_shared.files.FileTimeComparison.MODIFIED)
            RemoveOutdatedFile(
                newest_tile, MaskImageNode.FullPath, nornir_shared.files.FileTimeComparison.MODIFIED)
        # RemoveInvalidImageFile(image_node.FullPath)
        # RemoveInvalidImageFile(MaskImageNode.FullPath)
    except FileNotFoundError:
        pass

    # The codes the tiles at this level hold: their level's own quantization under the level rule (crushlevels).
    tile_params = crushlevels.held_params(filter_node, filter_node.TilePyramid, thisLevel) \
        if crush_params is not None else None
    image_params = noise_crush.read_crush_params(image_node.FullPath) \
        if crush_params is not None and os.path.exists(image_node.FullPath) else None
    if crush_params is not None and os.path.exists(image_node.FullPath) and image_params is None:
        # Assembled before crushed filters kept their codes: contrast-stretched and unlabelled.
        Logger.warning("Replacing %s: assembled from a crushed filter without crush metadata", image_node.FullPath)
        os.remove(image_node.FullPath)
    elif tile_params is not None and image_params is not None and not tile_params.same_quantization(image_params):
        # Assembled from tiles quantized another way (before the level rule rebuilt this level).
        Logger.warning("Replacing %s: assembled from tiles of another quantization", image_node.FullPath)
        os.remove(image_node.FullPath)
    elif crush_params is not None and os.path.exists(image_node.FullPath) and             image_node.attrib.get('TileGainsChecksum') != filter_node.attrib.get('TileGainsChecksum'):
        # Crushed tiles are gain-corrected while assembling (see Tile value_scale).
        Logger.warning("Replacing %s: assembled with other tile gains", image_node.FullPath)
        os.remove(image_node.FullPath)
    elif crush_params is not None and os.path.exists(image_node.FullPath) and \
            image_node.attrib.get('TileShadingChecksum') != tile_shading.applied_checksum(filter_node.attrib):
        # And divided by the section's shade field (tile_shading; every recorded field since 2026-12-14).
        Logger.warning("Replacing %s: assembled with another shade field", image_node.FullPath)
        os.remove(image_node.FullPath)

    assemble_outputs_current = (
            os.path.exists(image_node.FullPath)
            and os.path.exists(MaskImageNode.FullPath)
            and image_node.IsInputTransformMatched(transform_node)
            and MaskImageNode.IsInputTransformMatched(transform_node))
    if assemble_outputs_current:
        Logger.info("Skipping assemble; outputs are current for " + transform_node.FullPath)
    elif not (os.path.exists(image_node.FullPath) and os.path.exists(MaskImageNode.FullPath)):

        ImageDir = InputLevelNode.FullPath
        # ImageDir = os.path.join(FilterNode.TilePyramid.FullPath, LevelFormatStr)

        os.makedirs(os.path.dirname(image_node.FullPath), exist_ok=True)
        os.makedirs(os.path.dirname(MaskImageNode.FullPath), exist_ok=True)
        tempOutputFullPath = os.path.join(os.path.dirname(image_node.FullPath), 'Temp' + image_ext)
        tempMaskOutputFullPath = os.path.join(os.path.dirname(MaskImageNode.FullPath), 'TempMask' + image_ext)

        Logger.info("Assembling " + transform_node.FullPath)

        def assemble() -> tuple[NDArray | None, NDArray | None]:
            """Load the mosaic and tileset on the active backend and assemble it (rerun on NumPy if the GPU is full)."""
            # The mosaic is loaded here, inside the fallback: on CuPy a Grid transform is parsed into a GPU component
            # that allocates on the device, and that is where a full shared GPU failed first (RC3 srv-2f, 2026-12-12:
            # 56 sections, "Out of memory allocating 2,048 bytes" in GridTransform_GPUComponent).
            mosaic = nornir_imageregistration.Mosaic.LoadFromMosaicFile(transform_node.FullPath)
            # Crushed tiles share one code unit per section: load them on that fixed scale, not each
            # tile's own maximum, so the assembled image keeps the codes (RC1_Crush, 2026-11).
            # A flagged section's tiles are also divided by its shade field (tile_shading; none for unflagged ones).
            mosaicTileset = nornir_imageregistration.mosaic_tileset.CreateFromMosaic(
                mosaic, ImageDir, image_to_source_space_scale=thisLevel,
                tile_value_scale=tile_params.max_code if tile_params is not None else None,
                tile_shading=tile_shading.applied_coefficients(filter_node.attrib) if tile_params is not None else None)
            if RequestedBoundingBox is None:
                _warn_if_mosaic_origin_is_negative(mosaicTileset, transform_node.FullPath, Logger)
            return mosaicTileset.AssembleImage(FixedRegion=RequestedBoundingBox, target_space_scale=1.0 / thisLevel)

        try:
            (mosaicImage, maskImage) = _run_with_numpy_fallback(assemble, "Assembling " + transform_node.FullPath,
                                                                Logger)
        except Exception as e:
            missing_message = missing_mosaic_tiles_message(transform_node.FullPath, ImageDir, filter_node)
            if missing_message is None:
                raise
            raise NornirUserException(f"{filter_node.FullPath}: {missing_message}") from e

        if mosaicImage is None or maskImage is None:
            Logger.error("No output produced assembling " + transform_node.FullPath)
            return

        # Cropping based on the transform usually enlarges the image to match the largest transform in the volume.  We don't crop if a specfic region was already requested
        if transform_node.CropBox is not None and RequestedBoundingBox is None:
            (Xo, Yo, Width, Height) = transform_node.CropBoxDownsampled(thisLevel)

            Logger.warn("Cropping assembled image to volume boundary")

            mosaicImage = nornir_imageregistration.CropImage(mosaicImage, Xo, Yo, Width, Height)
            maskImage = nornir_imageregistration.CropImage(maskImage, Xo, Yo, Width, Height)

        if tile_params is not None:
            noise_crush.save_crushed_png(tempOutputFullPath,
                                         noise_crush.codes_from_unit_image(mosaicImage, tile_params), tile_params)
        else:
            nornir_imageregistration.SaveImage(tempOutputFullPath, mosaicImage, bpp=OutputFilterNode.BitsPerPixel)  # type: ignore[arg-type]
        nornir_imageregistration.SaveImage(tempMaskOutputFullPath, maskImage)  # type: ignore[arg-type]

        # Run convert on the output to make sure it is interlaced
        if Interlace and image_ext == 'png':
            ConvertCmd = 'magick convert ' + tempOutputFullPath + ' -quality 106 -interlace PNG ' + tempOutputFullPath
            Logger.warn("Interlacing assembled image")
            subprocess.call(ConvertCmd + " && exit", shell=True)

        shutil.move(tempOutputFullPath, image_node.FullPath)
        shutil.move(tempMaskOutputFullPath, MaskImageNode.FullPath)

        image_node.SetTransform(transform_node)
        MaskImageNode.SetTransform(transform_node)
        gains_checksum = filter_node.attrib.get('TileGainsChecksum') if crush_params is not None else None
        # Attribute assignment and deletion (not .attrib[...]) mark the node changed: an image node kept from an
        # earlier build is saved with its new checksums, or the next run would replace the image again.
        if gains_checksum is None:
            del image_node.TileGainsChecksum
        else:
            image_node.TileGainsChecksum = gains_checksum
        shading_checksum = tile_shading.applied_checksum(filter_node.attrib) if crush_params is not None else None
        if shading_checksum is None:
            del image_node.TileShadingChecksum
        else:
            image_node.TileShadingChecksum = shading_checksum

        # ImageNode.Checksum = nornir_shared.Checksum.FilesizeChecksum(ImageNode.FullPath)
        # MaskImageNode.Checksum = nornir_shared.Checksum.FilesizeChecksum(MaskImageNode.FullPath)
    if AddedFilters:
        yield OutputChannelNode
    else:
        yield OutputFilterNode
        yield OutputMaskFilterNode

    image_set = BuildImagePyramid(OutputFilterNode.Imageset, Interlace=Interlace, **kwargs)
    if image_set is not None:
        yield image_set

    mask_image_set = BuildImagePyramid(OutputMaskFilterNode.Imageset, Interlace=Interlace, **kwargs)
    if mask_image_set is not None:
        yield mask_image_set


#
# 
# def AssembleTransformIrTools(Parameters, Logger, FilterNode, TransformNode, ThumbnailSize=256, Interlace=True, **kwargs):
#     '''Assemble a transform using the ir-tools
#        @ChannelNode - TransformNode lives under ChannelNode
#        '''
#     Feathering = Parameters.get('Feathering', 'binary')
# 
#     (added_mask_filter, MaskFilterNode) = FilterNode.GetOrCreateMaskFilter(FilterNode.MaskName)
#     ChannelNode = FilterNode.FindParent('Channel')
#     SectionNode = ChannelNode.FindParent('Section')
# 
#     NodesToSave = []
# 
#     MangledName = misc.GenNameFromDict(Parameters) + TransformNode.Type
# 
#     PyramidLevels = nornir_shared.misc.SortedListFromDelimited(kwargs.get('Levels', [1, 2, 4, 8, 16, 32, 64, 128, 256]))
# 
#     OutputImageNameTemplate = nornir_buildmanager.templates.Current.SectionTemplate % SectionNode.Number + "_" + ChannelNode.Name + "_" + FilterNode.Name + ".png"
#     OutputImageMaskNameTemplate = nornir_buildmanager.templates.Current.SectionTemplate % SectionNode.Number + "_" + ChannelNode.Name + "_" + MaskFilterNode.Name + ".png"
# 
#     FilterNode.Imageset.SetTransform(TransformNode)
#     MaskFilterNode.Imageset.SetTransform(TransformNode)
# 
#     argstring = misc.ArgumentsFromDict(Parameters)
#     irassembletemplate = 'ir-assemble ' + argstring + ' -sh 1 -sp %(pixelspacing)i -save %(OutputImageFile)s -load %(InputFile)s -mask %(OutputMaskFile)s -image_dir %(ImageDir)s '
# 
#     LevelFormatTemplate = FilterNode.TilePyramid.attrib.get('LevelFormat', nornir_buildmanager.templates.Current.LevelFormat)
# 
#     thisLevel = PyramidLevels[0]
# 
#     # Create a node for this level
#     [added_image_level, ImageLevelNode] = FilterNode.Imageset.GetOrCreateLevel(thisLevel)
#     [added_mask_level, ImageMaskLevelNode] = MaskFilterNode.Imageset.GetOrCreateLevel(thisLevel)
# 
#     os.makedirs(ImageLevelNode.FullPath, exist_ok=True)
#     os.makedirs(ImageMaskLevelNode.FullPath, exist_ok=True)
# 
#     # Should Replace any child elements
#     ImageNode = ImageLevelNode.find('Image')
#     if(ImageNode is None):
#         ImageNode = nb.VolumeManager.ImageNode.Create(OutputImageNameTemplate)
#         ImageLevelNode.append(ImageNode)
# 
#     MaskImageNode = ImageMaskLevelNode.find('Image')
#     if(MaskImageNode is None):
#         MaskImageNode = nb.VolumeManager.ImageNode.Create(OutputImageMaskNameTemplate)
#         ImageMaskLevelNode.append(MaskImageNode)
# 
#     ImageNode.MaskPath = MaskImageNode.FullPath
# 
#     if not (os.path.exists(ImageNode.FullPath) and os.path.exists(MaskImageNode.FullPath)):
#         LevelFormatStr = LevelFormatTemplate % thisLevel
#         ImageDir = os.path.join(FilterNode.TilePyramid.FullPath, LevelFormatStr)
# 
#         tempOutputFullPath = os.path.join(ImageDir, 'Temp.png')
#         tempMaskOutputFullPath = os.path.join(ImageDir, 'TempMask.png')
# 
#         cmd = irassembletemplate % {'pixelspacing' : thisLevel,
#                                     'OutputImageFile' : tempOutputFullPath,
#                                     'OutputMaskFile' : tempMaskOutputFullPath,
#                                     'InputFile' : TransformNode.FullPath,
#                                     'ImageDir' : ImageDir}
#         prettyoutput.Log(cmd)
#         subprocess.call(cmd + " && exit", shell=True)
# 
#         if hasattr(TransformNode, 'CropBox'):
#             cmdTemplate = "magick convert %(Input)s -crop %(width)dx%(height)d%(Xo)+d%(Yo)+d! -background black -flatten %(Output)s"
#             (Xo, Yo, Width, Height) = nornir_shared.misc.ListFromAttribute(TransformNode.CropBox)
# 
#             # Figure out the downsample level, adjust the crop box, and crop
#             Xo = Xo / float(thisLevel)
#             Yo = Yo / float(thisLevel)
#             Width = Width / float(thisLevel)
#             Height = Height / float(thisLevel)
# 
#             cmd = cmdTemplate % {'Input' : tempOutputFullPath,
#                                  'Output' : tempOutputFullPath,
#                                  'Xo' :-Xo,
#                                  'Yo' :-Yo,
#                                  'width' : Width,
#                                  'height' : Height}
# 
#             maskcmd = cmdTemplate % {'Input' : tempMaskOutputFullPath,
#                                  'Output' : tempMaskOutputFullPath,
#                                  'Xo' :-Xo,
#                                  'Yo' :-Yo,
#                                  'width' : Width,
#                                  'height' : Height}
# 
#             Logger.warn("Cropping assembled image to volume boundary")
#             # subprocess.call(cmd + " && exit", shell=True)
#             # subprocess.call(maskcmd + " && exit", shell=True)
# 
#         # Run convert on the output to make sure it is interlaced
#         if(Interlace):
#             ConvertCmd = 'magick convert ' + tempOutputFullPath + ' -quality 106 -interlace PNG ' + tempOutputFullPath
#             Logger.warn("Interlacing assembled image")
#             subprocess.call(ConvertCmd + " && exit", shell=True)
# 
#         if os.path.exists(tempOutputFullPath):
#             shutil.move(tempOutputFullPath, ImageNode.FullPath)
#             shutil.move(tempMaskOutputFullPath, MaskImageNode.FullPath)
#         else:
#             Logger.error("Assemble produced no output " + ImageNode.FullPath)
# 
#         # ImageNode.Checksum = nornir_shared.Checksum.FilesizeChecksum(ImageNode.FullPath)
#         # MaskImageNode.Checksum = nornir_shared.Checksum.FilesizeChecksum(MaskImageNode.FullPath)
#     
#     yield FilterNode
# 
#     ImageSet = BuildImagePyramid(FilterNode.Imageset, Logger, **kwargs)
#     if not ImageSet is None:
#         yield ImageSet 
#         
#     MaskImageSet = BuildImagePyramid(MaskFilterNode.Imageset, Logger, **kwargs)
#     if not MaskImageSet is None:
#         yield MaskImageSet


def AssembleTileset(Parameters, filter_node, pyramid_node, transform_node, TileShape=None, TileSetName=None,
                    Logger: logging.Logger | None = None,
                    **kwargs):
    """Legacy tileset builder via external ``ir-assemble`` CLI.

    Deprecated: the active AssembleTiles pipeline uses :func:`AssembleTilesetNumpy`.
    This entry point is retained for reference and may be removed in a future release.
    """
    warnings.warn(
        'AssembleTileset (ir-assemble shell) is deprecated; use AssembleTilesetNumpy '
        '(AssembleTiles pipeline default).',
        DeprecationWarning,
        stacklevel=2,
    )
    prettyoutput.CurseString('Stage', "Assemble Tile Pyramids (legacy ir-assemble)")
    if Logger is None:
        Logger = logging.getLogger(__name__)

    assert TileShape is not None, "TileShape must be provided"
    TileWidth = TileShape[0]
    TileHeight = TileShape[1]

    Feathering = Parameters.get('Feathering', 'binary')

    InputTransformNode = transform_node
    filter_node = pyramid_node.FindParent('Filter')

    if TileSetName is None:
        TileSetName = 'Tileset'

    InputLevelNode = pyramid_node.GetLevel(1)
    if InputLevelNode is None:
        Logger.warning("No input tiles found for assembletiles")
        return

    def GetOrCreateTilesetNode(new_node: nornir_buildmanager.volumemanager.TilesetNode | None):
        """Get or create the tileset node for the filter"""
        tile_set_node = nornir_buildmanager.volumemanager.TilesetNode.Create() if new_node is None else new_node
        [added, tile_set_node] = filter_node.GetOrCreateChildByAttrib(tile_set_node, 'Path')
        return added, tile_set_node

    tile_set_node = nornir_buildmanager.volumemanager.TilesetNode.Create()
    [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
    if not added:
        if tile_set_node.TileXDim != str(TileWidth) or tile_set_node.TileYDim != str(TileHeight):
            Logger.warning(
                "Tileset dimensions do not match requested tile size, cleaning tileset: %s" % tile_set_node.FullPath)
            tile_set_node.Clean("Tileset dimensions do not match requested tile size")
            [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
        elif InputTransformNode.CreationTime > tile_set_node.CreationTime:
            Logger.warning(
                "Input Transform was created after the existing optimized tileset, cleaning tileset: %s" % tile_set_node.FullPath)
            tile_set_node.Clean("Input Transform was created after the existing optimized tileset")
            [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
        elif tile_set_node.InputTransformChecksum is not None and tile_set_node.InputTransformChecksum != InputTransformNode.Checksum:
            Logger.warning(
                "Input Transform checksum does not match the existing optimized tileset, cleaning tileset: %s" % tile_set_node.FullPath)
            tile_set_node.Clean("Input Transform checksum does not match the existing optimized tileset")
            [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
        else:
            # Check if the size of the first tile matches the requested tile size
            pass

    tile_set_node.TileXDim = str(TileWidth)
    tile_set_node.TileYDim = str(TileHeight)
    tile_set_node.FilePostfix = '.png'
    if not tile_set_node.FilePrefix or tile_set_node.GetChildByAttrib('Level', 'Downsample', 1) is None:
        # A new tileset takes the filter's name; an existing one keeps the names its tiles were written with.
        tile_set_node.FilePrefix = filter_node.Name + '_'
    tile_set_node.CoordFormat = nornir_buildmanager.templates.Current.GridTileCoordFormat

    os.makedirs(tile_set_node.FullPath, exist_ok=True)

    # OK, check if the first level of the tileset exists
    LevelOne = tile_set_node.GetChildByAttrib('Level', 'Downsample', 1)
    if LevelOne is None:
        # Need to call ir-assemble
        LevelOne = nornir_buildmanager.volumemanager.LevelNode.Create(Level=1)
        [added, LevelOne] = tile_set_node.UpdateOrAddChildByAttrib(LevelOne, 'Downsample')

        os.makedirs(LevelOne.FullPath, exist_ok=True)

        # The output file name is used as a prefix for the tiles written
        OutputPath = os.path.join(LevelOne.FullPath, filter_node.Name + '.png')
        OutputXML = os.path.join(LevelOne.FullPath, filter_node.Name + '.xml')

        assembleTemplate = 'ir-assemble -load %(transform)s -save %(LevelPath)s -image_dir %(ImageDir)s -feathering %(feathering)s -load_as_needed -tilesize %(width)d %(height)d -sp 1'
        cmd = assembleTemplate % {'transform': InputTransformNode.FullPath,
                                  'LevelPath': OutputPath,
                                  'ImageDir': InputLevelNode.FullPath,
                                  'feathering': Feathering,
                                  'width': TileWidth,
                                  'height': TileHeight}

        if not os.path.exists(OutputXML):
            Logger.info(cmd)
            prettyoutput.Log(cmd)
            subprocess.call(cmd + " && exit", shell=True)

            # Figure out the grid tile format

        else:
            Logger.info("Assemble tiles output already exists")

        if not os.path.exists(OutputXML):
            # Something went wrong, do not save
            return None

        Info = nornir_buildmanager.metadata.tilesetinfo.TilesetInfo.Load(OutputXML, Logger=Logger)
        if Info is not None:
            LevelOne.GridDimX = Info.GridDimX
            LevelOne.GridDimY = Info.GridDimY

    return filter_node


_TILE_IO_WORKERS_ENV = "NORNIR_TILE_IO_WORKERS"
_TILE_ENCODE_WORKERS_ENV = "NORNIR_TILE_ENCODE_WORKERS"
_TILE_COPY_WORKERS_ENV = "NORNIR_TILE_COPY_WORKERS"
_TILE_COPY_WORKERS_DEFAULT = 3
# Copy workers when the tileset is on a network share. Benchmark 2026-11-05 (2,000 RC2 1240 tiles of 145 KB, Windows
# to the Synology share, nornir_shared.files.copy_file): 3 threads 42 files/s, 8 92-94, 16 104, 32 96-102, 64 92-99.
# Throughput flattens at 16 and dips beyond it, so a fixed 16 beats growing the pool.
_TILE_COPY_WORKERS_NETWORK_DEFAULT = 16
# Linux network destinations use the same 16. A 4-worker default (c30a353, 2026-12-19) was measured on a Synology share
# (843 files/s at 4 threads, 827 at 16) and regressed on build2's storage2, where write latency is several to tens of
# ms (RAID6 HDD with an NVMe cache): 75 KB creates into one folder 330/s at 1 thread, 460/s at 4, 670/s at 16 and 64;
# a 43k-tile level 1 took about 38 min per section with 4 workers, against a 15-20 min whole section on 1.7.65.
# The best worker count depends on the share's write latency, so the default stays at the high plateau and
# NORNIR_TILE_COPY_WORKERS lowers it for a low-latency share.
_NETWORK_FILESYSTEMS = frozenset({'cifs', 'smb3', 'smbfs', 'nfs', 'nfs4', '9p', 'fuse.sshfs'})
_TILE_TWO_STAGE_SAVE_ENV = "NORNIR_TILE_TWO_STAGE_SAVE"
_TILESET_MAX_IN_FLIGHT_ENV = "NORNIR_TILESET_MAX_IN_FLIGHT"
# Each in-flight task is a `magick montage | magick convert` pipeline, so this bounds
# concurrent subprocesses rather than cheap work items. Four per processor keeps the pool
# fed while a task blocks on network I/O without letting a wide section queue thousands.
_TILESET_MAX_IN_FLIGHT_DEFAULT = (os.cpu_count() or 1) * 4


def _positive_int_from_env(
    env_name: str,
    default: int,
    *,
    label: str,
) -> int:
    """Parse a positive integer from an environment variable."""
    raw = os.environ.get(env_name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        logging.warning(
            "%s=%r is not a valid integer; using default %d for %s",
            env_name,
            raw,
            default,
            label,
        )
        return default
    if value < 1:
        logging.warning(
            "%s=%r must be >= 1; using default %d for %s",
            env_name,
            raw,
            default,
            label,
        )
        return default
    return value


def _tile_io_workers_default() -> int:
    """The logical processors, capped by ``MAX_PYTHON_THREADS`` as nornir pools are, read when a pool is sized."""
    return nornir_pools.ApplyOSThreadLimit(os.cpu_count() or 1) or 1


def _tile_io_worker_count() -> int:
    """Return concurrent tile encode/copy workers (local temp + network copy).

    Override with ``NORNIR_TILE_IO_WORKERS``; defaults to the number of logical
    processors when unset or invalid. ``MAX_PYTHON_THREADS`` caps the result, an override too, as it caps
    every nornir pool (``nornir_pools.ApplyOSThreadLimit``): sized from the core count at import, the encoders
    ignored it (Docs RC, 1.7.37).
    """
    count = _positive_int_from_env(
        _TILE_IO_WORKERS_ENV,
        _tile_io_workers_default(),
        label="tile I/O workers",
    )
    return nornir_pools.ApplyOSThreadLimit(count) or 1


def _tileset_max_in_flight_tasks() -> int:
    """Cap on queued-but-unawaited ImageMagick tileset tasks.

    Override with ``NORNIR_TILESET_MAX_IN_FLIGHT``; defaults to four per logical processor.
    """
    return _positive_int_from_env(
        _TILESET_MAX_IN_FLIGHT_ENV,
        _TILESET_MAX_IN_FLIGHT_DEFAULT,
        label="tileset in-flight tasks",
    )


def _tile_encode_worker_count() -> int:
    """Encode-stage workers for two-stage save (default ``NORNIR_TILE_IO_WORKERS``), capped by MAX_PYTHON_THREADS."""
    count = _positive_int_from_env(
        _TILE_ENCODE_WORKERS_ENV,
        _tile_io_worker_count(),
        label="tile encode workers",
    )
    return nornir_pools.ApplyOSThreadLimit(count) or 1


def _is_network_path(path: str) -> bool:
    """True when *path* is on a network share: a UNC path, a Windows mapped network drive, or a CIFS/NFS mount."""
    path = os.path.abspath(path)
    if path.startswith(('\\\\', '//')):
        return True
    if os.name == 'nt':
        import ctypes
        drive = os.path.splitdrive(path)[0]
        if not drive:
            return False
        drive_remote = 4
        return ctypes.windll.kernel32.GetDriveTypeW(drive + '\\') == drive_remote  # type: ignore[attr-defined]
    try:
        with open('/proc/mounts', encoding='utf-8') as mounts:
            entries = [line.split()[1:3] for line in mounts if len(line.split()) >= 3]
    except OSError:
        return False
    best_mount, best_type = '', ''
    for mount_point, fs_type in entries:
        mount_point = mount_point.replace('\\040', ' ')
        inside = path == mount_point or path.startswith(mount_point.rstrip('/') + '/')
        if inside and len(mount_point) > len(best_mount):
            best_mount, best_type = mount_point, fs_type
    return best_type in _NETWORK_FILESYSTEMS


def _tile_copy_worker_count(dest_dir: str | None = None) -> int:
    """Copy-stage workers for two-stage save.

    ``NORNIR_TILE_COPY_WORKERS`` overrides. Otherwise 16 for a network destination (see
    ``_TILE_COPY_WORKERS_NETWORK_DEFAULT``) and 3 for local disks or an unknown destination (815 CIFS io-sweep
    on Linux favoured 2-3).
    """
    default = _TILE_COPY_WORKERS_DEFAULT
    if dest_dir is not None and _is_network_path(dest_dir):
        default = _TILE_COPY_WORKERS_NETWORK_DEFAULT
    return _positive_int_from_env(
        _TILE_COPY_WORKERS_ENV,
        default,
        label="tile copy workers",
    )


def _warn_deprecated_two_stage_save_opt_out(
    logger: logging.Logger | None = None,
) -> None:
    """Warn if ``NORNIR_TILE_TWO_STAGE_SAVE=0`` is set (ignored; production is always two-stage)."""
    raw = os.environ.get(_TILE_TWO_STAGE_SAVE_ENV)
    if raw is None:
        return
    if str(raw).strip().lower() not in ("0", "false", "no"):
        return
    message = (
        f"{_TILE_TWO_STAGE_SAVE_ENV}={raw!r} is deprecated and ignored; "
        "AssembleTilesetNumpy always uses two-stage tile save."
    )
    logging.warning(message)
    if logger is not None:
        logger.warning(message)


def _use_two_stage_tile_save() -> bool:
    """Two-stage tile save is always used (encode pool + bounded copy queue)."""
    return True


@dataclass(frozen=True)
class _TileCopyJob:
    temp_path: str
    dest_path: str


def _encode_tile_to_temp(
    temp_output_tile_fullpath: str,
    tile_image: NDArray,
    bpp: int | None,
    *,
    optimize: bool = True,
    crush_params: noise_crush.CrushParams | None = None,
) -> None:
    """PNG-encode a tile to a local temp path; crushed tiles as codes of ``crush_params`` with its chunk."""
    if crush_params is not None:
        noise_crush.save_crushed_png(temp_output_tile_fullpath,
                                     noise_crush.codes_from_unit_image(tile_image, crush_params), crush_params)
        return
    nornir_imageregistration.SaveImage(
        ImageFullPath=temp_output_tile_fullpath,
        image=tile_image,
        bpp=bpp,
        optimize=optimize,
    )


@contextlib.contextmanager
def _sigint_ignored() -> Iterator[None]:
    """Ignore SIGINT in the block, then restore the handler. Only the main thread can change handlers; elsewhere a no-op."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


class _TwoStageTileSavePipeline:
    """Encode tiles to local temp, then copy to dest via a bounded queue.

    Memory and local disk stay bounded when the destination is slow: the copy queue holds at most
    ``2 * copy_workers`` encoded files, encoders block on it, and the caller waits in ``wait_one_encode``
    once ``2 * encode_workers`` tiles are in flight, so assembly stops instead of piling up tiles.
    """

    def __init__(
        self,
        *,
        encode_workers: int,
        copy_workers: int,
        bpp: int | None,
        optimize: bool = True,
        collect_thread_timings: bool = False,
        crush_params: noise_crush.CrushParams | None = None,
    ) -> None:
        self._encode_workers = encode_workers
        self._copy_workers = copy_workers
        self._bpp = bpp
        self._crush_params = crush_params
        self._optimize = optimize
        self._max_encode_active = encode_workers * 2
        self._copy_queue: queue.Queue[_TileCopyJob | None] = queue.Queue(
            maxsize=copy_workers * 2,
        )
        self._encode_executor = nornir_pools.InstrumentedThreadPoolExecutor('tile-encode', max_workers=encode_workers)
        self._copy_executor = nornir_pools.InstrumentedThreadPoolExecutor('tile-copy', max_workers=copy_workers)
        self._active_encode: list[concurrent.futures.Future[None]] = []
        self._copy_futures = [
            self._copy_executor.submit(self._copy_consumer)
            for _ in range(copy_workers)
        ]
        self._timing_lock = threading.Lock() if collect_thread_timings else None
        self.sum_encode_thread_s = 0.0
        self.sum_copy_thread_s = 0.0

    @property
    def max_active_tasks(self) -> int:
        return self._max_encode_active

    @property
    def active_encode_count(self) -> int:
        self._prune_completed_encodes()
        return len(self._active_encode)

    def _prune_completed_encodes(self) -> None:
        """Drop finished encode futures and propagate errors."""
        if not self._active_encode:
            return
        still_pending: list[concurrent.futures.Future[None]] = []
        for finished in self._active_encode:
            if finished.done():
                finished.result()
            else:
                still_pending.append(finished)
        self._active_encode = still_pending

    def _encode_and_enqueue(
        self,
        dest_path: str,
        temp_path: str,
        tile_image: NDArray,
    ) -> None:
        t0 = time.perf_counter()
        _encode_tile_to_temp(temp_path, tile_image, self._bpp, optimize=self._optimize,
                             crush_params=self._crush_params)
        if self._timing_lock is not None:
            with self._timing_lock:
                self.sum_encode_thread_s += time.perf_counter() - t0
        self._copy_queue.put(_TileCopyJob(temp_path=temp_path, dest_path=dest_path))

    def _copy_consumer(self) -> None:
        while True:
            job = self._copy_queue.get()
            try:
                if job is None:
                    return
                t0 = time.perf_counter()
                nornir_shared.files.copy_file(job.temp_path, job.dest_path)
                if self._timing_lock is not None:
                    with self._timing_lock:
                        self.sum_copy_thread_s += time.perf_counter() - t0
            finally:
                self._copy_queue.task_done()

    def submit(self, dest_path: str, temp_path: str, tile_image: NDArray) -> None:
        """Queue one tile for encode; caller should backpressure via ``wait_one_encode``."""
        task = self._encode_executor.submit(
            self._encode_and_enqueue,
            dest_path,
            temp_path,
            tile_image,
        )
        self._active_encode.append(task)

    def wait_one_encode(self) -> None:
        """Wait for one in-flight encode to finish and propagate errors."""
        self._prune_completed_encodes()
        if not self._active_encode:
            return
        done, _ = wait(self._active_encode, return_when=FIRST_COMPLETED)
        for finished in done:
            finished.result()
            self._active_encode.remove(finished)

    def finish(self) -> int:
        """Drain encodes and copies; shut down pools. Returns remaining encode count at drain start."""
        self._prune_completed_encodes()
        remaining = len(self._active_encode)
        for finished in as_completed(self._active_encode):
            finished.result()
        self._active_encode.clear()
        self._copy_queue.join()
        for _ in range(self._copy_workers):
            self._copy_queue.put(None)
        for copy_future in self._copy_futures:
            copy_future.result()
        self._encode_executor.shutdown(wait=True)
        self._copy_executor.shutdown(wait=True)
        return remaining

    def abort(self) -> None:
        """Stop after an error: drop queued encodes, let running ones and their copies finish, stop the threads.

        Without this the copy consumers stay blocked on the queue and the process cannot exit (RC2 1240, 2026-11-05:
        an allocation failure in assembly left nornir-build hung in interpreter shutdown).
        """
        # A second Ctrl-C inside this cleanup raised KeyboardInterrupt from a thread join and left the process unable
        # to exit (RC2-v2 AssembleTiles, 2026-12-22: 128 encode threads blocked on the executor's idle-semaphore lock
        # in the interpreter-exit join). The cleanup finishes in seconds, so interrupts wait until it is done.
        with _sigint_ignored():
            for task in self._active_encode:
                task.cancel()
            wait(self._active_encode)
            self._active_encode.clear()
            self._copy_queue.join()
            for _ in range(self._copy_workers):
                self._copy_queue.put(None)
            wait(self._copy_futures)
            self._encode_executor.shutdown(wait=True)
            self._copy_executor.shutdown(wait=True)


@dataclass(frozen=True)
class Level001SaveTimeline:
    """Structured save-tail metrics for level-001 assemble (production + bench)."""

    level001_wall_s: float
    output_io_wait_backpressure_s: float
    output_io_wait_drain_s: float
    save_encode_thread_s: float
    save_copy_thread_s: float
    tiles_saved: int
    encode_workers: int
    copy_workers: int
    max_active_encode: int
    last_strip_yield_to_drain_s: float | None
    tasks_at_drain: int
    two_stage: bool

    @property
    def output_io_wait_s(self) -> float:
        """Total main-thread I/O wait (backpressure + drain)."""
        return self.output_io_wait_backpressure_s + self.output_io_wait_drain_s

    def as_dict(self) -> dict[str, float | int | bool | None]:
        """Serialize timeline fields for structured logging or bench JSON."""
        return {
            'level001_wall_s': self.level001_wall_s,
            'output_io_wait_s': self.output_io_wait_s,
            'output_io_wait_backpressure_s': self.output_io_wait_backpressure_s,
            'output_io_wait_drain_s': self.output_io_wait_drain_s,
            'save_encode_thread_s': self.save_encode_thread_s,
            'save_copy_thread_s': self.save_copy_thread_s,
            'tiles_saved': self.tiles_saved,
            'encode_workers': self.encode_workers,
            'copy_workers': self.copy_workers,
            'max_active_encode': self.max_active_encode,
            'last_strip_yield_to_drain_s': self.last_strip_yield_to_drain_s,
            'tasks_at_drain': self.tasks_at_drain,
            'two_stage': self.two_stage,
        }


def _log_level001_save_timeline(
    logger: logging.Logger,
    timeline: Level001SaveTimeline,
) -> None:
    """Emit human-readable and structured level-001 save-tail metrics."""
    tail = (
        f"Level-001 save tail: drain={timeline.output_io_wait_drain_s:.2f}s  "
        f"backpressure={timeline.output_io_wait_backpressure_s:.2f}s  "
        f"encode_thread_s={timeline.save_encode_thread_s:.2f}  "
        f"copy_thread_s={timeline.save_copy_thread_s:.2f}"
    )
    prettyoutput.Log(tail)
    logger.info(
        "Level-001 save tail: drain=%.2fs backpressure=%.2fs "
        "encode_thread_s=%.2f copy_thread_s=%.2f tiles_saved=%d "
        "encode_workers=%d copy_workers=%d max_active_encode=%d "
        "last_strip_yield_to_drain_s=%s tasks_at_drain=%d two_stage=%s",
        timeline.output_io_wait_drain_s,
        timeline.output_io_wait_backpressure_s,
        timeline.save_encode_thread_s,
        timeline.save_copy_thread_s,
        timeline.tiles_saved,
        timeline.encode_workers,
        timeline.copy_workers,
        timeline.max_active_encode,
        f"{timeline.last_strip_yield_to_drain_s:.2f}"
        if timeline.last_strip_yield_to_drain_s is not None
        else "n/a",
        timeline.tasks_at_drain,
        timeline.two_stage,
    )
    logger.info("Level-001 save timeline: %s", timeline.as_dict())
    prettyoutput.Log(
        f"Output I/O wait: {timeline.output_io_wait_s:.2f} s wall "
        f"({timeline.tasks_at_drain} tasks at drain)"
    )
    logger.info(
        "Output I/O wait: %.2f s wall (%d tasks at drain)",
        timeline.output_io_wait_s,
        timeline.tasks_at_drain,
    )


def _SaveImageAndCopy(ImageFullPath: str, temp_output_tile_fullpath: str, tile_image: NDArray, bpp: int | None,
                      optimize=True):
    """Monolithic save: encode to local temp then copy to final dest (legacy single pool)."""
    _encode_tile_to_temp(temp_output_tile_fullpath, tile_image, bpp, optimize=optimize)
    nornir_shared.files.copy_file(temp_output_tile_fullpath, ImageFullPath)
    return


def _crushed_tileset_stale_reason(tile_set_node, filter_node: FilterNode,
                                  crush_params: noise_crush.CrushParams | None) -> str | None:
    """Why a crushed filter's optimized tileset must be rebuilt, or None when it is current.

    Tilesets built before crushed filters kept their codes were stretched by each tile's own maximum and carry no
    ``Crush*`` attributes. Tiles are gain-corrected while assembling, so new gains (``TileGainsChecksum``) also
    make the tileset stale.
    """
    if crush_params is None:
        return None
    if not crush_params.same_quantization(noise_crush.CrushParams.from_attributes(tile_set_node.attrib)):
        return "Optimized tileset was not built from the filter's crushed codes"
    if tile_set_node.attrib.get('TileGainsChecksum') != filter_node.attrib.get('TileGainsChecksum'):
        return "Optimized tileset was built with other tile gains"
    # A flagged section's shade field is baked in too; unflagged sections record none, so they are not rebuilt.
    if tile_set_node.attrib.get('TileShadingChecksum') != tile_shading.applied_checksum(filter_node.attrib):
        return "Optimized tileset was built with another shade field"
    return None


def _record_crushed_tileset(tile_set_node, filter_node: FilterNode, crush_params: noise_crush.CrushParams) -> None:
    """Record the section quanta (gain 1) and the tile gains the tileset was built with, for Viking and staleness."""
    for name, value in crush_params.to_attributes().items():
        tile_set_node.attrib[name] = value
    gains_checksum = filter_node.attrib.get('TileGainsChecksum')
    if gains_checksum is None:
        tile_set_node.attrib.pop('TileGainsChecksum', None)
    else:
        tile_set_node.attrib['TileGainsChecksum'] = gains_checksum
    shading_checksum = tile_shading.applied_checksum(filter_node.attrib)
    if shading_checksum is None:
        tile_set_node.attrib.pop('TileShadingChecksum', None)
    else:
        tile_set_node.attrib['TileShadingChecksum'] = shading_checksum


def AssembleTilesetNumpy(Parameters: dict, filter_node: FilterNode, pyramid_node: TilePyramidNode,
                         transform_node: TransformNode, TileShape, TileSetName=None,
                         max_temp_image_area=None, ignore_stale=False, Logger: logging.Logger | None = None, **kwargs):
    """Create full resolution tiles of specfied size for the mosaics
       @FilterNode
       @TransformNode"""
    prettyoutput.CurseString('Stage', "Assemble Tileset Level 001")
    if Logger is None:
        Logger = logging.getLogger(__name__)
    job_start = time.time()  # The post-stage tile check requires every tile it samples to be written after this

    TileWidth = TileShape[0]
    TileHeight = TileShape[1]

    downsample_level = 1

    tile_dims = numpy.asarray((TileWidth, TileHeight), dtype=numpy.int64)

    #    Feathering = Parameters.get('Feathering', 'binary')

    InputTransformNode = transform_node
    filter_node = cast(FilterNode, pyramid_node.FindParent('Filter'))
    section_node = filter_node.FindParent('Section') if filter_node is not None else None
    # Crushed tiles are assembled on the section's code unit with their gains applied and saved as codes of the same
    # quanta (gain 1): no inflate to counts, no per-tile stretch.
    crush_params = noise_crush.CrushParams.from_attributes(filter_node.attrib)

    if TileSetName is None:
        TileSetName = 'Tileset'

    InputLevelNode = pyramid_node.GetLevel(1)
    if InputLevelNode is None:
        Logger.warning("No input tiles found for assembletiles")
        return

    def GetOrCreateTilesetNode(new_node: nornir_buildmanager.volumemanager.TilesetNode | None):
        """Get or create the tileset node for the filter"""
        tile_set_node = nornir_buildmanager.volumemanager.TilesetNode.Create() if new_node is None else new_node
        [added, tile_set_node] = filter_node.UpdateOrAddChildByAttrib(tile_set_node, 'Path')
        if added:
            # A cleaned tileset added back is a new build: without a new date it stays older than its transform, so
            # every later run rebuilt it (Docs RC, prod-1.7.38, 2026-12-07).
            tile_set_node.attrib['CreationDate'] = XElementWrapper.__GetCreationTimeString__()
        return added, tile_set_node

    tile_set_node = nornir_buildmanager.volumemanager.TilesetNode.Create()
    try:
        [added, tile_set_node] = filter_node.UpdateOrAddChildByAttrib(tile_set_node, 'Path')
    except UnreadableLinkedMetadataError:
        # A run stopped after cleaning the tileset, before its new VolumeData.xml was written, leaves the link with
        # no XML (Dominic 2616564, killed for an image install, 2026-12-12). This stage rebuilds the tileset from
        # the transform, so drop the link and build it as new. A damaged XML still raises.
        path = filter_node.ReleaseMissingLink("Tileset_Link")
        if path is None:
            raise
        Logger.warning("Tileset %s has no VolumeData.xml; building it again", os.path.join(filter_node.FullPath, path))
        [added, tile_set_node] = GetOrCreateTilesetNode(None)

    # Check if the tileset is older than the transform we are building from
    if not added and not ignore_stale:
        if InputTransformNode.CreationTime > tile_set_node.CreationTime:
            tile_set_node.Clean("Input Transform was created after the existing optimized tileset")
            [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
        elif tile_set_node.InputTransformChecksum is not None and tile_set_node.InputTransformChecksum != InputTransformNode.Checksum:
            tile_set_node.Clean("Input Transform checksum does not match the existing optimized tileset")
            [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
        elif (crushed_stale_reason := _crushed_tileset_stale_reason(tile_set_node, filter_node,
                                                                     crush_params)) is not None:
            tile_set_node.Clean(crushed_stale_reason)
            [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
        elif tile_set_node.TileXDim != TileWidth or tile_set_node.TileYDim != TileHeight:
            Logger.warning(
                "Tileset dimensions do not match requested tile size, cleaning tileset: %s" % tile_set_node.FullPath)
            tile_set_node.Clean("Tileset dimensions do not match requested tile size")
            [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
        else:
            # Check if the size of the first tile matches the requested tile size
            LevelOne = cast(LevelNode | None, tile_set_node.GetChildByAttrib('Level', 'Downsample', downsample_level))
            if LevelOne is not None:
                # Get the first png file in the folder, check its size
                first_tile = tile_set_node.GetTileAtLevel(LevelOne)
                if first_tile is not None:
                    first_tile_size = nornir_imageregistration.GetImageSize(first_tile)
                    if first_tile_size[0] != TileWidth or first_tile_size[1] != TileHeight:
                        Logger.warning(
                            f"Tileset tile file actual size did not match requested tile size or meta-data size.  Cleaning tileset and rebuilding at {tile_set_node.TileXDim}x{tile_set_node.TileYDim}")
                        tile_set_node.Clean("Tileset dimensions do not match requested tile size")
                        [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
                elif fs_checks.folder_is_confirmed_empty(LevelOne.FullPath, files_and_folders_only=True):
                    tile_set_node.Clean("Tileset empty")
                    [added, tile_set_node] = GetOrCreateTilesetNode(tile_set_node)
                else:
                    on_disk_prefix = tile_set_node.TilePrefixOnDisk(LevelOne)
                    if on_disk_prefix is not None and on_disk_prefix != tile_set_node.FilePrefix:
                        # Tiles named for an earlier filter name (RC1_Crush Raw8 -> Quantized): FilePrefix follows the
                        # files, or every level built from them finds no input and writes nothing.
                        Logger.warning(f"Tileset {tile_set_node.FullPath}: tiles are named '{on_disk_prefix}', not "
                                       f"'{tile_set_node.FilePrefix}'; using the names on disk")
                        tile_set_node.FilePrefix = on_disk_prefix
                    else:
                        # One scan found no level-1 tile but a rescan found files: a share's listing came back empty
                        # or ENOENT for a moment. Keep the tileset; the level-1 build below checks its tiles one by one.
                        Logger.warning(f"Tileset level 1 {LevelOne.FullPath}: the first scan found no tile, a rescan "
                                       "found files; keeping the tileset")

    tile_set_node.TileXDim = str(TileWidth)
    tile_set_node.TileYDim = str(TileHeight)
    tile_set_node.FilePostfix = '.png'
    if not tile_set_node.FilePrefix or tile_set_node.GetChildByAttrib('Level', 'Downsample', downsample_level) is None:
        # A new tileset takes the filter's name; an existing one keeps the names its tiles were written with.
        tile_set_node.FilePrefix = filter_node.Name + '_'
    tile_set_node.CoordFormat = nornir_buildmanager.templates.Current.GridTileCoordFormat
    tile_set_node.SetTransform(InputTransformNode)

    ensure_directory(tile_set_node.FullPath)

    # OK, check if the first level of the tileset exists
    LevelOne = tile_set_node.GetChildByAttrib('Level', 'Downsample', downsample_level)

    bpp = filter_node.BitsPerPixel

    if LevelOne is None:
        try:
            _cap_cupy_pool_for_assembly(Logger)

            # Need to call ir-assemble
            LevelOne = nornir_buildmanager.volumemanager.LevelNode.Create(Level=1)
            [added, LevelOne] = tile_set_node.UpdateOrAddChildByAttrib(LevelOne, 'Downsample')

            ensure_directory(LevelOne.FullPath)

            # The output file name is used as a prefix for the tiles written
            # OutputPath = os.path.join(LevelOne.FullPath, FilterNode.Name + '.png')
            # OutputXML = os.path.join(LevelOne.FullPath, FilterNode.Name + '.xml')

            # pool = nornir_pools.GetGlobalThreadPool()
            # pool = nornir_pools.GetThreadPool("IOPool", num_threads=multiprocessing.cpu_count() * 2)

            expected_scale = 1.0 / LevelOne.Downsample

            def _load_mosaic_tileset() -> nornir_imageregistration.mosaic_tileset.MosaicTileset:
                """Load the section's mosaic tileset on the active backend."""
                mosaic = nornir_imageregistration.Mosaic.LoadFromMosaicFile(InputTransformNode.FullPath)
                # Exported tilesets have a flagged section's shade field baked in, as they have the gains.
                return nornir_imageregistration.mosaic_tileset.CreateFromMosaic(
                    mosaic, image_folder=InputLevelNode.FullPath, image_to_source_space_scale=expected_scale,
                    tile_value_scale=crush_params.max_code if crush_params is not None else None,
                    tile_shading=tile_shading.applied_coefficients(filter_node.attrib)
                    if crush_params is not None else None)

            # Parsing a Grid mosaic on CuPy allocates on the device; on a full shared GPU, load it on NumPy instead
            # (the strip loop below then finishes on NumPy too if the GPU is still full).
            mosaicTileset = _run_with_numpy_fallback(_load_mosaic_tileset, "Loading " + InputTransformNode.FullPath,
                                                     Logger)

            scaled_fixed_bounding_box_shape = numpy.ceil(
                mosaicTileset.TargetBoundingBox.shape / (1.0 / expected_scale)).astype(numpy.int64)
            expected_grid_dims = nornir_imageregistration.TileGridShape(scaled_fixed_bounding_box_shape,
                                                                        tile_size=tile_dims)

            prettyoutput.Log("Section {4}: Generating a {0}x{1} grid of {2}x{3} tiles".format(expected_grid_dims[1],
                                                                                              expected_grid_dims[0],
                                                                                              tile_dims[1], tile_dims[0],
                                                                                              section_node.Number if section_node is not None else '?'))

            temp_level_dir = get_temp_dir_for_tileset_level(LevelOne)
            # The pyramid reads level 1 from this directory without comparing it to the share, so it must hold only
            # the tiles this build writes: not leftovers of an earlier build of this section.
            nornir_shared.files.rmtree(temp_level_dir, ignore_errors=True)
            ensure_directory(temp_level_dir)

            if max_temp_image_area is None:
                max_temp_image_area = EstimateMaxTempImageArea()
                prettyoutput.Log(
                    "No memory limit specified, calculated {0}.".format(
                        _format_pixel_area_log(max_temp_image_area)))

            task_timer = nornir_shared.tasktimer.TaskTimer()
            level001_task_name = f"Assemble Optimized Tiles Level {InputLevelNode.Downsample}"
            task_timer.Start(level001_task_name)
            t_level_start = time.perf_counter()
            output_io_wait_backpressure_s = 0.0
            output_io_wait_drain_s = 0.0
            tiles_saved = 0
            last_tile_submit_time: float | None = None
            t_drain: float | None = None
            remaining_output_tasks = 0
            written_positions: set[tuple[int, int]] = set()  # (x, y) of the tiles written; empty cells write none

            _warn_deprecated_two_stage_save_opt_out(Logger)

            encode_workers = _tile_encode_worker_count()
            copy_workers = _tile_copy_worker_count(LevelOne.FullPath)
            max_active_tasks = encode_workers * 2
            prettyoutput.Log(
                f"Two-stage tile save: encode_workers={encode_workers}, "
                f"copy_workers={copy_workers}, max_active_encode={max_active_tasks}, "
                f"copy_queue_max={copy_workers * 2}")
            Logger.info(
                "Two-stage tile save: encode_workers=%d copy_workers=%d "
                "max_active_encode=%d copy_queue_max=%d",
                encode_workers,
                copy_workers,
                max_active_tasks,
                copy_workers * 2,
            )
            two_stage_pipeline = _TwoStageTileSavePipeline(
                encode_workers=encode_workers,
                copy_workers=copy_workers,
                bpp=bpp,
                optimize=True,
                collect_thread_timings=True,
                crush_params=crush_params,
            )

            def _submit_tile_save(
                output_tile_fullpath: str,
                temp_output_tile_fullpath: str,
                tile_image: NDArray,
            ) -> None:
                nonlocal output_io_wait_backpressure_s, tiles_saved, last_tile_submit_time
                tiles_saved += 1
                last_tile_submit_time = time.perf_counter()
                two_stage_pipeline.submit(
                    output_tile_fullpath, temp_output_tile_fullpath, tile_image)
                while two_stage_pipeline.active_encode_count >= max_active_tasks:
                    t_wait = time.perf_counter()
                    two_stage_pipeline.wait_one_encode()
                    output_io_wait_backpressure_s += time.perf_counter() - t_wait

            try:
                for iRow, iCol, tile_image in _optimized_tiles_with_numpy_fallback(
                        mosaicTileset, _load_mosaic_tileset,
                        target_space_scale=1.0 / InputLevelNode.Downsample,
                        tile_dims=tile_dims,
                        max_temp_image_area=max_temp_image_area,
                        section_label=str(section_node.Number) if section_node is not None else '?',
                        Logger=Logger):
                    tilename = nornir_buildmanager.templates.Current.GridTileName(
                        tile_set_node.FilePrefix, iCol, iRow, tile_set_node.FilePostfix)
                    temp_output_tile_fullpath = os.path.join(temp_level_dir, tilename)
                    output_tile_fullpath = os.path.join(LevelOne.FullPath, tilename)
                    _submit_tile_save(
                        output_tile_fullpath, temp_output_tile_fullpath, tile_image)
                    written_positions.add((iCol, iRow))
            except BaseException as e:
                two_stage_pipeline.abort()
                missing_message = (missing_mosaic_tiles_message(InputTransformNode.FullPath, InputLevelNode.FullPath,
                                                                filter_node)
                                   if isinstance(e, Exception) else None)
                if missing_message is not None:
                    raise NornirUserException(f"Section {section_node.Number if section_node is not None else '?'}: "
                                              f"{missing_message}") from e
                raise

            t_drain = time.perf_counter()
            remaining_output_tasks = two_stage_pipeline.finish()
            output_io_wait_drain_s = time.perf_counter() - t_drain

            task_timer.End(level001_task_name)
            level001_wall_s = task_timer.ElapsedTimes.get(level001_task_name, time.perf_counter() - t_level_start)
            last_strip_yield_to_drain_s: float | None = None
            if last_tile_submit_time is not None and t_drain is not None:
                last_strip_yield_to_drain_s = max(0.0, t_drain - last_tile_submit_time)

            timeline = Level001SaveTimeline(
                level001_wall_s=level001_wall_s,
                output_io_wait_backpressure_s=output_io_wait_backpressure_s,
                output_io_wait_drain_s=output_io_wait_drain_s,
                save_encode_thread_s=two_stage_pipeline.sum_encode_thread_s,
                save_copy_thread_s=two_stage_pipeline.sum_copy_thread_s,
                tiles_saved=tiles_saved,
                encode_workers=encode_workers,
                copy_workers=copy_workers,
                max_active_encode=max_active_tasks,
                last_strip_yield_to_drain_s=last_strip_yield_to_drain_s,
                tasks_at_drain=remaining_output_tasks,
                two_stage=True,
            )
            _log_level001_save_timeline(Logger, timeline)


            prettyoutput.Log("Generation of tileset complete")
            #         else:
            #             Logger.info("Assemble tiles output already exists")

            # if not os.path.exists(OutputXML):
            # Something went wrong, do not save
            #    return None

            # Info = nornir_buildmanager.metadata.tilesetinfo.TilesetInfo.Load(OutputXML, Logger=Logger)
            LevelOne.GridDimX = expected_grid_dims[1]
            LevelOne.GridDimY = expected_grid_dims[0]
            if crush_params is not None:
                _record_crushed_tileset(tile_set_node, filter_node, crush_params)
            tilecheck.check_tileset_levels(tile_set_node, filter_node, [(LevelOne, None)], job_start, Logger,
                                           level_one_written=written_positions)

        finally:
            # Stage pools must not leak when assemble raises (#142).
            nornir_pools.ReleaseStagePools()
            # Another process sharing the GPU can use what this section no longer needs.
            if nornir_imageregistration.UsingCupy():
                nornir_imageregistration.ReleaseCupyMemoryPools()

    return filter_node


def _requested_downsample_levels(
        Levels: Sequence[int | float] | str | int | float | None) -> list[float] | None:
    """Parse the Levels argument; None or empty means use existing ImageSet levels only."""
    if Levels is None:
        return None
    if isinstance(Levels, str) and not Levels.strip():
        return None
    parsed = _SortedNumberListFromLevelsParameter(Levels)
    if not parsed:
        return None
    return [float(level) for level in parsed]


def _existing_image_downsamples(image_set_node: ImageSetNode) -> list[float]:
    """Downsample factors that currently have an image file on disk."""
    return [float(level.Downsample) for level in image_set_node.Levels
            if image_set_node.HasImage(level.Downsample)]


def _image_pyramid_levels(image_set_node: ImageSetNode,
                          requested: list[float] | None,
                          existing: list[float],
                          reference_image_sets: Sequence[ImageSetNode | None] | None = None) -> list[float]:
    """Levels to walk for Shrink, finest to coarsest.

    Unions requested Levels with every existing on-disk downsample so a current
    leftover finer level (for example Blob/008) can produce 16/32/64. A newly
    added finer assembled level still does not replace neighbors that do not
    record it as their shrink parent.

    Leftover levels that do not match an assembled reference (when provided) are
    omitted so an older Blob/8 cannot overwrite a Blob/16 generated from Leveled.
    """
    if requested is None:
        levels = list(existing)
    else:
        levels = sorted(frozenset(requested) | frozenset(existing))

    if not levels:
        return []

    if not image_set_node.HasImage(levels[0]):
        levels = _InsertExistingLevelIfMissing(image_set_node, list(levels))

    levels = sorted(frozenset(float(level) for level in levels))
    if reference_image_sets is None:
        return levels

    requested_set = None if requested is None else {float(level) for level in requested}
    kept: list[float] = []
    for level in levels:
        if requested_set is not None and level in requested_set:
            kept.append(level)
            continue
        image = image_set_node.GetImage(level)
        if image is None:
            continue
        if (_is_current_pyramid_source(image)
                and _finer_image_matches_assembled_reference(
                    image, level, reference_image_sets)):
            kept.append(level)
    return kept


def _is_current_pyramid_source(image_node: ImageNode) -> bool:
    """True when the image file exists and its recorded filesize is not stale."""
    if not os.path.exists(image_node.FullPath):
        return False
    return not _parent_image_rewritten(image_node)


def _pixel_shape(path: str) -> tuple[int, int] | None:
    """Return ``(height, width)`` for an image file, or None if unreadable."""
    if not os.path.exists(path):
        return None
    try:
        size = nornir_imageregistration.GetImageSize(path)
    except (OSError, ValueError):
        return None
    height_width = numpy.asarray(size, dtype=int).reshape(-1)
    if height_width.size < 2:
        return None
    return int(height_width[0]), int(height_width[1])


def _images_same_pixel_shape(left: ImageNode, right: ImageNode) -> bool:
    """True when both image files exist and have the same height and width."""
    left_hw = _pixel_shape(left.FullPath)
    right_hw = _pixel_shape(right.FullPath)
    return left_hw is not None and left_hw == right_hw


def _first_reference_image(
        downsample: float,
        reference_image_sets: Sequence[ImageSetNode | None] | None) -> ImageNode | None:
    """First existing reference image at ``downsample``, typically Leveled then Mask."""
    if reference_image_sets is None:
        return None
    for image_set in reference_image_sets:
        if image_set is None:
            continue
        image = image_set.GetImage(downsample)
        if image is not None and os.path.exists(image.FullPath):
            return image
    return None


def _finer_image_matches_assembled_reference(
        image: ImageNode,
        downsample: float,
        reference_image_sets: Sequence[ImageSetNode | None] | None) -> bool:
    """True when leftover finer image matches the assembled canvas at that level.

    If ``reference_image_sets`` is None, skip the size check. If references are
    provided but none exist at ``downsample``, the leftover is not current — it
    cannot be verified against the latest assemble.
    """
    if reference_image_sets is None:
        return True
    reference = _first_reference_image(downsample, reference_image_sets)
    if reference is None:
        return False
    return _images_same_pixel_shape(image, reference)


def _crop_or_pad_to_shape(image: NDArray, height: int, width: int) -> NDArray:
    """Copy ``image`` onto a ``(height, width)`` canvas, cropping or zero-padding."""
    if image.ndim < 2:
        raise ValueError('Expected at least a 2D image')
    src_h = int(image.shape[0])
    src_w = int(image.shape[1])
    if src_h == height and src_w == width:
        return image
    out_shape = (height, width) + tuple(image.shape[2:])
    out = numpy.zeros(out_shape, dtype=image.dtype)
    copy_h = min(height, src_h)
    copy_w = min(width, src_w)
    out[:copy_h, :copy_w, ...] = image[:copy_h, :copy_w, ...]
    return out


def _load_image_pixels(path: str) -> NDArray:
    """Load file pixels without LoadImage's mask/extrema rewrite."""
    return load_image_array(path)


def _align_image_node_to_references(
        image_node: ImageNode,
        downsample: float,
        reference_image_sets: Sequence[ImageSetNode | None] | None,
        logger: logging.Logger) -> bool:
    """Crop or pad ``image_node`` to the assembled reference shape at this level."""
    reference = _first_reference_image(downsample, reference_image_sets)
    if reference is None:
        return False
    return _align_image_node_to_image(image_node, reference, logger)


def _masked_image_sets(image_set_node: ImageSetNode) -> list[ImageSetNode]:
    """ImageSets of the filters in this channel that name this ImageSet's filter as their mask.

    Empty when the ImageSet's filter is not a mask (no sibling filter has ``MaskName`` equal to its name).
    """
    filter_node = image_set_node.FindParent('Filter')
    channel_node = None if filter_node is None else filter_node.FindParent('Channel')
    if filter_node is None or channel_node is None:
        return []
    mask_name = filter_node.attrib.get('Name')
    return [f.Imageset for f in channel_node.findall('Filter')
            if f is not filter_node and f.attrib.get('MaskName') == mask_name and f.find('ImageSet') is not None]


def _masked_image(masked_image_sets: Sequence[ImageSetNode],
                  mask_parent: ImageNode,
                  parent_level: float,
                  level: float) -> ImageNode | None:
    """The image a derived mask level must match: the first masked image at ``level``.

    Only an image set whose image at ``parent_level`` has the mask parent's shape counts: it was assembled
    with the same geometry, so its ``level`` image is the one this mask level masks.
    """
    if not masked_image_sets:
        return None
    parent_hw = _pixel_shape(mask_parent.FullPath)
    if parent_hw is None:
        return None
    for image_set in masked_image_sets:
        parent = image_set.GetImage(parent_level)
        image = image_set.GetImage(level)
        if (parent is not None and image is not None and os.path.exists(image.FullPath)
                and _pixel_shape(parent.FullPath) == parent_hw):
            return image
    return None


def _align_image_node_to_image(image_node: ImageNode, reference: ImageNode, logger: logging.Logger) -> bool:
    """Crop or pad ``image_node`` to the pixel shape of ``reference``; True when the file was rewritten."""
    target_hw = _pixel_shape(image_node.FullPath)
    reference_hw = _pixel_shape(reference.FullPath)
    if target_hw is None or reference_hw is None or target_hw == reference_hw:
        return False

    aligned = _crop_or_pad_to_shape(
        _load_image_pixels(image_node.FullPath),
        reference_hw[0],
        reference_hw[1])
    nornir_imageregistration.SaveImage(image_node.FullPath, aligned)
    if 'Dimensions' in image_node.attrib:
        del image_node.attrib['Dimensions']
        image_node.AttributesChanged = True
    logger.info(
        'Aligned %s from %s to %s to match assembled reference',
        image_node.FullPath, target_hw, reference_hw)
    return True


def finest_current_finer_image(
        image_set_node: ImageSetNode,
        this_level: float,
        reference_image_sets: Sequence[ImageSetNode | None] | None = None) -> ImageNode | None:
    """Finest existing image strictly finer than ``this_level`` that is current.

    When ``reference_image_sets`` is provided, a leftover finer level is current
    only if the first assembled reference at that downsample has the same pixel
    shape. A leftover Blob/8 from an older assemble is then ignored.
    """
    best_image: ImageNode | None = None
    best_downsample: float | None = None
    for level in image_set_node.Levels:
        downsample = float(level.Downsample)
        if downsample >= float(this_level):
            continue
        image = image_set_node.GetImage(downsample)
        if image is None or not _is_current_pyramid_source(image):
            continue
        if not _finer_image_matches_assembled_reference(
                image, downsample, reference_image_sets):
            continue
        if best_downsample is None or downsample < best_downsample:
            best_downsample = downsample
            best_image = image
    return best_image


def _live_filesize_checksum(path: str) -> str | None:
    """Return the live filesize checksum, or None if the file is missing."""
    try:
        return nornir_shared.checksum.FilesizeChecksum(path)
    except OSError:
        return None


def _write_image_filesize_checksum(image_node: ImageNode, checksum: str) -> None:
    """Set Checksum to live filesize without using the sticky ImageNode.Checksum getter."""
    if image_node.attrib.get('Checksum') != checksum:
        image_node.attrib['Checksum'] = checksum
        image_node.AttributesChanged = True


def _shrink_input_image_checksum(image_node: ImageNode) -> str | None:
    """Parent PNG filesize recorded at Shrink time.

    Read the raw attrib. Do not use ImageNode.InputImageChecksum, which aliases
    InputTransformChecksum (the mosaic transform).
    """
    return image_node.attrib.get('InputImageChecksum')


def _write_shrink_input_image_checksum(image_node: ImageNode, parent_checksum: str) -> None:
    """Record the parent PNG filesize on a derived (shrunk) child."""
    if image_node.attrib.get('InputImageChecksum') != parent_checksum:
        image_node.attrib['InputImageChecksum'] = parent_checksum
        image_node.AttributesChanged = True


def _parent_image_rewritten(parent: ImageNode) -> bool:
    """True when a recorded filesize Checksum exists and no longer matches the live file."""
    live = _live_filesize_checksum(parent.FullPath)
    stored = parent.attrib.get('Checksum')
    return live is not None and stored is not None and stored != live


def _should_rebuild_pyramid_child(*,
                                  parent: ImageNode,
                                  child: ImageNode | None,
                                  child_path: str,
                                  parent_dirty: bool) -> bool:
    """Return True if child should be Shrink'd from parent.

    Derived children record the parent filesize in InputImageChecksum. A derived
    child is stale when that filesize no longer matches, or when the parent file
    was written after the child (the mtime rule Assemble uses for tiles). The
    filesize alone misses a rewritten mask: a binary mask one row shorter often
    compresses to the same PNG size (RC3 1666 Mask 016, 2026-12).

    Existing levels without that attrib are assembled or unknown and are rebuilt
    only when the parent image was rewritten or shrunk during this call.
    """
    if child is None or not os.path.exists(child_path):
        return True

    recorded = _shrink_input_image_checksum(child)
    if recorded is not None:
        return (recorded != _live_filesize_checksum(parent.FullPath)
                or bool(OutdatedFile(parent.FullPath, child_path)))

    return parent_dirty


def _refresh_parent_filesize_checksum(parent: ImageNode) -> str | None:
    """Write live filesize to Checksum after rebuild decisions for this parent."""
    live = _live_filesize_checksum(parent.FullPath)
    if live is None:
        return None
    _write_image_filesize_checksum(parent, live)
    return live


def _read_crush_params_or_none(path: str) -> noise_crush.CrushParams | None:
    """The ``nornir_crush`` parameters of an image file, or None when it has none or cannot be opened."""
    try:
        return noise_crush.read_crush_params(path)
    except (OSError, ValueError):
        return None


def ShrinkAssembledImage(source_path: str, target_path: str, scale: float, filter_node: Any,
                         target_downsample: float) -> None:
    """Shrink an assembled image to a coarser level of its ImageSet.

    A crushed image is decoded to counts, shrunk in float and quantized with the target level's own parameters
    (``crushlevels``); masks, uncrushed images, and crushed filters without a usable code histogram are shrunk as
    before (``nornir_imageregistration.Shrink``).
    """
    target = crushlevels.level_params(filter_node, target_downsample)
    source = _read_crush_params_or_none(source_path) if target is not None else None
    if target is not None and source is not None and float(target_downsample) > 1:
        noise_crush.shrink_crushed_file(source_path, target_path, scale, source, target)
    else:
        nornir_imageregistration.Shrink(source_path, target_path, scale)


def _assembled_image_quantization_stale(source_path: str, target_path: str, filter_node: Any,
                                        target_downsample: float) -> bool:
    """True when a crushed assembled image at a coarse level is not quantized with that level's rule parameters."""
    if float(target_downsample) <= 1:
        return False
    target = crushlevels.level_params(filter_node, target_downsample)
    if target is None or _read_crush_params_or_none(source_path) is None:
        return False
    return not target.same_quantization(_read_crush_params_or_none(target_path))


def BuildImagePyramid(image_set_node: ImageSetNode,
                      Levels: Sequence[int | float] | str | int | float | None = None,
                      Interlace: bool = True,
                      reference_image_sets: Sequence[ImageSetNode | None] | None = None,
                      **kwargs) -> ImageSetNode | None:
    """Shrink coarser ImageSet levels from finer parents when derived children are missing or stale.

    Unions requested Levels with existing on-disk downsamples, including leftover
    finer levels, so a current 8 can produce 16/32/64. Does not replace an
    assembled neighbor from a newly added finer level that the neighbor does
    not already record as its shrink parent.

    When ``reference_image_sets`` is provided (typically assembled Leveled, then
    Mask), each derived child is cropped or padded to that assembled shape so
    integer Shrink rounding cannot drift one pixel from assemble.

    A mask ImageSet (one another filter names as its ``MaskName``) is held to the
    image it masks: a derived mask level whose shape differs from that filter's
    image at the same level is rebuilt from its parent, then cropped or padded to
    that shape (RC3-v2 1482, 2026-12: Mask 016 7201 rows, Quantized 016 7200).
    """

    Logger = kwargs.get('Logger', None)
    if Logger is None:
        Logger = logging.getLogger('BuildImagePyramid')

    requested = _requested_downsample_levels(Levels)
    existing = _existing_image_downsamples(image_set_node)

    PyramidLevels = _image_pyramid_levels(
        image_set_node, requested, existing, reference_image_sets)

    if not PyramidLevels:
        return None

    SaveImageSet = False
    shrunk_this_call: set[float] = set()
    filter_node = image_set_node.FindParent('Filter')
    masked_image_sets = _masked_image_sets(image_set_node) if reference_image_sets is None else []

    for i in range(1, len(PyramidLevels)):
        SourceLevel = PyramidLevels[i - 1]
        SourceImageNode = image_set_node.GetImage(SourceLevel)
        if SourceImageNode is None:
            Logger.error('Source image not found in level' + str(SourceLevel))
            return None

        thisLevel = PyramidLevels[i]
        assert SourceLevel != thisLevel
        TargetImageNode = image_set_node.GetOrCreateImage(thisLevel, SourceImageNode.Path, GenerateData=False)

        assert TargetImageNode.Parent is not None
        os.makedirs(TargetImageNode.Parent.FullPath, exist_ok=True)

        if os.path.exists(TargetImageNode.FullPath):
            RemoveInvalidImageFile(TargetImageNode.FullPath)

        child_exists = os.path.exists(TargetImageNode.FullPath)
        parent_dirty = (
            _parent_image_rewritten(SourceImageNode)
            or float(SourceLevel) in shrunk_this_call)
        buildLevel = _should_rebuild_pyramid_child(
            parent=SourceImageNode,
            child=TargetImageNode if child_exists else None,
            child_path=TargetImageNode.FullPath,
            parent_dirty=parent_dirty)
        if not buildLevel and child_exists and _assembled_image_quantization_stale(
                SourceImageNode.FullPath, TargetImageNode.FullPath, filter_node, float(thisLevel)):
            Logger.info('Rebuilding %s: quantized before the level rule', TargetImageNode.FullPath)
            buildLevel = True
        masked_image = _masked_image(masked_image_sets, SourceImageNode, float(SourceLevel), float(thisLevel))
        if not buildLevel and child_exists and masked_image is not None and not _images_same_pixel_shape(
                TargetImageNode, masked_image):
            Logger.info('Rebuilding %s: its shape differs from the image it masks, %s',
                        TargetImageNode.FullPath, masked_image.FullPath)
            buildLevel = True

        if buildLevel:
            scale = SourceLevel / thisLevel
            ShrinkAssembledImage(SourceImageNode.FullPath, TargetImageNode.FullPath, scale, filter_node,
                                 float(thisLevel))
            SaveImageSet = True

            Logger.info('Shrunk ' + TargetImageNode.FullPath)

            if Interlace:
                ConvertCmd = 'magick convert ' + TargetImageNode.FullPath + ' -quality 106 -interlace PNG ' + TargetImageNode.FullPath
                Logger.info('Interlacing start ' + TargetImageNode.FullPath)
                prettyoutput.Log(ConvertCmd)
                subprocess.call(ConvertCmd + " && exit", shell=True)

            if _align_image_node_to_references(
                    TargetImageNode, float(thisLevel), reference_image_sets, Logger):
                SaveImageSet = True
            if masked_image is not None and _align_image_node_to_image(TargetImageNode, masked_image, Logger):
                SaveImageSet = True

            parent_live = _refresh_parent_filesize_checksum(SourceImageNode)
            child_live = _live_filesize_checksum(TargetImageNode.FullPath)
            if child_live is not None:
                _write_image_filesize_checksum(TargetImageNode, child_live)
            if parent_live is not None:
                _write_shrink_input_image_checksum(TargetImageNode, parent_live)
            if 'Dimensions' in TargetImageNode.attrib:
                del TargetImageNode.attrib['Dimensions']
                TargetImageNode.AttributesChanged = True
            shrunk_this_call.add(float(thisLevel))
        else:
            if _align_image_node_to_references(
                    TargetImageNode, float(thisLevel), reference_image_sets, Logger):
                child_live = _live_filesize_checksum(TargetImageNode.FullPath)
                if child_live is not None:
                    _write_image_filesize_checksum(TargetImageNode, child_live)
                SaveImageSet = True
            stored_before = SourceImageNode.attrib.get('Checksum')
            live = _refresh_parent_filesize_checksum(SourceImageNode)
            if live is not None and stored_before != live:
                SaveImageSet = True

    if SaveImageSet:
        return image_set_node

    return None


def _image_basenames_in_dir(directory: str, image_ext: str) -> frozenset[str]:
    """Return tile basenames under *directory* matching ``*{image_ext}`` via scandir.

    Avoids ``glob.glob`` full-path lists that peak at O(tiles) host memory per level.
    """
    return _image_entries_in_dir(directory, image_ext)[0]


def _image_entries_in_dir(directory: str, image_ext: str) -> tuple[frozenset[str], frozenset[str]]:
    """Return (regular files, other entries) under *directory* named ``*{image_ext}``, from one scandir.

    An other entry (a folder, a link) has a tile's name but is not a tile image the pyramid can read.
    """
    if not image_ext or not os.path.isdir(directory):
        return frozenset(), frozenset()
    names: list[str] = []
    others: list[str] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.name.endswith(image_ext):
                if entry.is_file(follow_symlinks=False):
                    names.append(entry.name)
                else:
                    others.append(entry.name)
    return frozenset(names), frozenset(others)


#: Concurrent file rewrites in StampCrushMetadata; each reads and rewrites one tile over the NAS.
_STAMP_CRUSH_WORKERS: int = 16


def StampCrushMetadata(filter_node: FilterNode, Logger: logging.Logger, **kwargs):
    """Add the ``nornir_crush`` PNG chunk to a crushed filter's tile-pyramid tiles that lack it.

    Pixels are not decoded or changed. Repairs levels built before Shrink carried the chunk
    (RC1_Crush 002-256, 2026-11). Assembled images are not stamped: ones made before Assemble
    kept crushed codes are contrast-stretched, and Assemble replaces them.
    """
    crush_params = noise_crush.CrushParams.from_attributes(filter_node.attrib)
    if crush_params is None or not filter_node.HasTilePyramid:
        return

    tile_paths = sorted(glob.glob(os.path.join(filter_node.TilePyramid.FullPath, '*', '*.png')))
    with ThreadPoolExecutor(max_workers=_STAMP_CRUSH_WORKERS) as executor:
        stamped = sum(executor.map(lambda path: noise_crush.stamp_crush_png(path, crush_params), tile_paths))
    message = f"StampCrushMetadata {filter_node.FullPath}: stamped {stamped} of {len(tile_paths)} tiles"
    Logger.info(message)
    prettyoutput.Log(message)


def BuildTilePyramids(PyramidNode=None, Levels=None, **kwargs):
    """ @PyramidNode
        Build the image pyramid for the specified path.  We expect the "001" level of the pyramid to be pre-populated"""
    prettyoutput.CurseString('Stage', "BuildPyramids")
    Logger = kwargs.get('Logger') or logging.getLogger(__name__)
    job_start = time.time()  # The post-stage tile check requires every tile it samples to be written after this
    level_writes: list[tilecheck.PyramidLevelWrite] = []  # The tiles this run wrote, per level

    SavePyramidNode = False
    pool = None
    PyramidLevels = _SortedNumberListFromLevelsParameter(Levels)

    if PyramidNode is None:
        prettyoutput.LogErr("No volume element available for BuildTilePyramids")
        return

    local_thread_pool = nornir_pools.GetThreadPool('BuildTilePyramids')

    LevelFormatStr = PyramidNode.attrib.get('LevelFormat', nornir_buildmanager.templates.Current.LevelFormat)

    InputPyramidFullPath = PyramidNode.FullPath

    prettyoutput.Log("Checking path for unbuilt pyramids: " + InputPyramidFullPath)

    # Crushed filters: every level coarser than 1 is quantized with its own step (crushlevels). A level built before
    # the rule, or with another histogram, is stale: rebuild it with every other existing level, from the level above.
    filter_node = PyramidNode.FindParent('Filter')
    crush_rule = crushlevels.rule_applies(filter_node)
    if crush_rule and any(not crushlevels.level_is_current(level, filter_node) for level in PyramidNode.Levels):
        PyramidLevels = sorted(frozenset(PyramidLevels) | {level.Downsample for level in PyramidNode.Levels})

    PyramidLevels = _InsertExistingLevelIfMissing(PyramidNode, PyramidLevels)

    # Ensure each level is unique
    PyramidLevels = sorted(frozenset(PyramidLevels))

    # Tiles this call wrote into the level above: their tiles in this level were built from the old source (or
    # are missing) and are rebuilt, whatever the level's sample check says.
    WrittenToUpLevel: frozenset[str] = frozenset()

    # The first level is the source of the others. When it is short of the pyramid's tiles (a tile deleted as
    # corrupt), start from the next finer level so the missing tiles are rebuilt rather than left out of every
    # level below. The listing is reused as the first level's source listing, so a complete pyramid lists nothing
    # extra.
    # A folder or link with a tile's name is not a tile either: rebuild the tile from the finer level (which fails
    # naming it, as the folder is kept) rather than leave it out of the levels below.
    FirstSourceListing: tuple[str, tuple[frozenset[str], frozenset[str]]] | None = None
    while len(PyramidLevels) > 1:
        first_dir = os.path.join(InputPyramidFullPath, LevelFormatStr % PyramidLevels[0])
        FirstSourceListing = (first_dir, _image_entries_in_dir(first_dir, PyramidNode.ImageFormatExt))
        (first_files, first_others) = FirstSourceListing[1]
        if len(first_files) >= PyramidNode.NumberOfTiles and not first_others:
            break
        finer_level = PyramidNode.MoreDetailedLevel(PyramidLevels[0])
        if finer_level is None:
            # An entry that is not a file (a folder with a tile's name) fails later with its own message.
            if len(first_files) + len(first_others) < PyramidNode.NumberOfTiles:
                # Nothing finer can rebuild a missing tile of the finest level. Fail now, cheaply, rather than
                # re-validate every tile of every level on each run and still leave the pyramid short (James,
                # q001017: fail once instead of re-walking every run).
                _raise_finest_level_short(PyramidNode, first_dir, first_files)
            break
        prettyoutput.Log(f"{first_dir} has {len(first_files)} of {PyramidNode.NumberOfTiles} tiles"
                         + (f" and {len(first_others)} entries that are not files" if first_others else "")
                         + f"; building it from level {finer_level.Downsample:g}")
        PyramidLevels.insert(0, finer_level.Downsample)

    i = 0
    while True:
        i += 1
        if i >= len(PyramidLevels):
            # A level that gained or changed tiles makes the same tiles of the next existing level stale (Docs RC,
            # prod-1.7.38: 016/000.png was rebuilt and 032 kept 3 of 4 tiles). Carry on down the pyramid.
            next_level = PyramidNode.LessDetailedLevel(PyramidLevels[-1]) if WrittenToUpLevel else None
            if next_level is None:
                break
            PyramidLevels.append(next_level.Downsample)

        LevelHeaderPrinted = False

        upLevel = PyramidLevels[i - 1]
        thisLevel = PyramidLevels[i]

        upLevelPathStr = LevelFormatStr % upLevel
        thisLevePathlStr = LevelFormatStr % thisLevel

        shrinkFactor = float(upLevel) / float(thisLevel)

        upLevelNode = nornir_buildmanager.volumemanager.LevelNode.Create(upLevel)
        [LevelNodeCreated, upLevelNode] = PyramidNode.UpdateOrAddChildByAttrib(upLevelNode, "Downsample")
        if LevelNodeCreated:
            SavePyramidNode = True

        thisLevelNode = nornir_buildmanager.volumemanager.LevelNode.Create(thisLevel)
        [LevelNodeCreated, thisLevelNode] = PyramidNode.UpdateOrAddChildByAttrib(thisLevelNode, "Downsample")
        if LevelNodeCreated:
            SavePyramidNode = True

        InputTileDir = os.path.join(InputPyramidFullPath, upLevelPathStr)
        OutputTileDir = os.path.join(InputPyramidFullPath, thisLevePathlStr)

        # Under the level rule, a level whose recorded quantization is not the rule's is rebuilt whole.
        crush_target = crushlevels.level_params(filter_node, thisLevel) if crush_rule else None
        crush_source = crushlevels.held_params(filter_node, PyramidNode, upLevel) if crush_rule else None
        rebuild_level = crush_target is not None and not crushlevels.level_is_current(thisLevelNode, filter_node)
        level_failed = False

        # Basename sets only — avoid full glob path lists + duplicate frozensets per level.
        if i == 1 and FirstSourceListing is not None and FirstSourceListing[0] == InputTileDir:
            DestFileBaseNames = _image_basenames_in_dir(OutputTileDir, PyramidNode.ImageFormatExt)
            (SourceFileBaseNames, SourceNotFiles) = FirstSourceListing[1]
        else:
            SourceFilesTask = local_thread_pool.add_task(
                f"Get Source Files {InputTileDir}",
                _image_entries_in_dir, InputTileDir, PyramidNode.ImageFormatExt)
            DestFileBaseNames = _image_basenames_in_dir(OutputTileDir, PyramidNode.ImageFormatExt)
            (SourceFileBaseNames, SourceNotFiles) = SourceFilesTask.wait_return()
        taskList = []
        # Every source tile that is not built into this level, and why. A level never ends short without saying so.
        failed_tiles: list[str] = [f"{os.path.join(InputTileDir, name)}: the source is not a file "
                                   f"({'a directory' if os.path.isdir(os.path.join(InputTileDir, name)) else 'a link or special file'})"
                                   for name in sorted(SourceNotFiles)]
        too_small_tiles: set[str] = set()

        # Create directories if we have source files and the directories are missing
        if len(SourceFileBaseNames) > 0:
            os.makedirs(OutputTileDir, exist_ok=True)

        level_is_current = False
        if (not rebuild_level and len(DestFileBaseNames) == PyramidNode.NumberOfTiles and
                len(SourceFileBaseNames) == len(DestFileBaseNames)):

            # If the first pair of files are not out of data assume the 
            # rest are current and check the next pyramid level
            sample_name = next(iter(SourceFileBaseNames))
            outdated = OutdatedFile(
                os.path.join(InputTileDir, sample_name),
                os.path.join(OutputTileDir, sample_name))
            level_is_current = outdated is not None and not outdated

        if level_is_current and not WrittenToUpLevel and not SourceNotFiles:
            continue

        MissingDestFiles = SourceFileBaseNames - DestFileBaseNames

        # Go collect all the information we are going to need to collect with File I/O using threads
        ExistingDestFiles = SourceFileBaseNames.intersection(DestFileBaseNames)
        DestNeedsReplacmentTasks = []
        DestFileIsValid = []
        WrittenToThisLevel: set[str] = set()

        with nornir_pools.InstrumentedThreadPoolExecutor('tile-pyramid') as executor:
            tasks = []
            if rebuild_level:
                DestFileIsValid.extend((filename, False) for filename in ExistingDestFiles)
                ExistingDestFiles = frozenset()
            else:
                # Tiles whose source this call rewrote are stale. When the sample check found the level current,
                # trust its other tiles as the sample check always has, so only the rewritten tiles cost I/O.
                stale = ExistingDestFiles.intersection(WrittenToUpLevel)
                DestFileIsValid.extend((filename, False) for filename in stale)
                if level_is_current:
                    DestFileIsValid.extend((filename, True) for filename in ExistingDestFiles - stale)
                    ExistingDestFiles = frozenset()
                else:
                    ExistingDestFiles = ExistingDestFiles - stale
            for filename in ExistingDestFiles:
                outputFile = os.path.join(OutputTileDir, filename)
                inputFile = os.path.join(InputTileDir, filename)
                assert (outputFile != inputFile)

                t = executor.submit(
                    lambda infile, outfile: not RemoveOutdatedFile(infile, outfile) and not RemoveInvalidImageFile(
                        outfile), inputFile, outputFile)
                t.filename = filename  # type: ignore[attr-defined]
                tasks.append(t)

            for t in concurrent.futures.as_completed(tasks):
                try:
                    DestFileIsValid.append((t.filename, t.result()))  # type: ignore[attr-defined]
                except Exception as e:
                    DestFileIsValid.append((t.filename, False))  # type: ignore[attr-defined]
                    prettyoutput.error(
                        f'Could not validate tile, regenerating {os.path.join(OutputTileDir, t.filename)}'  # type: ignore[attr-defined]
                    )

        del DestNeedsReplacmentTasks
        DestNeedsReplacment = list(filter(lambda disv: not disv[1], DestFileIsValid))
        DestIsValid = set([d[0] for d in filter(lambda disv: disv[1], DestFileIsValid)])
        DestNeedsReplacment.extend([(f, True) for f in MissingDestFiles])

        DestFileNeedsReplacmentSet = frozenset([d[0] for d in DestNeedsReplacment])
        del DestNeedsReplacment

        # The sources are not stat'ed first: the shrink's own read is the one attempt. An empty, corrupt or
        # unreadable source fails the shrink, which names it below and deletes it only when proven corrupt.
        for filename in DestFileNeedsReplacmentSet:
            # filename = os.path.basename(f)

            outputFile = os.path.join(OutputTileDir, filename)
            inputFile = os.path.join(InputTileDir, filename)

            # Just because it exists doesn't mean it is valid
            # DestFileExists = filename in DestFileBaseNames
            # if DestFileExists:
            #     DestFileExists = DestFileExists and not RemoveOutdatedFile(inputFile, outputFile) and not RemoveInvalidImageFile(outputFile)
            #
            # if DestFileExists:
            #     continue
            #
            # # Don't process if the input is temp file
            # try:
            #     if(os.path.getsize(inputFile) <= 0):
            #         continue
            # except:
            #     continue

            if pool is None:
                # Pool = nornir_pools.GetThreadPool('BuildTilePyramids {0}'.format(OutputTileDir), multiprocessing.cpu_count() * 2)
                num_threads = multiprocessing.cpu_count() * 2
                if num_threads > len(SourceFileBaseNames):
                    num_threads = len(SourceFileBaseNames) + 1
                # Pool = nornir_pools.GetMultithreadingPool("Shrink", num_threads=num_threads)
                pool = nornir_pools.GetMultithreadingPool("Shrink", num_threads=num_threads)

            if not LevelHeaderPrinted:
                #         prettyoutput.Log(str(upLevel) + ' -> ' + str(thisLevel) + '\n')
                LevelHeaderPrinted = True

            taskStr = "{0} -> {1}".format(inputFile, outputFile)
            if crush_target is not None and crush_source is not None:
                t = pool.add_task(taskStr, noise_crush.shrink_crushed_file, inputFile, outputFile, shrinkFactor,
                                  crush_source, crush_target)
            else:
                t = pool.add_task(taskStr, nornir_imageregistration.Shrink, inputFile, outputFile, shrinkFactor)
            t.filename = filename
            t.inputFile = inputFile
            taskList.append(t)

        if pool is not None:

            for t in taskList:
                RemoveSource = False
                if hasattr(t, 'returncode'):
                    if t.returncode > 0:
                        RemoveSource = True
                        failed_tiles.append(f"{t.inputFile} -> {os.path.join(OutputTileDir, t.filename)}: "
                                            f"exit code {t.returncode}")
                        DestIsValid.discard(t.filename)
                        # The source is deleted below only if it is proven corrupt.
                else:
                    try:
                        t.wait()  # We do this to ensure any exceptions are raised
                        RemoveSource = False
                        DestIsValid.add(t.filename)
                        WrittenToThisLevel.add(t.filename)
                    except Exception as e:
                        RemoveSource = True
                        if t.filename in DestIsValid:
                            DestIsValid.remove(t.filename)
                        # A read or write that failed (OSError: ENOMEM, EIO, an unreadable PNG) leaves a hole.
                        # A tile too small to shrink at this level (ValueError "height and width must be > 0")
                        # has no pixels there and is skipped, as before.
                        if isinstance(e, OSError):
                            output_path = os.path.join(OutputTileDir, t.filename)
                            # Windows reports writing over a folder as "Permission denied": say what is in the way.
                            in_the_way = " (the output is a directory)" if os.path.isdir(output_path) else ""
                            failed_tiles.append(f"{t.inputFile} -> {output_path}: {e}{in_the_way}")
                        else:
                            too_small_tiles.add(t.filename)

                if RemoveSource:
                    level_failed = True
                    # A failed shrink must not leave a partial tile that the next run's
                    # "level is complete" check (it samples one tile) would accept. A folder in the tile's place
                    # is kept: the failure names it.
                    with contextlib.suppress(OSError):
                        os.remove(os.path.join(OutputTileDir, t.filename))
                    # Delete the source only when it is proven corrupt. A source that could not be read (ENOMEM,
                    # an SMB timeout) is kept: the level fails naming it, and the next run reads it again.
                    try:
                        source_is_valid = nornir_shared.images.IsValidImageOrRaise(t.inputFile)
                    except OSError as e:
                        source_is_valid = True
                        failed_tiles.append(f"{t.inputFile}: kept, could not be read to check it: {e}")
                    if not source_is_valid:
                        failed_tiles.append(f"{t.inputFile}: the source is missing, empty or not a valid image; "
                                            "deleted so a rerun can add it again")
                        prettyoutput.LogErr(
                            '\n*** Suspected bad input file to pyramid, deleting the source image.  Rerun scripts to attempt adding the file again.\n')
                        try:
                            os.remove(t.inputFile)
                        except OSError:
                            pass

        if not failed_tiles:
            # Whatever the reason, a source tile with no tile in this level fails the level (no I/O: set arithmetic).
            failed_tiles.extend(f"{os.path.join(InputTileDir, name)}: no tile was built from it"
                                for name in sorted(SourceFileBaseNames - DestIsValid - too_small_tiles))

        if failed_tiles:
            # A level with a hole is served by Viking and read by Assemble: fail the section, naming the tiles,
            # rather than build coarser levels from it. The next run regenerates the missing tiles.
            raise RuntimeError(
                f"BuildTilePyramids: {len(failed_tiles)} tile(s) of level {thisLevePathlStr} under "
                f"{InputPyramidFullPath} could not be built:\n  " + "\n  ".join(failed_tiles))

        WrittenToUpLevel = frozenset(WrittenToThisLevel)
        if WrittenToThisLevel:
            level_writes.append(tilecheck.PyramidLevelWrite(OutputTileDir, float(thisLevel), InputTileDir,
                                                            float(upLevel), WrittenToUpLevel))

        # Only a level whose every tile was written under the rule records its quantization; else it stays stale.
        if crush_target is not None and not level_failed and len(SourceFileBaseNames) > 0:
            if crushlevels.record_level(thisLevelNode, crush_target):
                SavePyramidNode = True

    if crush_rule and crushlevels.update_rule(PyramidNode, filter_node, PyramidNode.Levels):
        SavePyramidNode = True

    if level_writes and tilecheck.is_checked(filter_node, InputPyramidFullPath, Logger):
        # Level 1 is only read here: one listing confirms it still holds every tile (the first source's, if listed)
        level_one_dir = os.path.join(InputPyramidFullPath, LevelFormatStr % 1)
        if FirstSourceListing is not None and FirstSourceListing[0] == level_one_dir:
            level_one_count = len(FirstSourceListing[1][0])
        else:
            level_one_count = len(_image_basenames_in_dir(level_one_dir, PyramidNode.ImageFormatExt))
        tilecheck.check_tile_pyramid_levels(PyramidNode, filter_node, level_writes, level_one_count, job_start,
                                            Logger)

    if pool is not None:
        # pool.shutdown()
        pool = None

    if local_thread_pool is not None:
        # local_thread_pool.shutdown()
        local_thread_pool = None

    if SavePyramidNode:
        return PyramidNode

    return None


def _InsertExistingLevelIfMissing(PyramidNode, Levels):
    """If the first level in the list does not exist, insert it into the list so a source is available to build from"""

    if not PyramidNode.HasLevel(Levels[0]):
        MoreDetailedLevel = PyramidNode.MoreDetailedLevel(Levels[0])
        if MoreDetailedLevel is None:
            raise Exception(
                "No pyramid level available with more detail than %d in %s" % (Levels[0], PyramidNode.FullPath))

        Levels.insert(0, MoreDetailedLevel.Downsample)
    elif PyramidNode.MaxResLevel.Downsample != Levels[0]:
        # There is an existing level.  We will attempt to add a more detailed level is available we will not throw an exception. , so we will continue. Highest resolution is probably already included.
        MoreDetailedLevel = PyramidNode.MoreDetailedLevel(Levels[0])
        if MoreDetailedLevel is not None:
            Levels.insert(0, MoreDetailedLevel.Downsample)

    return Levels


def _SortedNumberListFromLevelsParameter(Levels=None):
    if Levels is None:
        Levels = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    elif isinstance(Levels, str):
        Levels = nornir_shared.misc.SortedListFromDelimited(Levels)
    elif isinstance(Levels, int) or isinstance(Levels, float):
        Levels = [Levels]

    return sorted(Levels)


# def UpdateNode(Parameters, Logger, Node):
#    '''This is a placeholder for patching up volume.xml files on a case-by-case basis'''
# return


def BuildTilesetLevel(SourcePath: str, DestPath: str, DestGridDimensions: tuple[int, int], TileDim: tuple[int, int],
                      FilePrefix: str, FilePostfix: str, pool=None,
                      max_in_flight: int | None = None, **kwargs):
    """ImageMagick tileset assembler — unused fallback, not on the live path (#254).

    Production uses :func:`BuildTilesetLevelWithPillow`. This ImageMagick variant is
    retained for performance comparisons and environments where Pillow is a poor fit;
    nothing in the repo currently calls it. Prefer the Pillow entry point for new work.

    :param SourcePath:
    :param DestPath:
    :param TileDim: (Y, X) Size of cell (tile) in the grid
    :param DestGridDimensions:  (GridDimY,GridDimX) Number of tiles along each axis
    :param FilePrefix:
    :param FilePostfix:
    :param pool: Process/local-machine pool for ``add_process``; defaults to
        ``GetGlobalProcessPool()``.
    :param max_in_flight: Cap on queued-but-unawaited tasks; defaults to
        ``_tileset_max_in_flight_tasks()``.
    """

    os.makedirs(DestPath, exist_ok=True)

    if pool is None:
        # add_process requires a process/local-machine pool; ThreadPool refuses it (#224).
        pool = nornir_pools.GetGlobalProcessPool()

    total_rows = int(DestGridDimensions[0])
    assemble_track_id = "assemble:rows"
    assemble_label = f"Assemble pyramid rows → {os.path.basename(DestPath)}"
    if total_rows:
        report_iterate(assemble_track_id, 0, total_rows, assemble_label, depth=1)

    # Bound queued-but-unawaited tasks. The gate used to run once per row and then wait on
    # only that row's *first* task, which a row enqueues before anything is awaited, so a
    # wide section could queue one `magick montage` subprocess per column before the first
    # wait -- and that wait was near-free because the first task was usually already done.
    # It was also hasattr-gated on `tasks`/`ActiveTasks`, so it did nothing at all for a
    # LocalMachinePool, which exposes neither. Waiting on the oldest outstanding task
    # whenever the window is full keeps the pool fed while capping concurrent subprocesses
    # regardless of grid width or pool type. (#148)
    if max_in_flight is None:
        max_in_flight = _tileset_max_in_flight_tasks()
    in_flight: collections.deque = collections.deque()

    # Merge all the tiles we can find into tiles of the same size
    for iY in range(0, DestGridDimensions[0]):
        for iX in range(0, DestGridDimensions[1]):

            X1 = iX * 2
            X2 = X1 + 1
            Y1 = iY * 2
            Y2 = Y1 + 1

            # OutputFile = FilePrefix + 'X' + nornir_buildmanager.templates.GridTileCoordFormat % iX + '_Y' + nornir_buildmanager.templates.GridTileCoordFormat % iY + FilePostfix
            OutputFile = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, iX, iY, FilePostfix)

            OutputFileFullPath = os.path.join(DestPath, OutputFile)

            # Skip if file already exists
            # if(os.path.exists(OutputFileFullPath)):
            #    continue

            # TopLeft = FilePrefix + 'X' + nornir_buildmanager.templates.GridTileCoordFormat % X1 + '_Y' + nornir_buildmanager.templates.GridTileCoordFormat % Y1 + FilePostfix
            # TopRight = FilePrefix + 'X' + nornir_buildmanager.templates.GridTileCoordFormat % X2 + '_Y' + nornir_buildmanager.templates.GridTileCoordFormat % Y1 + FilePostfix
            # BottomLeft = FilePrefix + 'X' + nornir_buildmanager.templates.GridTileCoordFormat % X1 + '_Y' + nornir_buildmanager.templates.GridTileCoordFormat % Y2 + FilePostfix
            # BottomRight = FilePrefix + 'X' + nornir_buildmanager.templates.GridTileCoordFormat % X2 + '_Y' + nornir_buildmanager.templates.GridTileCoordFormat % Y2 + FilePostfix
            TopLeft = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, X1, Y1, FilePostfix)
            TopRight = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, X2, Y1, FilePostfix)
            BottomLeft = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, X1, Y2, FilePostfix)
            BottomRight = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, X2, Y2, FilePostfix)

            TopLeft = os.path.join(SourcePath, TopLeft)
            TopRight = os.path.join(SourcePath, TopRight)
            BottomLeft = os.path.join(SourcePath, BottomLeft)
            BottomRight = os.path.join(SourcePath, BottomRight)

            nullCount = 0

            if os.path.exists(TopLeft) is False:
                TopLeft = 'null:'
                nullCount += 1
            if os.path.exists(TopRight) is False:
                TopRight = 'null:'
                nullCount += 1
            if os.path.exists(BottomLeft) is False:
                BottomLeft = 'null:'
                nullCount += 1
            if os.path.exists(BottomRight) is False:
                BottomRight = 'null:'
                nullCount += 1

            if nullCount == 4:
                continue

            # Complicated ImageMagick call reads in up to four adjacent tiles, merges them, and shrinks
            # BUG this assumes we only downsample by a factor of two
            #             cmd = ("magick montage " + TopLeft + ' ' + TopRight + ' ' +
            #                   BottomLeft + ' ' + BottomRight +
            #                   ' -geometry %dx%d' % (TileDim[1] / 2, TileDim[0] / 2)
            #                   + ' -set colorspace RGB  -mode Concatenate -tile 2x2 -background black '
            #                   + ' -depth 8 -type Grayscale -define png:format=png8 ' + OutputFileFullPath)
            # prettyoutput.CurseString('Cmd', cmd)
            # prettyoutput.Log(
            # TestOutputFileFullPath = os.path.join(NextLevelNode.FullPath, 'Test_' + OutputFile)

            cmd_template = 'magick montage %(TopLeft)s %(TopRight)s %(BottomLeft)s %(BottomRight)s -geometry %(TileXDim)dx%(TileYDim)d ' + \
                           '-mode Concatenate -tile 2x2 -background black -type Grayscale tif:- | ' \
                           'magick convert tif:- -depth 8 -resize %(TileXDim)dx%(TileYDim)d -set colorspace Gray -type Grayscale -define png:format=png8 %(OutputFile)s'

            # montageBugFixCmd_template = 'magick convert %(OutputFile)s -set colorspace RGB -type Grayscale -resize %(TileXDim)dx%(TileYDim)d %(OutputFile)s'

            cmd = cmd_template % {'TopLeft': TopLeft,
                                  'TopRight': TopRight,
                                  'BottomLeft': BottomLeft,
                                  'BottomRight': BottomRight,
                                  'TileXDim': TileDim[1],
                                  'TileYDim': TileDim[0],
                                  'OutputFile': OutputFileFullPath}

            # montageBugFixCmd_ = 'magick ' + OutputFileFullPath + ' -set colorspace RGB -type Grayscale ' + OutputFileFullPath
            # montageBugFixCmd = montageBugFixCmd_template % {'OutputFile': OutputFileFullPath,
            #                                                'TileXDim': TileDim[1],
            #                                                'TileYDim': TileDim[0]}

            # montageBugFixCmd_template = 
            # task = Pool.add_process(cmd, cmd + " && " + montageBugFixCmd + " && exit", shell=True)
            t = pool.add_process(cmd, cmd + " && exit", shell=True)
            in_flight.append(t)

            while len(in_flight) >= max_in_flight:
                in_flight.popleft().wait()

        # TaskString = "Building tiles for downsample %g" % NextLevelNode.Downsample
        if total_rows:
            report_iterate(assemble_track_id, iY + 1, total_rows, assemble_label, depth=1)

        prettyoutput.Log("\nBeginning Row %d of %d" % (iY + 1, DestGridDimensions[0]))

    if pool is not None:
        pool.wait_completion()


class _TileMover:
    """Moves locally built pyramid tiles to their final path on copy threads, so building the next tile does not wait
    on the share.  ``submit`` blocks once ``2 * workers`` tiles are queued; ``close`` waits for every move and raises the
    first failure, so a level is only complete after ``close`` returns.
    """

    _queue: queue.Queue
    _threads: list[threading.Thread]
    _error: BaseException | None

    def __init__(self, workers: int, destination_dir: str) -> None:
        self._queue = queue.Queue(maxsize=2 * workers)
        self._error = None
        self._destination_dir = destination_dir
        self._threads = [threading.Thread(target=self._run, name=f'tile-mover-{i}', daemon=True)
                         for i in range(workers)]
        for thread in self._threads:
            thread.start()

    def _run(self) -> None:
        pin_directory_for_worker(self._destination_dir)
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                if self._error is None:
                    tileset_functions.copy_tile_to_destination(*job)
            except BaseException as e:
                if self._error is None:
                    self._error = e
            finally:
                self._queue.task_done()

    def submit(self, local_tile: str, destination: str) -> None:
        """Queue a tile move; raises an earlier move's failure instead of queueing more work behind it."""
        if self._error is not None:
            raise self._error
        self._queue.put((local_tile, destination))

    def close(self) -> None:
        """Wait for the queued moves, stop the threads and raise the first failure."""
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            thread.join()
        if self._error is not None:
            raise self._error


# Level attribute set once every parent tile with a child in the finer level was seen on disk
LINEAGE_COMPLETE_ATTRIB = 'LineageComplete'
PYRAMID_IN_MEMORY_ENV = 'NORNIR_PYRAMID_IN_MEMORY'
PYRAMID_MEMORY_FRACTION_ENV = 'NORNIR_PYRAMID_MEMORY_FRACTION'
_DEFAULT_PYRAMID_MEMORY_FRACTION = 0.25
_PYRAMID_TILE_SIZE_MARGIN = 1.25
_PYRAMID_TILE_SIZE_SAMPLES = 8


def pyramid_level_memory_estimate(sample_tile_bytes: Sequence[int], output_tile_count: int) -> int:
    """Bytes needed to hold a pyramid level's encoded tiles, extrapolated from the sizes of a few of its tiles.

    Tiles of a tileset share a dimension and (crushed) a bit depth, so their encoded sizes are close; the mean of the
    sample times the count, plus a margin, is the estimate.  A downsampled tile compresses to about the size of the tiles
    it came from, so the finer level's sizes stand in for the level being built.
    """
    if not sample_tile_bytes:
        return 0
    mean_bytes = sum(sample_tile_bytes) / len(sample_tile_bytes)
    return int(mean_bytes * output_tile_count * _PYRAMID_TILE_SIZE_MARGIN)


def pyramid_memory_budget_bytes() -> int:
    """Bytes of RAM a pyramid level may hold: a fraction of what is available now (``NORNIR_PYRAMID_MEMORY_FRACTION``,
    default 0.25, so four concurrent builds cannot take more than the machine has).  0 when ``NORNIR_PYRAMID_IN_MEMORY``
    turns the feature off or psutil is not installed."""
    if os.environ.get(PYRAMID_IN_MEMORY_ENV, '1').strip().lower() in ('0', 'false', 'no', 'off'):
        return 0
    try:
        import psutil  # type: ignore[reportMissingModuleSource]
    except ImportError:
        return 0
    try:
        fraction = float(os.environ.get(PYRAMID_MEMORY_FRACTION_ENV, _DEFAULT_PYRAMID_MEMORY_FRACTION))
    except ValueError:
        fraction = _DEFAULT_PYRAMID_MEMORY_FRACTION
    return int(psutil.virtual_memory().available * max(0.0, min(fraction, 1.0)))


def pyramid_level_fits_in_memory(source_dir: str, source_names: AbstractSet[str],
                                 memory_inputs: tileset_functions.TileMemoryCache | None,
                                 output_tile_count: int, logger: logging.Logger) -> bool:
    """Whether the next pyramid level's encoded tiles fit in RAM, so it can skip the local temp directory.

    The tile size comes from the held finer level when there is one, otherwise from a few tiles of the source level on
    the share.  The finer level held in memory is already counted out of the available memory.
    """
    budget = pyramid_memory_budget_bytes()
    if budget <= 0:
        return False

    if memory_inputs is not None and len(memory_inputs) > 0:
        sample = [memory_inputs.nbytes // len(memory_inputs)]
    else:
        sample = []
        for name in sorted(source_names)[:_PYRAMID_TILE_SIZE_SAMPLES]:
            try:
                sample.append(os.path.getsize(os.path.join(source_dir, name)))
            except OSError:
                continue
    estimate = pyramid_level_memory_estimate(sample, output_tile_count)
    fits = 0 < estimate <= budget
    logger.info("Pyramid level of %d tiles needs about %.2f GB and %.2f GB may be held: %s", output_tile_count,
                estimate / 1e9, budget / 1e9, "building it in memory" if fits else "building it in the temp directory")
    return fits


def BuildTilesetLevelWithPillow(SourcePath: str, DestPath: str, DestGridDimensions: tuple[int, int], TileDim: tuple[int, int],
                                FilePrefix: str, FilePostfix: str, temp_input_dir: str | None, temp_output_dir: str, pool=None,
                                memory_inputs: tileset_functions.TileMemoryCache | None = None,
                                memory_outputs: tileset_functions.TileMemoryCache | None = None,
                                crush_params: noise_crush.CrushParams | None = None,
                                **kwargs) -> list[tuple[int, int]]:
    """
    :param SourcePath:
    :param DestPath:
    :param DestGridDimensions:
    :param TileDim: Dimensions of tile (Y,X)
    :param temp_input_dir: Temporary directory for input files, if not None, it is assumed to exist
    :param FilePrefix:
    :param FilePostfix:
    :param pool:
    :param memory_inputs: Tiles of the finer level held in RAM; read in preference to the temp directory
    :param memory_outputs: When given, this level's tiles are kept here for the next level and not written to
        ``temp_output_dir``
    :param crush_params: For a crushed tileset, this level's quantization (``crushlevels.level_params``); None
        copies the codes through the shrink
    :return: Parent tile coordinates missing from DestPath after the build.
    """

    ensure_directory(DestPath)
    if memory_outputs is None:
        ensure_directory(temp_output_dir)
    dest_path_abs = os.path.abspath(DestPath)

    temp_input_dir = None if (temp_input_dir is None or not os.path.exists(temp_input_dir)) else temp_input_dir

    tile_workers = _tile_io_worker_count()

    mover = _TileMover(_tile_copy_worker_count(dest_path_abs), dest_path_abs)
    source_tile_names = frozenset(tileset_functions.list_directory_names(SourcePath))
    if not memory_inputs and not any(name.startswith(FilePrefix) and name.endswith(FilePostfix)
                                     for name in source_tile_names):
        # Every output would be skipped as empty space and the level recorded as rebuilt (RC1_Crush, 2026-12-12:
        # FilePrefix Quantized_ over tiles named Raw8_, 254 sections "rebuilt" with no tile written).
        raise ValueError(f"Tileset level {DestPath} not built: {SourcePath} has no tiles named "
                         f"{FilePrefix}X###_Y###{FilePostfix}")

    def process_tile(coords: tuple[int, int], executor: ThreadPoolExecutor):
        """Process a single tile with the given parameters"""
        nonlocal TileDim
        iY, iX = coords
        X1 = iX * 2
        X2 = X1 + 1
        Y1 = iY * 2
        Y2 = Y1 + 1

        OutputFile = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, iX, iY, FilePostfix)
        OutputFileFullPath = os.path.join(DestPath, OutputFile)

        TopLeft = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, X1, Y1, FilePostfix)
        TopRight = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, X2, Y1, FilePostfix)
        BottomLeft = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, X1, Y2, FilePostfix)
        BottomRight = nornir_buildmanager.templates.Current.GridTileName(FilePrefix, X2, Y2, FilePostfix)

        TopLeft = os.path.join(SourcePath, TopLeft)
        TopRight = os.path.join(SourcePath, TopRight)
        BottomLeft = os.path.join(SourcePath, BottomLeft)
        BottomRight = os.path.join(SourcePath, BottomRight)
 
        return tileset_functions.CreateOneTilesetTileWithPillowOverNetwork(
            TileDim,
            TopLeft=TopLeft, TopRight=TopRight,
            BottomLeft=BottomLeft, BottomRight=BottomRight,
            temp_input_dir=temp_input_dir,
            OutputFileFullPath=OutputFileFullPath,
            output_level_temp_dir=temp_output_dir,
            executor=executor,
            move_to_destination=mover.submit,
            source_tile_names=source_tile_names,
            memory_inputs=memory_inputs,
            memory_outputs=memory_outputs,
            crush_params=crush_params)

    try:
        with nornir_pools.InstrumentedThreadPoolExecutor('tile-rows', 
            max_workers=tile_workers,
            initializer=pin_directory_for_worker,
            initargs=(dest_path_abs,),
        ) as executor:
            with nornir_pools.InstrumentedThreadPoolExecutor('tile-tiles', max_workers=tile_workers) as tile_executor:
                # Create a new function with executor pre-bound
                process_tile_with_executor = partial(process_tile, executor=tile_executor)

                # Pipeline one destination row while draining the previous so peak
                # result buffering stays near two rows, not the whole level (#147).
                # (Comment historically said "column"; the outer index is row Y.)
                this_row_tasks: typing.Iterable = ()
                for iY in range(DestGridDimensions[0]):
                    last_row_tasks = this_row_tasks
                    tile_coords = [(iY, iX) for iX in range(DestGridDimensions[1])]
                    this_row_tasks = executor.map(process_tile_with_executor, tile_coords)
                    for _ in last_row_tasks:
                        pass

                for _ in this_row_tasks:
                    pass
        mover.close()
    except BaseException:
        try:
            mover.close()
        except BaseException:
            pass
        raise

    missing_parents = tileset_functions.find_missing_lineage_parent_tiles(
        SourcePath, DestPath, FilePrefix, FilePostfix)
    if missing_parents:
        sample_limit = 10
        sample_names = [
            nornir_buildmanager.templates.Current.GridTileName(FilePrefix, x, y, FilePostfix)
            for x, y in missing_parents[:sample_limit]
        ]
        logging.getLogger(__name__).error(
            "Tileset pyramid level incomplete after build: dest=%s missing %d parent tile(s); examples=%s",
            DestPath,
            len(missing_parents),
            sample_names,
        )
    return missing_parents


def get_temp_dir_for_tileset_level(level: nornir_buildmanager.volumemanager.LevelNode):
    section = level.FindParent('Section')
    section_name = section.Path if section is not None else 'section_root'
    root = level.FindParent('Volume')
    root_name = 'assemble_root' if root is None else os.path.basename(root.Path)

    result = os.path.join(nornir_imageregistration.gettempdir(), 'nornir', 'assemble_tiles', root_name, section_name,
                          os.path.basename(level.FullPath))
    return result


def tileset_final_downsample(width: float, height: float, tile_width: int, tile_height: int) -> int:
    """Downsample of a tileset's coarsest level, for a section *width* x *height* pixels at downsample 1.

    The whole section in one tile, unless that leaves the short side at most half a tile (no tall,
    skinny column tiles): then the short side fills one tile and the long side takes a 1xN row of
    tiles. A 1024x945 section with 1024x1024 tiles ends in one tile; 1024x2048 ends in 1x2 tiles.
    Rounded up to an integer, so the level still fits, because Viking reads Downsample as an int.
    """
    across = width / tile_width
    down = height / tile_height
    long_side = max(across, down)
    short_side = min(across, down)
    fit_both = max(1, math.ceil(long_side))
    if short_side / fit_both > 0.5:
        return fit_both
    return max(1, math.ceil(short_side))


def _set_lineage_complete(level_node: Any, complete: bool) -> None:
    """Set or clear a tileset level's LineageComplete mark, flagging the level so the next save writes it."""
    if complete:
        changed = level_node.attrib.get(LINEAGE_COMPLETE_ATTRIB) != '1'
        level_node.attrib[LINEAGE_COMPLETE_ATTRIB] = '1'
    else:
        changed = level_node.attrib.pop(LINEAGE_COMPLETE_ATTRIB, None) is not None
    if changed:
        crushlevels.mark_attributes_changed(level_node)


def _build_rescaled_tileset_level(source_level, dest_level, source_grid: tuple[int, int],
                                  dest_grid: tuple[int, int], tile_dim: tuple[int, int], file_prefix: str,
                                  file_postfix: str, temp_input_dir: str | None,
                                  memory_inputs: tileset_functions.TileMemoryCache | None,
                                  Logger: logging.Logger,
                                  crush_params: noise_crush.CrushParams | None = None) -> bool:
    """Build *dest_level* by resampling all of *source_level* by source / dest downsample; False when it had no tiles.

    For the coarsest level, whose downsample need not be twice the finer one's, so the 2x2-parent
    rule of :func:`BuildTilesetLevelWithPillow` does not apply. That level's downsample is under twice
    the finer level's, so the finer level is at most about twice the final level's tiles per axis and
    is composed in RAM whole. Tiles are read from memory, the temp directory, then the share.

    :param source_grid: (rows, columns) of the finer level
    :param dest_grid: (rows, columns) of the level built
    :param tile_dim: (height, width) of a tile
    :param crush_params: For a crushed tileset, *dest_level*'s quantization (``crushlevels.level_params``): the
        finer level is decoded to counts, resampled in float and quantized with it. None copies the codes.
    """
    tile_height, tile_width = tile_dim
    composite: Image.Image | None = None
    crush_texts: list[str] = []
    counts: NDArray | None = None  # Level rule: the finer level in counts, each tile decoded with its own chunk
    for iy in range(source_grid[0]):
        for ix in range(source_grid[1]):
            name = nornir_buildmanager.templates.Current.GridTileName(file_prefix, ix, iy, file_postfix)
            data: str | bytes | None = memory_inputs.get(name) if memory_inputs is not None else None
            if data is None:
                for directory in (temp_input_dir, source_level.FullPath):
                    if directory is not None and os.path.isfile(os.path.join(directory, name)):
                        data = os.path.join(directory, name)
                        break
            if data is None:
                continue  # No tile here: empty space at the mosaic's edge
            with Image.open(io.BytesIO(data) if isinstance(data, bytes) else data) as source:
                source.load()
                crush_text = getattr(source, 'text', {}).get(noise_crush.PNG_TEXT_KEY)
                if crush_text:
                    crush_texts.append(crush_text)
                if composite is None:
                    composite = Image.new(source.mode, (source_grid[1] * tile_width, source_grid[0] * tile_height),
                                          color=0)
                composite.paste(source, box=(ix * tile_width, iy * tile_height))
                if crush_params is not None and crush_text:
                    held = noise_crush.CrushParams.from_json(crush_text)
                    if counts is None:  # Empty space is code 0, which decodes to the offset
                        counts = numpy.full((source_grid[0] * tile_height, source_grid[1] * tile_width),
                                            held.offset, dtype=numpy.float32)
                    tile_counts = noise_crush.counts_for_resampling(numpy.asarray(source), held)
                    counts[iy * tile_height:iy * tile_height + tile_counts.shape[0],
                           ix * tile_width:ix * tile_width + tile_counts.shape[1]] = tile_counts

    if composite is None:
        Logger.warning("Tileset level %s not built: level %s has no tiles", dest_level.Downsample,
                       source_level.FullPath)
        return False

    # Resample over an exact box, so a pixel maps by exactly the downsample ratio, not by rounded sizes.
    scale = float(source_level.Downsample) / float(dest_level.Downsample)
    resized_size = (max(1, int(composite.size[0] * scale)), max(1, int(composite.size[1] * scale)))
    resize_box = (0, 0, resized_size[0] / scale, resized_size[1] / scale)
    pnginfo = None
    if counts is not None and crush_params is not None:
        # Level rule: shrink in counts, quantize with this level's own parameters.
        resized = Image.fromarray(noise_crush.resize_counts_to_codes(counts, crush_params, resized_size,
                                                                     box=resize_box))
        del counts
        pnginfo = PngInfo()
        pnginfo.add_text(noise_crush.PNG_TEXT_KEY, noise_crush.level_chunk_text(crush_texts[0], crush_params))
    else:
        resized = composite.resize(resized_size, resample=Image.Resampling.LANCZOS, box=resize_box)
    del composite
    if crush_texts and pnginfo is None:
        # Lanczos rings past the top code at sharp edges; codes above max_code do not exist.
        max_code = noise_crush.CrushParams.from_json(crush_texts[0]).max_code
        codes = numpy.asarray(resized)
        if codes.max() > max_code:
            resized = Image.fromarray(numpy.minimum(codes, max_code).astype(codes.dtype))
        pnginfo = PngInfo()
        pnginfo.add_text(noise_crush.PNG_TEXT_KEY, crush_texts[0])

    canvas = Image.new(resized.mode, (dest_grid[1] * tile_width, dest_grid[0] * tile_height), color=0)
    canvas.paste(resized, box=(0, 0))  # Clipped at the canvas edge: the excess is padding of the finer level
    ensure_directory(dest_level.FullPath)
    for iy in range(dest_grid[0]):
        for ix in range(dest_grid[1]):
            tile_image = canvas.crop((ix * tile_width, iy * tile_height, (ix + 1) * tile_width, (iy + 1) * tile_height))
            encoded = io.BytesIO()
            if pnginfo is not None:
                tile_image.save(encoded, format='PNG', compress_level=noise_crush.PNG_COMPRESS_LEVEL, pnginfo=pnginfo)
            else:
                tile_image.save(encoded, format='PNG', optimize=True)
            name = nornir_buildmanager.templates.Current.GridTileName(file_prefix, ix, iy, file_postfix)
            tileset_functions.copy_tile_to_destination(encoded.getvalue(), os.path.join(dest_level.FullPath, name))
    return True


def _build_final_tileset_level(tile_set_node, source_level, final_downsample: int, finest_grid: tuple[int, int],
                               finest_downsample: float, temp_input_dir: str | None,
                               memory_inputs: tileset_functions.TileMemoryCache | None, force: bool,
                               Logger: logging.Logger, filter_node: Any = None):
    """Build or check the coarsest level, at a downsample that need not be a power of 2 (tileset_final_downsample).

    :param finest_grid: (rows, columns) of the finest level, at *finest_downsample*
    :param force: Rebuild even if the level exists, because *source_level* was rebuilt in this run
    :param filter_node: The tileset's filter; a crushed one quantizes the level with its own parameters (crushlevels)
    :returns: (generator return value) the level node when this call wrote its tiles, else None
    """
    grid = (math.ceil(finest_grid[0] * finest_downsample / final_downsample),
            math.ceil(finest_grid[1] * finest_downsample / final_downsample))
    new_level_node = nornir_buildmanager.volumemanager.LevelNode.Create(final_downsample)
    [added, level] = tile_set_node.UpdateOrAddChildByAttrib(new_level_node, 'Downsample')
    if not added:
        if level.GridDimX != grid[1] or level.GridDimY != grid[0]:
            force = True
        elif not force:
            valid, _reason = level.IsValid()
            force = not valid or not crushlevels.level_is_current(level, filter_node)
        if not force:
            return None
        level.Clean("Final tileset level is out of date")
        [added, level] = tile_set_node.UpdateOrAddChildByAttrib(new_level_node, 'Downsample')
    level.GridDimX = grid[1]
    level.GridDimY = grid[0]
    yield tile_set_node
    level_crush = crushlevels.level_params(filter_node, final_downsample)
    built = _build_rescaled_tileset_level(
        source_level, level, (int(source_level.GridDimY), int(source_level.GridDimX)), grid,
        (tile_set_node.TileYDim, tile_set_node.TileXDim), tile_set_node.FilePrefix, tile_set_node.FilePostfix,
        temp_input_dir, memory_inputs, Logger, crush_params=level_crush)
    # Every tile of the grid was written from the whole finer level
    _set_lineage_complete(level, built)
    if built and level_crush is not None:
        crushlevels.record_level(level, level_crush)
    yield tile_set_node
    prettyoutput.Log(f"\nTileset level {final_downsample} completed")
    return level if built else None


def _clean_levels_past_final(tile_set_node, final_downsample: float) -> bool:
    """Clean the tileset levels coarser than *final_downsample*: their tiles on disk and their <Level> entries.

    A pyramid built before the final-level rule (tileset_final_downsample) went on to coarser power-of-2
    levels; Viking would still list them. Locked levels and no-delete mode are respected by Clean.

    :returns: True when a level was cleaned, so the caller saves the tileset
    """
    stale = [level for level in tile_set_node.Levels if float(level.Downsample) > final_downsample]
    for level in stale:
        level.Clean(f"Tileset level {level.Downsample:g} is past the coarsest level {final_downsample:g}")
    return len(stale) > 0


# OK, now build/check the remaining levels of the tile pyramids
def BuildTilesetPyramid(tile_set_node, HighestDownsample=None, pool=None, Logger: logging.Logger | None = None, **kwargs):
    """@TileSetNode"""
    if Logger is None:
        Logger = logging.getLogger(__name__)

    try:
        yield from _build_tileset_pyramid_levels(
            tile_set_node, HighestDownsample=HighestDownsample, pool=pool, Logger=Logger, **kwargs)
    finally:
        nornir_pools.ReleaseStagePools()


def _build_tileset_pyramid_levels(tile_set_node, HighestDownsample=None, pool=None, Logger: logging.Logger | None = None,
                                  **kwargs):
    if Logger is None:
        Logger = logging.getLogger(__name__)

    MinResolutionLevel = tile_set_node.MaxResLevel
    # Crushed tilesets: each level coarser than 1 is quantized with its own step (crushlevels); a level built before
    # the rule, or with another histogram, is rebuilt.
    filter_node = tile_set_node.FindParent('Filter')

    input_temp_dir = get_temp_dir_for_tileset_level(MinResolutionLevel)
    temp_level_paths = [input_temp_dir]  # Paths to levels we generate to ensure temp directories are cleaned later
    memory_inputs: tileset_functions.TileMemoryCache | None = None  # The finer level, when it was built in memory

    TileWidth = tile_set_node.TileXDim
    TileHeight = tile_set_node.TileYDim

    # The coarsest level (tileset_final_downsample) from the finest level's grid; partial edge tiles make
    # the section size an overestimate of at most one tile per axis.
    final_downsample: int | None = None
    finest_grid = (0, 0)
    finest_downsample = float(MinResolutionLevel.Downsample)
    if hasattr(MinResolutionLevel, 'GridDimX') and hasattr(MinResolutionLevel, 'GridDimY'):
        finest_grid = (int(MinResolutionLevel.GridDimY), int(MinResolutionLevel.GridDimX))
        final_downsample = tileset_final_downsample(finest_grid[1] * TileWidth * finest_downsample,
                                                    finest_grid[0] * TileHeight * finest_downsample,
                                                    TileWidth, TileHeight)
    pyramid_complete = False  # True when the power-of-2 levels stopped at the final downsample
    level_rebuilt = False  # The current MinResolutionLevel was (re)built in this run
    job_start = time.time()  # The post-stage tile check requires every tile it samples to be written after this
    built_levels: list[tuple[Any, Any]] = []  # (level, the finer level it was built from) written in this run

    while MinResolutionLevel is not None:

        # The grid attributes are missing if the meta-data was created but there are no tiles
        if not (hasattr(MinResolutionLevel, 'GridDimX') and hasattr(MinResolutionLevel, 'GridDimY')):
            prettyoutput.Log("Tileset incomplete: " + tile_set_node.FullPath)
            break

        if HighestDownsample is not None and (MinResolutionLevel.Downsample >= float(HighestDownsample)):
            break

        # Power-of-2 levels stop before passing the coarsest level's downsample
        if final_downsample is None or MinResolutionLevel.Downsample * 2 > final_downsample:
            pyramid_complete = True
            break

        ShrinkFactor = 0.5
        newYDim = float(MinResolutionLevel.GridDimY) * ShrinkFactor
        newXDim = float(MinResolutionLevel.GridDimX) * ShrinkFactor

        newXDim = int(math.ceil(newXDim))
        newYDim = int(math.ceil(newYDim))

        # Need to call ir-assemble
        new_level_node = nornir_buildmanager.volumemanager.LevelNode.Create(MinResolutionLevel.Downsample * 2)
        [added, NextLevelNode] = tile_set_node.UpdateOrAddChildByAttrib(new_level_node, 'Downsample')

        output_temp_dir = get_temp_dir_for_tileset_level(NextLevelNode)

        if added is True:
            NextLevelNode.GridDimX = newXDim
            NextLevelNode.GridDimY = newYDim
            yield tile_set_node
        elif NextLevelNode.GridDimX != newXDim or NextLevelNode.GridDimY != newYDim:
            # If the level already exists, but the dimensions do not match, we need to regenerate it.
            # Clean only this level directory — never rmtree(dirname(level)), which would delete
            # the whole Tileset (including VolumeData.xml and other levels).
            Logger.warning(
                f"Tileset level {NextLevelNode.Downsample} already exists but dimensions do not match requested size.  Cleaning tileset and rebuilding at {newYDim}x{newXDim}")
            NextLevelNode.Clean("Tileset dimensions do not match requested tile size")
            [added, NextLevelNode] = tile_set_node.UpdateOrAddChildByAttrib(new_level_node, 'Downsample')
            ensure_directory(tile_set_node.FullPath)
            ensure_directory(NextLevelNode.FullPath)
            NextLevelNode.GridDimX = newXDim
            NextLevelNode.GridDimY = newYDim
        else:
            # Check if the tile size matches the tileset, if not, delete the layer and regenerate
            random_tile = tile_set_node.GetTileAtLevel(NextLevelNode)
            if random_tile is not None:
                first_tile_size = nornir_imageregistration.GetImageSize(random_tile)
                if first_tile_size[0] != TileWidth or first_tile_size[1] != TileHeight:
                    Logger.warning(
                        f"Tileset tile file actual size did not match requested tile size or meta-data size.  Cleaning tileset and rebuilding at {tile_set_node.TileXDim}x{tile_set_node.TileYDim}")
                    NextLevelNode.Clean("Tileset dimensions do not match requested tile size")
                    nornir_shared.files.rmtree(input_temp_dir)  # Delete any temporary files
                    [added, NextLevelNode] = tile_set_node.UpdateOrAddChildByAttrib(new_level_node, 'Downsample')
                    NextLevelNode.GridDimX = newXDim
                    NextLevelNode.GridDimY = newYDim
            else:
                nornir_shared.files.rmtree(input_temp_dir)  # Delete any temporary files

        # Check to make sure the level hasn't already been generated and we've just missed the
        [Valid, Reason] = NextLevelNode.IsValid()
        if Valid and not crushlevels.level_is_current(NextLevelNode, filter_node):
            Valid = False
            Logger.info("Tileset level %s was quantized before the level rule; rebuilding it: %s",
                        NextLevelNode.Downsample, NextLevelNode.FullPath)
        if Valid and NextLevelNode.attrib.get(LINEAGE_COMPLETE_ATTRIB) != '1':
            # IsValid spot-checks one tile of the last column, so a run killed mid-level looks complete. Every parent
            # tile with a source tile in the finer level must exist (RC1_Crush 194: levels 2+ about half built).
            # Listing both levels on the share costs about 10 s per section, so a level that passed is marked and
            # not listed again (the mark goes with the level node when the level is cleaned or rebuilt).
            missing_parents = tileset_functions.find_missing_lineage_parent_tiles(
                MinResolutionLevel.FullPath, NextLevelNode.FullPath, tile_set_node.FilePrefix, tile_set_node.FilePostfix)
            if missing_parents:
                Valid = False
                Logger.warning("Tileset level %s is missing %d of its tiles; rebuilding it: %s",
                               NextLevelNode.Downsample, len(missing_parents), NextLevelNode.FullPath)
            else:
                _set_lineage_complete(NextLevelNode, True)
                yield tile_set_node
        if not Valid:
            temp_level_paths.append(output_temp_dir)

            # Keep this level's tiles in RAM for the next level whenever they all fit, otherwise stage them in the
            # temp directory.  The share only ever receives the final copy (the mover).
            memory_outputs: tileset_functions.TileMemoryCache | None = None
            if pyramid_level_fits_in_memory(
                    MinResolutionLevel.FullPath,
                    frozenset(tileset_functions.list_directory_names(MinResolutionLevel.FullPath))
                    if memory_inputs is None else frozenset(),
                    memory_inputs, newXDim * newYDim, Logger):
                memory_outputs = tileset_functions.TileMemoryCache()

            # XMLOutput = os.path.join(NextLevelNode, os.path.basename(XmlFilePath))
            _set_lineage_complete(NextLevelNode, False)
            missing_after_build = BuildTilesetLevelWithPillow(MinResolutionLevel.FullPath, NextLevelNode.FullPath,
                                        DestGridDimensions=(newYDim, newXDim),
                                        TileDim=(tile_set_node.TileYDim, tile_set_node.TileXDim),
                                        FilePrefix=tile_set_node.FilePrefix,
                                        FilePostfix=tile_set_node.FilePostfix,
                                        temp_input_dir=input_temp_dir,
                                        temp_output_dir=output_temp_dir,
                                        pool=pool,
                                        memory_inputs=memory_inputs,
                                        memory_outputs=memory_outputs,
                                        crush_params=crushlevels.level_params(filter_node, NextLevelNode.Downsample))
            if memory_inputs is not None:
                memory_inputs.clear()  # Whatever the level did not consume is not needed again
            memory_inputs = memory_outputs
            _set_lineage_complete(NextLevelNode, not missing_after_build)
            level_params = crushlevels.level_params(filter_node, NextLevelNode.Downsample)
            if level_params is not None:
                crushlevels.record_level(NextLevelNode, level_params)

            # This was a lot of work, make sure it is saved before queueing the next level
            yield tile_set_node
            prettyoutput.Log("\nTileset level %d completed" % NextLevelNode.Downsample)
            level_rebuilt = True
            built_levels.append((NextLevelNode, MinResolutionLevel))
        else:
            logging.info("Level was already generated " + str(tile_set_node))
            if memory_inputs is not None:
                memory_inputs.clear()
            memory_inputs = None  # The next level reads this one from the share
            level_rebuilt = False

        input_temp_dir = output_temp_dir
        MinResolutionLevel = NextLevelNode

    if (pyramid_complete and final_downsample is not None and final_downsample > MinResolutionLevel.Downsample
            and (HighestDownsample is None or final_downsample <= float(HighestDownsample))):
        final_level = yield from _build_final_tileset_level(
            tile_set_node, MinResolutionLevel, final_downsample, finest_grid, finest_downsample,
            input_temp_dir, memory_inputs, force=level_rebuilt, Logger=Logger, filter_node=filter_node)
        if final_level is not None:
            built_levels.append((final_level, MinResolutionLevel))
    if memory_inputs is not None:
        memory_inputs.clear()

    if final_downsample is not None and \
            _clean_levels_past_final(tile_set_node, max(float(final_downsample), finest_downsample)):
        yield tile_set_node

    tilecheck.check_tileset_levels(tile_set_node, filter_node, built_levels, job_start, Logger)

    if crushlevels.rule_applies(filter_node) and \
            crushlevels.update_rule(tile_set_node, filter_node, tile_set_node.Levels):
        yield tile_set_node

    tileset_functions.ClearTempDirectories(temp_level_paths)
    return
