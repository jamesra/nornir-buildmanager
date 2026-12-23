"""
Created on Aug 27, 2013

@author: u0490822
"""

import logging
import importlib
import os
from typing import Any

from nornir_buildmanager.exceptions import NornirUserException
import nornir_buildmanager.operations.tile
from nornir_buildmanager.volumemanager import *
import nornir_shared
from nornir_shared import *


def _blob_filter_module():
    return importlib.import_module("nornir_imageregistration.blob_filter")


def _run_python_blob(InputImagePath: str,
                     OutputImagePath: str,
                     Radius: int,
                     Median: int,
                     Max: float,
                     InputMaskPath: str | None):
    return _blob_filter_module().BlobFilterImageFile(
        InputImagePath,
        OutputImagePath,
        radius=Radius,
        median_radius=Median,
        max_value=Max,
        mask_path=InputMaskPath,
        return_diagnostics=True)


# Blob filter defaults for direct callers: the same values as Pipelines.xml's -Radius/-Median/-Max defaults
# (James, 2026-12-22, review q002323). Pipelines.xml is the source; keep these equal to it.
BLOB_DEFAULT_RADIUS: int = 9
BLOB_DEFAULT_MEDIAN: int = 7
BLOB_DEFAULT_MAX: int = 3


def CreateBlobFilter(Parameters: dict[str, Any], Logger: logging.Logger,
                     InputFilter: FilterNode,
                     OutputFilterName: str, ImageExtension: str | None = None,
                     **kwargs) -> XElementWrapper | None:
    """@FilterNode.  Create  a new filter which has been processed with blob"""
    Radius = Parameters.get('r', str(BLOB_DEFAULT_RADIUS))
    Median = Parameters.get('median', str(BLOB_DEFAULT_MEDIAN))
    Max = Parameters.get('max', str(BLOB_DEFAULT_MAX))
    if ImageExtension is None:
        ImageExtension = '.png'

    if hasattr(ImageSetNode, 'Type'):  # type: ignore[attr-defined]
        MangledName = misc.GenNameFromDict(Parameters) + ImageSetNode.Type  # type: ignore[attr-defined]
    else:
        MangledName = misc.GenNameFromDict(Parameters)

    PyramidLevels = nornir_shared.misc.SortedListFromDelimited(kwargs.get('Levels', [1, 2, 4, 8, 16, 32, 64, 128, 256]))

    ###########################################
    # STOPPED HERE.  NEED TO CREATE A FILTER  #
    ###########################################
    SaveFilterNode = False
    (SaveFilterNode, OutputFilterNode) = InputFilter.Parent.UpdateOrAddChildByAttrib(  # type: ignore[union-attr]
        FilterNode.Create(Name=OutputFilterName), "Name")

    # DownsampleSearchTemplate = "Level[@Downsample='%(Level)d']/Image"

    OutputBlobName = OutputFilterNode.DefaultImageName(ImageExtension)

    BlobImageSet = OutputFilterNode.Imageset

    # OutputImageSet.

    # BlobSetNode = VolumeManagerETree.ImageSetNode.Create('blob', MangledName, 'blob', {'MaskName' :  ImageSetNode.MaskName})
    # [added, BlobSetNode] = FilterNode.UpdateOrAddChildByAttrib(BlobSetNode, 'Path')
    # BlobSetNode.MaskName = ImageSetNode.MaskName

    os.makedirs(BlobImageSet.FullPath, exist_ok=True)

    # BlobSetNode.Type = ImageSetNode.Type + '_' + MangledName

    thisLevel = PyramidLevels[0]
    assembled_references = (InputFilter.Imageset, InputFilter.MaskImageset)
    finer_source = nornir_buildmanager.operations.tile.finest_current_finer_image(
        OutputFilterNode.Imageset,
        float(thisLevel),
        reference_image_sets=assembled_references)

    # DownsampleSearchString = DownsampleSearchTemplate % {'Level': thisLevel}
    # InputMaskLevelNode = MaskSetNode.find(DownsampleSearchString)

    InputImageNode = None
    BlobImageNode = OutputFilterNode.Imageset.GetImage(thisLevel)
    recorded_input_checksum = None if BlobImageNode is None else BlobImageNode.attrib.get('InputImageChecksum')
    leveled_checksum = None
    skip_blob_generate = finer_source is not None

    if not skip_blob_generate:
        try:
            InputImageNode = InputFilter.GetOrCreateImage(thisLevel)
        except NornirUserException as e:
            prettyoutput.LogErr("Missing input level nodes for blob level: " + str(thisLevel))
            Logger.error("Missing input level nodes for blob level: " + str(thisLevel) + ' ' + InputFilter.FullPath)
            return

        if InputImageNode is None:
            prettyoutput.LogErr("Missing input level nodes for blob level: " + str(thisLevel))
            Logger.error("Missing input level nodes for blob level: " + str(thisLevel) + ' ' + InputFilter.FullPath)
            return

        InputMaskPath = None
        if InputFilter.HasMask:
            try:
                InputMaskImageNode = InputFilter.GetOrCreateMaskImage(thisLevel)
            except NornirUserException:
                # The mask is optional here; a mask pyramid that cannot reach this
                # level must not abort blob creation for the leveled image.
                Logger.warning("No mask image available at blob level %s for %s",
                               str(thisLevel), InputFilter.FullPath)
                InputMaskImageNode = None

            if InputMaskImageNode is not None and not os.path.exists(InputMaskImageNode.FullPath):
                InputMaskImageNode = None

            if not InputMaskImageNode is None:
                OutputFilterNode.MaskName = InputFilter.MaskName
                InputMaskPath = InputMaskImageNode.FullPath

        # Compare the raw attrib. ImageNode.InputImageChecksum aliases InputTransformChecksum.
        leveled_checksum = str(InputImageNode.Checksum) if InputImageNode.Checksum is not None else None
        if (BlobImageNode is not None
                and recorded_input_checksum is not None
                and leveled_checksum is not None
                and recorded_input_checksum != leveled_checksum):
            BlobImageNode.Clean(
                reason="InputImageChecksum = %s unequal to target value of %s" % (
                    recorded_input_checksum, leveled_checksum))
            BlobImageNode = None

        if BlobImageNode is None:
            try:
                BlobImageNode = OutputFilterNode.Imageset.GetOrCreateImage(thisLevel, OutputBlobName, GenerateData=False)
            except NornirUserException as e:
                prettyoutput.Log("Missing input blob image for blob level: " + str(thisLevel))
                Logger.warning("Missing input blob image for blob level: " + str(thisLevel) + ' ' + InputFilter.FullPath)
                return

    will_generate_blob = (
        not skip_blob_generate
        and BlobImageNode is not None
        and not os.path.exists(BlobImageNode.FullPath))
    if will_generate_blob:
        os.makedirs(os.path.dirname(BlobImageNode.FullPath), exist_ok=True)

        try:
            diagnostics = nornir_buildmanager.operations.tile._run_with_numpy_fallback(
                lambda: _run_python_blob(
                    InputImageNode.FullPath,
                    BlobImageNode.FullPath,
                    Radius=int(Radius),
                    Median=int(Median),
                    Max=float(Max),
                    InputMaskPath=InputMaskPath),
                "Blob filter " + BlobImageNode.FullPath, Logger)

            if diagnostics is not None and Logger is not None:
                Logger.info("Created blob image with python backend=%s numpy_fallback=%s",
                            diagnostics.backend, diagnostics.used_numpy_fallback)
        except Exception:
            SaveFilterNode = False
            raise

        if not os.path.exists(BlobImageNode.FullPath):
            SaveFilterNode = False
            raise NornirUserException("Unable to create blob image at path: %s" % BlobImageNode.FullPath)

        SaveFilterNode = True

    if (not skip_blob_generate
            and BlobImageNode is not None
            and leveled_checksum is not None
            and BlobImageNode.attrib.get('InputImageChecksum') != leveled_checksum):
        BlobImageNode.attrib['InputImageChecksum'] = leveled_checksum
        BlobImageNode.AttributesChanged = True
        SaveFilterNode = True

    BlobPyramidImageSet = nornir_buildmanager.operations.tile.BuildImagePyramid(
        OutputFilterNode.Imageset,
        reference_image_sets=assembled_references,
        **kwargs)
    SaveFilterNode = SaveFilterNode or (not BlobPyramidImageSet is None)

    if SaveFilterNode:
        return InputFilter.Parent

    return None
