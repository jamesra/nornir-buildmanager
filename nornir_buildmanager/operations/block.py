"""
Created on Jun 22, 2012

@author: Jamesan
"""
import collections
import concurrent.futures
import contextlib
import copy
import datetime
import math
import logging
import os
import re
import filecmp
import shutil
from dataclasses import dataclass
import numpy as np
import subprocess
import time
import typing
from enum import Enum
from xml.parsers.expat import ExpatError

from nornir_buildmanager.exceptions import AllBrutePosesAmbiguousError, MissingMaskError, NornirUserException
import nornir_buildmanager.no_delete as _no_delete_mod
from nornir_buildmanager.metadatautils import *
import nornir_buildmanager.operations.helpers.mosaicvolume as mosaicvolume
import nornir_buildmanager.operations.helpers.stosgroupvolume as stosgroupvolume
import nornir_buildmanager.operations.stosgroup_workers as stosgroup_workers
from nornir_buildmanager.operations import stos_brute_pairs
from nornir_buildmanager.operations.stosmap import format_cycle, require_existing_center_section
from nornir_buildmanager.operations.pixel_spacing_overrides import (
    PixelSpacingOverride, PixelSpacingOverrides, load_pixel_spacing_overrides)
from nornir_buildmanager.operations.stos_scan import (
    iter_stos_group_transforms,
    report_stos_work_progress,
)
from nornir_buildmanager.operations.transform_refine_orchestrator import TransformRefineOrchestrator
from nornir_buildmanager.validation import transforms
from nornir_buildmanager.volumemanager import *
from nornir_buildmanager.volumemanager import link_prefetch, save_throttle
import nornir_imageregistration
from nornir_imageregistration import assemble, local_distortion_correction, mosaic
from nornir_imageregistration.background_file_writer import BackgroundFileWriter
from nornir_imageregistration.files import stosfile
from nornir_imageregistration.refine_shared import image_prefetch
import nornir_imageregistration.stos_quality as stos_quality
from nornir_imageregistration.transforms import *
from nornir_imageregistration.views import TransformWarpView
import nornir_imageregistration.settings
import nornir_pools
from nornir_shared import files, misc, plot, prettyoutput
from nornir_shared.histogram import Histogram
import nornir_shared
from nornir_imageregistration.settings import AngleSearchRange
from nornir_buildmanager.progress import report_iterate, report_iterate_complete




def _resolve_min_blend(min_blend: float | None,
                       linear_blend_factor: float | None) -> float | None:
    """Accept deprecated linear_blend_factor pipeline kwarg as min_blend."""
    if linear_blend_factor is not None:
        if min_blend is not None and min_blend != linear_blend_factor:
            raise ValueError("min_blend and linear_blend_factor disagree")
        if min_blend is None:
            return linear_blend_factor
    return min_blend


def _resolve_slice_to_volume_blend_params(
        no_linear_blend: bool,
        min_blend: float | None,
        travel_limit: float | None,
        max_blend: float | None,
        linear_blend_factor: float | None) -> tuple[float | None, float | None, float | None]:
    """Apply -NoLinearBlend and resolve deprecated linear_blend_factor alias."""
    if no_linear_blend:
        return None, None, None
    return _resolve_min_blend(min_blend, linear_blend_factor), travel_limit, max_blend


def _get_stos_group_pool(pool_name: str, workers: int | None):
    """Return a process pool for STOS group work, or None for serial execution."""
    workers = stosgroup_workers.resolve_stos_group_workers(workers)
    if workers == 1:
        return None
    return nornir_pools.GetLocalMachinePool(pool_name, num_threads=workers)


@contextlib.contextmanager
def _ensure_stage_pools_released():
    """Release stage pools even when the stage raises (#142)."""
    try:
        yield
    finally:
        nornir_pools.ReleaseStagePools()


@dataclass(frozen=True, slots=True)
class _LinearBlendParams:
    """Linear-blend pipeline parameters that travel together through one blend stage."""

    min_blend: float | None
    travel_limit: float | None
    reblend_iterations: int | None
    reblend_tolerance: float | None
    max_blend: float | None

    @property
    def enabled(self) -> bool:
        """True when a min_blend or travel_limit asks for terminal linear blending."""
        return self.min_blend is not None or self.travel_limit is not None

    def is_matched(self, node: typing.Any, chain_consistent_linear: bool) -> bool:
        """True when the parameters stamped on ``node`` match these values."""
        return node.IsLinearBlendParamsMatched(
            self.min_blend,
            self.travel_limit,
            self.reblend_iterations,
            self.reblend_tolerance,
            max_blend=self.max_blend,
            chain_consistent_linear=chain_consistent_linear)

    def stamp(self, node: TransformNode, chain_consistent_linear: bool) -> None:
        """Persist these parameters on ``node`` so a later run can detect a change."""
        node.SetLinearBlendParams(
            self.min_blend,
            self.travel_limit,
            self.reblend_iterations,
            self.reblend_tolerance,
            max_blend=self.max_blend,
            chain_consistent_linear=chain_consistent_linear)


@dataclass
class _LinearBlendJobContext:
    """Main-process metadata for one linear-blend job."""

    output_stos_node: TransformNode
    input_transform_node: TransformNode
    output_group_node: StosGroupNode


@dataclass
class _ScaleStosJobContext:
    """Main-process metadata for one scale STOS job."""

    output_stos_node: TransformNode
    input_transform_node: TransformNode
    output_group_node: StosGroupNode
    input_stos_path: str


@dataclass
class _RefineStosJobContext:
    """Main-process metadata for one STOS grid refine job."""

    output_stos_node: TransformNode
    input_transform_node: TransformNode
    output_section_mapping_node: SectionMappingsNode
    output_group_node: StosGroupNode
    control_filter: FilterNode
    mapped_filter: FilterNode
    output_file: str
    output_type: str
    use_masks: bool
    downsample: int
    mapped_section: int
    control_section: int
    input_stos_path: str
    input_stos_checksum: str
    output_stos_path: str
    manual_path: str | None
    decision: stosgroup_workers.RefineScanDecision
    decision_reason: str


def _stos_image_check_snapshot(
        stos_node: TransformNode,
        checksum_attr: str,
        image_node: ImageNode | None) -> stosgroup_workers.ImageCheckSnapshot:
    """Capture checksum/path facts for one STOS input image or mask."""
    if image_node is None:
        return stosgroup_workers.ImageCheckSnapshot(
            stored_checksum='',
            image_checksum=None,
            image_path=None,
        )
    return stosgroup_workers.ImageCheckSnapshot(
        stored_checksum=stos_node.attrib.get(checksum_attr, '') or '',
        image_checksum=getattr(image_node, 'Checksum', None),
        image_path=getattr(image_node, 'FullPath', None),
    )


def _build_refine_image_check_snapshots(
        output_group_node: StosGroupNode,
        stos_node: TransformNode,
        control_filter: FilterNode,
        mapped_filter: FilterNode,
        use_masks: bool) -> tuple[stosgroup_workers.ImageCheckSnapshot, ...]:
    """Build path-based image/mask check snapshots for refine scan decisions."""
    try:
        control_image = control_filter.GetOrCreateImage(output_group_node.Downsample)
        mapped_image = mapped_filter.GetOrCreateImage(output_group_node.Downsample)
    except NornirUserException:
        return (
            stosgroup_workers.ImageCheckSnapshot('', None, None),
            stosgroup_workers.ImageCheckSnapshot('', None, None),
        )

    checks: list[stosgroup_workers.ImageCheckSnapshot] = [
        _stos_image_check_snapshot(stos_node, 'ControlImageChecksum', control_image),
        _stos_image_check_snapshot(stos_node, 'MappedImageChecksum', mapped_image),
    ]
    if use_masks:
        checks.append(_stos_image_check_snapshot(
            stos_node, 'ControlMaskImageChecksum',
            control_filter.GetMaskImage(output_group_node.Downsample)))
        checks.append(_stos_image_check_snapshot(
            stos_node, 'MappedMaskImageChecksum',
            mapped_filter.GetMaskImage(output_group_node.Downsample)))
    return tuple(checks)


# LinearBlendStosGroup never uses composed rigid slice-to-slice chains; stamp and match False
# so a chain-consistent SliceToVolume stamp cannot be silently reused (#144 / C08-B008).
_LINEAR_BLEND_CHAIN_CONSISTENT = False


def _linear_blend_params_matched(output_stos_node: TransformNode,
                                 blend: _LinearBlendParams) -> bool:
    """True when stored linear-blend params match this stage (always non-chain)."""
    return blend.is_matched(output_stos_node, _LINEAR_BLEND_CHAIN_CONSISTENT)


def _apply_linear_blend_job(context: _LinearBlendJobContext,
                            result: stosgroup_workers.LinearBlendResult,
                            blend: _LinearBlendParams) -> None:
    """Update volume metadata after a linear-blend worker completes."""
    blend.stamp(context.output_stos_node, _LINEAR_BLEND_CHAIN_CONSISTENT)
    context.output_stos_node.ResetChecksum()
    context.output_stos_node.SetTransform(context.input_transform_node)


def _scale_stos_output_stale(input_transform_node: TransformNode,
                             output_stos_node: TransformNode) -> bool:
    """Return True when a scaled output .stos should be regenerated from the input."""
    if not output_stos_node.IsInputTransformMatched(input_transform_node):
        return True
    if not os.path.exists(output_stos_node.FullPath):
        return True
    return files.IsOutdated(input_transform_node.FullPath, output_stos_node.FullPath)


def _apply_scale_stos_job(context: _ScaleStosJobContext,
                          result: stosgroup_workers.ScaleStosResult) -> None:
    """Update volume metadata after a scale STOS worker completes."""
    if not result.generated:
        shutil.copyfile(context.input_stos_path, context.output_stos_node.FullPath)
    context.output_stos_node.ResetChecksum()
    context.output_stos_node.SetTransform(context.input_transform_node)




def SectionNumberKey(SectionNodeA) -> int:
    """Sort section nodes by number"""
    val = SectionNodeA.get('Number', 0)
    return int(val) if val is not None else 0


def SectionNumberCompare(SectionNodeA, SectionNodeB) -> int:
    """Sort section nodes by number"""
    a_val = SectionNodeA.get('Number', 0)
    b_val = SectionNodeB.get('Number', 0)
    a = int(a_val) if a_val is not None else 0
    b = int(b_val) if b_val is not None else 0
    return (a > b) - (a < b)


def _GetCenterSection(Parameters, mapping_node: nornir_buildmanager.volumemanager.StosMapNode) -> int | None:
    """Returns the number of the center section from the Block Node if possible, otherwise it checks the parameters.  Returns None if unspecified"""

    _center = Parameters.get('CenterSection', None)
    if _center is not None:
        try:
            return int(_center)
        except (TypeError, ValueError):
            pass

    CenterSection = mapping_node.CenterSection
    if CenterSection is not None:
        return mapping_node.CenterSection

    return CenterSection


def UpdateStosMapWithRegistrationTree(StosMap: nornir_buildmanager.volumemanager.StosMapNode,
                                      RT: registrationtree.RegistrationTree, Mirror: bool, Logger):
    """Adds any mappings missing in the StosMap with those from the registration tree
    @param StosMap StosMap: The Slice-to-slice mapping node to update
    @param registrationtree RT: The registration tree with new mappings
    @param bool Mirror: Remove all mappings that are not found in the registration tree
    @param Logger Logger: A logger class with an info method
     """

    # Part one, add all RT mappings to the existing nodes
    Modified = False
    mappings = list(StosMap.Mappings)

    if Mirror:
        for m in mappings:
            StosMap.remove(m)
            Modified = True
    else:
        for mapping in mappings:
            control = mapping.Control
            if control is None:
                continue
            rt_node = RT.Nodes.get(control, None)
            if not rt_node:
                Logger.info("Removing mapping missing from registration tree: " + str(mapping))
                StosMap.remove(mapping)
                Modified = True
                continue

            known_mappings = mapping.Mapped
            for rt_mapped in rt_node.Children:
                if rt_mapped.SectionNumber not in known_mappings:
                    Modified = True
                    mapping.AddMapping(rt_mapped.SectionNumber)

    # Part two, create nodes existing in the RT but not the StosMap
    for rt_node in list(RT.Nodes.values()):

        if len(rt_node.Children) == 0:
            continue

        known_mappings = StosMap.GetMappingsForControl(rt_node.SectionNumber)
        mappingNode = next(known_mappings, None)
        if mappingNode is None:
            # Create a mapping
            mappingNode = nornir_buildmanager.volumemanager.mappingnode.MappingNode.Create(rt_node.SectionNumber, None)
            StosMap.append(mappingNode)
            Logger.info("\tAdded Center %d" % rt_node.SectionNumber)
            Modified = True

        for rt_mapped in rt_node.Children:
            if rt_mapped.SectionNumber not in mappingNode.Mapped:
                mappingNode.AddMapping(rt_mapped.SectionNumber)
                Logger.info("\tAdded %d <- %d" % (rt_node.SectionNumber, rt_mapped.SectionNumber))
                Modified = True

    # Part three, remove nodes existing in the StosMap, but not the RT.
    # list(): removing while iterating the live children would skip the next mapping.
    for mapping in list(StosMap.Mappings):
        control_section = mapping.Control
        if control_section not in RT.Nodes:
            StosMap.RemoveMapping(control_section)  # type: ignore[arg-type]
            Logger.info(f"\tRemoved missing control section {control_section}")
            Modified = True
            continue

        rt_node = RT.Nodes[control_section]
        rt_node_mapped_sections = frozenset(rt_node.ChildSectionNumbers)
        missing_sections = mapping.Mapped - rt_node_mapped_sections
        for missing_section in sorted(missing_sections):
            mapping.RemoveMapping(missing_section)
            Logger.info(f"\tRemoved mapping for missing mapped section {control_section} <- {missing_section}")
            Modified = True

    return Modified


def CreateOrUpdateSectionToSectionMapping(Parameters,
                                          block_node: nornir_buildmanager.volumemanager.BlockNode,
                                          ChannelsRegEx: str | None,
                                          FiltersRegEx: str | None,
                                          Logger: logging.Logger | None,
                                          **kwargs):
    """Figure out which sections should be registered to each other.
    Currently the only correct way to change the center section is to pass the center section
    to the align pipeline which forwards it to this function
        @BlockNode"""
    NumAdjacentSections = int(Parameters.get('NumAdjacentSections', '1'))
    # Pipelines.xml passes the name as a PythonCall attribute, which arrives in kwargs. Reading only Parameters
    # named the map PotentialRegistrationChain whatever -OutputStosMap said; the pipeline's Select for the
    # requested name then matched nothing and StosBruteAll was skipped (RC1, 2026-11-21).
    StosMapName: str = kwargs.get('OutputStosMapName') or Parameters.get('OutputStosMapName',
                                                                        'PotentialRegistrationChain')

    _center = Parameters.get('CenterSection', None)
    CenterSectionParameter: int | None = None
    if _center is not None:
        try:
            CenterSectionParameter = int(_center)
        except (TypeError, ValueError):
            pass

    # An unknown center was saved as given while the tree was built toward the nearest section, and the next stage
    # failed with a cycle (Docs RC, 2026-12-07). Refuse it before the map is created or changed.
    require_existing_center_section(block_node, CenterSectionParameter)

    StosMapType = StosMapName + misc.GenNameFromDict(Parameters)

    SaveBlock = False
    CenterChanged = False
    SaveOutputMapping = False
    # Create a node to store the stos mappings
    OutputMappingNode = nornir_buildmanager.volumemanager.stosmapnode.StosMapNode.Create(Name=StosMapName,
                                                                                         Type=StosMapType)
    (NewStosMap, OutputMappingNode) = block_node.UpdateOrAddChildByAttrib(OutputMappingNode)

    SectionNodeList = list(block_node.Sections)
    SectionNodeList.sort(key=SectionNumberKey)

    # Ensure we do not have banned control sections in the output map
    NonStosSectionNumbersSet = block_node.NonStosSectionNumbers
    if not NewStosMap:
        existing_sections = [s.Number for s in SectionNodeList]
        removed_controls = OutputMappingNode.ClearMissingSections(existing_sections)
        removedControls = removed_controls or OutputMappingNode.ClearBannedControlMappings(NonStosSectionNumbersSet)
        if removedControls:
            SaveBlock = True

    # Add sections which do not have the correct channels or filters to the non-stos section list.  These will not be used as control sections
    MissingChannelOrFilterSections = [s for s in SectionNodeList if
                                      not any(s.MatchChannelFilterPattern(ChannelsRegEx, FiltersRegEx))]
    # SectionNode exposes Number (attrib), not SectionNumber — this line was never hit
    # while MatchChannelFilterPattern(...) is False always left the list empty.
    MissingChannelOrFilterSectionNumbers = [SectionNumberKey(s) for s in MissingChannelOrFilterSections]
    if MissingChannelOrFilterSectionNumbers and Logger is not None:
        # A section without the requested channel/filter (e.g. no Leveled because AdjustContrast has not run on its
        # Raw8 or Quantized filter) is silently left out of the registration; say so, naming the sections (RC3 516, 2026-11-10).
        Logger.warning("Sections dropped from registration: no channel matching %r with a filter matching %r: %s",
                       ChannelsRegEx, FiltersRegEx, ", ".join(str(n) for n in sorted(MissingChannelOrFilterSectionNumbers)))
    NonStosSectionNumbersSet = NonStosSectionNumbersSet.union(MissingChannelOrFilterSectionNumbers)

    # Identify the sections that can be control sections
    StosControlSectionNumbers = frozenset([SectionNumberKey(s) for s in SectionNodeList]).difference(
        NonStosSectionNumbersSet)

    adjusted_center_section = CenterSectionParameter
    if CenterSectionParameter in NonStosSectionNumbersSet:
        adjusted_center_section = registrationtree.NearestSection(StosControlSectionNumbers, CenterSectionParameter)  # type: ignore[arg-type]
        if Logger is not None:
            Logger.warning(
                "Requested center section %1d was invalid.  Using %2d" % (CenterSectionParameter, adjusted_center_section))
        # CenterSectionParameter = adjusted_center_section  

    if not NewStosMap:
        if adjusted_center_section is None:
            adjusted_center_section = OutputMappingNode.CenterSection
            # A map saved by 1.7.36 with -Center 700 kept building toward the nearest section with exit 0.
            require_existing_center_section(block_node, adjusted_center_section,
                                            f"StosMap {StosMapName}'s saved center")

        CenterChanged = adjusted_center_section != OutputMappingNode.CenterSection
        if CenterChanged:
            # We are changing the center section, so remove all of the section mappings
            if Logger is not None:
                Logger.warning(
                    f"Requested center section {CenterSectionParameter} has changed from current value of {OutputMappingNode.CenterSection}.  Replacing existing mappings.")
            OutputMappingNode.CenterSection = adjusted_center_section
    else:
        if adjusted_center_section is not None:
            OutputMappingNode.CenterSection = adjusted_center_section

    # CenterSectionNumber = adjusted_center_section#_GetCenterSection(Parameters, OutputMappingNode)

    DefaultRT = registrationtree.RegistrationTree.CreateRegistrationTree(StosControlSectionNumbers,
                                                                         adjacentThreshold=NumAdjacentSections,
                                                                         center=adjusted_center_section)
    DefaultRT.AddNonControlSections(block_node.NonStosSectionNumbers, center=adjusted_center_section)

    if DefaultRT.IsEmpty:
        return None

    if OutputMappingNode.CenterSection is None:
        OutputMappingNode.CenterSection = list(DefaultRT.RootNodes.values())[0].SectionNumber

    if OutputMappingNode.ClearBannedControlMappings(NonStosSectionNumbersSet):
        SaveOutputMapping = True

    if UpdateStosMapWithRegistrationTree(OutputMappingNode, DefaultRT, CenterChanged, Logger):
        SaveOutputMapping = True

    SaveBlock = SaveBlock or NewStosMap

    if SaveBlock:
        return block_node
    elif SaveOutputMapping:
        # Cannot save OutputMapping, it is not a container
        return block_node

    return None


def __CallNornirStosBrute(stosNode: TransformNode, Downsample: int,
                          target_image_fullpath: str, source_image_fullpath: str,
                          target_mask_fullpath: str | None = None, source_mask_fullpath: str | None = None,
                          AngleSearchRange: list[float] | None = None, TestForFlip: bool = True,
                          WarpedImageScaleFactors=None,
                          method: nornir_imageregistration.settings.SliceToSliceMethod | None = None,
                          argstring=None, Logger=None):
    """Call the stos-brute version from nornir-imageregistration.

    Thin wrapper over :func:`stos_brute_pairs.run_stos_brute_pair`, the function
    StosBruteAll's pool workers run, so both paths share one implementation.
    """
    if method is None:
        method = nornir_imageregistration.settings.SliceToSliceMethod.BruteForce

    stos_brute_pairs.run_stos_brute_pair(stos_brute_pairs.StosBrutePairJob(
        pair_name=os.path.basename(stosNode.FullPath),
        output_stos_path=stosNode.FullPath,
        target_image_path=target_image_fullpath,
        source_image_path=source_image_fullpath,
        target_mask_path=target_mask_fullpath,
        source_mask_path=source_mask_fullpath,
        downsample=Downsample,
        method=method,
        angle_search_range=AngleSearchRange,
        test_for_flip=TestForFlip,
        warped_scale=WarpedImageScaleFactors,
    ))


def __CallIrToolsStosBrute(stosNode, ControlImageNode: ImageNode, MappedImageNode: ImageNode,
                           ControlMaskImageNode: ImageNode | None = None,
                           MappedMaskImageNode: ImageNode | None = None, argstring: str | None = None, Logger=None):
    if argstring is None:
        argstring = ""

    StosBruteTemplate = 'ir-stos-brute ' + argstring + '-save %(OutputFile)s -load %(ControlImage)s %(MovingImage)s -mask %(ControlMask)s %(MovingMask)s'
    StosBruteTemplateNoMask = 'ir-stos-brute ' + argstring + '-save %(OutputFile)s -load %(ControlImage)s %(MovingImage)s '

    cmd = None
    if not (ControlMaskImageNode is None or MappedMaskImageNode is None):
        cmd = StosBruteTemplate % {'OutputFile': stosNode.FullPath,
                                   'ControlImage': ControlImageNode.FullPath,
                                   'MovingImage': MappedImageNode.FullPath,
                                   'ControlMask': ControlMaskImageNode.FullPath,
                                   'MovingMask': MappedMaskImageNode.FullPath}
    else:
        cmd = StosBruteTemplateNoMask % {'OutputFile': stosNode.FullPath,
                                         'ControlImage': ControlImageNode.FullPath,
                                         'MovingImage': MappedImageNode.FullPath}

    prettyoutput.Log(cmd)
    subprocess.call(cmd + " && exit", shell=True)

    CmdRan = True

    if not os.path.exists(stosNode.FullPath):
        if Logger is not None:
            Logger.error("Stos brute did not produce useable output\n" + cmd)
        return None


_full_frame_mask_filters_logged: set[str] = set()


def filter_has_assemble_mask(filter_node: FilterNode) -> bool:
    """True when the filter has an Assemble Mask filter (named by MaskName, else the default "Mask")."""
    return filter_node.GetMaskFilter(filter_node.MaskName or filter_node.DefaultMaskName) is not None


def pair_uses_masks(control_filter: FilterNode, mapped_filter: FilterNode) -> bool:
    """True when both filters have an Assemble Mask filter, so the pair registers with the masks.

    A filter with no Mask filter (LM volumes have none) registers with a full-frame mask:
    the .stos names no masks and every pixel counts (James, 2026-11-20, "142: B"). Each such
    filter is logged once per process, so every section that falls back is in the log.

    Raises MissingMaskError when the filter names a mask other than the default (MaskName set on purpose, e.g.
    with SetFilterMaskName) and that mask filter does not exist: every registration uses the masks, so the
    chosen mask is never silently replaced by a full frame (James, 2026-12-06). The default name counts as
    unset because Assemble writes it on every filter it assembles.
    """
    uses_masks = True
    for filter_node in (control_filter, mapped_filter):
        if filter_has_assemble_mask(filter_node):
            continue
        section = filter_node.FindParent('Section')
        channel = filter_node.FindParent('Channel')
        mask_name = filter_node.MaskName or filter_node.DefaultMaskName
        where = (f"Section {getattr(section, 'Number', '?')} channel {getattr(channel, 'Name', '?')} "
                 f"filter {filter_node.Name}: mask filter {mask_name} does not exist")
        if isinstance(filter_node.MaskName, str) and filter_node.MaskName != filter_node.DefaultMaskName:
            raise MissingMaskError(f"{where}. Its MaskName was set to {mask_name}; build that mask filter or set "
                                   f"another with SetFilterMaskName ({filter_node.FullPath})")
        uses_masks = False
        if filter_node.FullPath not in _full_frame_mask_filters_logged:
            _full_frame_mask_filters_logged.add(filter_node.FullPath)
            message = f"{where}; registering with a full-frame mask ({filter_node.FullPath})"
            prettyoutput.Log(message)
            logging.getLogger(__name__).warning(message)
    return uses_masks


def _assemble_unfinished_hint(filter_node: FilterNode) -> str:
    """Why a section has no Assemble mask, when its metadata says so; else "".

    Called only after the mask lookup failed, on the mask filter that lookup just loaded. A mask filter with no
    image at any level was never assembled: TEMBuild stops a section at Assemble when a tile cannot be read
    (Docs RC, prod-1.7.38), and TEMAlign then only reported "No Assemble mask".
    """
    try:
        mask_filter = filter_node.GetMaskFilter(filter_node.MaskName or filter_node.DefaultMaskName)
        if mask_filter is not None and mask_filter.HasImageset and any(True for _ in mask_filter.Imageset.Images):
            return ""
    except Exception:  # The hint only adds to the error: never replace the error with a failure to explain it.
        return ""
    section = filter_node.FindParent('Section')
    number = getattr(section, 'Number', '?')
    return (f". Section {number} has no assembled mask at any level, so its Assemble did not finish: TEMBuild "
            f"stops a section at Assemble when a tile cannot be read. Fix or remove the tile TEMBuild named for "
            f"section {number}, re-run TEMBuild, then TEMAlign")


def GetOrCreateRegistrationImageNodes(filter_node: FilterNode, downsample: float,
                                      get_mask: bool, logger=None):
    """Retrieves or creates image nodes and their corresponding mask nodes for a given filter at a specified downsample level.

    Args:
        filter_node: Filter meta-data to get images for
        downsample: Resolution of the image node to fetch or create
        get_mask: True if the mask node should be returned
        logger: Logger instance for error reporting. If None, a default logger will be created.

    Returns:
        Tuple of (image_node, mask_node) for the filter at the given downsample level.
        If the image cannot be created or found, returns (None, None).

    Raises:
        MissingMaskError: ``get_mask`` is set and the Assemble mask cannot be created or its
            file is missing. Registrations always use the mask, so the caller must not go on.
    """
    if logger is None:
        logger = logging.getLogger(__name__ + ".FilterToFilterBruteRegistration")

    def _validate_node(node, node_type, path):
        """Helper function to validate if a node exists and its file is present."""
        if node is None:
            logger.error(f"{node_type} metadata missing {path}")
            return False

        if not os.path.exists(node.FullPath):
            logger.error(f"{node_type} file missing {node.FullPath}")
            return False

        return True

    # Get or create the image node
    image_node = filter_node.GetOrCreateImage(downsample)
    if not _validate_node(image_node, "Image", filter_node.FullPath):
        return None, None

    # Get or create the mask node if requested
    mask_image_node = None
    if get_mask:
        try:
            mask_image_node = filter_node.GetOrCreateMaskImage(downsample)
        except MissingMaskError:
            raise
        except NornirUserException as e:
            raise MissingMaskError(
                f"No Assemble mask for {filter_node.FullPath} at downsample {downsample}: {e}"
                f"{_assemble_unfinished_hint(filter_node)}") from e
        if not _validate_node(mask_image_node, "Mask image", filter_node.FullPath):
            path = mask_image_node.FullPath if mask_image_node is not None else filter_node.FullPath
            raise MissingMaskError(
                f"Assemble mask missing for {filter_node.FullPath} at downsample {downsample}: {path}. "
                "Slice-to-slice registration always uses the mask; re-run Assemble for this section.")

    return image_node, mask_image_node


def _CalculateFilterToFilterBruteRegistrationScaleFactor(ControlFilter: FilterNode,
                                                         MappedFilter: FilterNode) -> \
        tuple[float, float] | None:
    """Given two filters, determines if scale data is available.  If they are
       calculates how much to scale the mapped image to ensure it is at the
       same scale as the ControlFilter.
       """

    ControlScale = ControlFilter.Scale
    MappedScale = MappedFilter.Scale

    if ControlScale is None or MappedScale is None:
        return None

    # Scale is units per pixel. Resizing the mapped image by Mapped/Control brings its pixels
    # to the control's size (stos_brute's WarpedImageScaleFactors, as in test_SliceToSliceBrute).
    # This was Control/Mapped: harmless until 4582206 (2026-07-11) began passing it, after which
    # every mixed-resolution RC3 pair (2.143 vs 2.225 nm/px) was pre-scaled ~7.7% the wrong way.
    x_scale = MappedScale.X / ControlScale.X  # type: ignore[operator]
    y_scale = MappedScale.Y / ControlScale.Y  # type: ignore[operator]

    return x_scale, y_scale


def _IsotropicWarpedImageScaleFactor(ControlFilter: FilterNode,
                                     MappedFilter: FilterNode,
                                     pixel_spacing_overrides: PixelSpacingOverrides | None = None,
                                     logger: logging.Logger | None = None) -> float | None:
    """Return one isotropic scale factor for stos brute, or None if unavailable.

    Collapses per-axis VolumeData Scale ratios via geometric mean so registration
    never receives an anisotropic (sx, sy) pair. ``pixel_spacing_overrides``
    (``-PixelSpacingOverrides``) corrects either section's pixel size for this
    estimate only; the metadata is unchanged.
    """
    scale_result = _CalculateFilterToFilterBruteRegistrationScaleFactor(ControlFilter, MappedFilter)
    if scale_result is None:
        return None
    x_scale, y_scale = scale_result
    factor = float(np.sqrt(float(x_scale) * float(y_scale)))
    if pixel_spacing_overrides is None:
        return factor

    control_override = _section_pixel_spacing_override(ControlFilter, pixel_spacing_overrides)
    mapped_override = _section_pixel_spacing_override(MappedFilter, pixel_spacing_overrides)
    if control_override is None and mapped_override is None:
        return factor

    control_x, control_y = _overridden_units_per_pixel(ControlFilter, control_override)
    mapped_x, mapped_y = _overridden_units_per_pixel(MappedFilter, mapped_override)
    corrected = float(np.sqrt((mapped_x / control_x) * (mapped_y / control_y)))
    if logger is not None:
        logger.info("StosBrute pixel spacing override: control %s, mapped %s; warped scale %.5f "
                    "(metadata %.5f) from %s",
                    control_override.describe() if control_override else 'metadata',
                    mapped_override.describe() if mapped_override else 'metadata',
                    corrected, factor, pixel_spacing_overrides.source)
    return corrected


def _section_pixel_spacing_override(filter_node: FilterNode,
                                    overrides: PixelSpacingOverrides) -> PixelSpacingOverride | None:
    """The override entry for the section holding *filter_node*, if any."""
    section_node = filter_node.FindParent('Section')
    if section_node is None:
        return None
    return overrides.lookup(int(section_node.Number))


def _overridden_units_per_pixel(filter_node: FilterNode,
                                override: PixelSpacingOverride | None) -> tuple[float, float]:
    """Metadata (X, Y) units per pixel of *filter_node*, corrected by *override*."""
    scale = filter_node.Scale
    x = float(getattr(scale.X, 'UnitsPerPixel', scale.X))  # type: ignore[union-attr]
    y = float(getattr(scale.Y, 'UnitsPerPixel', scale.Y))  # type: ignore[union-attr]
    if override is None:
        return x, y
    return override.apply(x), override.apply(y)


def _brute_stos_was_masked(stos_node: TransformNode) -> bool:
    """True when an existing StosBrute .stos was registered with masks (it names mask files)."""
    try:
        return bool(stosfile.StosFile.Load(stos_node.FullPath).HasMasks)
    except (OSError, ValueError):
        return False


def _is_unmasked_brute(
        stos_group: nornir_buildmanager.volumemanager.StosGroupNode,
        stos_node: TransformNode) -> bool:
    """True for a StosBrute .stos registered without masks and not copied from a Manual override.

    Every brute uses the Assemble masks now, and James chose to recompute the older unmasked
    ones (2026-11-20, "95) Yes"). Mask checksums alone cannot find them: AddChecksumsToStos
    stamps the filters' mask checksums whether or not the registration used the masks. A
    Manual override is kept as it is, masked or not; recomputing it would only copy it again.
    """
    if _brute_stos_was_masked(stos_node):
        return False
    return stos_group.PathToManualTransform(stos_node.FullPath) is None


def brute_stos_needs_replacement(
        stos_group: nornir_buildmanager.volumemanager.StosGroupNode,
        control_filter: nornir_buildmanager.volumemanager.FilterNode,
        mapped_filter: nornir_buildmanager.volumemanager.FilterNode,
        use_masks: bool) -> bool:
    """Return True when FilterToFilterBruteRegistration would regenerate the pair.

    When ``Manual/<pair>.stos`` exists, the group-root product must be that Manual
    file (copied, not re-bruteforced). Replacement is required when
    ``InputTransformChecksum`` ≠ Manual checksum, or — if meta lacks ITC — when
    the root file checksum ≠ Manual. That keeps Manual and root transforms
    identical so the next downsample can scale the root into ``Automatic/``.
    """
    use_masks = use_masks and pair_uses_masks(control_filter, mapped_filter)
    stos_node = stos_group.GetStosTransformNode(control_filter, mapped_filter)
    if stos_node is None:
        return True
    if use_masks and _is_unmasked_brute(stos_group, stos_node):
        return True
    if stos_group.AreStosInputImagesOutdated(
            stos_node, control_filter, mapped_filter,
            MaskRequired=use_masks and _brute_stos_was_masked(stos_node)):
        return True

    attrib = getattr(stos_node, 'attrib', {}) or {}
    output_path = getattr(stos_node, 'FullPath', None)
    manual_path = stos_group.PathToManualTransform(output_path) if output_path else None

    if manual_path is not None:
        try:
            manual_checksum = stosfile.StosFile.LoadChecksum(manual_path)
        except (OSError, FileNotFoundError, ValueError):
            return True
        stored = attrib.get('InputTransformChecksum') if hasattr(attrib, 'get') else None
        if stored is not None:
            return stored != manual_checksum
        try:
            if output_path is None or not os.path.exists(output_path):
                return True
            existing_checksum = stosfile.StosFile.LoadChecksum(output_path)
        except (OSError, FileNotFoundError, ValueError):
            return True
        return existing_checksum != manual_checksum

    if 'InputTransformChecksum' in attrib:
        return True
    return output_path is None or not os.path.exists(output_path)


class BrutePairAction(Enum):
    """What :func:`prepare_filter_to_filter_brute_registration` decided for one pair."""

    CURRENT = 'current'  # Output .stos exists and is valid; nothing to do
    MANUAL = 'manual'  # Manual override copied to the output; needs finish only
    COMPUTE = 'compute'  # Run ``job``, then finish


@dataclass
class BrutePairPrepared:
    """Outcome of preparing one StosBrute pair in the main process."""

    stos_node: TransformNode
    action: BrutePairAction
    job: stos_brute_pairs.StosBrutePairJob | None = None


def _brute_pair_name(control_filter: FilterNode, mapped_filter: FilterNode) -> str:
    """'mapped -> control (MappedFilter -> ControlFilter)' for StosBrute log lines."""
    mapped_section = mapped_filter.FindParent('Section')
    control_section = control_filter.FindParent('Section')
    return (f"{mapped_section.Number if mapped_section is not None else '?'} -> "
            f"{control_section.Number if control_section is not None else '?'} "
            f"({mapped_filter.Name} -> {control_filter.Name})")


def _log_skipped_brute_pair(logger: logging.Logger, pair_name: str, reason: str) -> None:
    """Log an ERROR for a StosBrute pair that cannot be registered."""
    logger.error("StosBrute skips %s: %s", pair_name, reason)
    prettyoutput.LogErr(f"StosBrute skips {pair_name}: {reason}")


#: Pixels a registration image may differ, per axis, from the size scaled from its section's assembled image:
#: shrinking rounds at each pyramid level and Assemble rounds each level's bounds.
REGISTRATION_IMAGE_SIZE_TOLERANCE_PX: int = 3


def _assembled_reference_image(filter_node: FilterNode, exclude_path: str) -> tuple[ImageNode, float] | None:
    """The finest image Assemble wrote (it records its mosaic InputTransform) in ``filter_node`` or its mask filter.

    Derived filters such as Blob record no InputTransform, but their mask filter was assembled with the same bounds.
    ``exclude_path`` (the image being checked) is never its own reference. Returns (image, its downsample) or None.
    Reads metadata only: a missing reference file shows up in the stages that use it (q001067).
    """
    candidates: list[FilterNode] = [filter_node]
    mask_filter = filter_node.GetMaskFilter()
    if mask_filter is not None:
        candidates.append(mask_filter)
    best: tuple[ImageNode, float] | None = None
    for candidate in candidates:
        if not candidate.HasImageset:
            continue
        for image in candidate.Imageset.Images:
            if 'InputTransform' not in image.attrib or image.FullPath == exclude_path:
                continue
            level = image.FindParent('Level')
            if level is None:
                continue
            downsample = float(level.Downsample)
            if best is None or downsample < best[1]:
                best = (image, downsample)
    return best


def _validated_image_dimensions(image_node: ImageNode) -> tuple[int, int]:
    """(height, width) of ``image_node``: its recorded Dimensions while the file is unchanged, else its header.

    One stat, the test ImageNode.IsValid uses (file mtime against ValidationTime, with the mtime skew tolerance),
    decides whether the recorded value still describes the file. Otherwise the header is read and Dimensions
    updated; when the file size still matches the recorded Checksum, ValidationTime is updated as IsValid would,
    so the next run trusts the record (q001067).
    """
    if 'Dimensions' in image_node.attrib and not image_node.NeedsValidation:
        height, width = image_node.Dimensions
        return int(height), int(width)
    height, width = (int(v) for v in nornir_imageregistration.GetImageSize(image_node.FullPath))
    # Raw attribute: the property setter compares with the getter, which reads the header again when none is recorded.
    image_node.attrib['Dimensions'] = f"{width} {height}"
    if image_node.attrib.get('Checksum') == str(nornir_shared.checksum.FilesizeChecksum(image_node.FullPath)):
        image_node.UpdateValidationTime()
    image_node.AttributesChanged = True
    return height, width


def registration_image_size_error(image_node: ImageNode, downsample: float) -> str | None:
    """Why ``image_node`` does not have the size its downsample implies, or None when it does or nothing says.

    The expected size is the section's assembled image (:func:`_assembled_reference_image`) scaled to
    ``downsample``. The reference's size is its recorded Dimensions (its header only when none is recorded);
    the image's comes from :func:`_validated_image_dimensions`.
    """
    filter_node = image_node.FindParent('Filter')
    if filter_node is None:
        return None
    reference = _assembled_reference_image(filter_node, image_node.FullPath)  # type: ignore[arg-type]
    if reference is None:
        return None
    reference_image, reference_downsample = reference
    try:
        reference_height, reference_width = (int(v) for v in reference_image.Dimensions)
    except OSError:  # no Dimensions recorded and the file is gone: nothing to compare against
        return None
    height, width = _validated_image_dimensions(image_node)
    scale = reference_downsample / float(downsample)
    expected_height, expected_width = round(reference_height * scale), round(reference_width * scale)
    if (abs(height - expected_height) <= REGISTRATION_IMAGE_SIZE_TOLERANCE_PX
            and abs(width - expected_width) <= REGISTRATION_IMAGE_SIZE_TOLERANCE_PX):
        return None
    return (f"{image_node.FullPath} is {width}x{height} pixels, but downsample {float(downsample):g} of the assembled "
            f"image {reference_image.FullPath} ({reference_width}x{reference_height} at downsample "
            f"{reference_downsample:g}) is {expected_width}x{expected_height}: the image was rescaled or replaced "
            f"outside the pipeline")


#: Shortest side, in pixels, a section's image needs at the StosGroup's level for StosBrute to register it there.
#: A smaller pair registers at a finer existing level and its pose is scaled back to the group's level (James,
#: q001270 "auto-finer": RC2_4Square sections were about 122 px wide at downsample 64 and a pair registered
#: wrongly; downsample 16 fixed it).
STOS_BRUTE_MIN_SECTION_PX: int = 512


def _existing_image_levels(filter_node: FilterNode) -> set[float]:
    """Downsample levels at which ``filter_node``'s ImageSet records an image (metadata only)."""
    if not filter_node.HasImageset:
        return set()
    return {float(level.Downsample) for level in filter_node.Imageset.Levels if level.find('Image') is not None}


def choose_brute_registration_downsample(control_filter: FilterNode, mapped_filter: FilterNode,
                                         control_image: ImageNode, mapped_image: ImageNode,
                                         requested: float) -> float:
    """The level to brute-register a pair at, one for both sections (q001270).

    ``requested`` (the StosGroup's level) when both images are at least :data:`STOS_BRUTE_MIN_SECTION_PX` on their
    shorter side there. Otherwise the coarsest finer level both filters have an image at where the smaller
    section reaches that size, or the finest such level when none does; ``requested`` when there is no finer level.
    Sizes come from the images' recorded Dimensions, scaled to each level.
    """
    requested = float(requested)
    shortest = min(min(int(v) for v in control_image.Dimensions), min(int(v) for v in mapped_image.Dimensions))
    if shortest >= STOS_BRUTE_MIN_SECTION_PX:
        return requested
    finer = sorted((level for level in _existing_image_levels(control_filter) & _existing_image_levels(mapped_filter)
                    if level < requested), reverse=True)
    if not finer:
        return requested
    for level in finer:
        if shortest * requested / level >= STOS_BRUTE_MIN_SECTION_PX:
            return level
    return finer[-1]


def prepare_filter_to_filter_brute_registration(
        stos_group: nornir_buildmanager.volumemanager.StosGroupNode,
        control_filter: nornir_buildmanager.volumemanager.FilterNode,
        mapped_filter: nornir_buildmanager.volumemanager.FilterNode,
        output_type: str,
        output_path: str,
        use_masks: bool,
        angle_search_range: AngleSearchRange | None = None,
        test_for_flip: bool = True,
        method: nornir_imageregistration.settings.SliceToSliceMethod | None = None,
        logger: logging.Logger | None = None,
        *,
        staging_suffix: str | None = None,
        pixel_spacing_overrides: PixelSpacingOverrides | None = None) -> BrutePairPrepared | None:
    """Validate a pair, create its image and transform nodes, and decide what must run.

    Main process only: touches the volume tree and may create downsampled images or
    masks. Copies a Manual override straight to the output (action MANUAL). Returns None,
    after logging an ERROR naming the pair and the reason, when an input image is
    unavailable; the caller counts such pairs as skipped.

    With ``staging_suffix`` the compute job writes ``output + staging_suffix`` and
    :func:`finish_filter_to_filter_brute_registration` renames it into place.
    ``pixel_spacing_overrides`` corrects section pixel sizes for the brute's scale estimate.
    """
    if logger is None:
        logger = logging.getLogger(__name__ + ".FilterToFilterBruteRegistration")

    use_masks = use_masks and pair_uses_masks(control_filter, mapped_filter)
    stosNode = stos_group.GetStosTransformNode(control_filter, mapped_filter)
    if stosNode is not None:
        if use_masks and _is_unmasked_brute(stos_group, stosNode):
            stosNode.Clean("Registered without the Assemble masks")
            stosNode = None
        elif stos_group.AreStosInputImagesOutdated(stosNode, control_filter, mapped_filter,
                                                   MaskRequired=use_masks and _brute_stos_was_masked(stosNode)):
            stosNode.Clean("Input Images are Outdated")
            stosNode = None
        else:
            # Check if the manual stos file exists and is different than the output file
            ManualStosFileFullPath = stos_group.PathToManualTransform(stosNode.FullPath)
            ManualFileExists = ManualStosFileFullPath is not None
            manual_input_checksum = None
            if ManualFileExists:
                if 'InputTransformChecksum' in stosNode.attrib:
                    manual_input_checksum = stosfile.StosFile.LoadChecksum(ManualStosFileFullPath)  # type: ignore[arg-type]
                    stosNode = transforms.RemoveOnMismatch(stosNode, 'InputTransformChecksum', manual_input_checksum)
                else:
                    manual_input_checksum = stosfile.StosFile.LoadChecksum(ManualStosFileFullPath)  # type: ignore[arg-type]
                    try:
                        existing_stos_checksum = stosfile.StosFile.LoadChecksum(stosNode.FullPath)
                        if manual_input_checksum != existing_stos_checksum:
                            stosNode.Clean(
                                "No input checksum to test manual stos file against. Replacing with new manual input")
                            stosNode = None
                        else:
                            stosNode.InputTransformChecksum = manual_input_checksum

                    except FileNotFoundError:
                        stosNode.Clean(
                            "No existing stos file found to compare manual file against.  Using Manual input.")
                        stosNode = None

            if not ManualFileExists and stosNode is not None:
                if 'InputTransformChecksum' in stosNode.attrib:
                    stosNode.Clean("Manual file used to create transform but the manual file has been removed")
                    stosNode = None

    # Get or create the input images
    pair_name = _brute_pair_name(control_filter, mapped_filter)
    try:
        (ControlImageNode, ControlMaskImageNode) = GetOrCreateRegistrationImageNodes(control_filter,
                                                                                     stos_group.Downsample,
                                                                                     get_mask=use_masks, logger=logger)
        (MappedImageNode, MappedMaskImageNode) = GetOrCreateRegistrationImageNodes(mapped_filter, stos_group.Downsample,
                                                                                   get_mask=use_masks, logger=logger)
    except MissingMaskError:
        raise
    except NornirUserException as e:
        _log_skipped_brute_pair(logger, pair_name, str(e))
        return None
    if ControlImageNode is None or MappedImageNode is None:
        side = 'control' if ControlImageNode is None else 'mapped'
        _log_skipped_brute_pair(logger, pair_name, f"the {side} image at downsample {stos_group.Downsample} is "
                                                   f"missing and could not be made (see the error above)")
        return None

    group_downsample = float(stos_group.Downsample)  # type: ignore[arg-type]
    if (stosNode is not None and os.path.exists(stosNode.FullPath)
            and not all('Dimensions' in image.attrib for image in (ControlImageNode, MappedImageNode))):
        # Kept as it is: deciding its level would read image headers on every run (no standing I/O).
        return BrutePairPrepared(stos_node=stosNode, action=BrutePairAction.CURRENT)
    registration_downsample = choose_brute_registration_downsample(control_filter, mapped_filter, ControlImageNode,
                                                                   MappedImageNode, group_downsample)
    if stosNode is not None and os.path.exists(stosNode.FullPath):
        # A transform without a recorded level was registered at the group's level (or is a manual copy).
        recorded = stosNode.BruteDownsample
        recorded = group_downsample if recorded is None else recorded
        if recorded != registration_downsample and stos_group.PathToManualTransform(stosNode.FullPath) is None:
            stosNode.Clean(f"Registered at downsample {recorded:g}; this pair now registers at downsample "
                           f"{registration_downsample:g} (q001270)")
            stosNode = None

    if stosNode is None:
        stosNode = stos_group.CreateStosTransformNode(control_filter, mapped_filter, output_type, output_path)

        # We just created this, so remove any old files
        if os.path.exists(stosNode.FullPath):
            # Uncomment to leave the file in place and update the meta-data
            #             stosNode.ResetChecksum()
            #
            #             if ManualFileExists:
            #                 stosNode.InputTransformChecksum = stosfile.StosFile.LoadChecksum(ManualStosFileFullPath)
            #
            #             StosGroup.AddChecksumsToStos(stosNode, ControlFilter, MappedFilter)
            #             return stosNode
            os.remove(stosNode.FullPath)

    # print OutputFileFullPath

    if os.path.exists(stosNode.FullPath):
        return BrutePairPrepared(stos_node=stosNode, action=BrutePairAction.CURRENT)

    ManualStosFileFullPath = stos_group.PathToManualTransform(stosNode.FullPath)
    if ManualStosFileFullPath:
        prettyoutput.Log("Copy manual override stos file to output: " + os.path.basename(ManualStosFileFullPath))
        shutil.copy(ManualStosFileFullPath, stosNode.FullPath)
        # Relative image lines from Manual/ are wrong under the group root — rebase.
        try:
            RebaseCopiedStosPaths(
                stosNode.FullPath,
                control_filter,
                mapped_filter,
                stos_group.Downsample,  # type: ignore[arg-type]
                use_masks,
                StosTransformNode=stosNode,
            )
        except NornirUserException:
            # A copy left in place would be kept as CURRENT on the next run.
            os.remove(stosNode.FullPath)
            raise
        manual_input_checksum = stosfile.StosFile.LoadChecksum(ManualStosFileFullPath)

        stosNode.InputTransformChecksum = manual_input_checksum
        return BrutePairPrepared(stos_node=stosNode, action=BrutePairAction.MANUAL)

    # A Blob image rescaled to half size registered with weight 1.88 and only the ambiguous-pose warning
    # (Docs RC, 2026-12-06). Only pairs about to be computed are checked: a replaced or rescaled input image
    # changes its file size, so AreStosInputImagesOutdated has already made its pair stale (q001067).
    checked: list[tuple[ImageNode | None, float]] = [(node, group_downsample) for node in
                                                     (ControlImageNode, MappedImageNode, ControlMaskImageNode,
                                                      MappedMaskImageNode)]
    # Images the pair registers on: the group's level, or a finer one for small sections (q001270).
    reg_control, reg_mapped = ControlImageNode, MappedImageNode
    reg_control_mask, reg_mapped_mask = ControlMaskImageNode, MappedMaskImageNode
    if registration_downsample != group_downsample:
        try:
            (reg_control, reg_control_mask) = GetOrCreateRegistrationImageNodes(
                control_filter, registration_downsample, get_mask=use_masks, logger=logger)
            (reg_mapped, reg_mapped_mask) = GetOrCreateRegistrationImageNodes(
                mapped_filter, registration_downsample, get_mask=use_masks, logger=logger)
        except MissingMaskError:
            raise
        except NornirUserException as e:
            _log_skipped_brute_pair(logger, pair_name, str(e))
            stosNode.Clean("StosBrute skipped the pair: an input image could not be made")  # no .stos file yet
            return None
        if reg_control is None or reg_mapped is None:
            side = 'control' if reg_control is None else 'mapped'
            _log_skipped_brute_pair(logger, pair_name, f"the {side} image at downsample {registration_downsample:g} "
                                                       f"is missing and could not be made (see the error above)")
            stosNode.Clean("StosBrute skipped the pair: an input image could not be made")  # no .stos file yet
            return None
        checked += [(node, registration_downsample) for node in
                    (reg_control, reg_mapped, reg_control_mask, reg_mapped_mask)]
        shortest = min(min(int(v) for v in ControlImageNode.Dimensions),
                       min(int(v) for v in MappedImageNode.Dimensions))
        logger.info("StosBrute %s: the smaller section is %d px on its shorter side at downsample %g (under %d, "
                    "q001270); registering at downsample %g and scaling the pose to %g",
                    pair_name, shortest, group_downsample, STOS_BRUTE_MIN_SECTION_PX, registration_downsample,
                    group_downsample)

    for image_node, level in checked:
        if image_node is None:  # an Element with no children is falsy, so test for None
            continue
        size_error = registration_image_size_error(image_node, level)
        if size_error is not None:
            _log_skipped_brute_pair(logger, pair_name, size_error)
            stosNode.Clean("StosBrute skipped the pair: an input image has the wrong size")  # no .stos file yet
            return None

    if method is None:
        method = nornir_imageregistration.settings.SliceToSliceMethod.BruteForce

    warped_scale = _IsotropicWarpedImageScaleFactor(control_filter, mapped_filter,
                                                    pixel_spacing_overrides, logger)
    control_mask_path = ControlMaskImageNode.FullPath if ControlMaskImageNode is not None else None
    mapped_mask_path = MappedMaskImageNode.FullPath if MappedMaskImageNode is not None else None
    reg_control_mask_path = reg_control_mask.FullPath if reg_control_mask is not None else None
    reg_mapped_mask_path = reg_mapped_mask.FullPath if reg_mapped_mask is not None else None
    if use_masks and (control_mask_path is None or mapped_mask_path is None
                      or reg_control_mask_path is None or reg_mapped_mask_path is None):
        raise MissingMaskError(f"StosBrute {os.path.basename(stosNode.FullPath)}: no Assemble mask")

    finer = registration_downsample != group_downsample
    job = stos_brute_pairs.StosBrutePairJob(
        pair_name=os.path.basename(stosNode.FullPath),
        output_stos_path=stosNode.FullPath,
        target_image_path=reg_control.FullPath,
        source_image_path=reg_mapped.FullPath,
        target_mask_path=reg_control_mask_path,
        source_mask_path=reg_mapped_mask_path,
        downsample=registration_downsample if finer else stos_group.Downsample,  # type: ignore[arg-type]
        method=method,
        angle_search_range=angle_search_range,
        test_for_flip=test_for_flip,
        warped_scale=warped_scale,
        staging_path=stosNode.FullPath + staging_suffix if staging_suffix else None,
        output_downsample=group_downsample if finer else None,
        output_target_image_path=ControlImageNode.FullPath if finer else None,
        output_source_image_path=MappedImageNode.FullPath if finer else None,
        output_target_mask_path=control_mask_path if finer else None,
        output_source_mask_path=mapped_mask_path if finer else None,
    )
    return BrutePairPrepared(stos_node=stosNode, action=BrutePairAction.COMPUTE, job=job)


def finish_filter_to_filter_brute_registration(
        stos_group: nornir_buildmanager.volumemanager.StosGroupNode,
        prepared: BrutePairPrepared,
        control_filter: nornir_buildmanager.volumemanager.FilterNode,
        mapped_filter: nornir_buildmanager.volumemanager.FilterNode) -> TransformNode:
    """Publish a computed or manual-copied pair: move a staged .stos into place, record checksums."""
    stosNode = prepared.stos_node
    job = prepared.job
    if job is not None and job.staging_path is not None:
        os.replace(job.staging_path, stosNode.FullPath)
    # The caller records the new pose's angle and weight; a manual copy has none.
    stosNode.BruteAngle = None
    stosNode.BruteWeight = None
    # The level the pose was registered at, so the next run keeps it only while it would pick the same (q001270).
    stosNode.BruteDownsample = float(job.downsample) if job is not None else None

    # Load and save the stos file to ensure the transform doesn't have the original Ir-Tools floating point string representation which
    # have identical values but different checksums from the Python stos file objects %g representation
    stosNode.ResetChecksum()
    stos_group.AddChecksumsToStos(stosNode, control_filter, mapped_filter)
    return stosNode


def FilterToFilterBruteRegistration(stos_group: nornir_buildmanager.volumemanager.StosGroupNode,
                                    control_filter: nornir_buildmanager.volumemanager.FilterNode,
                                    mapped_filter: nornir_buildmanager.volumemanager.FilterNode,
                                    output_type: str,
                                    output_path: str,
                                    use_masks: bool,
                                    angle_search_range: AngleSearchRange | None = None,
                                    test_for_flip: bool = True,
                                    method: nornir_imageregistration.settings.SliceToSliceMethod | None = None,
                                    logger: logging.Logger | None = None,
                                    argstring=None) -> TransformNode | None:
    """Create a transform node, populate, and generate the transform.

    Serial composition of prepare, compute (in this process, on the active backend) and
    finish. Returns the transform node when a manual copy or a registration ran, else None.
    """
    prepared = prepare_filter_to_filter_brute_registration(stos_group, control_filter, mapped_filter,
                                                           output_type, output_path, use_masks,
                                                           angle_search_range=angle_search_range,
                                                           test_for_flip=test_for_flip,
                                                           method=method, logger=logger)
    if prepared is None or prepared.action == BrutePairAction.CURRENT:
        return None

    if prepared.job is not None:
        stos_brute_pairs.run_stos_brute_pair(prepared.job)

    return finish_filter_to_filter_brute_registration(stos_group, prepared, control_filter, mapped_filter)


def StosBrute(Parameters: dict, mapping_node: MappingNode, block_node: BlockNode, ChannelsRegEx: str, FiltersRegEx: str,
              Method: nornir_imageregistration.settings.SliceToSliceMethod,
              Logger: logging.Logger, **kwargs):
    """Create an initial rotation and translation alignment for a pair of unregistered images"""

    Downsample = int(Parameters.get('Downsample', 32))
    OutputStosGroupName = kwargs.get('OutputGroup', 'Brute')
    OutputStosType = kwargs.get('Type', 'Brute')
    AngleSearchRange = kwargs.get('AngleSearchRange', None)
    NoFlipCheck = bool(kwargs.get('NoFlipCheck', False))

    TestForFlip = not NoFlipCheck

    # Argparse value for 
    if AngleSearchRange == "None":
        AngleSearchRange = None

    # Additional arguments for stos-brute
    argstring = misc.ArgumentsFromDict(Parameters)

    UseMasks = True  # every .stos registration uses the Assemble masks (James, 2026-11-20)
    Parameters.pop("UseMasks", None)

    ControlNumber = mapping_node.Control
    AdjacentSections = mapping_node.Mapped

    # Find the nodes for the control and mapped sections
    ControlSectionNode = block_node.GetSection(ControlNumber)  # type: ignore[arg-type]
    if ControlSectionNode is None:
        Logger.debug(f"StosBrute skips mappings to control section {ControlNumber}: "
                     "it is not in the block (stale mapping)")
        return

    (added, stos_group_node) = block_node.GetOrCreateStosGroup(OutputStosGroupName, downsample=Downsample)
    stos_group_node.CreateDirectories()
    if added:
        (yield block_node)

    os.makedirs(stos_group_node.FullPath, exist_ok=True)

    # Pre-count mapped×control filter pairs for a nested dashboard track.
    pair_jobs: list[tuple[typing.Any, typing.Any, typing.Any]] = []
    for MappedSection in AdjacentSections:
        mapped_section_node = block_node.GetSection(MappedSection)
        if mapped_section_node is None:
            Logger.debug(f"StosBrute skips mapping {ControlNumber} <- {MappedSection}: "
                         f"section {MappedSection} is not in the block (stale mapping)")
            continue
        MappedFilterList = list(mapped_section_node.MatchChannelFilterPattern(ChannelsRegEx, FiltersRegEx))
        ControlFilterList = list(ControlSectionNode.MatchChannelFilterPattern(ChannelsRegEx, FiltersRegEx))
        for MappedFilter in MappedFilterList:
            for ControlFilter in ControlFilterList:
                pair_jobs.append((MappedSection, MappedFilter, ControlFilter))

    total_pairs = sum(
        1 for _mapped, mapped_filter, control_filter in pair_jobs
        if brute_stos_needs_replacement(
            stos_group_node, control_filter, mapped_filter, UseMasks)
    )
    completed_pairs = 0
    brute_track_id = "stos_brute:pairs"
    brute_label = f"StosBrute {AdjacentSections} → {ControlNumber}"
    if total_pairs:
        report_stos_work_progress(brute_track_id, 0, total_pairs, brute_label, depth=1)

    if 'Downsample' in Parameters:
        del Parameters['Downsample']

    for MappedSection, MappedFilter, ControlFilter in pair_jobs:
        print("\tMap - " + MappedFilter.FullPath)
        print("\tCtrl - " + ControlFilter.FullPath)

        OutputFile = nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode.GenerateStosFilename(
            ControlFilter, MappedFilter)  # type: ignore[arg-type]

        (added, stos_mapping_node) = stos_group_node.GetOrCreateSectionMapping(MappedSection)
        if added:
            (yield stos_mapping_node.Parent)

        stosNode = FilterToFilterBruteRegistration(stos_group=stos_group_node,
                                                   control_filter=ControlFilter,  # type: ignore[arg-type]
                                                   mapped_filter=MappedFilter,  # type: ignore[arg-type]
                                                   output_type=OutputStosType,
                                                   output_path=OutputFile,
                                                   use_masks=UseMasks,
                                                   angle_search_range=AngleSearchRange,  # type: ignore[arg-type]
                                                   test_for_flip=TestForFlip,
                                                   method=Method,
                                                   )

        if stosNode is not None:
            completed_pairs += 1
            if total_pairs:
                report_stos_work_progress(
                    brute_track_id, completed_pairs, total_pairs, brute_label, depth=1)
            (yield stosNode.Parent)

    return


#: StosBruteAll rewrites the StosGroup VolumeData.xml at most this often (plus once at the
#: end and before raising), instead of once per pair. A crash loses at most this much
#: metadata; those pairs are recomputed on the next run because their .stos files are
#: published (renamed from staging) only alongside the metadata update.
STOS_BRUTE_SAVE_INTERVAL_SECONDS: float = 15.0

#: Pair jobs write here first; the main process renames it to the output .stos.
_STOS_BRUTE_STAGING_SUFFIX: str = '.partial'


@dataclass(frozen=True)
class _BrutePairTask:
    """One mapped×control filter pair of a StosMap mapping, enumerated before any work."""

    mapping_index: int
    mapped_section: int
    mapped_filter: typing.Any
    control_filter: typing.Any
    needs_work: bool


def _resolve_no_flip_check(Parameters: dict, kwargs: dict) -> bool:
    """AlignSections passes NoFlipCheck as a <Parameters> entry; older callers as an attribute."""
    if 'NoFlipCheck' in Parameters:
        return bool(Parameters['NoFlipCheck'])
    return bool(kwargs.get('NoFlipCheck', False))


def _enumerate_brute_pair_tasks(mappings: list[MappingNode], block_node: BlockNode, ChannelsRegEx: str,
                                FiltersRegEx: str, stos_group_node: StosGroupNode, use_masks: bool,
                                Logger: logging.Logger) -> list[_BrutePairTask]:
    """List every pair StosBrute would visit, in the serial path's order.

    Metadata only (one entry per section pair and filter), so a list is fine; it gives
    the progress totals before any registration starts.
    """
    tasks: list[_BrutePairTask] = []
    for mapping_index, mapping_node in enumerate(mappings):
        ControlNumber = mapping_node.Control
        ControlSectionNode = block_node.GetSection(ControlNumber)  # type: ignore[arg-type]
        if ControlSectionNode is None:
            Logger.debug(f"StosBrute skips mappings to control section {ControlNumber}: "
                         "it is not in the block (stale mapping)")
            continue
        for MappedSection in mapping_node.Mapped:
            mapped_section_node = block_node.GetSection(MappedSection)
            if mapped_section_node is None:
                Logger.debug(f"StosBrute skips mapping {ControlNumber} <- {MappedSection}: "
                             f"section {MappedSection} is not in the block (stale mapping)")
                continue
            MappedFilterList = list(mapped_section_node.MatchChannelFilterPattern(ChannelsRegEx, FiltersRegEx))
            ControlFilterList = list(ControlSectionNode.MatchChannelFilterPattern(ChannelsRegEx, FiltersRegEx))
            for MappedFilter in MappedFilterList:
                for ControlFilter in ControlFilterList:
                    tasks.append(_BrutePairTask(
                        mapping_index=mapping_index,
                        mapped_section=MappedSection,
                        mapped_filter=MappedFilter,
                        control_filter=ControlFilter,
                        needs_work=brute_stos_needs_replacement(
                            stos_group_node, ControlFilter, MappedFilter, use_masks)))
    return tasks


def StosBruteAll(Parameters: dict, stos_map_node: StosMapNode, block_node: BlockNode, ChannelsRegEx: str,
                 FiltersRegEx: str, Method: nornir_imageregistration.settings.SliceToSliceMethod,
                 Logger: logging.Logger, GpuWorkers: int | str | None = None,
                 PixelSpacingOverrides: str | None = None, **kwargs):
    """Run StosBrute for every mapping of a StosMap, saving the StosGroup in batches.

    Called once per block (AlignSections). Every pair goes through prepare, compute and
    finish (:func:`_stos_brute_pairs`). Prepare and finish always run in this process.

    ``GpuWorkers`` (``-GpuWorkers``): 0 or unset (default) is automatic: one worker per
    core, capped by how many fit in the GPU's free memory
    (:func:`stos_brute_pairs.auto_gpu_worker_count`). 1 computes each pair here on the
    active backend (``-computational_library``), one at a time. N > 1 computes up to N
    pairs at once in spawned worker processes that each use CuPy on the shared GPU
    (:class:`stos_brute_pairs.GpuWorkerPairExecutor`). Workers need the CuPy backend; on
    NumPy every setting runs in this process. Other keyword arguments match StosBrute
    (OutputGroup, Type, AngleSearchRange, NoFlipCheck).

    ``PixelSpacingOverrides`` (``-PixelSpacingOverrides``) is an optional file of per-section
    pixel sizes or factors (:mod:`pixel_spacing_overrides`) used for the brute's scale
    estimate only. Pairs whose StosBrute files are already current are not recomputed.
    """
    no_flip_check = _resolve_no_flip_check(Parameters, kwargs)
    kwargs['NoFlipCheck'] = no_flip_check
    overrides = load_pixel_spacing_overrides(PixelSpacingOverrides)
    kwargs['PixelSpacingOverrides'] = overrides
    if overrides is not None:
        Logger.info("StosBruteAll: %d pixel spacing override(s) from %s; they apply to pairs "
                    "registered in this run, not to existing StosBrute files",
                    len(overrides), overrides.source)

    # One entry per mapped section of the block: metadata, small.
    mappings = list(stos_map_node.Mappings)

    Downsample = int(Parameters.get('Downsample', 32))
    OutputStosGroupName = kwargs.get('OutputGroup', 'Brute')
    (added, stos_group_node) = block_node.GetOrCreateStosGroup(OutputStosGroupName, downsample=Downsample)
    stos_group_node.CreateDirectories()
    if added:
        (yield block_node)
    os.makedirs(stos_group_node.FullPath, exist_ok=True)

    pair_tasks = _enumerate_brute_pair_tasks(mappings, block_node, ChannelsRegEx, FiltersRegEx,
                                             stos_group_node, True, Logger)
    total_pairs = sum(1 for t in pair_tasks if t.needs_work)
    executor = _create_stos_brute_executor(_parse_gpu_workers(GpuWorkers), total_pairs, Logger)
    yield from _stos_brute_pairs(Parameters, pair_tasks, len(mappings), stos_group_node, Method, Logger,
                                 executor, **kwargs)


@dataclass(frozen=True)
class _SinglePairMapping:
    """Stands in for a StosMap Mapping so StosBrutePair reuses StosBruteAll's pair enumeration."""

    Control: int
    Mapped: tuple[int, ...]


def StosBrutePair(Parameters: dict, block_node: BlockNode, ControlSection: int, MappedSection: int,
                  FiltersRegEx: str, Logger: logging.Logger, **kwargs):
    """Brute-register one section pair into a StosGroup, without a StosMap (StosBrutePair).

    Same prepare, compute and finish path as :func:`StosBruteAll` (masks on, flip check on,
    :attr:`SliceToSliceMethod.BruteForce`), one pair in this process. The StosMaps are not
    changed. A current StosBrute file for the pair is kept, as in StosBruteAll.
    Raises :class:`NornirUserException` when a section or a matching filter is missing.
    """
    ControlSection = int(ControlSection)
    MappedSection = int(MappedSection)
    if ControlSection == MappedSection:
        raise NornirUserException(f"StosBrutePair: -Control and -Mapped are both {ControlSection}")
    for number in (ControlSection, MappedSection):
        if block_node.GetSection(number) is None:
            raise NornirUserException(f"StosBrutePair: section {number} is not in block {block_node.Name}")

    Downsample = int(Parameters.get('Downsample', 32))
    OutputStosGroupName = kwargs.get('OutputGroup', 'StosBrute')
    (added, stos_group_node) = block_node.GetOrCreateStosGroup(OutputStosGroupName, downsample=Downsample)
    stos_group_node.CreateDirectories()
    if added:
        (yield block_node)
    os.makedirs(stos_group_node.FullPath, exist_ok=True)

    mappings = [_SinglePairMapping(Control=ControlSection, Mapped=(MappedSection,))]
    pair_tasks = _enumerate_brute_pair_tasks(mappings, block_node, '*', FiltersRegEx,  # type: ignore[arg-type]
                                             stos_group_node, True, Logger)
    if not pair_tasks:
        raise NornirUserException(f"StosBrutePair: no filter matching '{FiltersRegEx}' in both section "
                                  f"{ControlSection} and section {MappedSection}")
    if not any(t.needs_work for t in pair_tasks):
        Logger.info("StosBrutePair: %d <- %d is already current in %s; delete its .stos to recompute",
                    ControlSection, MappedSection, stos_group_node.Name)

    kwargs['NoFlipCheck'] = False
    kwargs.pop('Method', None)
    yield from _stos_brute_pairs(Parameters, pair_tasks, len(mappings), stos_group_node,
                                 nornir_imageregistration.settings.SliceToSliceMethod.BruteForce, Logger,
                                 stos_brute_pairs.InProcessPairExecutor(), **kwargs)


def _parse_gpu_workers(gpu_workers: typing.Any) -> int:
    """Pipeline ``GpuWorkers`` attribute -> int; unset, empty or <= 0 is 0 (automatic)."""
    if gpu_workers is None or gpu_workers == '':
        return 0
    return max(0, int(gpu_workers))


def _create_stos_brute_executor(gpu_workers: int, total_pairs: int,
                                Logger: logging.Logger) -> stos_brute_pairs.StosBrutePairExecutor:
    """Pick the pair executor: GPU worker processes when asked for and useful, else in process."""
    if gpu_workers == 1:
        return stos_brute_pairs.InProcessPairExecutor()
    if not nornir_imageregistration.UsingCupy():
        if gpu_workers > 1:
            Logger.warning("StosBruteAll: -GpuWorkers %d needs the CuPy backend; the active backend is "
                           "NumPy, so pairs register one at a time in this process", gpu_workers)
        return stos_brute_pairs.InProcessPairExecutor()
    memory_limit = stos_brute_pairs.gpu_worker_memory_limit()
    if gpu_workers == 0:
        gpu_workers = stos_brute_pairs.auto_gpu_worker_count()
        Logger.info("StosBruteAll: automatic -GpuWorkers = %d (%d cores, GPU memory fits %s)",
                    gpu_workers, os.cpu_count() or 1, memory_limit if memory_limit is not None else "?")
    workers = min(gpu_workers, total_pairs)
    if memory_limit is not None and workers > memory_limit:
        Logger.warning("StosBruteAll: %d GPU workers exceed the %d the GPU's free memory fits "
                       "(~%.1f GB each); workers may fail with out-of-memory errors",
                       workers, memory_limit, stos_brute_pairs.GPU_WORKER_DEVICE_BYTES / 2 ** 30)
    if workers <= 1:
        return stos_brute_pairs.InProcessPairExecutor()
    return stos_brute_pairs.GpuWorkerPairExecutor(workers)


def _stos_brute_pairs(Parameters: dict, pair_tasks: list[_BrutePairTask], mapping_count: int,
                      stos_group_node: StosGroupNode,
                      Method: nornir_imageregistration.settings.SliceToSliceMethod,
                      Logger: logging.Logger, executor: stos_brute_pairs.StosBrutePairExecutor,
                      save_interval_seconds: float = STOS_BRUTE_SAVE_INTERVAL_SECONDS, **kwargs):
    """Prepare each pair here, compute it on *executor*, publish it here; save in batches.

    Prepare and finish touch the volume tree, so they stay in this process. Pairs are
    prepared in ``pair_tasks`` order and published as they finish; only
    :func:`stos_brute_pairs.run_stos_brute_pair` goes to the executor, with at most
    ``executor.max_in_flight`` jobs submitted. Yields the StosGroup
    for saving at most every ``save_interval_seconds``, at the end and before raising.
    A failed pair stops new submissions; submitted pairs still finish and are saved, then
    :class:`stos_brute_pairs.StosBrutePairError` names every failed pair. A pair whose
    input image cannot be made is skipped with an ERROR; the skipped pairs are listed at
    the end, and :class:`NornirUserException` is raised when every pair was skipped.
    Shuts the executor down.
    """
    OutputStosType = kwargs.get('Type', 'Brute')
    AngleSearchRange = kwargs.get('AngleSearchRange', None)
    if AngleSearchRange == "None":
        AngleSearchRange = None
    TestForFlip = not bool(kwargs.get('NoFlipCheck', False))
    UseMasks = True  # every .stos registration uses the Assemble masks (James, 2026-11-20)
    pixel_spacing_overrides = kwargs.get('PixelSpacingOverrides', None)

    total_pairs = sum(1 for t in pair_tasks if t.needs_work)
    remaining_per_mapping = collections.Counter(t.mapping_index for t in pair_tasks if t.needs_work)
    mappings_with_work = len(remaining_per_mapping)
    completed_pairs = 0
    completed_mappings = 0

    pair_track_id = "stos_brute:pairs"
    pair_label = f"StosBrute {stos_group_node.Name} ({executor.description})"
    mapping_track_id = "stos_brute:mappings"
    mapping_label = f"StosBrute mappings ({mapping_count})"
    if total_pairs:
        report_stos_work_progress(mapping_track_id, 0, mappings_with_work, mapping_label, depth=0)
        report_stos_work_progress(pair_track_id, 0, total_pairs, pair_label, depth=1)
    Logger.info("StosBruteAll: %d pair(s) to register (%s)", total_pairs, executor.description)

    def _publish(task: _BrutePairTask, prepared: BrutePairPrepared) -> None:
        nonlocal completed_pairs, completed_mappings
        finish_filter_to_filter_brute_registration(stos_group_node, prepared,
                                                   task.control_filter, task.mapped_filter)
        completed_pairs += 1
        if total_pairs:
            report_stos_work_progress(pair_track_id, min(completed_pairs, total_pairs), total_pairs,
                                      pair_label, depth=1)
        if remaining_per_mapping[task.mapping_index] > 0:
            remaining_per_mapping[task.mapping_index] -= 1
            if remaining_per_mapping[task.mapping_index] == 0:
                completed_mappings += 1
                report_stos_work_progress(mapping_track_id, completed_mappings, mappings_with_work,
                                          mapping_label, depth=0)

    def _discard_staging(prepared: BrutePairPrepared) -> None:
        staging = prepared.job.staging_path if prepared.job is not None else None
        if staging is not None:
            with contextlib.suppress(FileNotFoundError):
                os.remove(staging)

    in_flight: collections.deque[tuple[_BrutePairTask, BrutePairPrepared,
                                       concurrent.futures.Future[stos_brute_pairs.StosBrutePairResult]]] = \
        collections.deque()
    failures: list[tuple[str, BaseException]] = []
    ambiguous: list[str] = []
    # (pair, angle, weight) of every pair whose .stos feeds the next stage: computed, manual or already current.
    chosen: list[tuple[str, float | None, float | None]] = []
    skipped: list[str] = []  # prepare logged why: an input image could not be made
    prepared_count = 0
    pending = iter(pair_tasks)
    unsaved = False
    last_save = time.monotonic()
    try:
        while True:
            # Read each time: the GPU executor allows more while pairs wait to run alone on the GPU.
            while not failures and len(in_flight) < max(1, int(executor.max_in_flight)):
                task = next(pending, None)
                if task is None:
                    break
                print("\tMap - " + task.mapped_filter.FullPath)
                print("\tCtrl - " + task.control_filter.FullPath)
                OutputFile = nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode.GenerateStosFilename(
                    task.control_filter, task.mapped_filter)  # type: ignore[arg-type]
                try:
                    (added, _stos_mapping_node) = stos_group_node.GetOrCreateSectionMapping(task.mapped_section)
                    unsaved = unsaved or added
                    prepared = prepare_filter_to_filter_brute_registration(
                        stos_group=stos_group_node,
                        control_filter=task.control_filter,
                        mapped_filter=task.mapped_filter,
                        output_type=OutputStosType,
                        output_path=OutputFile,
                        use_masks=UseMasks,
                        angle_search_range=AngleSearchRange,
                        test_for_flip=TestForFlip,
                        method=Method,
                        logger=Logger,
                        staging_suffix=_STOS_BRUTE_STAGING_SUFFIX,
                        pixel_spacing_overrides=pixel_spacing_overrides)
                    prepared_count += 1
                    if prepared is None:
                        skipped.append(OutputFile)
                        continue
                    if prepared.action == BrutePairAction.CURRENT:
                        chosen.append((_brute_pair_name(task.control_filter, task.mapped_filter),
                                       prepared.stos_node.BruteAngle, prepared.stos_node.BruteWeight))
                        continue
                    unsaved = True
                    if prepared.job is None:
                        _publish(task, prepared)
                        chosen.append((_brute_pair_name(task.control_filter, task.mapped_filter), None, None))
                        continue
                    _discard_staging(prepared)
                    try:
                        # The in-process executor computes the pair here.
                        future = executor.submit(prepared.job)
                    except BaseException:
                        _discard_staging(prepared)
                        raise
                except Exception as e:  # noqa: BLE001 - any failure stops submissions; reported with the pair
                    Logger.error("StosBrute could not prepare pair %s: %s", OutputFile, e)
                    failures.append((OutputFile, e))
                    break
                in_flight.append((task, prepared, future))

            if not in_flight:
                break

            # Publish whichever pair finishes first (oldest first among finished ones). Waiting on the oldest
            # left every other worker idle behind one slow pair (RC1, 2026-11-21: a pair on the NumPy fallback).
            finished = next((entry for entry in in_flight if entry[2].done()), None)
            if finished is None:
                concurrent.futures.wait([entry[2] for entry in in_flight],
                                        return_when=concurrent.futures.FIRST_COMPLETED)
                finished = next(entry for entry in in_flight if entry[2].done())
            in_flight.remove(finished)
            task, prepared, future = finished
            pair_name = prepared.job.pair_name if prepared.job is not None else str(task)
            try:
                result = future.result()
                _publish(task, prepared)
                # A timed save may have run since this pair was submitted: without this, a pair published after
                # it was never saved and lost its checksum and pose (BruteOnly test, pairs slower than the interval).
                unsaved = True
            except Exception as e:  # noqa: BLE001 - registration errors are arbitrary; reported with the pair
                Logger.error("StosBrute failed for pair %s: %s", pair_name, e)
                prettyoutput.LogErr(f"StosBrute failed for pair {pair_name}: {e}")
                failures.append((pair_name, e))
                _discard_staging(prepared)
                continue

            gpu_pool = (f", GPU pool {result.gpu_pool_bytes / 2 ** 20:.0f} MB"
                        if result.gpu_pool_bytes is not None else "")
            Logger.info("StosBrute %s: %s; %.1f s in process %d%s; masks %s, %s", result.pair_name,
                        result.describe(), result.elapsed_seconds, result.pid, gpu_pool,
                        prepared.job.target_mask_path if prepared.job is not None else None,
                        prepared.job.source_mask_path if prepared.job is not None else None)
            # Recorded so a rerun that keeps this .stos as current still knows its pose (q001269).
            prepared.stos_node.BruteAngle = result.angle
            prepared.stos_node.BruteWeight = result.weight
            chosen.append((_brute_pair_name(task.control_filter, task.mapped_filter), result.angle, result.weight))
            if result.ambiguous:
                ambiguous.append(result.pair_name)
                Logger.warning("StosBrute %s: ambiguous pose (weight %.2f < %.1f); it may differ between "
                               "runs or platforms, check it before trusting it", result.pair_name,
                               result.weight, stos_brute_pairs.STOS_BRUTE_AMBIGUOUS_WEIGHT)
            if time.monotonic() - last_save >= save_interval_seconds:
                unsaved = False
                last_save = time.monotonic()
                (yield stos_group_node)
    except BaseException as e:
        # Interrupted, or a bug in this loop: do not wait for submitted registrations, but
        # save the pairs already published before the exception propagates.
        executor.shutdown(cancel_pending=True)
        for _task, queued, _future in in_flight:
            _discard_staging(queued)
        if unsaved and not isinstance(e, GeneratorExit):
            (yield stos_group_node)
        raise

    executor.shutdown()

    skipped_message = None
    if skipped:
        skipped_message = (f"StosBrute {stos_group_node.Name}: {len(skipped)} of {prepared_count} pair(s) skipped "
                           f"because an input image could not be made (reasons logged above): {', '.join(skipped)}")
        Logger.error("%s", skipped_message)
        prettyoutput.LogErr(skipped_message)

    if ambiguous:
        prettyoutput.LogErr(f"StosBrute: {len(ambiguous)} ambiguous pose(s) (weight < "
                            f"{stos_brute_pairs.STOS_BRUTE_AMBIGUOUS_WEIGHT}): {', '.join(ambiguous)}")

    if unsaved:
        (yield stos_group_node)

    if failures:
        names = ", ".join(name for name, _ in failures)
        raise stos_brute_pairs.StosBrutePairError(
            f"StosBrute failed for {len(failures)} pair(s): {names}. "
            f"{completed_pairs} pair(s) completed and were saved.",
            [name for name, _ in failures]) from failures[0][1]

    if skipped_message is not None and len(skipped) == prepared_count:
        raise NornirUserException(skipped_message)

    _raise_if_every_pose_ambiguous(stos_group_node, chosen, Logger)


def _is_ambiguous_weight(weight: float | None) -> bool:
    """True when a recorded StosBrute weight is below :data:`stos_brute_pairs.STOS_BRUTE_AMBIGUOUS_WEIGHT`."""
    return weight is not None and weight < stos_brute_pairs.STOS_BRUTE_AMBIGUOUS_WEIGHT


def _raise_if_every_pose_ambiguous(stos_group_node: StosGroupNode,
                                   chosen: list[tuple[str, float | None, float | None]],
                                   Logger: logging.Logger) -> None:
    """Stop the run when every chosen pair's pose is ambiguous (James, q001269).

    ``chosen`` lists (pair, angle, weight) for every pair whose .stos feeds the next stage, including pairs kept as
    current (their weight is recorded on the transform node). A manual pair, or one registered before weights were
    recorded, has no weight and counts as unambiguous. One unambiguous pair keeps today's behaviour: per-pair
    warnings only. The .stos files are already written and saved, so Manual fixes can follow.
    """
    if not chosen or not all(_is_ambiguous_weight(weight) for _name, _angle, weight in chosen):
        return
    threshold = stos_brute_pairs.STOS_BRUTE_AMBIGUOUS_WEIGHT
    lines = [f"  {name}: angle {angle:.2f} deg, weight {weight:.2f}" if angle is not None else
             f"  {name}: weight {weight:.2f}" for name, angle, weight in chosen]
    manual_folder = os.path.join(stos_group_node.FullPath, 'Manual')
    message = (f"StosBrute {stos_group_node.Name}: every one of the {len(chosen)} pair(s) has an ambiguous pose "
               f"(weight < {threshold:g}), so the poses are likely wrong and later stages would refine from them:\n"
               + "\n".join(lines) +
               f"\nThe .stos files are written. Place a Manual .stos for these pairs in {manual_folder}, or rerun "
               f"AlignSections with other brute settings (-Method, -AngleRange, -Downsample).")
    Logger.error("%s", message)
    prettyoutput.LogErr(message)
    raise AllBrutePosesAmbiguousError(message, chosen)


def GetImage(block_node: BlockNode, SectionNumber: int, Channel: str, Filter: str, Downsample: int) \
        -> tuple[ImageNode | None, ImageNode | None]:
    """Return filter/mask images, or (None, None) when missing or not generable.

    Raises are converted to None so callers such as AssembleStosOverlays can skip
    pairs whose assembled mosaics are absent (empty ImageSet, no source level).
    """

    sectionNode = block_node.GetSection(SectionNumber)
    if sectionNode is None:
        return None, None

    channelNode = sectionNode.GetChannel(Channel)
    if channelNode is None:
        return None, None

    filterNode = channelNode.GetFilter(Filter)
    if filterNode is None:
        return None, None

    try:
        return filterNode.GetOrCreateImage(Downsample), filterNode.GetMaskImage(Downsample)
    except NornirUserException as e:
        prettyoutput.Log(
            f"Cannot obtain image for section {SectionNumber} {Channel}/{Filter} "
            f"downsample {Downsample}: {e}")
        return None, None


def _preload_stos_transform_images(block_node: BlockNode, transform_nodes: typing.Iterable[TransformNode]) -> None:
    """Load in parallel the section metadata ``StosImageNodes`` will look up for *transform_nodes*.

    Each lookup otherwise reads its Section, Channel, Filter, mask Filter and ImageSet
    ``VolumeData.xml`` files one at a time: 58% of the Grid32 overlay stage on the NAS
    (srv, RC3, 2026-11-02).
    """
    wanted: list[tuple[int, str, str]] = []
    for transform in transform_nodes:
        for number, channel, filter_name in (
                (transform.ControlSectionNumber, transform.ControlChannelName, transform.ControlFilterName),
                (transform.MappedSectionNumber, transform.MappedChannelName, transform.MappedFilterName)):
            if number is None or not isinstance(channel, str) or not isinstance(filter_name, str):
                continue
            try:
                section_number = int(number)
            except (TypeError, ValueError):
                continue
            wanted.append((section_number, channel, filter_name))
    link_prefetch.preload_section_images(block_node, wanted)


class StosImageNodesOutput(typing.NamedTuple):
    ControlImageNode: ImageNode | None
    ControlImageMaskNode: ImageNode | None
    MappedImageNode: ImageNode | None
    MappedImageMaskNode: ImageNode | None


def StosImageNodes(StosTransformNode: TransformNode, Downsample: int) -> StosImageNodesOutput:
    block_node = StosTransformNode.FindParent('Block')  # type: ignore[assignment]  # type: BlockNode | None

    (ControlImageNode, ControlImageMaskNode) = GetImage(block_node,  # type: ignore[arg-type]
                                                        SectionNumber=StosTransformNode.ControlSectionNumber,  # type: ignore[arg-type]
                                                        Channel=StosTransformNode.ControlChannelName,
                                                        Filter=StosTransformNode.ControlFilterName,
                                                        Downsample=Downsample)

    (MappedImageNode, MappedImageMaskNode) = GetImage(block_node,  # type: ignore[arg-type]
                                                      SectionNumber=StosTransformNode.MappedSectionNumber,  # type: ignore[arg-type]
                                                      Channel=StosTransformNode.MappedChannelName,
                                                      Filter=StosTransformNode.MappedFilterName,
                                                      Downsample=Downsample)

    return StosImageNodesOutput(ControlImageNode=ControlImageNode, ControlImageMaskNode=ControlImageMaskNode,
                                MappedImageNode=MappedImageNode, MappedImageMaskNode=MappedImageMaskNode)


def ValidateSectionMappingPipeline(Parameters, Logger, section_mapping_node: SectionMappingsNode, **kwargs) \
        -> XElementWrapper | None:
    return ValidateSectionMapping(section_mapping_node, Logger)


def ValidateSectionMapping(section_mapping_node: SectionMappingsNode, Logger) -> XElementWrapper | None:
    save_node = False
    cleaned, reason = section_mapping_node.CleanIfInvalid()
    save_node |= cleaned
    for t in section_mapping_node.Transforms:
        save_node |= ValidateSectionMappingTransform(t, Logger) is not None

    for img in section_mapping_node.Images:
        cleaned, reason = img.CleanIfInvalid()
        save_node |= cleaned

    if save_node:
        return section_mapping_node

    return None


def ValidateSectionMappingTransformPipeline(Parameters, Logger, stos_transform_node: TransformNode, **kwargs) \
        -> XElementWrapper | None:
    return ValidateSectionMappingTransform(stos_transform_node, Logger)


def ValidateSectionMappingTransform(stos_transform_node: TransformNode, Logger) -> XElementWrapper | None:
    parent = stos_transform_node.Parent
    stos_group = stos_transform_node.FindParent('StosGroup')
    downsample = int(stos_group.Downsample)  # type: ignore[union-attr]
    (mapped_filter, mapped_mask_filter) = __MappedFilterForTransform(stos_transform_node)  # type: ignore[union-attr]
    (control_filter, control_mask_filter) = __ControlFilterForTransform(stos_transform_node)  # type: ignore[union-attr]

    if mapped_filter is None or control_filter is None:
        Logger.warn("Removed stos file for missing filters: %s" % stos_transform_node.FullPath)
        parent.remove(stos_transform_node)  # type: ignore[union-attr]
        return parent

    # Could be a generated transform not pointing at actual images, move on if the input image does not exist at that level 
    if control_filter.GetImage(downsample) is None:
        return None
    if mapped_filter.GetImage(downsample) is None:
        return None

    if FixStosFilePaths(control_filter, mapped_filter, stos_transform_node, downsample):
        Logger.warn("Updated stos images: %s" % stos_transform_node.FullPath)
        return parent

    return None


def _stos_on_disk_has_windows_absolute_paths(stos_path: str) -> bool:
    """True when image/mask lines still store a Windows drive or UNC path."""
    try:
        with open(stos_path, encoding='utf-8') as handle:
            lines = handle.readlines()
    except OSError:
        return False
    candidates = [lines[0], lines[1]] if len(lines) >= 2 else []
    if len(lines) > 8:
        candidates.extend(lines[8:10])
    return any(stosfile._looks_like_windows_absolute(line.strip()) for line in candidates)


def UpdateStosImagePaths(StosTransformPath: str, ControlImageFullPath: str, MappedImageFullPath: str,
                         ControlImageMaskFullPath: str | None = None,
                         MappedImageMaskFullPath: str | None = None) -> bool:
    """
    Replace the paths of the stos file with the passed parameters
    :return: True if the stos file was updated
    """

    # Patch absolute/filter image paths into the .stos before assemble consumers load it.
    InputStos = stosfile.StosFile.Load(StosTransformPath)

    NeedsUpdate = (
        not stosfile.paths_refer_to_same_file(InputStos.ControlImageFullPath, ControlImageFullPath)
        or not stosfile.paths_refer_to_same_file(InputStos.MappedImageFullPath, MappedImageFullPath)
        or not stosfile.paths_refer_to_same_file(InputStos.ControlMaskFullPath, ControlImageMaskFullPath)
        or not stosfile.paths_refer_to_same_file(InputStos.MappedMaskFullPath, MappedImageMaskFullPath)
        or _stos_on_disk_has_windows_absolute_paths(StosTransformPath)
    )

    if NeedsUpdate:
        InputStos.ControlImageFullPath = ControlImageFullPath
        InputStos.MappedImageFullPath = MappedImageFullPath

        if InputStos.ControlMaskName is not None:
            InputStos.ControlMaskFullPath = ControlImageMaskFullPath

        if InputStos.MappedMaskName is not None:
            InputStos.MappedMaskFullPath = MappedImageMaskFullPath

        InputStos.Save(StosTransformPath)

    return NeedsUpdate


def FixStosFilePaths(ControlFilter: FilterNode, MappedFilter: FilterNode, StosTransformNode: TransformNode,
                     Downsample: int, StosFilePath: str | None = None):
    """Check if the stos file uses appropriate images for the passed filters"""

    if StosFilePath is None:
        StosFilePath = StosTransformNode.FullPath

    if ControlFilter.GetMaskImage(Downsample) is None or MappedFilter.GetMaskImage(Downsample) is None:
        return UpdateStosImagePaths(StosFilePath,
                                    ControlFilter.GetImage(Downsample).FullPath,  # type: ignore[union-attr]
                                    MappedFilter.GetImage(Downsample).FullPath)  # type: ignore[union-attr]
    else:
        return UpdateStosImagePaths(StosFilePath,
                                    ControlFilter.GetImage(Downsample).FullPath,  # type: ignore[union-attr]
                                    MappedFilter.GetImage(Downsample).FullPath,  # type: ignore[union-attr]
                                    ControlFilter.GetMaskImage(Downsample).FullPath,  # type: ignore[union-attr]
                                    MappedFilter.GetMaskImage(Downsample).FullPath)  # type: ignore[union-attr]


def _conventional_stos_name(t: TransformNode) -> str:
    """The conventional .stos basename for a transform's current section, channel and filter attributes."""
    return StosGroupNode.GenerateStosFilenameFromParts(
        t.attrib.get('MappedSectionNumber'), t.attrib.get('ControlSectionNumber'),  # type: ignore[arg-type]
        t.attrib.get('ControlChannelName'), t.attrib.get('ControlFilterName'),  # type: ignore[arg-type]
        t.attrib.get('MappedChannelName'), t.attrib.get('MappedFilterName'))  # type: ignore[arg-type]


def _rename_manual_override(stos_group: StosGroupNode, old_name: str, new_name: str,
                            Logger: logging.Logger) -> str | None:
    """Rename ``Manual/<old_name>`` to ``Manual/<new_name>`` so the hand fix still overrides the renamed transform.

    PathToManualTransform finds an override by the group-root file's basename, so a Manual file left under the
    old name would be silently ignored the next time that pair is refined (RC1_Crush Grid16, 2026-11-11). An
    existing override under the new name is kept and the old one left in place. Returns the override path, or
    None when there is none.
    """
    old_full = os.path.join(stos_group.ManualInputDirectory, old_name)
    new_full = os.path.join(stos_group.ManualInputDirectory, new_name)
    if old_name == new_name or not os.path.exists(old_full):
        return new_full if os.path.exists(new_full) else None
    if os.path.exists(new_full):
        Logger.warning("Manual override %s not renamed: %s already exists", old_full, new_full)
        return new_full
    shutil.move(old_full, new_full)
    nornir_buildmanager.volumemanager.stosgroupnode.invalidate_manual_folder_listing(stos_group.ManualInputDirectory)
    Logger.info("Manual override %s renamed to %s", old_full, new_name)
    return new_full


def RenameStosTransformFilter(stos_transform_node: TransformNode, OldName: str, NewName: str,
                              Logger: logging.Logger | None = None, **kwargs) -> XElementWrapper | None:
    """Point a stos transform that names filter ``OldName`` at ``NewName`` after a RenameFilter or re-import.

    A side (Control or Mapped) is updated only when its section's channel has ``NewName`` and no longer has
    ``OldName``, so sections that still hold ``OldName`` (e.g. legacy Raw8 next to crushed Quantized) keep their
    transforms. Without this a transform names a missing filter and validation deletes it unless it is locked
    (SectionMappingsNode.CleanTransformsIfInvalid). The .stos file, and a hand fix under the group's Manual/
    folder, are renamed to the conventional name and their image paths are pointed at the new filter when its
    images exist. The transform itself, and so its checksum, is unchanged.
    """
    if Logger is None:
        Logger = logging.getLogger(__name__ + '.RenameStosTransformFilter')

    t = stos_transform_node
    old_conventional_name = _conventional_stos_name(t)
    changed = False
    for side in ('Control', 'Mapped'):
        attrib_name = side + 'FilterName'
        if stos_transform_node.attrib.get(attrib_name) != OldName:
            continue
        filter_node = __GetFilter(stos_transform_node, int(stos_transform_node.attrib[side + 'SectionNumber']),
                                  stos_transform_node.attrib.get(side + 'ChannelName'), NewName)
        if filter_node is None or filter_node.Parent.GetFilter(OldName) is not None:  # type: ignore[union-attr]
            continue
        stos_transform_node.attrib[attrib_name] = NewName
        changed = True

    if not changed:
        return None

    stos_group = t.FindParent('StosGroup')
    if isinstance(stos_group, StosGroupNode):
        old_path = t.Path
        # Only files that follow the naming convention are renamed; hand-named .stos files keep their names.
        if t.Path == old_conventional_name:
            stos_group.EnsureConventionalStosPath(t, _conventional_stos_name(t))
        manual_path = _rename_manual_override(stos_group, old_path, t.Path, Logger)

        (mapped_filter, _) = __MappedFilterForTransform(t)  # type: ignore[misc]
        (control_filter, _) = __ControlFilterForTransform(t)  # type: ignore[misc]
        downsample = int(stos_group.Downsample)
        if (mapped_filter is not None and control_filter is not None
                and control_filter.GetImage(downsample) is not None
                and mapped_filter.GetImage(downsample) is not None):
            for stos_path in (t.FullPath, manual_path):
                if stos_path is not None and os.path.exists(stos_path):
                    FixStosFilePaths(control_filter, mapped_filter, t, downsample, StosFilePath=stos_path)

    Logger.info("Stos transform %s now names filter %s instead of %s", t.FullPath, NewName, OldName)
    return t.Parent


def RenameFilterImages(FilterNode: FilterNode, OldName: str, Logger: logging.Logger | None = None,
                       **kwargs) -> XElementWrapper | None:
    """Rename a renamed filter's assembled images from ``<section>_<channel>_<OldName>`` to the filter's name.

    RenameFilter moves the filter folder but left the assembled images named after the old filter
    (RC1_Crush ``Quantized/Images/032/0122_TEM_Raw8.png``). An image whose new name already exists is left alone.
    Run :func:`RenameStosImageReferences` afterwards so .stos files name the renamed images.
    """
    if Logger is None:
        Logger = logging.getLogger(__name__ + '.RenameFilterImages')
    if FilterNode.Name == OldName or not FilterNode.HasImageset:
        return None

    changed = False
    for image in list(FilterNode.Imageset.Images):
        extension = os.path.splitext(image.Path)[1]
        new_name = FilterNode.DefaultImageName(extension)
        old_name = new_name[:-len(FilterNode.Name + extension)] + OldName + extension
        if image.Path != old_name:
            continue
        old_full = image.FullPath
        new_full = os.path.join(os.path.dirname(old_full), new_name)
        if os.path.exists(old_full):
            if os.path.exists(new_full):
                Logger.warning("Image %s not renamed: %s already exists", old_full, new_full)
                continue
            shutil.move(old_full, new_full)
        image.Path = new_name
        changed = True
        Logger.info("Image %s renamed to %s", old_full, new_name)

    return FilterNode.Parent if changed else None


def _renamed_filter_image_path(path: str | None, OldName: str, NewName: str) -> str | None:
    """New path for a .stos image line that names an image of filter ``OldName`` renamed to ``NewName``.

    Matches ``<channel dir>/<OldName or NewName>/Images/<level>/<prefix>_<OldName><ext>`` and also
    ``<OldName>/Images/<level>/<any name>`` (the folder was moved), so lines naming levels that were never
    assembled are fixed too. None when the line does not name such an image, or when the section still has an
    ``OldName`` folder (that filter was not renamed).
    """
    if path is None:
        return None
    norm = os.path.normpath(path)
    level_dir, base = os.path.split(norm)
    images_dir = os.path.dirname(level_dir)
    if os.path.basename(images_dir) != 'Images':
        return None
    filter_dir = os.path.dirname(images_dir)
    filter_name = os.path.basename(filter_dir)
    if filter_name not in (OldName, NewName):
        return None
    channel_dir = os.path.dirname(filter_dir)
    if os.path.isdir(os.path.join(channel_dir, OldName)):
        return None
    stem, extension = os.path.splitext(base)
    if stem.endswith(f"_{OldName}"):
        base = stem[:-len(OldName)] + NewName + extension
    elif filter_name == NewName:
        return None
    new_path = os.path.join(channel_dir, NewName, 'Images', os.path.basename(level_dir), base)
    return None if os.path.normcase(new_path) == os.path.normcase(norm) else new_path


def RenameStosImageReferences(StosGroupNode: StosGroupNode, OldName: str, NewName: str,
                              Logger: logging.Logger | None = None, **kwargs) -> None:
    """Point the image and mask lines of every .stos under a StosGroup folder at a renamed filter's images.

    Covers the group root and its Manual/, Automatic/ and other subfolders, and lines naming image levels that were
    never assembled, which :func:`RenameStosTransformFilter` (existing images only) does not reach. Only the path
    lines change; the transform, and so its checksum, is kept.
    """
    if Logger is None:
        Logger = logging.getLogger(__name__ + '.RenameStosImageReferences')
    if OldName == NewName or not os.path.isdir(StosGroupNode.FullPath):
        return

    for dirpath, _, filenames in os.walk(StosGroupNode.FullPath):
        for filename in filenames:
            if not filename.lower().endswith('.stos'):
                continue
            stos_path = os.path.join(dirpath, filename)
            try:
                stos = stosfile.StosFile.Load(stos_path)
            except (OSError, ValueError) as e:
                Logger.warning("Skipping unreadable stos %s: %s", stos_path, e)
                continue
            changed = False
            for attr in ('ControlImageFullPath', 'MappedImageFullPath', 'ControlMaskFullPath', 'MappedMaskFullPath'):
                new_path = _renamed_filter_image_path(getattr(stos, attr), OldName, NewName)
                if new_path is not None:
                    setattr(stos, attr, new_path)
                    changed = True
            if changed:
                stos.Save(stos_path)
                Logger.info("Stos %s now names %s images", stos_path, NewName)


# Slack, in group-image pixels, when comparing a .stos's image dims with the images it is installed on.
# Downsampled sizes round, so one level's dims times the factor can miss the next level's by a pixel.
_STOS_IMAGE_DIM_SLACK_PX = 2.0

# A .stos whose dims are within this fraction of the group's images was drawn at the group's downsample (pyramid
# levels differ by 2x). Real Manual files differ by up to ~1% because the section was re-assembled after the hand
# fix was drawn (RC2-mirror and RPC1: 16 of 192 Manual files, 2026-12-03); they keep today's install as drawn.
_STOS_SAME_LEVEL_FRACTION = 0.25


def _stos_dims_match(stos_dims: list[tuple[float, float]], image_dims: list[tuple[float, float]],
                     scalar: float) -> bool:
    """True when every (width, height) in *stos_dims* times *scalar* is within the slack of *image_dims*."""
    return all(abs(s * scalar - i) <= _STOS_IMAGE_DIM_SLACK_PX
               for stos_wh, image_wh in zip(stos_dims, image_dims)
               for s, i in zip(stos_wh, image_wh))


def RescaleStosToGroupImages(StosFilePath: str, ControlImageFullPath: str, MappedImageFullPath: str,
                             Downsample: float) -> bool:
    """Rescale a copied ``.stos`` drawn at another downsample to the group's images.

    A hand fix saved into a group's Manual folder may have been drawn on images of
    another downsample (Quantized ds32 saved into StosBrute64/Manual). Its transform
    and image dims are then in that downsample's pixels, and rewriting only the image
    paths installs a mis-scaled pose. When the control and mapped dims differ from
    the group's images by one integer-downsample factor (within
    ``_STOS_IMAGE_DIM_SLACK_PX``), the file is rescaled with
    :meth:`StosFile.ChangeTransformPixelSpacing`, the scaler ScaleStosGroup uses.
    When the dims already match, the file is not touched. Dims within
    ``_STOS_SAME_LEVEL_FRACTION`` of the images are the same level on re-assembled
    images: the file is not touched and a warning names both sizes. Images missing
    on disk skip the check.

    :raises NornirUserException: the dims are another level's and no single downsample factor explains both.
    :return: True if the file was rescaled.
    """
    if not (os.path.exists(ControlImageFullPath) and os.path.exists(MappedImageFullPath)):
        return False

    stos = stosfile.StosFile.Load(StosFilePath)
    if stos.ControlImageDim is None or stos.MappedImageDim is None:
        return False
    stos_dims = [(float(stos.ControlImageDim[2]), float(stos.ControlImageDim[3])),
                 (float(stos.MappedImageDim[2]), float(stos.MappedImageDim[3]))]
    (control_h, control_w) = nornir_imageregistration.core.GetImageSize(ControlImageFullPath)
    (mapped_h, mapped_w) = nornir_imageregistration.core.GetImageSize(MappedImageFullPath)
    image_dims = [(float(control_w), float(control_h)), (float(mapped_w), float(mapped_h))]

    if _stos_dims_match(stos_dims, image_dims, 1.0):
        return False

    logger = logging.getLogger(__name__ + '.RescaleStosToGroupImages')
    dims_text = (f"image dims (control {stos_dims[0][0]:g}x{stos_dims[0][1]:g}, "
                 f"mapped {stos_dims[1][0]:g}x{stos_dims[1][1]:g}) vs the ds{Downsample:g} images "
                 f"(control {image_dims[0][0]:g}x{image_dims[0][1]:g}, "
                 f"mapped {image_dims[1][0]:g}x{image_dims[1][1]:g})")
    stos_total = sum(sum(wh) for wh in stos_dims)
    image_total = sum(sum(wh) for wh in image_dims)
    if stos_total <= 0 or abs(stos_total / image_total - 1.0) < _STOS_SAME_LEVEL_FRACTION:
        logger.warning("%s: %s differ but are the same downsample; installed as drawn", StosFilePath, dims_text)
        return False

    # Downsample the .stos was drawn at, snapped to an integer level.
    stos_downsample = round(Downsample * image_total / stos_total)
    if stos_downsample < 1 or not _stos_dims_match(stos_dims, image_dims, stos_downsample / Downsample):
        raise NornirUserException(
            f"{StosFilePath}: {dims_text} differ by no single downsample factor. "
            "Redraw the registration on this group's images.")

    rescaled = stos.ChangeTransformPixelSpacing(
        oldspacing=stos_downsample,
        newspacing=int(Downsample),
        ControlImageFullPath=ControlImageFullPath,
        MappedImageFullPath=MappedImageFullPath,
        ControlMaskFullPath=stos.ControlMaskFullPath,
        MappedMaskFullPath=stos.MappedMaskFullPath)
    rescaled.Save(StosFilePath)
    logger.info(
        "%s was drawn at ds%d (control %gx%g); rescaled to the group's ds%g images (control %gx%g)",
        StosFilePath, stos_downsample, stos_dims[0][0], stos_dims[0][1], Downsample,
        image_dims[0][0], image_dims[0][1])
    return True


def RebaseCopiedStosPaths(StosFilePath: str,
                          ControlFilter: FilterNode,
                          MappedFilter: FilterNode,
                          Downsample: int,
                          UseMasks: bool,
                          StosTransformNode: TransformNode | None = None) -> None:
    """Rewrite image/mask paths after copying a ``.stos`` into a new directory.

    Relative image lines are valid only for the source directory. After a Manual
    → group-root (or reverse) ``shutil.copy``, rewrite absolute filter paths and
    ``Save`` so on-disk lines are relative to the destination ``.stos``.

    A hand fix drawn at another downsample (Manual on ds32 images saved into a ds64
    group) is first rescaled to the group's images; see
    :func:`RescaleStosToGroupImages`.
    """
    control_image = ControlFilter.GetImage(Downsample)
    mapped_image = MappedFilter.GetImage(Downsample)
    if control_image is not None and mapped_image is not None:
        RescaleStosToGroupImages(StosFilePath, control_image.FullPath, mapped_image.FullPath, Downsample)

    if StosTransformNode is not None:
        FixStosFilePaths(
            ControlFilter, MappedFilter, StosTransformNode, Downsample, StosFilePath=StosFilePath)
    else:
        if control_image is None or mapped_image is None:
            prettyoutput.LogErr(
                f"Cannot rebase STOS paths; missing images for {StosFilePath}")
            return
        control_mask = ControlFilter.GetMaskImage(Downsample)
        mapped_mask = MappedFilter.GetMaskImage(Downsample)
        if control_mask is None or mapped_mask is None:
            UpdateStosImagePaths(StosFilePath, control_image.FullPath, mapped_image.FullPath)
        else:
            UpdateStosImagePaths(
                StosFilePath,
                control_image.FullPath,
                mapped_image.FullPath,
                control_mask.FullPath,
                mapped_mask.FullPath,
            )
    SetStosFileMasks(StosFilePath, ControlFilter, MappedFilter, UseMasks, Downsample)


def SectionToVolumeImage(Parameters, transform_node: TransformNode, Logger, CropUndefined: bool = True,
                         **kwargs) -> XElementWrapper | None:
    """Assemble the mapped image into control space for a slice-to-volume transform."""

    GroupNode = transform_node.FindParent("StosGroup")
    SaveRequired = False

    SectionMappingNode = transform_node.FindParent('SectionMappings')

    FilePrefix = str(SectionMappingNode.MappedSectionNumber) + '-' + str(transform_node.ControlSectionNumber) + '_'  # type: ignore[union-attr]
    WarpedOutputFilename = FilePrefix + 'warped_' + GroupNode.Name + "_" + transform_node.Type + '.png'  # type: ignore[union-attr]
    WarpedOutputFileFullPath = os.path.join(GroupNode.FullPath, WarpedOutputFilename)  # type: ignore[union-attr]

    # Create a node in the XML records

    (created, WarpedImageNode) = GetOrCreateImageNodeHelper(SectionMappingNode, WarpedOutputFileFullPath)
    WarpedImageNode.Type = 'Warped_' + transform_node.Type

    stosImages = StosImageNodes(transform_node, GroupNode.Downsample)  # type: ignore[union-attr]

    if stosImages.ControlImageNode is None or stosImages.MappedImageNode is None:
        prettyoutput.Log(
            f"Skipping SectionToVolumeImage for {transform_node.Path}: missing control or mapped image")
        return None

    # Compare the .stos file creation date to the output

    WarpedImageNode = transforms.RemoveOnMismatch(WarpedImageNode, 'InputTransformChecksum', transform_node.Checksum)

    if WarpedImageNode is not None:
        files.RemoveOutdatedFile(stosImages.ControlImageNode.FullPath, WarpedImageNode.FullPath)
        files.RemoveOutdatedFile(stosImages.MappedImageNode.FullPath, WarpedImageNode.FullPath)
    else:
        (created, WarpedImageNode) = GetOrCreateImageNodeHelper(SectionMappingNode, WarpedOutputFileFullPath)
        WarpedImageNode.Type = 'Warped_' + transform_node.Type

    if not os.path.exists(WarpedImageNode.FullPath):
        SaveRequired = True
        WarpedImageNode.InputTransformChecksum = transform_node.Checksum
        assemble.TransformStos(transform_node.FullPath, OutputFilename=WarpedImageNode.FullPath,
                               CropUndefined=CropUndefined)
        prettyoutput.Log("Saving image: " + WarpedImageNode.FullPath)

    if SaveRequired:
        return GroupNode
    else:
        return None


def AssembleStosOverlays(Parameters,
                         stos_map_node: nornir_buildmanager.volumemanager.StosMapNode,
                         group_node: nornir_buildmanager.volumemanager.StosGroupNode,
                         Logger, **kwargs) -> XElementWrapper | None:
    """Write overlay, difference, and warped preview PNGs for each STOS mapping.

    Uses ``assemble.WriteStosPreviewImages`` (mapped→control warp plus Pyre
    ChannelDodge overlay and absolute-difference images). Does not call ir-stom
    or ImageMagick.

    The PNGs are written on background threads while the next pair warps: on the
    NAS, writing a pair's ~45 MB of previews took longer than producing them
    (srv, RC3 Grid32, 2026-11-02). Every write finishes before this returns.
    """

    SectionMappingSaveRequired = False

    overlay_jobs: list[tuple[typing.Any, typing.Any, typing.Any]] = []
    for mapping_node in stos_map_node.Mappings:
        for MappedSection in mapping_node.Mapped:
            StosTransformNodes = group_node.TransformsForMapping(MappedSection, mapping_node.Control)  # type: ignore[arg-type]
            if StosTransformNodes is None:
                Logger.warn(
                    "No transform found for mapping: " + str(MappedSection) + " -> " + str(mapping_node.Control))
                continue
            for StosTransformNode in StosTransformNodes:
                if not os.path.exists(StosTransformNode.FullPath):
                    Logger.warn(
                        "Skipping AssembleStosOverlays; transform file missing: " + StosTransformNode.FullPath)
                    continue
                overlay_jobs.append((mapping_node, MappedSection, StosTransformNode))

    block_for_preload = group_node.FindParent('Block')
    if block_for_preload is not None:
        _preload_stos_transform_images(block_for_preload, (transform for _, _, transform in overlay_jobs))

    total_overlay_jobs = len(overlay_jobs)
    completed_overlay_jobs = 0
    overlay_track_id = "stos_overlays:jobs"
    overlay_label = f"AssembleStosOverlays → {group_node.Name}"
    if total_overlay_jobs:
        report_stos_work_progress(overlay_track_id, 0, total_overlay_jobs, overlay_label, depth=0)

    # Previews are diagnostics the next run regenerates when a file is missing, so a failed
    # write is logged rather than failing the stage (RC2, 2026-11-02: one CIFS connection
    # abort after six hours of overlays lost the stage's metadata and its downstream steps).
    preview_writer = BackgroundFileWriter(raise_errors=False)
    try:
        for mapping_node, MappedSection, StosTransformNode in overlay_jobs:
            SectionMappingNode = StosTransformNode.FindParent('SectionMappings')
            [TransformBaseFilename, ext] = os.path.splitext(StosTransformNode.Path)
            OverlayOutputFilename = 'overlay_' + TransformBaseFilename + '.png'
            DiffOutputFilename = 'diff_' + TransformBaseFilename + '.png'
            WarpedOutputFilename = 'warped_' + TransformBaseFilename + '.png'

            OverlayOutputFileFullPath = os.path.join(group_node.FullPath, OverlayOutputFilename)
            DiffOutputFileFullPath = os.path.join(group_node.FullPath, DiffOutputFilename)
            WarpedOutputFileFullPath = os.path.join(group_node.FullPath, WarpedOutputFilename)

            # Create a node in the XML records
            (created_overlay, OverlayImageNode) = GetOrCreateImageNodeHelper(SectionMappingNode,
                                                                             OverlayOutputFileFullPath)
            OverlayImageNode.Type = 'Overlay_' + StosTransformNode.Type
            (created_diff, DiffImageNode) = GetOrCreateImageNodeHelper(SectionMappingNode,
                                                                       DiffOutputFileFullPath)
            DiffImageNode.Type = 'Diff_' + StosTransformNode.Type
            (created_warped, WarpedImageNode) = GetOrCreateImageNodeHelper(SectionMappingNode,
                                                                           WarpedOutputFileFullPath)
            WarpedImageNode.Type = 'Warped_' + StosTransformNode.Type

            SectionMappingSaveRequired = SectionMappingSaveRequired or created_overlay or created_diff or created_warped

            stosImages = StosImageNodes(StosTransformNode, group_node.Downsample)  # type: ignore[arg-type]

            if stosImages.ControlImageNode is None or stosImages.MappedImageNode is None:
                prettyoutput.Log(
                    f"Skipping STOS overlay for {StosTransformNode.Path}: missing control or mapped image "
                    f"(empty or incomplete ImageSet)")
                completed_overlay_jobs += 1
                if total_overlay_jobs:
                    report_stos_work_progress(
                        overlay_track_id, completed_overlay_jobs, total_overlay_jobs, overlay_label, depth=0
                    )
                continue

            if created_overlay:
                OverlayImageNode.SetTransform(StosTransformNode)
            else:
                if not OverlayImageNode.CleanIfInputTransformMismatched(StosTransformNode):
                    files.RemoveOutdatedFile(StosTransformNode.FullPath, OverlayImageNode.FullPath)
                    files.RemoveOutdatedFile(stosImages.ControlImageNode.FullPath, OverlayImageNode.FullPath)
                    files.RemoveOutdatedFile(stosImages.MappedImageNode.FullPath, OverlayImageNode.FullPath)

            if created_diff:
                DiffImageNode.SetTransform(StosTransformNode)
            else:
                DiffImageNode.CleanIfInputTransformMismatched(StosTransformNode)

            if created_warped:
                WarpedImageNode.SetTransform(StosTransformNode)
            else:
                WarpedImageNode.CleanIfInputTransformMismatched(StosTransformNode)

            if not (os.path.exists(OverlayImageNode.FullPath) and os.path.exists(
                    DiffImageNode.FullPath) and os.path.exists(WarpedImageNode.FullPath)):

                # Keep .stos image paths aligned with filter ImageSet paths before assemble.
                if stosImages.ControlImageMaskNode is None or stosImages.MappedImageMaskNode is None:
                    UpdateStosImagePaths(StosTransformNode.FullPath,
                                         stosImages.ControlImageNode.FullPath,
                                         stosImages.MappedImageNode.FullPath, )
                else:
                    UpdateStosImagePaths(StosTransformNode.FullPath,
                                         stosImages.ControlImageNode.FullPath,
                                         stosImages.MappedImageNode.FullPath,
                                         stosImages.ControlImageMaskNode.FullPath,
                                         stosImages.MappedImageMaskNode.FullPath)

                assemble.WriteStosPreviewImages(
                    StosTransformNode.FullPath,
                    overlay_path=OverlayImageNode.FullPath,
                    diff_path=DiffImageNode.FullPath,
                    warped_path=WarpedImageNode.FullPath,
                    fixedImage=stosImages.ControlImageNode.FullPath,
                    warpedImage=stosImages.MappedImageNode.FullPath,
                    writer=preview_writer,
                )
                prettyoutput.Log(
                    f"Queued STOS previews for {StosTransformNode.Path}: "
                    f"overlay/diff/warped under {group_node.FullPath}")

                SectionMappingSaveRequired = True

                OverlayImageNode.SetTransform(StosTransformNode)
                DiffImageNode.SetTransform(StosTransformNode)
                WarpedImageNode.SetTransform(StosTransformNode)

            completed_overlay_jobs += 1
            if total_overlay_jobs:
                report_stos_work_progress(
                    overlay_track_id, completed_overlay_jobs, total_overlay_jobs, overlay_label, depth=0
                )
        preview_writer.close()
        if preview_writer.failed_paths:
            prettyoutput.LogErr(
                f"{len(preview_writer.failed_paths)} STOS preview(s) could not be written and will be "
                f"regenerated on the next run, e.g. {preview_writer.failed_paths[0]}")
    finally:
        # No-op after a clean close; on an error, still finish the queued writes.
        with contextlib.suppress(Exception):
            preview_writer.close()
        nornir_pools.ReleaseStagePools()

    if SectionMappingSaveRequired:
        return group_node

    return None


def CalculateStosGroupWarpMeasurementImages(Parameters, stos_map_node: StosMapNode, group_node: StosGroupNode, Logger,
                                            **kwargs) -> XElementWrapper:
    """Generate warp images and histograms for a STOS group."""

    maxReportedAngle = kwargs.get('MaxReportedAngle', None)
    RenderToSourceSpace = kwargs.get('RenderToSourceSpace', True)

    # oldDir = os.getcwd()
    TransformXPathTemplate = "SectionMappings[@MappedSectionNumber='%(MappedSection)d']/Transform[@ControlSectionNumber='%(ControlSection)d']"

    SaveRequired = False
    block_node = stos_map_node.FindParent('Block')

    for mapping_node in stos_map_node.findall('Mapping'):
        MappedSectionList = mapping_node.Mapped

        for MappedSection in MappedSectionList:
            # Find the inputTransformNode in the InputGroupNode
            # TransformXPath = TransformXPathTemplate % {'MappedSection' : MappedSection,
            #                                           'ControlSection' : mapping_node.Control}

            # StosTransformNode = GroupNode.find(TransformXPath)
            StosTransformNodes = group_node.TransformsForMapping(MappedSection, mapping_node.Control)
            if StosTransformNodes is None:
                Logger.warn(
                    "No transform found for mapping: " + str(MappedSection) + " -> " + str(mapping_node.Control))
                continue

            for StosTransformNode in StosTransformNodes:

                if not os.path.exists(StosTransformNode.FullPath):
                    continue

                SectionMappingNode = StosTransformNode.FindParent('SectionMappings')
                [TransformBaseFilename, ext] = os.path.splitext(StosTransformNode.Path)
                WarpImageOutputFilename = 'warp_' + TransformBaseFilename + '.png'
                HistogramOutputFilename = 'warpHistogram_' + TransformBaseFilename + '.xml'
                HistogramImageOutputFilename = 'warpHistogram_' + TransformBaseFilename + '.png'

                WarpImageOutputFileFullPath = os.path.join(group_node.FullPath, WarpImageOutputFilename)
                HistogramOutputFileFullPath = os.path.join(group_node.FullPath, HistogramOutputFilename)

                # Create a node in the XML records
                (created_warp, WarpImageNode) = GetOrCreateImageNodeHelper(SectionMappingNode,
                                                                           WarpImageOutputFileFullPath)
                WarpImageNode.Type = 'WarpMetricImage_' + StosTransformNode.Type
                #                 (created_histogram_image, WarpHistogramImageNode) = GetOrCreateImageNodeHelper(SectionMappingNode, HistogramImageOutputFileFullPath, StosTransformNode)
                #                 WarpHistogramImageNode.Type = 'WarpHistogram_' + StosTransformNode.Type
                (created_histogram, WarpHistogramNode) = GetOrCreateHistogramNodeHelper(SectionMappingNode,
                                                                                        HistogramOutputFilename,
                                                                                        HistogramImageOutputFilename,
                                                                                        StosTransformNode,
                                                                                        Type=f'WarpHistogram_{StosTransformNode.Type}')

                if created_warp:
                    WarpImageNode.SetTransform(StosTransformNode)
                else:
                    if WarpImageNode.CleanIfInputTransformMismatched(StosTransformNode):
                        files.RemoveOutdatedFile(StosTransformNode.FullPath, WarpImageNode.FullPath)

                #                 if created_histogram_image:
                #                     WarpHistogramImageNode.SetTransform(StosTransformNode)

                # Compare the .stos file creation date to the output

                # ===========================================================
                # if hasattr(OverlayImageNode, 'InputTransformChecksum'):
                #     transforms.RemoveOnMismatch(OverlayImageNode, 'InputTransformChecksum', StosTransformNode.Checksum)
                # if hasattr(DiffImageNode, 'InputTransformChecksum'):
                #     transforms.RemoveOnMismatch(DiffImageNode, 'InputTransformChecksum', StosTransformNode.Checksum)
                # if hasattr(WarpedImageNode, 'InputTransformChecksum'):
                #     transforms.RemoveOnMismatch(WarpedImageNode, 'InputTransformChecksum', StosTransformNode.Checksum)
                # ===========================================================

                twarpView = None

                if not os.path.exists(WarpImageNode.FullPath):

                    if twarpView is None:
                        twarpView = TransformWarpView(StosTransformNode.FullPath)

                    twarpView.GenerateWarpImage(outputfullpath=WarpImageNode.FullPath,
                                                RenderToSourceSpace=RenderToSourceSpace,
                                                title=str(MappedSection) + " -> " + str(mapping_node.Control),
                                                maxAngle=maxReportedAngle)
                    WarpImageNode.SetTransform(StosTransformNode)
                    SaveRequired = True

                histogram_files_exist = (os.path.exists(WarpHistogramNode.DataFullPath)
                                         and os.path.exists(WarpHistogramNode.ImageFullPath))
                # A node written before the bin format was recorded on it: read the file once, record the format if
                # the file is current, rebuild it below if not.
                if (histogram_files_exist and WarpHistogramNode.attrib.get('IntegerValues') is None
                        and _warp_histogram_has_continuous_bins(WarpHistogramNode.DataFullPath)):
                    WarpHistogramNode.IntegerValues = str(False)  # sets the attribute and marks the node changed
                    SaveRequired = True

                if not (histogram_files_exist and WarpHistogramNode.attrib.get('IntegerValues') == str(False)):

                    if twarpView is None:
                        twarpView = TransformWarpView(StosTransformNode.FullPath)

                    h = twarpView.GenerateWarpHistogram(WarpHistogramNode.DataFullPath)
                    h.Save(WarpHistogramNode.DataFullPath)
                    # The bin format, as in the data file, so a re-run checks the node instead of reading the file.
                    WarpHistogramNode.IntegerValues = str(bool(h.IntegerValues))

                    # The data file keeps radians; the plot axis is degrees, like the warp map's colour bar.
                    plot.Histogram(TransformWarpView.WarpHistogramInDegrees(h), WarpHistogramNode.ImageFullPath,
                                   Title=str(MappedSection) + " -> " + str(mapping_node.Control),
                                   xlabel='Angle delta (degrees)')

                    WarpHistogramNode.SetTransform(StosTransformNode)
                    # WarpHistogramImageNode.SetTransform(StosTransformNode) 
                    SaveRequired = True

        # Figure out where our output should live...

        # try:
        # shutil.rmtree('Temp')
        # except:
        # pass

    if SaveRequired:
        return block_node  # type: ignore[return-value]
    else:
        return group_node


def _warp_histogram_has_continuous_bins(data_path: str) -> bool:
    """True when a warpHistogram_*.xml was written with continuous (IntegerValues="False") bins.

    Files written before 2026-12-06 binned the angles as integers, so each of the 120 bins was one radian wider and
    they covered 0..72 degrees instead of 0..15. Those files read as IntegerValues True (stated or absent), so
    CalculateStosGroupWarpMetrics rebuilds them; an unreadable file is rebuilt too. The stage calls this only for a
    Histogram node without an IntegerValues attribute (written before 2026-12-07), so each old file is read once.
    """
    try:
        h = Histogram.Load(data_path)
    except (OSError, ExpatError):
        return False
    return h is not None and not h.IntegerValues


def _merge_refine_quality_summary(output_stos_path: str) -> None:
    """Merge refine-pass diagnostics into ``stos_quality.json`` for *output_stos_path*.

    Does not recompute pair ZNCC. Safe no-op when diagnostics or the output file
    are missing.
    """
    if not os.path.isfile(output_stos_path):
        return
    group_folder = os.path.dirname(output_stos_path)
    found = stos_quality.find_refine_diagnostics_for_stos(group_folder, output_stos_path)
    if found is None:
        return
    npz_path, pass_index = found
    refine = stos_quality.refine_summary_from_diagnostics(
        npz_path, pass_index=pass_index)
    if refine is None:
        return
    cache = stos_quality.load_quality_cache(group_folder)
    key = stos_quality.cache_key_for_stos(group_folder, output_stos_path)
    stos_quality.merge_entry(cache, key, refine=refine)
    stos_quality.save_quality_cache(group_folder, cache)


def _missing_stos_images_reason(stos_path: str) -> str | None:
    """Name the images *stos_path* points at that are missing, and the downsample folders that hold them.

    Returns None when the stos cannot be read or both images exist.
    """
    try:
        stos = stosfile.StosFile.Load(stos_path)
    except (OSError, ValueError, IndexError):
        return None
    reasons: list[str] = []
    for image_path in (stos.ControlImageFullPath, stos.MappedImageFullPath):
        if not image_path or os.path.isfile(image_path):
            continue
        level_dir = os.path.dirname(image_path)
        images_dir = os.path.dirname(level_dir)
        name = os.path.basename(image_path)
        try:
            levels = sorted(d for d in os.listdir(images_dir)
                            if d != os.path.basename(level_dir) and os.path.isfile(os.path.join(images_dir, d, name)))
        except OSError:
            levels = []
        if levels:
            reasons.append(f"{image_path} is missing; {name} exists at downsample {', '.join(levels)}")
        else:
            reasons.append(f"{image_path} is missing")
    return '; '.join(reasons) if reasons else None


def ScoreStosGroupQuality(Parameters,
                          stos_map_node: nornir_buildmanager.volumemanager.StosMapNode,
                          group_node: StosGroupNode,
                          Logger,
                          **kwargs) -> XElementWrapper | None:
    """Score Automatic (and Manual) STOS files with full-pair ZNCC.

    Writes ``stos_quality.json`` under the group folder and sets Transform
    ``PairZNCC`` when a transform node exists. Skips non-stale cache entries
    unless ``Force`` is true.
    """
    force_raw = kwargs.get('Force', Parameters.get('Force', False))
    if isinstance(force_raw, str):
        force = force_raw.strip().lower() in ('1', 'true', 'yes', 'y')
    else:
        force = bool(force_raw)
    max_side = kwargs.get('MaxSide', Parameters.get('MaxSide', None))
    if max_side is not None and str(max_side).strip() != '':
        try:
            max_side = int(max_side)
        except (TypeError, ValueError):
            max_side = stos_quality.DEFAULT_MAX_SIDE
    else:
        max_side = stos_quality.DEFAULT_MAX_SIDE

    group_folder = group_node.FullPath
    cache = stos_quality.load_quality_cache(group_folder)
    save_meta = False
    scored = 0
    skipped = 0
    failures: list[tuple[str, str]] = []

    paths_to_score: list[tuple[str, TransformNode | None]] = []
    for mapping_node in stos_map_node.Mappings:
        for MappedSection in mapping_node.Mapped:
            StosTransformNodes = group_node.TransformsForMapping(MappedSection, mapping_node.Control)  # type: ignore[arg-type]
            if not StosTransformNodes:
                Logger.warn(
                    "No transform found for mapping: " + str(MappedSection) + " -> " + str(mapping_node.Control))
                continue

            for StosTransformNode in StosTransformNodes:
                if os.path.isfile(StosTransformNode.FullPath):
                    paths_to_score.append((StosTransformNode.FullPath, StosTransformNode))
                manual_path = group_node.PathToManualTransform(StosTransformNode.FullPath)
                if manual_path is not None and os.path.isfile(manual_path):
                    paths_to_score.append((manual_path, None))

    work_paths = [
        item for item in paths_to_score
        if force or stos_quality.entry_is_stale(
            cache.entries.get(stos_quality.cache_key_for_stos(group_folder, item[0])),
            item[0])
    ]
    total_quality = len(work_paths)
    completed_quality = 0
    quality_track_id = "stos_quality:files"
    quality_label = f"ScoreStosGroupQuality → {getattr(group_node, 'Name', group_folder)}"
    if total_quality:
        report_stos_work_progress(quality_track_id, 0, total_quality, quality_label, depth=0)

    for stos_path, transform_node in paths_to_score:
        try:
            cache, entry, computed = stos_quality.score_stos_into_cache(
                group_folder,
                stos_path,
                cache=cache,
                force=force,
                max_side=max_side,
                refine_diagnostics_dir=group_folder,
            )
        except Exception as exc:
            Logger.warn(f"ScoreStosGroupQuality failed for {stos_path}: {exc}")
            prettyoutput.LogErr(f"ScoreStosGroupQuality failed for {stos_path}: {exc}")
            failures.append((stos_path, str(exc)))
            continue

        if computed:
            scored += 1
            completed_quality += 1
            if total_quality:
                report_stos_work_progress(
                    quality_track_id, completed_quality, total_quality, quality_label, depth=0)
        else:
            skipped += 1

        pair_zncc = entry.get('pair_zncc')
        if transform_node is not None and pair_zncc is not None:
            try:
                value = float(pair_zncc)
            except (TypeError, ValueError):
                continue
            if transform_node.PairZNCC != value:
                transform_node.PairZNCC = value
                save_meta = True

    stos_quality.save_quality_cache(group_folder, cache)
    failed_text = f" failed={len(failures)} (first: {failures[0][1]})" if failures else " failed=0"
    prettyoutput.Log(
        f"ScoreStosGroupQuality: scored={scored} reused={skipped}{failed_text} "
        f"cache={os.path.join(group_folder, 'stos_quality.json')}")

    if failures and scored == 0 and skipped == 0:
        # Docs RC 2026-12-06: scoring SliceToVolume1 without downsample-1 images failed every pair and exited 0.
        first_path, first_error = failures[0]
        cause = _missing_stos_images_reason(first_path) or first_error
        raise NornirUserException(
            f"ScoreStosGroupQuality: none of the {len(failures)} pairs in {group_folder} could be scored. "
            f"First failure, {first_path}: {cause}")

    if save_meta:
        block_node = group_node.FindParent('Block')
        return block_node if block_node is not None else group_node
    return group_node


def _pick_best_mean_transform(task_list, Logger):
    """Return the transform_node with the lowest ImageMagick mean among tasks.

    Per-task failures are logged and skipped. ``KeyboardInterrupt`` / ``SystemExit``
    propagate. Returns ``None`` when every candidate fails (#146).
    """
    winning_transform = None
    best_mean = None
    for t in task_list:
        try:
            mean_str = t.wait_return()
            mean_val = float(mean_str)
        except Exception as e:
            Logger.error(
                "Could not evaluate ImageMagick mean for mapping candidate %s: %s",
                getattr(t, 'transform_node', t), e)
            continue
        if best_mean is None or best_mean > mean_val:
            winning_transform = t.transform_node
            best_mean = mean_val
    return winning_transform


#: Downsample of the images SelectBestRegistrationChain scores candidate pairs on (Stos-overlay-contrast rule).
CHAIN_SCORE_IMAGE_DOWNSAMPLE: int = 32
#: Filters whose images candidate pairs are scored on, in order of preference; never Blob.
CHAIN_SCORE_FILTERS: tuple[str, ...] = ('Leveled', 'Quantized')


def _chain_score_level(stos_downsample: int) -> tuple[int, int]:
    """(image downsample, shrink) to score a .stos of ``stos_downsample`` on: ds32 images reduced to the .stos's
    downsample (a ds64 brute is scored on ds32 images shrunk by 2), or the .stos's own level when it is finer."""
    if stos_downsample >= CHAIN_SCORE_IMAGE_DOWNSAMPLE and stos_downsample % CHAIN_SCORE_IMAGE_DOWNSAMPLE == 0:
        return CHAIN_SCORE_IMAGE_DOWNSAMPLE, stos_downsample // CHAIN_SCORE_IMAGE_DOWNSAMPLE
    return stos_downsample, 1


def _chain_score_images(block_node: BlockNode, section: int, channel: str, downsample: int) -> tuple[str, str]:
    """Paths of a section's Leveled (else Quantized) image and its Assemble mask at ``downsample``.

    Raises ValueError naming what is missing. Does not generate images.
    """
    section_node = block_node.GetSection(section)
    if section_node is None:
        raise ValueError(f"section {section} is not in the block")
    channel_node = section_node.GetChannel(channel)
    if channel_node is None:
        raise ValueError(f"section {section} has no channel {channel}")
    for filter_name in CHAIN_SCORE_FILTERS:
        filter_node = channel_node.GetFilter(filter_name)
        image = filter_node.GetImage(downsample) if filter_node is not None else None
        if image is None:
            continue
        mask = filter_node.GetMaskImage(downsample)  # type: ignore[union-attr]
        if mask is None:
            raise ValueError(f"section {section} {filter_name} has no mask image at downsample {downsample}")
        return image.FullPath, mask.FullPath
    raise ValueError(f"section {section} has no {' or '.join(CHAIN_SCORE_FILTERS)} image at downsample {downsample}")


#: A candidate pair's score: (contrasted NCC, overlap), or the reason it could not be scored.
ChainPairOutcome = tuple[float, float] | str


def _score_chain_pair(stos_path: str, stos_name: str, control_image: str, control_mask: str, mapped_image: str,
                      mapped_mask: str, downsample: int, shrink: int) -> ChainPairOutcome:
    """Score one candidate pair by contrasted masked NCC; return (ncc, overlap), or the reason it cannot be scored.

    Runs on a worker thread. Failures come back as text, not exceptions, so a queued result never keeps a
    traceback (and the images in its frames) alive.
    """
    try:
        result = stos_quality.score_stos_contrasted(stos_path, control_image, control_mask, mapped_image, mapped_mask,
                                                    shrink=shrink)
        if math.isnan(result.ncc):
            return f"the masks overlap in {stos_quality.CONTRASTED_NCC_MIN_PIXELS} pixels or fewer"
        return result.ncc, result.overlap
    except stos_quality.StosInputMismatch as exc:
        return f"the ds{downsample} images do not fit {stos_name}: {exc}"
    except Exception as exc:  # noqa: BLE001 - an unscorable candidate is reported and skipped, never fatal
        return str(exc)


def _submit_chain_pair(pool: concurrent.futures.Executor | None, block_node: BlockNode, group_node: StosGroupNode,
                       mapped: int, control: int,
                       transform: TransformNode) -> concurrent.futures.Future[ChainPairOutcome]:
    """Queue the scoring of one candidate pair on ``pool``, or score it now when ``pool`` is None.

    The image paths are looked up here, on the calling thread, because the lookup may load linked metadata.
    """
    downsample, shrink = _chain_score_level(int(group_node.Downsample))
    future: concurrent.futures.Future[ChainPairOutcome]
    try:
        control_image, control_mask = _chain_score_images(block_node, control, transform.ControlChannelName,  # type: ignore[arg-type]
                                                          downsample)
        mapped_image, mapped_mask = _chain_score_images(block_node, mapped, transform.MappedChannelName,  # type: ignore[arg-type]
                                                        downsample)
    except Exception as exc:  # noqa: BLE001 - an unscorable candidate is reported and skipped, never fatal
        future = concurrent.futures.Future()
        future.set_result(str(exc))
        return future
    args = (transform.FullPath, transform.Path, control_image, control_mask, mapped_image, mapped_mask, downsample,
            shrink)
    if pool is not None:
        return pool.submit(_score_chain_pair, *args)
    future = concurrent.futures.Future()
    future.set_result(_score_chain_pair(*args))
    return future


def _pick_best_contrasted_ncc_transform(block_node: BlockNode, group_node: StosGroupNode, mapped: int,
                                        candidates: list[tuple[int, list[TransformNode]]],
                                        logger: logging.Logger,
                                        queued: dict[str, concurrent.futures.Future[ChainPairOutcome]] | None = None
                                        ) -> TransformNode | None:
    """Return the candidate transform with the highest contrasted masked NCC, or None when none can be scored.

    Each pair is scored by ``stos_quality.score_stos_contrasted`` (the Stos-overlay-contrast rule, as
    ``score_stos.py``) on the sections' Leveled or Quantized images and Assemble masks. A candidate that cannot be
    scored (missing image or mask, images that do not fit the .stos, no overlap) gets a WARNING naming the reason and
    is never chosen over a scored one. One INFO line lists every candidate's score. ``queued`` holds scores already
    queued on a thread pool, by .stos path; a candidate not in it is scored here.
    """
    scored: list[tuple[float, int, TransformNode]] = []
    described: list[str] = []
    for control, control_transforms in sorted(candidates, key=lambda c: c[0]):
        for transform in control_transforms:
            future = queued.get(transform.FullPath) if queued is not None else None
            if future is None:
                future = _submit_chain_pair(None, block_node, group_node, mapped, control, transform)
            outcome = future.result()
            if not isinstance(outcome, str):
                ncc, overlap = outcome
                scored.append((ncc, control, transform))
                described.append(f"{control}={ncc:.3f} (overlap {overlap:.2f})")
                continue
            logger.warning("%d -> %d: not scored (%s); a scored control is chosen over it", mapped, control, outcome)
            described.append(f"{control}=n/a")

    if not scored:
        logger.warning("%d: no candidate control could be scored by contrasted NCC; choosing by overlay mean", mapped)
        return None

    _, best_control, best_transform = max(scored, key=lambda s: s[0])
    logger.info("%d: contrasted NCC by control %s; chose %d", mapped, ", ".join(described), best_control)
    return best_transform


#: SectionMappings attribute where SelectBestRegistrationChain records a choice it made by scoring:
#: ``<output StosMap>;<winning control>:<winner's Checksum>;<control>:<Checksum>,...`` over every candidate transform.
#: Every run scored every multi-candidate section again (1-2 s and two ds32 images and masks read per candidate; about
#: 2600 candidates on RC2 with -NumAdjacentSections 2), so a section is scored again only when its candidates or their
#: .stos checksums (already in the metadata) changed, or its output StosMap row is no longer the recorded winner's
#: (James, q001012 'cache').
CHAIN_CHOICE_ATTRIB: str = 'ChainChoice'


def _chain_candidates(section_mapping: SectionMappingsNode,
                      potential_controls: typing.Iterable[int]) -> list[tuple[int, list[TransformNode]]]:
    """(control, its transforms in ``section_mapping``) for each potential control."""
    return [(control, list(section_mapping.TransformsToSection(control))) for control in potential_controls]


def _is_single_chain_candidate(candidates: list[tuple[int, list[TransformNode]]]) -> bool:
    """True when there is one control with one transform, so nothing needs scoring."""
    return len(candidates) == 1 and len(candidates[0][1]) == 1


def _chain_candidate_key(candidates: list[tuple[int, list[TransformNode]]]) -> str | None:
    """``control:Checksum`` of every candidate transform, in a fixed order; None when one has no checksum."""
    entries: list[str] = []
    for control, control_transforms in sorted(candidates, key=lambda c: c[0]):
        for transform in sorted(control_transforms, key=lambda t: t.Path):
            if not transform.Checksum:
                return None
            entries.append(f"{control}:{transform.Checksum}")
    return ",".join(entries)


def _record_chain_choice(section_mapping: SectionMappingsNode, map_name: str,
                         candidates: list[tuple[int, list[TransformNode]]], winner: TransformNode) -> None:
    """Record on ``section_mapping`` that ``winner`` was chosen by scoring ``candidates`` for ``map_name``."""
    key = _chain_candidate_key(candidates)
    record = None if key is None else f"{map_name};{int(winner.ControlSectionNumber)}:{winner.Checksum};{key}"  # type: ignore[arg-type]
    if section_mapping.attrib.get(CHAIN_CHOICE_ATTRIB) == record:
        return
    if record is None:
        del section_mapping.attrib[CHAIN_CHOICE_ATTRIB]
    else:
        section_mapping.attrib[CHAIN_CHOICE_ATTRIB] = record
    section_mapping.AttributesChanged = True


def _recorded_chain_winner(section_mapping: SectionMappingsNode, map_name: str,
                           candidates: list[tuple[int, list[TransformNode]]],
                           known_controls: set[int | None]) -> TransformNode | None:
    """The winner recorded when exactly these candidates (same checksums) were scored for ``map_name``, or None.

    None too when the output map's rows for the section (``known_controls``) are not the winner's alone, e.g. after
    the user edited the map.
    """
    record = section_mapping.attrib.get(CHAIN_CHOICE_ATTRIB)
    key = _chain_candidate_key(candidates)
    if record is None or key is None:
        return None
    parts = record.split(';')
    if len(parts) != 3 or parts[0] != map_name or parts[2] != key:
        return None
    winner_control, _, winner_checksum = parts[1].partition(':')
    for control, control_transforms in candidates:
        if str(control) != winner_control or known_controls != {control}:
            continue
        for transform in control_transforms:
            if transform.Checksum == winner_checksum:
                return transform
    return None


def _queue_chain_scoring(pool: concurrent.futures.Executor, block_node: BlockNode, group_node: StosGroupNode,
                         work: list[tuple[int, list[tuple[int, list[TransformNode]]]]]
                         ) -> dict[str, concurrent.futures.Future[ChainPairOutcome]]:
    """Queue the scoring of every candidate pair in ``work`` on ``pool``; return the futures by .stos path."""
    queued: dict[str, concurrent.futures.Future[ChainPairOutcome]] = {}
    for mapped, candidates in work:
        for control, control_transforms in candidates:
            for transform in control_transforms:
                queued[transform.FullPath] = _submit_chain_pair(pool, block_node, group_node, mapped, control,
                                                                transform)
    return queued


def _chain_recorded_winner_for(output_group: StosGroupNode, mapped: int, map_name: str,
                               candidates: list[tuple[int, list[TransformNode]]],
                               known_controls: set[int | None]) -> TransformNode | None:
    """``_recorded_chain_winner`` on the output group's SectionMappings for ``mapped``, or None when it has none."""
    output_mapping = output_group.GetSectionMapping(mapped)
    if output_mapping is None:
        return None
    return _recorded_chain_winner(output_mapping, map_name, candidates, known_controls)


def _chain_sections_to_score(input_group: StosGroupNode, output_group: StosGroupNode, output_map: StosMapNode,
                             map_name: str, mapped_to_controls: dict[int, set[int]]
                             ) -> list[tuple[int, list[tuple[int, list[TransformNode]]]]]:
    """(mapped, candidates) for each section SelectBestRegistrationChain will score: the sections its loop neither
    skips as already mapped, nor has a single candidate for, nor finds unchanged since they were scored."""
    work = []
    for mapped in sorted(mapped_to_controls):
        potential = mapped_to_controls[mapped]
        if not potential:
            continue
        known = set(output_map.FindAllControlsForMapped(mapped))
        if known == potential and len(known) < 2:
            continue
        section_mapping = input_group.GetSectionMapping(mapped)
        if section_mapping is None:
            continue
        candidates = _chain_candidates(section_mapping, potential)
        if _is_single_chain_candidate(candidates):
            continue
        if _chain_recorded_winner_for(output_group, mapped, map_name, candidates, known & potential) is not None:
            continue
        work.append((mapped, candidates))
    return work


def SelectBestRegistrationChain(Parameters, InputGroupNode: nornir_buildmanager.volumemanager.StosGroupNode,
                                InputStosMapNode: nornir_buildmanager.volumemanager.StosMapNode,
                                OutputStosMapName: str, Logger, **kwargs):
    """Figure out which sections should be registered to each other"""
    Pool = None
    # Assess all of the images
    ComparisonImageType = kwargs.get('ComparisonImageType', 'Diff_Brute')
    ImageSearchXPathTemplate = "Image[@InputTransformChecksum='%(InputTransformChecksum)s']"

    # OutputStosMapName = kwargs.get('OutputStosMapName', 'FinalStosMap')

    block_node = InputGroupNode.FindParent('Block')

    # OK, we have the best mapping. Add it to our registration chain.
    # Create a node to store the stos mappings
    OutputStosMapNode = nornir_buildmanager.volumemanager.stosmapnode.StosMapNode.Create(Name=OutputStosMapName,
                                                                                         Type=OutputStosMapName,
                                                                                         CenterSection=str(
                                                                                             InputStosMapNode.CenterSection))
    (NewStosMap, OutputStosMapNode) = block_node.UpdateOrAddChildByAttrib(OutputStosMapNode)  # type: ignore[union-attr]

    # A cycle leaves its sections with no path to the center; fail before changing anything (Docs RC, 2026-12-06).
    _require_no_stos_map_cycle(InputStosMapNode)
    _require_no_stos_map_cycle(OutputStosMapNode)

    if OutputStosMapNode.CenterSection != InputStosMapNode.CenterSection:
        OutputStosMapNode.CenterSection = InputStosMapNode.CenterSection
        yield block_node

    # Ensure we do not have banned control sections in the output map
    if not NewStosMap:
        NonStosSectionNumbersSet = block_node.NonStosSectionNumbers  # type: ignore[union-attr]
        removedControls = OutputStosMapNode.ClearBannedControlMappings(NonStosSectionNumbersSet)
        if removedControls:
            yield block_node

    OutputStosGroupNode = nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode(
        attrib=InputGroupNode.attrib.copy())
    (added, OutputStosGroupNode) = block_node.UpdateOrAddChildByAttrib(OutputStosGroupNode, 'Path')  # type: ignore[union-attr]

    # Look at all of the mappings and create a list of potential control sections for each mapped section
    # Mappings = list(InputStosMapNode.findall('Mapping'))

    MappedToControlCandidateList = InputStosMapNode.MappedToControls()

    # A section dropped from the input map kept its old row, and SliceToVolume later stopped on a pair nothing
    # registers any more (Docs RC, 2026-12-06).
    # Only sections with a channel InputGroupNode registers count: TEMAlign never maps CMP sections (q001233).
    if _remove_rows_of_dropped_sections(OutputStosMapNode, InputStosMapNode, InputGroupNode, block_node,  # type: ignore[arg-type]
                                        Logger):
        yield block_node

    #    for mappingNode in Mappings:
    #        for mappedSection in mappingNode.Mapped:
    #            if mappedSection in MappedToControlCandidateList:
    #                MappedToControlCandidateList[mappedSection].append(mappingNode.Control)
    #            else:
    #                MappedToControlCandidateList[mappedSection] = [mappingNode.Control]

    # OK, fetch the mapped section numbers and lets work through them in order
    mappedSectionNumbers = list(MappedToControlCandidateList.keys())
    mappedSectionNumbers.sort()

    total_mapped = len(mappedSectionNumbers)
    completed_mapped = 0
    chain_track_id = "stos_chain:mappings"
    chain_label = f"SelectBestRegistrationChain → {OutputStosMapName}"
    if total_mapped:
        report_stos_work_progress(chain_track_id, 0, total_mapped, chain_label, depth=0)

    # Score every pair that needs it up front, on a bounded thread pool; the loop below takes the scores in order.
    scoring_work = _chain_sections_to_score(InputGroupNode, OutputStosGroupNode, OutputStosMapNode,  # type: ignore[arg-type]
                                            OutputStosMapName, MappedToControlCandidateList)  # type: ignore[arg-type]
    scoring_pool: concurrent.futures.ThreadPoolExecutor | None = None
    queued_scores: dict[str, concurrent.futures.Future[ChainPairOutcome]] = {}
    if scoring_work:
        num_pairs = sum(len(control_transforms) for _, candidates in scoring_work
                        for _, control_transforms in candidates)
        workers = nornir_pools.ApplyOSThreadLimit(min(num_pairs, os.cpu_count() or 1)) or 1
        prettyoutput.Log(f"SelectBestRegistrationChain: scoring {num_pairs} candidate pairs of {len(scoring_work)} "
                         f"sections on {workers} threads")
        scoring_pool = nornir_pools.InstrumentedThreadPoolExecutor('stos-chain-score', max_workers=workers,
                                                                   thread_name_prefix='stos-chain-score')
        queued_scores = _queue_chain_scoring(scoring_pool, block_node, InputGroupNode, scoring_work)  # type: ignore[arg-type]

    # If a section is used as a control, then prefer it when generat
    try:
        for mappedSection in mappedSectionNumbers:
            try:
                potentialControls = MappedToControlCandidateList[mappedSection]
                if len(potentialControls) == 0:
                    # No need to test, copy over the transform
                    Logger.error(str(mappedSection) + " -> ? No control section candidates found")
                    continue

                knownControlSections = set(OutputStosMapNode.FindAllControlsForMapped(mappedSection))
                # More than one known control is a loser left beside a winner (see _remove_losing_rows); score again.
                if knownControlSections == potentialControls and len(knownControlSections) < 2:
                    Logger.info(str(mappedSection) + " -> " + str(knownControlSections) + " was previously mapped, skipping")
                    continue
                else:
                    excess_control_sections = knownControlSections - potentialControls  # type: ignore[operator]
                    for control in excess_control_sections:
                        OutputStosMapNode.RemoveMapping(control=control, mapped=mappedSection)
                        Logger.info(f'Removing {mappedSection} -> {control}: No longer considered a valid control section.')
                        prettyoutput.Log(
                            f'Removing {mappedSection} -> {control}: No longer considered a valid control section.')

                # Examine each stos image if it exists and determine the best match
                WinningTransform = None

                InputSectionMappingNode = InputGroupNode.GetSectionMapping(mappedSection)
                if InputSectionMappingNode is None:
                    Logger.error(str(mappedSection) + " -> ? No SectionMapping data found")
                    continue

                PotentialTransforms = _chain_candidates(InputSectionMappingNode, potentialControls)

                # Check if there is only one candidate
                single_candidate = _is_single_chain_candidate(PotentialTransforms)
                scored_choice = False
                if single_candidate:
                    # No need to test, copy over the transform
                    WinningTransform = PotentialTransforms[0][1][0]
                elif (recorded := _chain_recorded_winner_for(
                        OutputStosGroupNode, mappedSection, OutputStosMapName, PotentialTransforms,  # type: ignore[arg-type]
                        set(OutputStosMapNode.FindAllControlsForMapped(mappedSection)))) is not None:
                    Logger.info("%d -> %d: candidates unchanged since they were scored, keeping it", mappedSection,
                                int(recorded.ControlSectionNumber))  # type: ignore[arg-type]
                    continue
                else:
                    # The overlay mean below measures how dark the overlay is, which the control image's own brightness
                    # dominates: 691 chose the damaged, darker 693 (Docs RC, 2026-12-07), and RC2 1227 the torn 1226.
                    # Choose by contrasted masked NCC on Leveled images (Stos-overlay-contrast rule); raw ZNCC on the
                    # Blob images kept weaker pairs (RC2 920, 1215). The overlay mean is used only when no candidate can
                    # be scored.
                    WinningTransform = _pick_best_contrasted_ncc_transform(block_node, InputGroupNode, mappedSection,  # type: ignore[arg-type]
                                                                           PotentialTransforms, Logger, queued_scores)
                    scored_choice = WinningTransform is not None
                if WinningTransform is None and not single_candidate:
                    TaskList = []
                    for (controlSection, Transforms) in PotentialTransforms:
                        for Transform in Transforms:
                            try:
                                ImageSearchXPath = ImageSearchXPathTemplate % {'InputTransformChecksum': Transform.Checksum}
                                image_node = InputSectionMappingNode.find(ImageSearchXPath)

                                if image_node is None:
                                    Logger.error(f'{mappedSection} -> {controlSection}')
                                    Logger.error("No image node found for transform")
                                    Logger.error("Checksum: " + Transform.Checksum)
                                    continue

                                identifyCmd = 'magick identify -format %[mean] -verbose ' + image_node.FullPath

                                if Pool is None:
                                    Pool = nornir_pools.GetLocalMachinePool()

                                task = Pool.add_process(image_node.attrib['Path'], identifyCmd + " && exit", shell=True)
                                task.transform_node = Transform  # type: ignore[attr-defined]
                                TaskList.append(task)
                                Logger.info("Evaluating " + str(mappedSection) + ' -> ' + str(controlSection))

                            except Exception as e:
                                Logger.error("Could not evalutate mapping " + str(mappedSection) + ' -> ' + str(controlSection))

                    WinningTransform = _pick_best_mean_transform(TaskList, Logger)

                if WinningTransform is None:
                    Logger.error("Winning transform is none, section #" + str(mappedSection))
                    Logger.info("No mapping found for " + str(mappedSection))
                    continue

                OutputStosMapNode.AddMapping(WinningTransform.ControlSectionNumber, mappedSection)
                # When the candidates grew (-NumAdjacentSections 1 -> 2) the old row lost but stayed, so the section had
                # two controls and SliceToVolume kept the old placement (Docs RC, 2026-12-07).
                _remove_losing_rows(OutputStosMapNode, mappedSection, WinningTransform.ControlSectionNumber, block_node,  # type: ignore[arg-type]
                                    Logger)

                OutputSectionMappingNode = nornir_buildmanager.volumemanager.sectionmappingsnode.SectionMappingsNode.Create(
                    attrib=InputSectionMappingNode.attrib)
                (added, OutputSectionMappingNode) = OutputStosGroupNode.UpdateOrAddChildByAttrib(OutputSectionMappingNode,
                                                                                                 'MappedSectionNumber')

                (added, OutputTransformNode) = OutputSectionMappingNode.UpdateOrAddChildByAttrib(WinningTransform, 'Path')
                if scored_choice:
                    _record_chain_choice(OutputSectionMappingNode, OutputStosMapName, PotentialTransforms,
                                         WinningTransform)
                # OutputTransformNode.attrib = copy.deepcopy(WinningTransform.attrib)

                # if controlSection is None:
                #    Logger.info("No mapping found for " + str(mappedSection))
                # else:
                Logger.info("Created mapping " + str(mappedSection) + ' -> ' + str(WinningTransform.ControlSectionNumber))
            finally:
                completed_mapped += 1
                if total_mapped:
                    report_stos_work_progress(chain_track_id, completed_mapped, total_mapped, chain_label, depth=0)
    finally:
        if scoring_pool is not None:
            scoring_pool.shutdown(wait=True, cancel_futures=True)

    _require_no_stos_map_cycle(OutputStosMapNode)
    yield block_node


def _pair_has_locked_transform(block_node: BlockNode, mapped: int, control: int) -> bool:
    """True when any StosGroup of the block holds a locked transform registering ``mapped`` onto ``control``."""
    for stos_group in block_node.StosGroups:
        if any(t.Locked for t in stos_group.TransformsForMapping(mapped, control)):
            return True
    return False


def _remove_losing_rows(output_map: StosMapNode, mapped: int, winner: int, block_node: BlockNode,
                        logger: logging.Logger) -> bool:
    """Remove ``output_map`` rows mapping ``mapped`` onto any control other than ``winner``.

    A row whose pair has a locked transform in any StosGroup stays, with a warning. Returns True when a row was
    removed.
    """
    losers = sorted(c for c in set(output_map.FindAllControlsForMapped(mapped)) if c is not None and c != winner)
    removed: list[str] = []
    for control in losers:
        if _pair_has_locked_transform(block_node, mapped, control):
            logger.warning("Keeping %s row %d -> %d beside the winner %d -> %d: its transform is locked",
                           output_map.Name, mapped, control, mapped, winner)
            continue
        output_map.RemoveMapping(control=control, mapped=mapped)
        removed.append(f"{mapped} -> {control}")

    if removed:
        message = (f"Removed {len(removed)} {output_map.Name} row(s) that lost to {mapped} -> {winner}: "
                   f"{', '.join(removed)}")
        logger.info(message)
        prettyoutput.Log(message)
    return bool(removed)


def _registered_channels(group: StosGroupNode) -> dict[str, str]:
    """Channel names the transforms of ``group`` register (both sides), casefolded name -> name as written.

    Read from the group's transforms, which the stage has already loaded: no section metadata is read.
    """
    channels: dict[str, str] = {}
    for section_mapping in group.SectionMappings:
        for transform in section_mapping.Transforms:
            for attrib in ('MappedChannelName', 'ControlChannelName'):
                name = transform.attrib.get(attrib)
                if name:
                    channels.setdefault(name.casefold(), name)
    return channels


def _mapped_channels_of_pair(block_node: BlockNode, mapped: int, control: int) -> set[str]:
    """Casefolded mapped-side channel names of the pair's transforms in any StosGroup of the block.

    When no StosGroup holds a transform for the pair, the mapped section's own channels are used instead.
    """
    channels = {name.casefold() for stos_group in block_node.StosGroups
                for t in stos_group.TransformsForMapping(mapped, control)
                if (name := t.attrib.get('MappedChannelName'))}
    if channels:
        return channels
    section = block_node.GetSection(mapped)
    if section is None:
        return set()
    return {channel.Name.casefold() for channel in section.Channels if channel.Name}


def _remove_rows_of_dropped_sections(output_map: StosMapNode, input_map: StosMapNode, input_group: StosGroupNode,
                                     block_node: BlockNode, logger: logging.Logger) -> bool:
    """Remove ``output_map`` rows whose mapped section is no longer mapped in ``input_map``.

    Only sections this registration considers are removed: ``input_group`` registers some channels (TEM for
    TEMAlign, which aligns with ``-Channels TEM``), and a row whose mapped section has none of them (a CMP section
    added with AddToStosMap) stays, with one INFO line. The mapped section's channels come from its pair's
    transforms, or from the section when no StosGroup has one. A row whose pair has a locked transform in any
    StosGroup stays, with a warning. Returns True when a row was removed.
    """
    still_mapped = set(input_map.MappedToControls())
    dropped = sorted((mapped, mapping.Control) for mapping in output_map.Mappings if mapping.Control is not None
                     for mapped in mapping.Mapped if mapped not in still_mapped)
    if not dropped:
        return False

    registered = _registered_channels(input_group)
    removed: list[str] = []
    outside: list[str] = []
    for mapped, control in dropped:
        if registered:
            mapped_channels = _mapped_channels_of_pair(block_node, mapped, control)
            if mapped_channels and not (mapped_channels & registered.keys()):
                outside.append(f"section {mapped} has no {'/'.join(sorted(registered.values()))} channel "
                               f"({mapped} -> {control})")
                continue
        if _pair_has_locked_transform(block_node, mapped, control):
            logger.warning("Keeping %s row %d -> %d although section %d is no longer mapped in %s: its transform "
                           "is locked", output_map.Name, mapped, control, mapped, input_map.Name)
            continue
        output_map.RemoveMapping(control=control, mapped=mapped)
        removed.append(f"{mapped} -> {control}")

    if outside:
        logger.info("Kept %d %s row(s) not in %s: %s; not part of this registration", len(outside), output_map.Name,
                    input_map.Name, '; '.join(outside))

    if removed:
        message = (f"Removed {len(removed)} {output_map.Name} row(s) whose mapped section is no longer mapped in "
                   f"{input_map.Name}: {', '.join(removed)}")
        logger.info(message)
        prettyoutput.Log(message)
    return bool(removed)


def _require_no_stos_map_cycle(stos_map_node: nornir_buildmanager.volumemanager.StosMapNode) -> None:
    """Raise NornirUserException naming the cycle when ``stos_map_node`` has one."""
    cycle = stos_map_node.FindCycle()
    if cycle is None:
        return
    raise NornirUserException(
        f"Stos map {stos_map_node.Name} has a cycle ({format_cycle(cycle)}, each section registered onto the one "
        "before it), so those sections cannot reach the center. Remove one of its mappings with RemoveFromStosMap "
        "and run again.")


@dataclass(frozen=True, slots=True)
class _StosOutputSpec:
    """Filters, downsample and mask request that a scaled ``.stos`` must reference.

    Owns the rule for which image and mask paths such a ``.stos`` embeds: each
    filter's imageset path at ``downsample`` (predicted when that level does not
    exist yet) and the mask imageset paths only when masks are used.
    """

    control_filter: FilterNode
    mapped_filter: FilterNode
    downsample: int
    use_masks: bool | None  # None: copy HasMasks from the input .stos

    def image_paths(self) -> tuple[str, str]:
        """Return the (control, mapped) image paths at ``downsample``.

        Reading ``FilterNode.Imageset`` creates a missing imageset node.
        """
        return (self.control_filter.Imageset.GetOrPredictImageFullPath(self.downsample),
                self.mapped_filter.Imageset.GetOrPredictImageFullPath(self.downsample))

    def mask_paths(self, use_masks: bool) -> tuple[str | None, str | None]:
        """Return the (control, mapped) mask paths at ``downsample``, or ``(None, None)`` without masks."""
        if not use_masks:
            return None, None
        return (self.control_filter.MaskImageset.GetOrPredictImageFullPath(self.downsample),  # type: ignore[union-attr]
                self.mapped_filter.MaskImageset.GetOrPredictImageFullPath(self.downsample))  # type: ignore[union-attr]


def _stos_references_paths(stos: stosfile.StosFile, ControlImageFullPath: str, MappedImageFullPath: str,
                           ControlMaskFullPath: str | None, MappedMaskFullPath: str | None) -> bool:
    """True when ``stos`` embeds all four image and mask paths (a None mask must be absent)."""
    return (stosfile.paths_refer_to_same_file(stos.ControlImageFullPath, ControlImageFullPath)
            and stosfile.paths_refer_to_same_file(stos.MappedImageFullPath, MappedImageFullPath)
            and stosfile.paths_refer_to_same_file(stos.ControlMaskFullPath, ControlMaskFullPath)
            and stosfile.paths_refer_to_same_file(stos.MappedMaskFullPath, MappedMaskFullPath))


def __GetOrCreateInputStosFileForRegistration(stos_group_node: StosGroupNode, InputTransformNode: TransformNode,
                                              spec: _StosOutputSpec):
    """Build the scaled input ``.stos`` for refine under the *output* StosGroup.

    Cascade (honors transform checksums end-to-end):

    1. If ``OutputGroup/Manual/<pair>.stos`` exists, use that file as the refine
       input path (and delete a stale ``Automatic/`` copy). Refine itself will
       usually short-circuit to copying Manual onto the group root instead of
       running — see :func:`stosgroup_workers.decide_stos_grid_refine_need`.
    2. Otherwise scale ``InputTransformNode`` (previous group's *root* product,
       which is itself Manual when that group had a Manual override) into
       ``OutputGroup/Automatic/<pair>.stos`` when outdated vs the input file.

    So Grid32 Manual → copied to Grid32 root → scaled into Grid16/Automatic →
    refined (or Manual-copied) to Grid16 root. The checksum recorded on the
    output node is the Manual/Automatic file checksum used as input, not a
    stale prior Automatic checksum.
    """
    # Begin selecting the input transform for registration
    AutomaticInputDir = os.path.join(stos_group_node.FullPath, 'Automatic')
    os.makedirs(AutomaticInputDir, exist_ok=True)

    ExpectedStosFileName = nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode.GenerateStosFilename(
        spec.control_filter, spec.mapped_filter)

    # Copy the input stos or converted stos to the input directory
    AutomaticInputStosFullPath = os.path.join(AutomaticInputDir, InputTransformNode.Path)
    ManualInputStosFullPath = stos_group_node.PathToManualTransform(ExpectedStosFileName)

    InputStosFullPath = __SelectAutomaticOrManualStosFilePath(AutomaticInputStosFullPath=AutomaticInputStosFullPath,
                                                              ManualInputStosFullPath=ManualInputStosFullPath)  # type: ignore[arg-type]
    InputChecksum = None
    if InputStosFullPath == AutomaticInputStosFullPath:
        __GenerateStosFileIfOutdated(InputTransformNode, AutomaticInputStosFullPath, spec)
        InputChecksum = InputTransformNode.attrib.get('Checksum')
        if InputChecksum is None:
            if os.path.exists(InputTransformNode.FullPath):
                InputChecksum = InputTransformNode.Checksum
            elif os.path.exists(AutomaticInputStosFullPath):
                InputChecksum = stosfile.StosFile.LoadChecksum(AutomaticInputStosFullPath)
    else:
        RebaseCopiedStosPaths(
            InputStosFullPath,
            spec.control_filter,
            spec.mapped_filter,
            spec.downsample,
            spec.use_masks,  # type: ignore[arg-type]
        )
        InputChecksum = stosfile.StosFile.LoadChecksum(InputStosFullPath)

    return InputStosFullPath, InputChecksum


def SetStosFileMasks(stosFullPath: str, ControlFilter: FilterNode, MappedFilter: FilterNode, UseMasks: bool,
                     Downsample: int):
    """
    Ensure the stos file has masks
    """

    OutputStos = stosfile.StosFile.Load(stosFullPath)
    if OutputStos.HasMasks == UseMasks:
        return
    else:
        if not UseMasks:
            if OutputStos.HasMasks:
                OutputStos.ClearMasks()
                OutputStos.Save(stosFullPath, AddMasks=False)

            return
        else:
            ControlMaskImageFullPath = ControlFilter.MaskImageset.GetOrPredictImageFullPath(Downsample)  # type: ignore[union-attr]
            MappedMaskImageFullPath = MappedFilter.MaskImageset.GetOrPredictImageFullPath(Downsample)  # type: ignore[union-attr]

            OutputStos.ControlMaskFullPath = ControlMaskImageFullPath
            OutputStos.MappedMaskFullPath = MappedMaskImageFullPath
            OutputStos.Save(stosFullPath)
            return


def IsStosNodeOutdated(InputTransformNode: TransformNode, OutputTransformNode: TransformNode, ControlFilter: FilterNode,
                       MappedFilter: FilterNode, UseMasks: bool,
                       OutputDownsample: int):
    """
    :param InputTransformNode:
    :param OutputTransformNode:
    :param ControlFilter:
    :param MappedFilter:
    :param OutputDownsample:
    :param bool UseMasks: True if masks should be included.  None if we should use masks if they exist in the input stos transform
    :Return: true if the output stos transform is stale
    """

    if not os.path.exists(OutputTransformNode.FullPath):
        return True

    if OutputTransformNode is None:
        return True

    OutputStosGroup = OutputTransformNode.GetParent('StosGroup')

    InputStos = stosfile.StosFile.Load(InputTransformNode.FullPath)
    if UseMasks is None:
        UseMasks = InputStos.HasMasks

    if 'InputTransformChecksum' in OutputTransformNode.attrib:
        if not transforms.IsValueMatched(OutputTransformNode, 'InputTransformChecksum', InputTransformNode.Checksum):
            return True

    if OutputStosGroup.AreStosInputImagesOutdated(OutputTransformNode, ControlFilter, MappedFilter,
                                                  MasksRequired=UseMasks):
        return True

    if UseMasks is None:
        InputStos = stosfile.StosFile.Load(InputTransformNode.FullPath)
        UseMasks = InputStos.HasMasks

    OutputStos = stosfile.StosFile.Load(OutputTransformNode.FullPath)
    if OutputStos.HasMasks != UseMasks:
        return True

    spec = _StosOutputSpec(ControlFilter, MappedFilter, OutputDownsample, UseMasks)
    return not (
        _stos_references_paths(OutputStos, *spec.image_paths(), *spec.mask_paths(UseMasks))
        and OutputStos.HasMasks == UseMasks)


def IsStosFileOutdated(InputTransformNode: TransformNode, OutputTransformPath: str, spec: _StosOutputSpec):
    """
    :param InputTransformNode:
    :param OutputTransformPath:
    :param spec: Filters and downsample the output must reference.  ``spec.use_masks`` True if masks should be
                 included, None if we should use masks if they exist in the input stos transform
    :return: True if any part of the stos file is out of date compared to the input stos file
    """

    # Replace the automatic files if they are outdated.
    # RemoveOutdatedFile returns True when the output is missing or was removed as
    # older than the input; False when the output exists and is not time-outdated.
    # (It never returns None — that is OutdatedFile's API.)
    if files.RemoveOutdatedFile(InputTransformNode.FullPath, OutputTransformPath):
        return True

    if not os.path.exists(OutputTransformPath):
        return True

    UseMasks = spec.use_masks
    if UseMasks is None:
        InputStos = stosfile.StosFile.Load(InputTransformNode.FullPath)
        UseMasks = InputStos.HasMasks

    OutputStos = stosfile.StosFile.Load(OutputTransformPath)
    if not stosfile.stos_transform_maps_onto_control_image(OutputStos):
        prettyoutput.LogErr(
            f"Scaled STOS transform is off the control image; regenerating {OutputTransformPath}")
        return True
    if not OutputStos.HasMasks == UseMasks:
        return True

    ControlImageFullPath, MappedImageFullPath = spec.image_paths()
    if not (
            stosfile.paths_refer_to_same_file(OutputStos.ControlImageFullPath, ControlImageFullPath)
            and stosfile.paths_refer_to_same_file(OutputStos.MappedImageFullPath, MappedImageFullPath)):
        return True

    # Mask paths are compared only when masks are used; HasMasks already matched above.
    if UseMasks:
        ControlMaskImageFullPath, MappedMaskImageFullPath = spec.mask_paths(UseMasks)
        if not (
                stosfile.paths_refer_to_same_file(OutputStos.ControlMaskFullPath, ControlMaskImageFullPath)
                and stosfile.paths_refer_to_same_file(OutputStos.MappedMaskFullPath, MappedMaskImageFullPath)):
            return True

    return False


def __GenerateStosFileIfOutdated(InputTransformNode: TransformNode, OutputTransformPath: str,
                                 spec: _StosOutputSpec):
    """Only generates a stos file if the Output stos path has an earlier last modified time compared to the input
    :param spec: ``spec.use_masks`` True if masks should be included.  None if we should copy setting from input
                 stos transform
    :return: True if a file was generated and saved, False if the output already existed and was valid
    """

    # We should not be trying to create output if we have no input
    # assert(os.path.exists(InputTransformNode.FullPath))
    if IsStosFileOutdated(InputTransformNode, OutputTransformPath, spec):
        try:
            os.remove(OutputTransformPath)
        except (OSError, FileNotFoundError):
            pass

    if not os.path.exists(OutputTransformPath):
        result = __GenerateStosFile(InputTransformNode, spec)
        result.Save(OutputTransformPath)
        return True

    return False


def __PredictStosImagePaths(filter_node: FilterNode, Downsample: int):
    """
    .stos files embed file names.  However if we scale .stos files past the point where they have an assembled image we need to put the filename we would expect
    without actually creating meta-data for a non-existent image level
    """

    imageFullPath = filter_node.PredictImageFullPath(Downsample)
    maskFullPath = filter_node.PredictMaskFullPath(Downsample) if filter_node.HasMask else None
    return imageFullPath, maskFullPath


def _require_finite_downsample(value: float | int | None, *, source: str) -> float:
    """Return a finite downsample factor or raise for missing/NaN XML defaults."""
    if value is None:
        raise NornirUserException(f"{source} has no Downsample; cannot scale STOS transforms.")
    downsample = float(value)
    if math.isnan(downsample) or math.isinf(downsample):
        raise NornirUserException(
            f"{source} Downsample is {downsample!r}; expected a finite value.")
    return downsample


def __GenerateStosFile(InputTransformNode: TransformNode, spec: _StosOutputSpec):
    """Generates a new stos file using the specified filters and scales the transform to match the
       requested downsample as needed.
       :param spec: ``spec.use_masks`` True if masks should be included.  None if we should copy setting from
                    input stos transform
       :return: The StosFile to save at the output path. When the input already names the requested images,
                downsample and masks it is returned unchanged (it may be the group's Manual override).
    """

    stos_group_node = InputTransformNode.FindParent('StosGroup')
    group_label = getattr(stos_group_node, 'Name', 'StosGroup') if stos_group_node is not None else 'StosGroup'
    InputDownsample = _require_finite_downsample(
        None if stos_group_node is None else stos_group_node.Downsample,
        source=f"StosGroup {group_label!r}")

    InputStos = stosfile.StosFile.Load(InputTransformNode.FullPath)
    if not stosfile.stos_transform_maps_onto_control_image(InputStos):
        manual_path = None
        if stos_group_node is not None:
            manual_path = stos_group_node.PathToManualTransform(InputTransformNode.Path)
        if manual_path is not None and os.path.exists(manual_path):
            prettyoutput.LogErr(
                f"Input STOS transform does not map onto its control image "
                f"({InputTransformNode.FullPath}); using Manual {manual_path}")
            InputStos = stosfile.StosFile.Load(manual_path)
        else:
            prettyoutput.LogErr(
                f"Input STOS transform does not map onto its control image: "
                f"{InputTransformNode.FullPath}")
    UseMasks = InputStos.HasMasks if spec.use_masks is None else spec.use_masks

    ControlImageFullPath, MappedImageFullPath = spec.image_paths()
    ControlMaskImageFullPath, MappedMaskImageFullPath = spec.mask_paths(UseMasks)

    # If all the core details are the same we can save time by copying the data instead
    if not (
            _stos_references_paths(InputStos, ControlImageFullPath, MappedImageFullPath,
                                   ControlMaskImageFullPath, MappedMaskImageFullPath)
            and float(spec.downsample) == InputDownsample
            and InputStos.HasMasks == UseMasks):

        ModifiedInputStos = InputStos.ChangeTransformPixelSpacing(oldspacing=InputDownsample,
                                                                  newspacing=spec.downsample,
                                                                  ControlImageFullPath=ControlImageFullPath,
                                                                  MappedImageFullPath=MappedImageFullPath,
                                                                  ControlMaskFullPath=ControlMaskImageFullPath,
                                                                  MappedMaskFullPath=MappedMaskImageFullPath)

        return ModifiedInputStos

    # Same images, downsample and masks: the input is already the output. Returning None here crashed the caller's
    # Save (RC1_Crush 123-122 Brute32 -> Grid32, 2026-11-13).
    return InputStos


def __SelectAutomaticOrManualStosFilePath(AutomaticInputStosFullPath: str, ManualInputStosFullPath: str):
    """ Use the manual stos file if it exists, prevent any cleanup from occurring on the manual file """

    # If we know there is no manual file, then use the automatic file
    if not ManualInputStosFullPath:
        return AutomaticInputStosFullPath

    # If we haven't generated an automatic file and a manual file exists, use the manual file.  Delete the automatic if it also exists.
    # InputStosFullPath = AutomaticInputStosFullPath
    if os.path.exists(ManualInputStosFullPath):
        # InputStosFullPath = ManualInputStosFullPath
        # Files.RemoveOutdatedFile(ManualInputStosFullPath, OutputStosFullPath)

        try:

            # Clean up the automatic input if we have a manual override
            os.remove(AutomaticInputStosFullPath)
        except (OSError, FileNotFoundError):
            pass

        return ManualInputStosFullPath
    # else:
    # The local copy may have a different downsample level, in which case the checksums based on the transform would always be different
    # As a result we need to use the meta-data checksum records and not the automatically generated file.
    # In this case we should delete the automatic file and let it regenerate to be sure it is always fresh when the script executes
    # if os.path.exists(AutomaticInputStosFullPath):
    # os.remove(AutomaticInputStosFullPath)

    return AutomaticInputStosFullPath


def _require_stos_masks(InputStosFullPath: str) -> None:
    """Log the masks a refine input names; raise MissingMaskError when it names none or one is missing.

    Every .stos registration uses the Assemble masks (James, 2026-11-20). The pipeline writes
    them into the scaled input; this check makes sure no refine starts without them. The refine
    job calls it only for pairs that have masks (see :func:`pair_uses_masks`).
    """
    stos = stosfile.StosFile.Load(InputStosFullPath)
    name = os.path.basename(InputStosFullPath)
    if not stos.HasMasks:
        raise MissingMaskError(f"Refine input {InputStosFullPath} names no masks; "
                               "slice-to-slice registration always uses the Assemble masks.")
    for mask in (stos.ControlMaskFullPath, stos.MappedMaskFullPath):
        if not mask or not os.path.exists(mask):
            raise MissingMaskError(f"Refine input {name}: Assemble mask missing: {mask}")
    prettyoutput.Log(f'{name} masks: control {stos.ControlMaskFullPath}, mapped {stos.MappedMaskFullPath}')


def __RunIrStosGridCmd(InputStosFullPath: str, OutputStosFullPath: str, **kwargs):
    """Run SCI's original stos refinement algorithm"""
    argstring = misc.ArgumentsFromDict(kwargs)
    StosGridTemplate = 'ir-stos-grid -save %(OutputStosFullPath)s -load %(InputStosFullPath)s ' + argstring

    cmd = StosGridTemplate % {'OutputStosFullPath': OutputStosFullPath,
                              'InputStosFullPath': InputStosFullPath}

    prettyoutput.Log(cmd)
    subprocess.call(cmd + " && exit", shell=True)


def _stos_refine_recovery_path(OutputStosFullPath: str) -> str:
    """Sibling path for a Pyre-loadable recovery .stos when refine fails but the build still fails."""
    stem, _ext = os.path.splitext(OutputStosFullPath)
    return f'{stem}.unrefined.stos'


def _write_stos_refine_failure_recovery(InputStosFullPath: str, recovery_path: str) -> str:
    """Write a Pyre-loadable .stos after refine failure.

    Prefers the scaled input transform. If that file is missing or unloadable, writes the
    same image/mask paths with an identity (zero-translation) rigid transform.

    :return: short description of what was written (``scaled_input`` or ``identity``)
    """
    out_dir = os.path.dirname(recovery_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if os.path.isfile(InputStosFullPath):
        try:
            if stosfile.StosFile.IsValid(InputStosFullPath):
                shutil.copy(InputStosFullPath, recovery_path)
                return 'scaled_input'
        except Exception as copy_err:
            prettyoutput.LogErr(
                f'Could not copy scaled input STOS for recovery ({InputStosFullPath}): {copy_err}')

        try:
            recovery = stosfile.StosFile.Load(InputStosFullPath)
            recovery.Transform = nornir_imageregistration.transforms.TransformToIRToolsString(
                nornir_imageregistration.transforms.RigidTranslation((0.0, 0.0)))
            recovery.Save(recovery_path)
            return 'identity'
        except Exception as identity_err:
            prettyoutput.LogErr(
                f'Could not write identity STOS recovery from {InputStosFullPath}: {identity_err}')
            raise

    raise FileNotFoundError(
        f'No scaled input STOS at {InputStosFullPath}; cannot write refine failure recovery')


def __RunPythonGridRefinementCmd(InputStosFullPath: str, OutputStosFullPath: str, **kwargs):
    """Run the native python refinement algorithm"""

    if 'SaveImages' in kwargs or 'SavePlots' in kwargs:
        # We need to specify an output directory if we are saving plots
        kwargs['outputDir'] = os.path.dirname(OutputStosFullPath)

    prettyoutput.Log(f'Refining {InputStosFullPath} to {OutputStosFullPath}')

    try:
        local_distortion_correction.RefineStosFile(InputStos=InputStosFullPath,
                                                   OutputStosPath=OutputStosFullPath,
                                                   **kwargs)
    except Exception as e:
        prettyoutput.LogErr(f'Refining {InputStosFullPath} to {OutputStosFullPath} Failed!\n{e}')
        # Write a sibling Pyre-loadable recovery .stos, keep the official output absent, re-raise.
        recovery_path = _stos_refine_recovery_path(OutputStosFullPath)
        try:
            kind = _write_stos_refine_failure_recovery(InputStosFullPath, recovery_path)
            prettyoutput.LogErr(
                f'Wrote {kind} refine recovery for Pyre at {recovery_path} '
                f'(build still fails; open this file in Pyre to fix manually)')
        except Exception as recovery_err:
            prettyoutput.LogErr(f'Failed to write refine recovery STOS: {recovery_err}')
        raise

    prettyoutput.Log(f'Refining {InputStosFullPath} to {OutputStosFullPath} Complete!')
    try:
        _merge_refine_quality_summary(OutputStosFullPath)
    except Exception as quality_err:
        prettyoutput.LogErr(f'Failed to merge refine quality summary for {OutputStosFullPath}: {quality_err}')


def IrStosGridRefine(Parameters, mapping_node: MappingNode, InputGroupNode: StosGroupNode,
                     Downsample: int = 32,
                     ControlFilterPattern: str | None = None, MappedFilterPattern: str | None = None,
                     OutputStosGroup=None,
                     Type=None):
    """
    Invoke a command to execute a function with an input and output .stos file.  The function
    is expected to refine the input .stos file and write the output .stos file.  At the time
    this function was written there was a ir-refine-grid command line program and a native
    python implementation.
    """

    return RefineInvoker(__RunIrStosGridCmd,
                         Parameters=Parameters,
                         mapping_node=mapping_node,
                         InputGroupNode=InputGroupNode,
                         UseMasks=True,  # every .stos registration uses the Assemble masks
                         Downsample=Downsample,
                         ControlFilterPattern=ControlFilterPattern,
                         MappedFilterPattern=MappedFilterPattern,
                         OutputStosGroup=OutputStosGroup,
                         Type=Type
                         )


def StosGridRefine(Parameters, mapping_node: MappingNode, InputGroupNode, Downsample=32,
                   ControlFilterPattern=None, MappedFilterPattern=None, OutputStosGroup=None,
                   Type=None, MappedSections: None | list[int] | frozenset[int] = None, **kwargs) -> typing.Generator[
    XElementWrapper, None, None]:
    """
    Invoke a command to execute a function with an input and output .stos file.  The function
    is expected to refine the input .stos file and write the output .stos file.  At the time
    this function was written there was a ir-refine-grid command line program and a native
    python implementation.
    """

    # strip any XElements from kwargs before passing them on
    keys_to_strip = []
    for k, v in kwargs.items():
        if isinstance(v, nornir_buildmanager.volumemanager.XElementWrapper):
            keys_to_strip.append(k)

    for k in keys_to_strip:
        del kwargs[k]

    if MappedSections is not None:
        MappedSections = frozenset(MappedSections)

    return RefineInvoker(__RunPythonGridRefinementCmd,
                         PrefetchFunc=image_prefetch.prefetch_stos_images,
                         mapping_node=mapping_node,
                         InputGroupNode=InputGroupNode,
                         UseMasks=True,  # every .stos registration uses the Assemble masks
                         Downsample=Downsample,
                         ControlFilterPattern=ControlFilterPattern,
                         MappedFilterPattern=MappedFilterPattern,
                         OutputStosGroup=OutputStosGroup,
                         Type=Type, MappedSections=MappedSections, **kwargs)


def manual_overrides_for_pair(stos_group: StosGroupNode, mapped: int, control: int) -> list[str]:
    """Full paths of ``<group>/Manual/<mapped>-<control>_*.stos`` hand fixes (any channel and filter)."""
    try:
        names = os.listdir(stos_group.ManualInputDirectory)
    except OSError:
        return []
    prefix = f"{mapped}-{control}_"
    return sorted(os.path.join(stos_group.ManualInputDirectory, n) for n in names
                  if n.startswith(prefix) and n.lower().endswith(".stos"))


def _enumerate_stos_grid_refine_candidates(
        mapping_node: MappingNode,
        InputGroupNode: StosGroupNode,
        OutputStosGroupNode: StosGroupNode,
        *,
        UseMasks: bool,
        Downsample: int,
        ControlFilterPattern: str | None,
        MappedFilterPattern: str | None,
        MappedSections: frozenset[int] | None,
        Type: str,
        Logger: logging.Logger) -> typing.Generator[
            tuple[stosgroup_workers.RefineScanSnapshot, _RefineStosJobContext] | XElementWrapper,
            None,
            None]:
    """Yield XML updates and (snapshot, context) pairs for STOS grid refine scan."""
    block_node = InputGroupNode.FindParent('Block')

    for MappedSection in sorted(mapping_node.Mapped):
        if MappedSections is not None and MappedSection not in MappedSections:
            continue

        InputTransformNodes = list(
            InputGroupNode.TransformsForMapping(MappedSection, mapping_node.Control))  # type: ignore[arg-type]
        if not InputTransformNodes:
            manual = manual_overrides_for_pair(OutputStosGroupNode, MappedSection, mapping_node.Control)  # type: ignore[arg-type]
            if manual:
                # A hand fix with no input transform to carry it is dropped; say so loudly (RC1 223-219, 2026-12-01).
                Logger.error(
                    "Manual override %s for %d -> %d was NOT used: input group %s has no %d -> %d transform for "
                    "refine to carry it through, so %s will lack this pair and SliceToVolume will stop. Register the "
                    "pair in %s (e.g. StosBrutePair) and refine again.",
                    ", ".join(manual), MappedSection, mapping_node.Control, InputGroupNode.Name, MappedSection,
                    mapping_node.Control, OutputStosGroupNode.Name, InputGroupNode.Name)
            else:
                Logger.warning(
                    "No transform found for mapping " + str(MappedSection) + " -> " + str(mapping_node.Control))
            continue

        for InputTransformNode in InputTransformNodes:
            OutputDownsample = Downsample

            InputSectionMappingNode = InputTransformNode.FindParent('SectionMappings')
            OutputSectionMappingNode = nornir_buildmanager.volumemanager.sectionmappingsnode.SectionMappingsNode.Create(
                **InputSectionMappingNode.attrib)  # type: ignore[union-attr]

            ControlFilter = __GetFirstMatchingFilter(block_node,
                                                     InputTransformNode.ControlSectionNumber,
                                                     InputTransformNode.ControlChannelName,
                                                     ControlFilterPattern)

            MappedFilter = __GetFirstMatchingFilter(block_node,
                                                    InputTransformNode.MappedSectionNumber,
                                                    InputTransformNode.MappedChannelName,
                                                    MappedFilterPattern)

            (added, OutputSectionMappingNode) = OutputStosGroupNode.UpdateOrAddChildByAttrib(
                OutputSectionMappingNode, 'MappedSectionNumber')

            existing_output_transform_node = None
            if added:
                yield OutputStosGroupNode
            else:
                existing_output_transform_node = OutputSectionMappingNode.FindStosTransform(
                    ControlSectionNumber=mapping_node.Control,
                    ControlChannelName=InputTransformNode.ControlChannelName,
                    ControlFilterName=InputTransformNode.ControlFilterName,
                    MappedSectionNumber=MappedSection,
                    MappedChannelName=InputTransformNode.MappedChannelName,
                    MappedFilterName=InputTransformNode.MappedFilterName)

            if ControlFilter is None:
                Logger.warning("No control filter, skipping refinement")
                if existing_output_transform_node is not None:
                    existing_output_transform_node.Clean("No control filter found in stos grid")

            if MappedFilter is None:
                Logger.warning("No mapped filter, skipping refinement")
                if existing_output_transform_node is not None:
                    existing_output_transform_node.Clean("No mapped filter found in stos grid")

            if ControlFilter is None or MappedFilter is None:
                yield OutputStosGroupNode
                continue

            # A filter without an Assemble Mask filter (LM) registers with a full-frame mask.
            PairUsesMasks = UseMasks and pair_uses_masks(ControlFilter, MappedFilter)

            try:
                GetOrCreateRegistrationImageNodes(
                    ControlFilter, OutputDownsample, get_mask=PairUsesMasks, logger=Logger)
                GetOrCreateRegistrationImageNodes(
                    MappedFilter, OutputDownsample, get_mask=PairUsesMasks, logger=Logger)
            except MissingMaskError:
                raise
            except NornirUserException as e:
                prettyoutput.LogErr(str(e))
                continue

            OutputFile = nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode.GenerateStosFilename(
                ControlFilter, MappedFilter)
            OutputStosFullPath = os.path.join(OutputStosGroupNode.FullPath, OutputFile)
            stosNode = (
                existing_output_transform_node
                if existing_output_transform_node is not None
                else OutputStosGroupNode.GetStosTransformNode(ControlFilter, MappedFilter))
            if stosNode is None:
                stosNode = OutputStosGroupNode.CreateStosTransformNode(
                    ControlFilter, MappedFilter, OutputType=Type, OutputPath=OutputFile)

            (InputStosFullPath, InputStosFileChecksum) = __GetOrCreateInputStosFileForRegistration(
                stos_group_node=OutputStosGroupNode,
                InputTransformNode=InputTransformNode,
                spec=_StosOutputSpec(ControlFilter, MappedFilter, OutputDownsample, PairUsesMasks))

            if not os.path.exists(InputStosFullPath):
                Logger.error("ir-stos-grid did not produce output for " + InputStosFullPath)
                InputGroupNode.remove(InputTransformNode)
                continue

            manual_path = OutputStosGroupNode.PathToManualTransform(stosNode.FullPath)
            image_checks = _build_refine_image_check_snapshots(
                OutputStosGroupNode, stosNode, ControlFilter, MappedFilter, PairUsesMasks)

            snapshot = stosgroup_workers.RefineScanSnapshot(
                output_stos_path=OutputStosFullPath,
                input_stos_path=InputStosFullPath,
                input_checksum=InputStosFileChecksum,
                input_transform_path=getattr(InputTransformNode, 'FullPath', None),
                locked=bool(getattr(stosNode, 'Locked', False)),
                has_input_transform_checksum_attr='InputTransformChecksum' in stosNode.attrib,
                stored_input_transform_checksum=stosNode.attrib.get('InputTransformChecksum'),
                manual_path=manual_path,
                mapped_section=int(MappedSection),
                control_section=int(mapping_node.Control),
                image_checks=image_checks,
                input_transform_name=getattr(InputTransformNode, 'Name', None),
                input_transform_type=getattr(InputTransformNode, 'Type', None),
                input_transform_cropbox=getattr(InputTransformNode, 'CropBox', None),
                output_input_transform=getattr(stosNode, 'InputTransform', None),
                output_input_transform_type=getattr(stosNode, 'InputTransformType', None),
                output_input_transform_cropbox=getattr(stosNode, 'InputTransformCropBox', None),
            )
            context = _RefineStosJobContext(
                output_stos_node=stosNode,
                input_transform_node=InputTransformNode,
                output_section_mapping_node=OutputSectionMappingNode,
                output_group_node=OutputStosGroupNode,
                control_filter=ControlFilter,
                mapped_filter=MappedFilter,
                output_file=OutputFile,
                output_type=Type,
                use_masks=PairUsesMasks,
                downsample=OutputDownsample,
                mapped_section=int(MappedSection),
                control_section=int(mapping_node.Control),
                input_stos_path=InputStosFullPath,
                input_stos_checksum=InputStosFileChecksum,
                output_stos_path=OutputStosFullPath,
                manual_path=manual_path,
                decision=stosgroup_workers.RefineScanDecision.SKIP,
                decision_reason='',
            )
            yield (snapshot, context)


def _prepare_refine_stos_output_node(context: _RefineStosJobContext, reason: str) -> TransformNode:
    """Invalidate a stale refine product on the main thread and recreate the node."""
    orchestrator = TransformRefineOrchestrator()
    orchestrator.invalidate_stale_output(context.output_stos_node, reason)
    stos_node = context.output_group_node.CreateStosTransformNode(
        context.control_filter,
        context.mapped_filter,
        OutputType=context.output_type,
        OutputPath=context.output_file)
    context.output_stos_node = stos_node
    return stos_node


def _publish_refine_stos_progress(
        progress: dict[str, typing.Any] | None,
        context: _RefineStosJobContext,
        *,
        current: int | None = None) -> None:
    """Publish dashboard iterate_progress for the active input ``.stos`` file."""
    if progress is None or int(progress.get("total", 0)) <= 0:
        return
    completed = int(progress.get("completed", 0))
    report_stos_work_progress(
        "stos_refine:files",
        completed if current is None else current,
        int(progress["total"]),
        str(progress.get("label") or "StosGridRefine"),
        depth=0,
        element=os.path.basename(context.input_stos_path),
        path=context.input_stos_path,
        section=context.mapped_section,
    )


def _run_refine_or_manual_copy(
        context: _RefineStosJobContext,
        RefineFunc,
        refine_kwargs: dict,
        prefetch_func: typing.Callable[[str], None] | None = None,
        next_input_stos_path: str | None = None) -> tuple[TransformNode | None, bool]:
    """Run refine or manual copy for one pair; return (stos node or None, refined_by_func).

    When *prefetch_func* is given, it is first called with *next_input_stos_path*, the
    next pair that will be refined, so its images load while this pair computes.
    """
    if prefetch_func is not None and next_input_stos_path is not None:
        prefetch_func(next_input_stos_path)

    progress = refine_kwargs.get("_refine_progress")
    _publish_refine_stos_progress(progress, context)

    if context.decision == stosgroup_workers.RefineScanDecision.INVALIDATE_THEN_REFINE:
        stos_node = _prepare_refine_stos_output_node(context, context.decision_reason)
    else:
        stos_node = context.output_stos_node

    if context.decision == stosgroup_workers.RefineScanDecision.MANUAL_COPY:
        ManualStosFileFullPath = context.manual_path
        if ManualStosFileFullPath is None:
            ManualStosFileFullPath = context.output_group_node.PathToManualTransform(stos_node.FullPath)
        if ManualStosFileFullPath is None:
            prettyoutput.LogErr(
                f"Manual copy requested but no manual STOS found for {context.output_stos_path}")
            return stos_node, False

        prettyoutput.Log(
            "Copy manual override stos file to output: " + os.path.basename(ManualStosFileFullPath))
        shutil.copy(ManualStosFileFullPath, context.output_stos_path)
        try:
            RebaseCopiedStosPaths(
                context.output_stos_path,
                context.control_filter,
                context.mapped_filter,
                context.downsample,
                context.use_masks,
                StosTransformNode=stos_node,
            )
        except NornirUserException:
            # A copy left in place would be installed as this pair's output.
            os.remove(context.output_stos_path)
            raise
        # Record Manual's checksum as the input identity (same as StosBrute), so a
        # later scan compares ITC to Manual rather than to a prior Automatic/Grid.
        try:
            context.input_stos_checksum = stosfile.StosFile.LoadChecksum(ManualStosFileFullPath)
        except (OSError, FileNotFoundError, ValueError, TypeError):
            pass
        return stos_node, False

    try:
        if context.use_masks:
            # A pair whose filters have no Assemble Mask filter (LM) refines full-frame.
            _require_stos_masks(context.input_stos_path)
        RefineFunc(context.input_stos_path, context.output_stos_path, **refine_kwargs)
    except MissingMaskError:
        raise  # a missing mask stops the stage; never refine without it
    except Exception as e:
        # Refine runs one slice at a time, so re-raising aborted the whole stage on
        # the first bad slice and no sibling slice ever ran. The two checks below
        # already treat a slice that refine failed to produce as one to drop and
        # move past, so a raised exception is handled the same way.
        Logger = logging.getLogger(__name__ + '.StosGrid')
        Logger.error("Exception calling stos refine function %s for %s: %s",
                     RefineFunc, context.input_stos_path, e, exc_info=True)
        prettyoutput.LogErr(
            f"Refine failed for {os.path.basename(context.input_stos_path)}, skipping this slice:\n{e}\n")
        # Anything refine managed to write before raising is partial; do not keep it.
        if os.path.exists(context.output_stos_path):
            try:
                os.remove(context.output_stos_path)
            except OSError:
                pass
        context.output_section_mapping_node.remove(stos_node)
        return None, False

    if not os.path.exists(context.output_stos_path):
        Logger = logging.getLogger(__name__ + '.StosGrid')
        Logger.error("ir-stos-grid did not produce output for " + context.input_stos_path)
        context.output_section_mapping_node.remove(stos_node)
        return None, False

    if not stosfile.StosFile.IsValid(context.output_stos_path):
        os.remove(context.output_stos_path)
        context.output_section_mapping_node.remove(stos_node)
        prettyoutput.Log(
            "Transform generated by refine was unable to be loaded. Deleting.  Check input transform: "
            + context.output_stos_path)
        return None, False

    return stos_node, True


def _next_refine_inputs(jobs: typing.Sequence[_RefineStosJobContext]) -> list[str | None]:
    """For each job, the input stos of the next job that RefineFunc will refine.

    Manual copies read no images, so they are skipped. The last refine has None.
    Each job prefetches this path so its images load while the job computes.
    """
    next_inputs: list[str | None] = []
    upcoming: str | None = None
    for context in reversed(jobs):
        next_inputs.append(upcoming)
        if context.decision != stosgroup_workers.RefineScanDecision.MANUAL_COPY:
            upcoming = context.input_stos_path
    next_inputs.reverse()
    return next_inputs


# (id(block), id(input group)) already preloaded by RefineInvoker in this process.
_refine_inputs_preloaded: set[tuple[int, int]] = set()


def _preload_refine_inputs_once(mapping_node: MappingNode, InputGroupNode: StosGroupNode, block_node) -> None:
    """On the first refine call for an input group, load every mapping's section metadata in parallel.

    The pipeline calls RefineInvoker once per mapping, so preloading only that mapping's
    two or three sections would still read the volume serially, a few files at a time.
    """
    key = (id(block_node), id(InputGroupNode))
    if key in _refine_inputs_preloaded:
        return
    _refine_inputs_preloaded.add(key)
    stos_map = getattr(mapping_node, 'Parent', None)
    mappings = list(getattr(stos_map, 'Mappings', None) or [mapping_node])
    transforms: list[TransformNode] = []
    for mapping in mappings:
        for mapped in mapping.Mapped:
            found = InputGroupNode.TransformsForMapping(mapped, mapping.Control)  # type: ignore[arg-type]
            if found:
                transforms.extend(found)
    _preload_stos_transform_images(block_node, transforms)


def _registration_image_requests(block_node, transform: TransformNode, downsample: int,
                                 use_masks: bool) -> list[tuple[str, typing.Any]]:
    """The image and mask files refine will load for *transform*'s pair, without creating anything."""
    image_dtype = image_prefetch.refine_image_dtype()
    requests: list[tuple[str, typing.Any]] = []
    for number, channel, filter_name in (
            (transform.ControlSectionNumber, transform.ControlChannelName, transform.ControlFilterName),
            (transform.MappedSectionNumber, transform.MappedChannelName, transform.MappedFilterName)):
        try:
            section = block_node.GetSection(int(number))
        except (TypeError, ValueError):
            continue
        channel_node = section.GetChannel(channel) if section is not None else None
        filter_node = channel_node.GetFilter(filter_name) if channel_node is not None else None
        if filter_node is None:
            continue
        image = filter_node.GetImage(downsample)
        if image is not None:
            requests.append((image.FullPath, image_dtype))
        if use_masks:
            # Refine falls back to the default mask filter when the filter names none.
            mask_filter = filter_node.GetMaskFilter(filter_node.MaskName or filter_node.DefaultMaskName)
            mask = mask_filter.GetImage(downsample) if mask_filter is not None else None
            if mask is not None:
                requests.append((mask.FullPath, bool))
    return requests


def _prefetch_next_mapping_images(mapping_node: MappingNode, InputGroupNode: StosGroupNode, block_node,
                                  downsample: int, use_masks: bool) -> None:
    """Start loading the next mapping's refine images while this mapping's pairs refine.

    The pipeline calls RefineInvoker once per mapping, in document order, so the
    within-call next-pair prefetch never reached the next call's pair: on srv
    (2026-11-02, RC3 Grid16) image loading was still about 60% of a pair. The next
    mapping's input stos is only written when its call starts, so its image files
    are looked up from the metadata instead. Never raises.
    """
    try:
        stos_map = mapping_node.Parent
        mappings = list(stos_map.Mappings)
        index = next(i for i, m in enumerate(mappings) if m is mapping_node)
        # Only the next call's first pair: a mapping's later pairs prefetch each other.
        for following in mappings[index + 1:]:
            for mapped in following.Mapped:
                for transform in InputGroupNode.TransformsForMapping(mapped, following.Control) or []:  # type: ignore[arg-type]
                    requests = _registration_image_requests(block_node, transform, downsample, use_masks)
                    if requests:
                        image_prefetch.prefetch_image_files(requests)
                        return
    except Exception as e:  # noqa: BLE001 - a prefetch must never fail the stage
        logging.getLogger(__name__ + '.StosGrid').debug("Next-mapping image prefetch skipped: %s", e)


def RefineInvoker(RefineFunc, mapping_node: MappingNode, InputGroupNode: StosGroupNode,
                  UseMasks: bool, Downsample: int = 32,
                  ControlFilterPattern: str | None = None, MappedFilterPattern: str | None = None,
                  OutputStosGroup: str | None = None, Type: str | None = None,
                  MappedSections: None | frozenset[int] = None,
                  PrefetchFunc: typing.Callable[[str], None] | None = None,
                  **kwargs) -> typing.Generator[XElementWrapper, None, None]:
    """
    Enumerate STOS pairs needing grid refine, decide in parallel, then refine serially.

    :param mapping_node:
    :param InputGroupNode:
    :param UseMasks:
    :param Downsample:
    :param ControlFilterPattern:
    :param MappedFilterPattern:
    :param OutputStosGroup:
    :param Type:
    :param func RefineFunc: Function to invoke when we have identified a stos file needing refinement
    :param PrefetchFunc: Called with the next pair's input stos path as each pair starts,
        so RefineFunc's inputs for that pair can load in the background
    """

    Logger = logging.getLogger(__name__ + '.StosGrid')

    block_node = InputGroupNode.FindParent('Block')

    if OutputStosGroup is None:
        OutputStosGroup = 'Grid'

    OutputStosGroupName = OutputStosGroup

    if Type is None:
        Type = 'Grid'

    (added, OutputStosGroupNode) = block_node.GetOrCreateStosGroup(OutputStosGroupName, Downsample)  # type: ignore[union-attr]
    OutputStosGroupNode.CreateDirectories()
    # The pipeline calls this once per mapping and saves the group after each pair. That file
    # grows with every pair, so save it on a checkpoint instead; the pipeline flushes the rest.
    save_throttle.throttle_saves(OutputStosGroupNode)
    _preload_refine_inputs_once(mapping_node, InputGroupNode, block_node)
    if PrefetchFunc is not None:
        _prefetch_next_mapping_images(mapping_node, InputGroupNode, block_node, Downsample, UseMasks)

    if added:
        yield block_node  # type: ignore[misc]

    refine_kwargs = dict(kwargs)
    refine_kwargs['progress_depth_base'] = 1

    candidates: list[tuple[stosgroup_workers.RefineScanSnapshot, _RefineStosJobContext]] = []
    for item in _enumerate_stos_grid_refine_candidates(
            mapping_node,
            InputGroupNode,
            OutputStosGroupNode,
            UseMasks=UseMasks,
            Downsample=Downsample,
            ControlFilterPattern=ControlFilterPattern,
            MappedFilterPattern=MappedFilterPattern,
            MappedSections=MappedSections,
            Type=Type,
            Logger=Logger):
        if isinstance(item, tuple):
            candidates.append(item)
        else:
            yield item

    snapshots = [snapshot for snapshot, _context in candidates]
    scan_track_id = "stos_refine:scan"
    scan_label = f"Scan STOS refine → {OutputStosGroupName}"
    if candidates:
        report_stos_work_progress(scan_track_id, 0, len(candidates), scan_label, depth=1)
    decisions = stosgroup_workers.decide_stos_grid_refine_needs(snapshots)
    if candidates:
        report_stos_work_progress(scan_track_id, len(candidates), len(candidates), scan_label, depth=1)
        report_iterate_complete(scan_track_id, len(candidates))

    pending_jobs: list[_RefineStosJobContext] = []
    for (_snapshot, context), decision_result in zip(candidates, decisions):
        if decision_result.decision == stosgroup_workers.RefineScanDecision.SKIP:
            Logger.info(
                "Skipping refine; %s: %s",
                decision_result.reason,
                context.output_stos_path)
            continue
        context.decision = decision_result.decision
        context.decision_reason = decision_result.reason
        if decision_result.decision == stosgroup_workers.RefineScanDecision.INVALIDATE_THEN_REFINE:
            Logger.warning(
                "Refine output exists but is stale (%s): %s",
                decision_result.reason,
                context.output_stos_path)
        pending_jobs.append(context)

    pending_jobs.sort(
        key=lambda ctx: (
            ctx.mapped_section,
            ctx.control_section,
            os.path.basename(ctx.output_stos_path),
        ))

    refine_func_jobs = [
        job for job in pending_jobs
        if job.decision != stosgroup_workers.RefineScanDecision.MANUAL_COPY
    ]
    total_refine_jobs = len(refine_func_jobs)
    completed_refine_jobs = 0
    refine_files_label = f"StosGridRefine → {OutputStosGroupName}"
    refine_progress = {
        "completed": 0,
        "total": total_refine_jobs,
        "label": refine_files_label,
    }
    refine_kwargs["_refine_progress"] = refine_progress
    if total_refine_jobs:
        report_stos_work_progress(
            "stos_refine:files", 0, total_refine_jobs, refine_files_label, depth=0)

    pool_jobs: list[stosgroup_workers.StosGroupPoolJob] = []
    for context, next_input in zip(pending_jobs, _next_refine_inputs(pending_jobs)):
        pool_jobs.append(stosgroup_workers.StosGroupPoolJob(
            name=os.path.basename(context.output_stos_path),
            func=_run_refine_or_manual_copy,
            args=(context, RefineFunc, refine_kwargs),
            kwargs={"prefetch_func": PrefetchFunc, "next_input_stos_path": next_input},
            context=context,
        ))

    dropped_slices: list[str] = []

    # Refine is dispatched serially on purpose; this is not a debug pin.
    #
    # Unlike ScaleStosGroup and LinearBlendStosGroup, whose pooled jobs return a
    # result that the parent then applies (_apply_scale_stos_job and friends),
    # _run_refine_or_manual_copy mutates the volume model itself: it creates the
    # output node, removes nodes it rejects, and rebases paths on the node it
    # returns. Passing a real pool would pickle `context` to a worker, land every
    # one of those mutations on a copy, and hand back a detached node -- the
    # parent's model would silently lose all of it. StosGroupPoolJob documents the
    # same constraint as "context stays on the main process".
    #
    # Outer parallelism would not buy much regardless: one slice's refine is
    # already parallel internally, since RefineStosFile -> RefineTransform and
    # _prewarp_all_tiles_for_grid_refine each take a global pool.
    #
    # Parallelising this stage means first splitting the function into a pure
    # compute half and a parent-side apply half, the way the other two stages are
    # arranged.
    for job, result in stosgroup_workers.run_bounded_stos_jobs(
            None, pool_jobs, max_in_flight=1):
        context = job.context
        stos_node, refined_by_func = result
        if stos_node is None:
            # Refine failed, produced nothing, or produced an unloadable transform.
            dropped_slices.append(os.path.basename(context.output_stos_path))
            yield context.output_section_mapping_node
            continue

        stos_node.Path = context.output_file
        if os.path.exists(context.output_stos_path):
            stos_node.ResetChecksum()
            stos_node.SetTransform(context.input_transform_node)
            stos_node.InputTransformChecksum = context.input_stos_checksum

        if refined_by_func:
            completed_refine_jobs += 1
            refine_progress["completed"] = completed_refine_jobs
            if total_refine_jobs:
                _publish_refine_stos_progress(
                    refine_progress, context, current=completed_refine_jobs)

        yield context.output_section_mapping_node

    if dropped_slices:
        # Individually skipping a slice keeps the stage running, but a run that
        # dropped everything means refine is broken rather than the data.
        summary = ", ".join(sorted(dropped_slices))
        Logger.error("Refine produced no usable transform for %d of %d slices in %s: %s",
                     len(dropped_slices), len(pool_jobs), OutputStosGroupName, summary)
        prettyoutput.LogErr(
            f"{len(dropped_slices)} of {len(pool_jobs)} slices produced no refined transform "
            f"in {OutputStosGroupName}. Those pairs were left out of the group; "
            f"review the log before relying on this stos group.")


def __StosMapToRegistrationTree(stos_map_node: StosMapNode):
    """Convert a collection of stos mappings into a tree.  The tree describes which transforms must be used to map points between sections"""

    rt = registrationtree.RegistrationTree()

    for mappingNode in stos_map_node.Mappings:
        for mappedSection in mappingNode.Mapped:
            rt.AddPair(mappingNode.Control, mappedSection)  # type: ignore[arg-type]

    return rt


def __RegistrationTreeToSliceToVolumeMap(rt: registrationtree.RegistrationTree, StosMapName: str):
    """Create a stos map where every mapping transforms to the root of the tree"""

    OutputStosMap = nornir_buildmanager.volumemanager.stosmapnode.StosMapNode.Create(StosMapName)

    for step in rt.GenerateOrderedMappingsToRoots():
        rootNode = step.RootNode  # type: ignore[attr-defined]
        mappedNode = step.MappedNode  # type: ignore[attr-defined]
        print("Mapping {0} -> {1}".format(mappedNode.SectionNumber, rootNode.SectionNumber))
        OutputStosMap.AddMapping(rootNode.SectionNumber, mappedNode.SectionNumber)

    return OutputStosMap


#
# def __AddRegistrationTreeNodeToStosMap(StosMapNode, rt, controlSectionNumber, mappedSectionNumber=None):
#     '''
#     Adds registration tree nodes to the stos map
#     
#     :param registrationtree.RegistrationTree rt: Registration Tree
#     :param int controlSectionNumber: Control Section Number
#     :param int mappedSectionNumber: Either an int or a RegistrationTreeNode for the Mapped Section Number
#     '''
#     
#     if mappedSectionNumber is None:
#         mappedSectionNumber = controlSectionNumber
#      
#     nodeStack = [mappedSectionNumber]
#     alreadyMapped = set()
#         
#     while len(nodeStack) > 0:
#         
#         rtNode = None #Registration tree node
#         mappedSectionNumber = nodeStack.pop()
#         
#         if isinstance(mappedSectionNumber, registrationtree.RegistrationTreeNode):
#             rtNode = mappedSectionNumber
#             mappedSectionNumber = mappedSectionNumber.SectionNumber
#         elif mappedSectionNumber in rt.Nodes:
#             rtNode = rt.Nodes[mappedSectionNumber]
#         else:
#             raise ValueError("Unexpected mappedSectionNumber {0}".format(mappedSectionNumber))
#             continue #Not sure how we could reach this state
#                
#         alreadyMapped.union([mappedSectionNumber])
#         print("Mapping {0} -> {1}".format(str(mappedSectionNumber), controlSectionNumber))
#        
#         # Can loop forever here if a section is mapped twice
#         for mapped in rtNode.Children:
#             StosMapNode.AddMapping(controlSectionNumber, mapped.SectionNumber)
#             
#             if mapped.SectionNumber in rt.Nodes and mapped.SectionNumber not in alreadyMapped:
#                 nodeStack.append(mapped.SectionNumber)
#                 


def __AddRegistrationTreeNodeToStosMapRecursive(stos_map_node: StosMapNode, rt: registrationtree.RegistrationTree,
                                                controlSectionNumber: int, mappedSectionNumber: int | None = None):
    """recursively adds registration tree nodes to the stos map

    This function was exceeding the recursion limit so it was replaced
    """

    if mappedSectionNumber is None:
        mappedSectionNumber = controlSectionNumber
    elif isinstance(mappedSectionNumber, registrationtree.RegistrationTreeNode):
        mappedSectionNumber = mappedSectionNumber.SectionNumber

    print("Adding " + str(mappedSectionNumber))

    rtNode = None
    if mappedSectionNumber in rt.Nodes:
        rtNode = rt.Nodes[mappedSectionNumber]
    else:
        return

    # Can loop forever here if a section is mapped twice*/
    for mapped in rtNode.Children:
        stos_map_node.AddMapping(controlSectionNumber, mapped.SectionNumber)

        if mapped.SectionNumber in rt.Nodes:
            __AddRegistrationTreeNodeToStosMapRecursive(stos_map_node, rt, controlSectionNumber, mapped.SectionNumber)


def TranslateVolumeToZeroOrigin(stos_group_node: StosGroupNode, **kwargs):
    vol = stosgroupvolume.StosGroupVolume.Load(stos_group_node)

    vol.TranslateToZeroOrigin()

    SavedStosGroupNode = vol.Save()

    return SavedStosGroupNode


def _use_chain_consistent_linear(chain_consistent_linear: bool,
                                 blend: _LinearBlendParams) -> bool:
    """Return True when linear blend should use the composed rigid slice-to-slice chain."""
    return bool(chain_consistent_linear and blend.enabled)


def _rigid_chain_for_slice_to_volume_hop(mapped_to_control_stos_path: str,
                                         control_section: int,
                                         center_section: int,
                                         section_to_rigid_map: dict) -> tuple[ITransform | None, ITransform]:
    """Estimate rigid A→center and optional rigid B→C for chain-consistent linear blending."""
    rigid_ab = stosfile.RigidTransformFromStosPath(mapped_to_control_stos_path)
    if control_section == center_section:
        return None, rigid_ab

    rigid_bc = section_to_rigid_map.get((control_section, center_section),
                                        stosfile.IdentityRigidTransform())
    rigid_ac = nornir_imageregistration.transforms.addition.AddTransforms(rigid_bc, rigid_ab)  # type: ignore[arg-type]
    return rigid_bc, rigid_ac


def _unblended_sidecar_path(output_stos_path: str) -> str:
    """Return the sidecar path storing the unblended composed transform for chaining."""
    base, ext = os.path.splitext(output_stos_path)
    return f"{base}.unblended{ext}"


def _compose_slice_to_volume_pair(mapped_to_control_path: str,
                                  control_to_volume_path: str,
                                  *,
                                  enrich_tolerance: float | None,
                                  blend: _LinearBlendParams,
                                  rigid_ac: ITransform | None) -> tuple[stosfile.StosFile, stosfile.StosFile]:
    """Compose mapped→center using an unblended B→C chain, then blend once at the terminal hop.

    ``blend.reblend_iterations`` of None runs a single blend pass.
    """
    unblended = stosfile.AddStosTransforms(mapped_to_control_path,
                                           control_to_volume_path,
                                           EnrichTolerance=enrich_tolerance,
                                           min_blend=None,
                                           travel_limit=None)
    if not blend.enabled:
        return unblended, unblended

    if rigid_ac is None:
        raise ValueError("rigid_ac is required when applying terminal linear blend")

    nonlinear = nornir_imageregistration.transforms.LoadTransform(unblended.Transform)  # type: ignore[arg-type]
    blend_kwargs: dict[str, float | int | None] = {
        'min_blend': blend.min_blend,
        'travel_limit': blend.travel_limit,
        'reblend_iterations': blend.reblend_iterations or 1,
    }
    if blend.reblend_tolerance is not None:
        blend_kwargs['reblend_tolerance'] = blend.reblend_tolerance
    if blend.max_blend is not None:
        blend_kwargs['max_blend'] = blend.max_blend

    blended_transform = nornir_imageregistration.transforms.utils.BlendTransformsIteratively(
        nonlinear,  # type: ignore[arg-type]
        rigid_ac,
        **blend_kwargs)
    blended = copy.deepcopy(unblended)
    blended.Transform = nornir_imageregistration.transforms.TransformToIRToolsString(blended_transform)  # type: ignore[arg-type]
    return unblended, blended


def _remove_stos_output_files(output_path: str) -> None:
    """Remove a composed STOS output and any unblended sidecar."""
    if os.path.exists(output_path):
        os.remove(output_path)
    sidecar = _unblended_sidecar_path(output_path)
    if os.path.exists(sidecar):
        os.remove(sidecar)


def _conventional_stos_filename(
        mapped_section: int | str,
        control_section: int | str,
        control_channel: str | None,
        control_filter: str | None,
        mapped_channel: str | None,
        mapped_filter: str | None) -> str:
    """Build the Grid / SliceToVolume STOS basename from mapping attributes."""
    if None in (control_channel, control_filter, mapped_channel, mapped_filter):
        raise NornirUserException(
            "Cannot build a conventional STOS filename; channel/filter names are missing "
            f"for mapping {mapped_section}->{control_section}.")
    return nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode.GenerateStosFilenameFromParts(
        mapped_section, control_section,
        control_channel, control_filter,
        mapped_channel, mapped_filter)


def _set_slice_to_volume_stos_path(
        output_transform: TransformNode,
        mapped_section: int | str,
        control_section: int | str) -> None:
    """Assign the conventional STOS basename and migrate a short-named file if present."""
    filename = _conventional_stos_filename(
        mapped_section, control_section,
        output_transform.ControlChannelName,
        output_transform.ControlFilterName,
        output_transform.MappedChannelName,
        output_transform.MappedFilterName)
    # Resolve the on-disk path before renaming Path. Swallowing FullPath errors
    # orphans the short-named .stos and its .unblended sidecar under the old name.
    old_full = output_transform.FullPath if output_transform.Path else None
    output_transform.Name = f"{mapped_section}-{control_section}"
    output_transform.Path = filename
    new_full = output_transform.FullPath
    if old_full and old_full != new_full and os.path.exists(old_full):
        os.makedirs(os.path.dirname(new_full), exist_ok=True)
        if not os.path.exists(new_full):
            shutil.move(old_full, new_full)
        else:
            os.remove(old_full)
        old_sidecar = _unblended_sidecar_path(old_full)
        new_sidecar = _unblended_sidecar_path(new_full)
        if os.path.exists(old_sidecar):
            if not os.path.exists(new_sidecar):
                shutil.move(old_sidecar, new_sidecar)
            else:
                os.remove(old_sidecar)


def _stos_nonfinite_user_error(introduced_in: str, files: list[str]) -> NornirUserException:
    """Build the Pyre-facing error used when a STOS transform contains NaN/Inf."""
    listed = "\n".join(f"  - {path}" for path in files if path)
    message = (
        f"NaN/Inf values were introduced in the STOS transform at:\n  {introduced_in}\n\n"
        "Open the listed .stos file(s) in Pyre, correct the registration, save the file, "
        "then re-run this pipeline stage. Do not continue with NaN transforms.\n\n"
        f"Files involved:\n{listed}"
    )
    return NornirUserException(message)


def _raise_if_stos_path_nonfinite(path: str, *, role: str) -> None:
    """Load a STOS file and abort if its transform contains NaN or Inf."""
    stos = stosfile.StosFile.Load(path)
    if stosfile.transform_text_contains_nonfinite(stos.Transform):
        raise _stos_nonfinite_user_error(f"{role}: {path}", [path])


# Matches nan/inf only as standalone numeric tokens. A bare substring test also
# fired on "info", "information" and, worse in a pipeline measured in nanometres,
# on "nanometer"; the trailing and leading classes also keep it from matching a
# path component such as C:\data\inf\0001.stos.
_NONFINITE_TOKEN_RE = re.compile(r'(?<![\w.\\/-])(?:nan|[-+]?inf(?:inity)?)(?![\w.\\/-])',
                                 re.IGNORECASE)


def _message_reports_nonfinite(text: str) -> bool:
    """Whether an error message is reporting a NaN/Inf value rather than merely containing those letters."""
    return _NONFINITE_TOKEN_RE.search(text) is not None


def _gather_volume_space_tiles(mosaic_transform, tasks, *, mosaic_path: str, Logger) -> None:
    """Replace each tile's transform with its composed volume-space result.

    A tile that fails to compose is removed rather than left in place. Its existing
    entry is the mosaic-to-section transform, so keeping it would mix section-space
    and volume-space tiles in a single mosaic that the caller then saves with a fresh
    checksum -- mis-registered output that no later run would rebuild.

    :raises NornirUserException: if any tile failed, so the caller writes nothing.
    """
    failed_tiles: list[str] = []
    attempted = 0

    for task in tasks:
        attempted += 1
        try:
            mosaic_transform.ImageToTransform[task.imagename] = task.wait_return()
        except Exception as e:
            Logger.error("Failed to compose tile %s into volume space: %s" % (task.imagename, e),
                         exc_info=True)
            failed_tiles.append(task.imagename)
            mosaic_transform.ImageToTransform.pop(task.imagename, None)

    if len(failed_tiles) == 0:
        return

    listed = "\n".join(f"  - {name}" for name in sorted(failed_tiles))
    raise NornirUserException(
        f"{len(failed_tiles)} of {attempted} tiles could not be composed into volume space for:\n"
        f"  {mosaic_path}\n\n"
        "Saving the mosaic now would mis-register those tiles and mark the result valid, so it has "
        "not been written. Correct the slice-to-volume registration and re-run this pipeline stage.\n\n"
        f"Tiles involved:\n{listed}")


def _reraise_stos_nonfinite(err: Exception, *, introduced_in: str, files: list[str]) -> None:
    """Re-raise a compose/save failure as a Pyre-facing user error when it is NaN/Inf."""
    if _message_reports_nonfinite(str(err)):
        raise _stos_nonfinite_user_error(introduced_in, files) from err


def _ensure_unblended_sidecar(output_transform,
                              mapped_to_control_path: str,
                              control_to_volume_unblended_path: str,
                              *,
                              enrich_tolerance: float | None) -> str:
    """Create or refresh the unblended sidecar used for downstream chain composition."""
    sidecar_path = _unblended_sidecar_path(output_transform.FullPath)
    if os.path.exists(sidecar_path):
        return sidecar_path

    unblended = stosfile.AddStosTransforms(mapped_to_control_path,
                                           control_to_volume_unblended_path,
                                           EnrichTolerance=enrich_tolerance,
                                           min_blend=None,
                                           travel_limit=None)
    unblended.Save(sidecar_path)
    return sidecar_path


def _as_transform_list(raw: typing.Any) -> list[typing.Any]:
    """Coerce TransformsForMapping results to a list without iterating mocks forever."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return list(raw)
    try:
        return list(raw)
    except TypeError:
        return []


def _slice_to_volume_hop_needs_write(
        mapped_to_control: typing.Any,
        output_transform: typing.Any | None,
        *,
        is_direct_to_center: bool,
        blend: _LinearBlendParams,
        use_chain_linear: bool,
        missing_inputs: typing.Container[str] | None = None) -> bool:
    """Return True when this hop will write a ``.stos`` given current files.

    ``missing_inputs``: input .stos paths not on disk, from _record_edited_input_transforms; None checks the file.
    """
    mapped_path = getattr(mapped_to_control, 'FullPath', None)
    if not mapped_path or _input_transform_missing(str(mapped_path), missing_inputs):
        return False
    if output_transform is None:
        return True
    output_path = getattr(output_transform, 'FullPath', None)
    matched = getattr(output_transform, 'IsInputTransformMatched', None)
    if callable(matched):
        try:
            if not matched(mapped_to_control):
                return True
        except (TypeError, AttributeError):
            return True
    if not output_path or not os.path.exists(str(output_path)):
        return True
    if is_direct_to_center:
        return False
    stored = getattr(output_transform, 'ControlToVolumeTransformChecksum', None)
    if stored is None:
        return True
    if callable(getattr(output_transform, 'IsLinearBlendParamsMatched', None)):
        try:
            if not blend.is_matched(output_transform, use_chain_linear):
                return True
        except TypeError:
            return True
    return False


def _count_slice_to_volume_stos_writes(
        rt: typing.Any,
        input_group: StosGroupNode,
        output_group: StosGroupNode,
        *,
        blend: _LinearBlendParams,
        chain_consistent_linear: bool,
        missing_inputs: typing.Container[str] | None = None) -> int:
    """Count registration-tree hops whose output ``.stos`` is missing or stale.

    ``missing_inputs``: input .stos paths not on disk, from _record_edited_input_transforms; None checks each file.
    """
    use_chain_linear = _use_chain_consistent_linear(chain_consistent_linear, blend)
    total = 0
    getter = getattr(output_group, 'GetSectionMapping', None)
    for section_number in list(getattr(rt, 'RootNodes', []) or []):
        nodes = getattr(rt, 'Nodes', {})
        root_node = nodes[section_number] if section_number in nodes else None
        if root_node is None:
            continue
        generate = getattr(rt, 'GenerateOrderedMappingsToRootNode', None)
        if not callable(generate):
            continue
        try:
            steps = _as_transform_list(generate(root_node))
        except TypeError:
            continue
        for step in steps:
            mapped_node = getattr(step, 'MappedNode', None)
            parent_node = getattr(step, 'ParentNode', None)
            if mapped_node is None or parent_node is None:
                continue
            mapped = mapped_node.SectionNumber
            intermediate = parent_node.SectionNumber
            transforms = _as_transform_list(
                input_group.TransformsForMapping(mapped, intermediate))
            is_direct = intermediate == section_number
            output_mapping = None
            if callable(getter):
                try:
                    output_mapping = getter(mapped)
                except TypeError:
                    output_mapping = None
            finder = getattr(output_mapping, 'FindStosTransform', None) if output_mapping is not None else None
            for mapped_to_control in transforms:
                control_section = (
                    getattr(mapped_to_control, 'ControlSectionNumber', intermediate)
                    if is_direct else section_number)
                output_transform = None
                if callable(finder):
                    try:
                        output_transform = finder(
                            ControlSectionNumber=control_section,
                            ControlChannelName=getattr(mapped_to_control, 'ControlChannelName', None),
                            ControlFilterName=getattr(mapped_to_control, 'ControlFilterName', None),
                            MappedSectionNumber=getattr(
                                mapped_to_control, 'SourceSectionNumber', mapped),
                            MappedChannelName=getattr(mapped_to_control, 'MappedChannelName', None),
                            MappedFilterName=getattr(mapped_to_control, 'MappedFilterName', None),
                        )
                    except TypeError:
                        output_transform = None
                if _slice_to_volume_hop_needs_write(
                        mapped_to_control,
                        output_transform,
                        is_direct_to_center=is_direct,
                        blend=blend,
                        use_chain_linear=use_chain_linear,
                        missing_inputs=missing_inputs):
                    total += 1
    return total


def slice_to_volume_missing_pairs(rt: registrationtree.RegistrationTree,
                                  input_group: StosGroupNode) -> list[tuple[int, int, list[int]]]:
    """StosMap pairs with no transform in ``input_group``, as (mapped, control, sections that depend on the pair).

    The dependent sections are the mapped section and every section registered through it, i.e. what
    SliceToVolume would leave without an updated volume transform.
    """
    missing: list[tuple[int, int, list[int]]] = []
    for root_number in rt.RootNodes:
        for step in rt.GenerateOrderedMappingsToRootNode(rt.Nodes[root_number]):
            mapped = step.MappedNode.SectionNumber  # type: ignore[attr-defined]
            control = step.ParentNode.SectionNumber  # type: ignore[attr-defined]
            if list(input_group.TransformsForMapping(mapped, control)):
                continue
            subtree: list[int] = []
            stack = [step.MappedNode]  # type: ignore[attr-defined]
            while stack:
                node = stack.pop()
                subtree.append(node.SectionNumber)
                stack.extend(node.Children)
            missing.append((mapped, control, sorted(subtree)))
    return missing


def slice_to_volume_detached_roots(rt: registrationtree.RegistrationTree,
                                   center_section: int | None) -> list[tuple[int, list[int]]]:
    """Roots of a StosMap's registration tree other than the center, as (root, sections registered through it).

    Each root is its own volume frame, so more than one root puts the volume in several frames. With no center
    every root is listed. A single root is one frame and returns nothing.
    """
    if len(rt.RootNodes) < 2:
        return []
    detached: list[tuple[int, list[int]]] = []
    for root_number in sorted(rt.RootNodes):
        if root_number == center_section:
            continue
        subtree: list[int] = []
        stack = [rt.RootNodes[root_number]]
        while stack:
            node = stack.pop()
            subtree.append(node.SectionNumber)
            stack.extend(node.Children)
        detached.append((root_number, sorted(subtree)))
    return detached


def _clean_slice_to_volume_outputs_to_old_root(output_group: StosGroupNode,
                                               rt: registrationtree.RegistrationTree) -> bool:
    """Clean slice-to-volume transforms of the map's sections that register to a section other than its root.

    Called after every hop was written. A section of the map has one volume transform, to the root (the center);
    a transform of it to another section was written for an earlier center and is superseded. After -Center 694 ->
    695 those stayed in SliceToVolume16, and the groups scaled and linearized from it, as 23 old files (Docs RC,
    2026-12-07). Sections outside the map are left alone. Clean keeps locked transforms and honours no-delete mode.
    Returns True when a transform was cleaned.
    """
    if len(rt.RootNodes) != 1:
        return False
    root = next(iter(rt.RootNodes))
    cleaned = False
    for transform in list(iter_stos_group_transforms(output_group)):
        if transform.MappedSectionNumber not in rt.Nodes or transform.ControlSectionNumber == root:
            continue
        reason = (f"SliceToVolume: section {transform.MappedSectionNumber} now registers to {root}, cleaning its "
                  f"transform to {transform.ControlSectionNumber}: {transform.FullPath}")
        logging.getLogger(__name__ + '.BuildSliceToVolumeTransforms').info(reason)
        if transform.Clean(reason) is not False:  # False: locked or no-delete, so kept
            _remove_stos_output_files(transform.FullPath)
            cleaned = True
    return cleaned


def detached_roots_message(detached: list[tuple[int, list[int]]], chain_count: int,
                           stos_map_node: StosMapNode) -> str:
    """User-facing summary of StosMap chains that do not reach the center section."""
    center = stos_map_node.CenterSection
    lines = [f"  section {root} has no control in {stos_map_node.Name}; {len(subtree)} section(s) hang off it: "
             f"{subtree}" for root, subtree in detached]
    return (f"SliceToVolume stopped before writing: StosMap '{stos_map_node.Name}' splits into {chain_count} "
            f"unconnected chains, so the volume would be built in several frames"
            + (f" (center section {center})" if center is not None else " (the map has no center section)")
            + ".\n" + "\n".join(lines) +
            f"\nAdd the missing pair for each listed section (register it to a neighbour that reaches "
            f"{center if center is not None else 'the center'}), or remove those sections from the map.")


def missing_pairs_message(missing: list[tuple[int, int, list[int]]], stos_map_node: StosMapNode,
                          input_group: StosGroupNode) -> str:
    """User-facing summary of StosMap pairs that have no transform, with the sections they would leave stale."""
    lines = []
    skipped: set[int] = set()
    for mapped, control, subtree in missing:
        skipped.update(subtree)
        line = f"  {mapped} -> {control}: no transform; {len(subtree)} section(s) depend on it: {subtree}"
        manual = manual_overrides_for_pair(input_group, mapped, control)
        if manual:
            line += (f"\n    Manual override {', '.join(os.path.basename(m) for m in manual)} exists but was never "
                     f"copied to the {input_group.Name} root: the refine's input group lacks {mapped} -> {control}")
        lines.append(line)
    return (f"SliceToVolume stopped before writing: {len(missing)} pair(s) of StosMap '{stos_map_node.Name}' have no "
            f"transform in {input_group.Name} ({input_group.FullPath}); {len(skipped)} section(s) would get no "
            f"updated volume transform.\n" + "\n".join(lines) +
            "\nRegister each pair into the earlier groups (e.g. StosBrutePair, then the refine stages) so it "
            "reaches this group, or remove the pair from the StosMap if the section must be left out.")


def BuildSliceToVolumeTransforms(stos_map_node: nornir_buildmanager.volumemanager.StosMapNode,
                                 stos_group_node: nornir_buildmanager.volumemanager.StosGroupNode,
                                 OutputMap: str,
                                 OutputGroupName: str,
                                 Downsample, Enrich: bool,
                                 Tolerance: float | None,
                                 linear_blend_factor: float | None = None,
                                 min_blend: float | None = None,
                                 travel_limit: float | None = None,
                                 max_blend: float | None = None,
                                 reblend_iterations: int | None = None,
                                 reblend_tolerance: float | None = None,
                                 chain_consistent_linear: bool = True,
                                 NoLinearBlend: bool = False,
                                 **kwargs):
    """Build a slice-to-volume transform for each section referenced in the StosMap

    :param stos_map_node:
    :param stos_group_node:
    :param OutputGroupName:
    :param Downsample:
    :param str OutputMap: Name of the StosMap to create, defaults to StosGroupNode name if None
    :param bool Enrich: True if additional control points should be added if the transformed centroids of delaunay triangles are too far from expected position
    :param float Tolerance: The maximum distance the transformed and actual centroids can be before an additional control point is added at the centroid
    :param bool NoLinearBlend: When True, compose the transform chain without per-section linear blend.
    """

    min_blend, travel_limit, max_blend = _resolve_slice_to_volume_blend_params(
        NoLinearBlend,
        min_blend,
        travel_limit,
        max_blend,
        linear_blend_factor,
    )

    block_node = stos_group_node.Parent
    InputStosGroupNode = stos_group_node

    # A map saved with an unknown center (1.7.36, -Center 700 on sections 690-698) was built toward section 698 with
    # exit 0; the detached-roots check below passes a single root whatever the center (Docs RC, 2026-12-07).
    require_existing_center_section(block_node, stos_map_node.CenterSection,  # type: ignore[arg-type]
                                    f"StosMap {stos_map_node.Name}'s center")

    if not OutputMap:
        OutputMap = OutputGroupName

    OutputGroupFullname = '%s%d' % (OutputGroupName, Downsample)

    if not Enrich:
        Tolerance = None
    else:
        # Scale the tolerance for the downsample level
        Tolerance /= float(Downsample)  # type: ignore[operator]

    if travel_limit is not None:
        travel_limit = travel_limit / float(Downsample)

    rt = __StosMapToRegistrationTree(stos_map_node)

    # An empty map returned here with exit 0 and left the previous output map, transforms and VikingXML in place,
    # still listing removed pairs (Docs RC, 2026-12-06).
    if len(rt.RootNodes) == 0:
        message = (f"SliceToVolume stopped before writing: StosMap '{stos_map_node.Name}' has no section pairs, "
                   f"so no section can be registered to the volume. Add the pairs (e.g. AlignSections) or pass "
                   f"-InputMap naming a map that has them.")
        logging.getLogger(__name__ + '.BuildSliceToVolumeTransforms').error(message)
        prettyoutput.LogErr(message)
        raise NornirUserException(message)

    # A pair removed from the middle of the chain left a second root, and the sections below it were registered to
    # it instead of the center: the volume ended up in two frames with exit 0 (Docs RC, 2026-12-06).
    detached = slice_to_volume_detached_roots(rt, stos_map_node.CenterSection)
    if detached:
        message = detached_roots_message(detached, len(rt.RootNodes), stos_map_node)
        logging.getLogger(__name__ + '.BuildSliceToVolumeTransforms').error(message)
        prettyoutput.LogErr(message)
        raise NornirUserException(message)

    # Stop before writing anything when a StosMap pair has no transform: every section registered through it
    # would silently keep a stale volume transform or get none (RC1 2026-12-01: 185 of 343 updated, exit 0).
    missing = slice_to_volume_missing_pairs(rt, InputStosGroupNode)
    if missing:
        message = missing_pairs_message(missing, stos_map_node, InputStosGroupNode)
        logging.getLogger(__name__ + '.BuildSliceToVolumeTransforms').error(message)
        prettyoutput.LogErr(message)
        raise NornirUserException(message)

    input_changed, missing_inputs = _record_edited_input_transforms("SliceToVolume", InputStosGroupNode)
    if input_changed:
        (yield InputStosGroupNode)

    (AddedGroupNode, OutputGroupNode) = block_node.GetOrCreateStosGroup(OutputGroupFullname,  # type: ignore[union-attr]
                                                                        InputStosGroupNode.Downsample)
    # One save per transform rewrote this group's VolumeData.xml (and its SQLite shadow)
    # every time; on srv that was the whole of LinearizeVolume (2026-11-02). Save on the
    # checkpoint instead; the pipeline flushes when the block Iterate ends.
    save_throttle.throttle_saves(OutputGroupNode)
    if AddedGroupNode:
        (yield block_node)

    # build the stos map again if it exists
    block_node.RemoveStosMap(map_name=OutputMap)  # type: ignore[union-attr]

    OutputStosMap = __RegistrationTreeToSliceToVolumeMap(rt, OutputMap)
    (AddedStosMap, OutputStosMap) = block_node.UpdateOrAddChildByAttrib(OutputStosMap)  # type: ignore[union-attr]
    OutputStosMap.CenterSection = stos_map_node.CenterSection

    if AddedStosMap:
        (yield block_node)

    total_stv = _count_slice_to_volume_stos_writes(
        rt,
        InputStosGroupNode,
        OutputGroupNode,
        blend=_LinearBlendParams(min_blend, travel_limit, reblend_iterations,
                                 reblend_tolerance, max_blend),
        chain_consistent_linear=chain_consistent_linear,
        missing_inputs=missing_inputs,
    )

    completed_stv = [0]
    stv_track_id = "slice_to_volume:stos"
    stv_label = f"SliceToVolume → {OutputGroupFullname}"

    def _stv_progress() -> None:
        completed_stv[0] += 1
        total = max(total_stv, completed_stv[0])
        report_stos_work_progress(stv_track_id, completed_stv[0], total, stv_label, depth=0)

    if total_stv:
        report_stos_work_progress(stv_track_id, 0, total_stv, stv_label, depth=0)

    hop_errors: list[str] = []
    for sectionNumber in rt.RootNodes:
        Node = rt.Nodes[sectionNumber]
        yield from SliceToVolumeFromRegistrationTreeNode(
            rt, Node, InputGroupNode=InputStosGroupNode,
            OutputGroupNode=OutputGroupNode, EnrichTolerance=Tolerance,
            ControlToVolumeTransform=None,
            min_blend=min_blend,
            max_blend=max_blend,
            travel_limit=travel_limit,
            reblend_iterations=reblend_iterations,
            reblend_tolerance=reblend_tolerance,
            chain_consistent_linear=chain_consistent_linear,
            progress_callback=_stv_progress,
            errors=hop_errors,
            missing_inputs=missing_inputs)

    if hop_errors:
        shown = "\n  ".join(hop_errors[:20])
        more = f"\n  ... and {len(hop_errors) - 20} more" if len(hop_errors) > 20 else ""
        message = (f"SliceToVolume {OutputGroupFullname}: {len(hop_errors)} transform(s) could not be written; those "
                   f"sections keep stale or no volume transforms:\n  {shown}{more}")
        logging.getLogger(__name__ + '.BuildSliceToVolumeTransforms').error(message)
        raise NornirUserException(message)

    if _clean_slice_to_volume_outputs_to_old_root(OutputGroupNode, rt):
        (yield OutputGroupNode)

    # TranslateVolumeToZeroOrigin(OutputGroupNode)
    # Do not use TranslateVolumeToZeroOrigin here because the center of the volume image does not get shifted with the rest of the sections. That is a problem.  We should probably create an identity transform for the root nodes in
    # the registration tree


def SliceToVolumeFromRegistrationTreeNode(rt: registrationtree.RegistrationTree,
                                          rootNode: registrationtree.RegistrationTreeNode,
                                          InputGroupNode: StosGroupNode, OutputGroupNode: StosGroupNode,
                                          EnrichTolerance: float | None = None,
                                          ControlToVolumeTransform=None,
                                          linear_blend_factor: float | None = None,
                                          min_blend: float | None = None,
                                          max_blend: float | None = None,
                                          travel_limit: float | None = None,
                                          reblend_iterations: int | None = None,
                                          reblend_tolerance: float | None = None,
                                          chain_consistent_linear: bool = True,
                                          progress_callback: typing.Callable[[], None] | None = None,
                                          errors: list[str] | None = None,
                                          missing_inputs: typing.Container[str] | None = None):
    """Write the slice-to-volume transform of every section under ``rootNode``.

    Each hop that cannot be written is logged as an error and appended to ``errors``; the caller raises once the
    other hops are done, so the stage exits non-zero instead of leaving a partly updated volume unnoticed.
    ``missing_inputs``: input .stos paths not on disk, from _record_edited_input_transforms; None checks each file.
    """
    Logger = logging.getLogger(__name__ + '.SliceToVolumeFromRegistrationTreeNode')

    def _fail(message: str) -> None:
        Logger.error(message)
        prettyoutput.LogErr(message)
        if errors is not None:
            errors.append(message.strip())


    blend = _LinearBlendParams(_resolve_min_blend(min_blend, linear_blend_factor),
                               travel_limit, reblend_iterations, reblend_tolerance, max_blend)

    SectionToRootTransformMap = {}
    SectionToRigidTransformMap = {}
    use_linear_blend = blend.enabled
    SectionToUnblendedPathMap: dict[tuple[int, int], str] = {} if use_linear_blend else None
    use_chain_linear = _use_chain_consistent_linear(chain_consistent_linear, blend)
    for step in rt.GenerateOrderedMappingsToRootNode(rootNode):
        MappedSectionNode = step.MappedNode  # type: ignore[attr-defined]
        IntermediateControlSection = step.ParentNode.SectionNumber  # type: ignore[attr-defined]

        mappedSectionNumber = MappedSectionNode.SectionNumber

        logStr = f"{mappedSectionNumber:d} -> {IntermediateControlSection:d} -> {rootNode.SectionNumber:d}"
        verboseStr = f"Mapping {mappedSectionNumber:d} -> {IntermediateControlSection:d} -> {rootNode.SectionNumber:d} to {mappedSectionNumber:d} -> {rootNode.SectionNumber:d}"
        # Logger.info(logStr)
        prettyoutput.Log(verboseStr)

        MappedToControlTransforms = list(
            InputGroupNode.TransformsForMapping(mappedSectionNumber, IntermediateControlSection))

        if MappedToControlTransforms is None or len(MappedToControlTransforms) == 0:
            _fail(f"{mappedSectionNumber} -> {IntermediateControlSection} mapping does not have a .stos transform at "
                  f"{InputGroupNode.FullPath}")
            continue

        # If we managed to locate an input .stos transform create the mapping
        (MappingAdded, OutputSectionMappingsNode) = OutputGroupNode.GetOrCreateSectionMapping(mappedSectionNumber)
        if MappingAdded:
            (yield OutputGroupNode)

        # In theory each iteration of this loop could be run in a seperate thread.  Useful when center is in center of volume.
        for MappedToControlTransform in MappedToControlTransforms:

            ControlSectionNumber = None
            ControlChannelName = None
            ControlFilterName = None

            ControlToVolumeTransform = None
            ControlToVolumeTransformKey = (IntermediateControlSection, rootNode.SectionNumber)
            if ControlToVolumeTransformKey in SectionToRootTransformMap:
                # prettyoutput.Log("Looking for {0}: FOUND".format(str(ControlToVolumeTransformKey)))
                ControlToVolumeTransform = SectionToRootTransformMap[ControlToVolumeTransformKey]
            elif ControlToVolumeTransformKey[0] != ControlToVolumeTransformKey[1]:
                # Skip before the output node exists: falling through added a copy of the input node (named for
                # the slice pair, no .stos on disk) to the output group (RC1 SliceToVolume16, 2026-12-01).
                _fail(f"{logStr}: Could not find {ControlToVolumeTransformKey[0]} -> {ControlToVolumeTransformKey[1]} "
                      ".stos transform (an earlier hop failed)")
                continue

            # Check the inputs before finding or creating the output node, so a skipped hop adds nothing.
            if _input_transform_missing(MappedToControlTransform.FullPath, missing_inputs):
                errorStr = (
                    f" {logStr}: Missing input mapped→control .stos, removing stale node: "
                    f"{MappedToControlTransform.FullPath}")
                _fail(errorStr)
                try:
                    MappedToControlTransform.Clean(errorStr)
                except Exception as clean_err:
                    Logger.warning("Could not clean missing transform node: %s", clean_err)
                continue

            if ControlToVolumeTransform is not None and not os.path.exists(ControlToVolumeTransform.FullPath):
                _fail(f" {logStr}: Missing control→volume .stos, skipping: {ControlToVolumeTransform.FullPath}")
                continue

            if ControlToVolumeTransform is None:
                ControlSectionNumber = MappedToControlTransform.ControlSectionNumber
                ControlChannelName = MappedToControlTransform.ControlChannelName
                ControlFilterName = MappedToControlTransform.ControlFilterName
            else:
                ControlSectionNumber = ControlToVolumeTransform.ControlSectionNumber
                ControlChannelName = ControlToVolumeTransform.ControlChannelName
                ControlFilterName = ControlToVolumeTransform.ControlFilterName

            OutputTransform = OutputSectionMappingsNode.FindStosTransform(ControlSectionNumber=ControlSectionNumber,  # type: ignore[arg-type]
                                                                          ControlChannelName=ControlChannelName,
                                                                          ControlFilterName=ControlFilterName,
                                                                          MappedSectionNumber=MappedToControlTransform.SourceSectionNumber,  # type: ignore[arg-type]
                                                                          MappedChannelName=MappedToControlTransform.MappedChannelName,
                                                                          MappedFilterName=MappedToControlTransform.MappedFilterName)

            if OutputTransform is None:
                OutputTransform = nornir_buildmanager.volumemanager.TransformNode(
                    attrib=MappedToControlTransform.attrib)
                OutputTransform.SetTransform(MappedToControlTransform)
                OutputTransformAdded = OutputSectionMappingsNode.AddOrUpdateTransform(OutputTransform)
                _set_slice_to_volume_stos_path(
                    OutputTransform, mappedSectionNumber, IntermediateControlSection)

                # Remove any residual transform file just in case
                _remove_stos_output_files(OutputTransform.FullPath)

            input_matched = OutputTransform.IsInputTransformMatched(MappedToControlTransform)
            if not input_matched:
                Logger.info(" %s: Outdated transform %s" % (logStr, OutputTransform.Path))

            # ControlToVolumeTransform can be none if:
            # 1) There was an error generating an earlier slice to volume transform,
            # 2) The .stos transform maps directly to the center without an intermediate.  In which case we need to skip all further steps 
            if ControlToVolumeTransform is None:

                # Handle the case of a transform that is mapped directly to the origin.  
                if ControlToVolumeTransformKey[0] == ControlToVolumeTransformKey[1]:
                    # This maps directly to the origin, add it to the output stos group
                    # Files.RemoveOutdatedFile(MappedToControlTransform.FullPath, OutputTransform.FullPath )

                    # The copy was only made when missing, so a changed input never replaced it.
                    if not input_matched and os.path.exists(OutputTransform.FullPath):
                        if OutputTransform.Locked:
                            Logger.info(" %s: input changed but output is locked, keeping %s",
                                        logStr, OutputTransform.Path)
                        else:
                            _remove_stos_output_files(OutputTransform.FullPath)

                    if not os.path.exists(OutputTransform.FullPath):
                        try:
                            _raise_if_stos_path_nonfinite(
                                MappedToControlTransform.FullPath, role="mapped→volume center")
                            Logger.info(
                                " %s: Copy mapped to volume center stos transform %s" % (logStr, OutputTransform.Path))
                            shutil.copy(MappedToControlTransform.FullPath, OutputTransform.FullPath)
                            OutputTransform.ResetChecksum()
                            # OutputTransform.Checksum = MappedToControlTransform.Checksum
                            OutputTransform.SetTransform(MappedToControlTransform)
                        except FileNotFoundError as e:
                            errorStr = " %s: Unable to copy mapped to volume center stos transform %s:\n%s" % (
                                logStr, OutputTransform.Path, str(e))
                            _fail(errorStr)
                            # No .stos was written: drop the node so the output group holds no entry without a file.
                            OutputTransform.Clean(errorStr)
                            continue

                        if progress_callback is not None:
                            progress_callback()
                        (yield OutputSectionMappingsNode)
                else:
                    # If we can't generate a transform we continue.  This allows other mapping to the center of the volume to still generate
                    continue

            else:
                OutputTransform.ControlSectionNumber = ControlToVolumeTransform.ControlSectionNumber
                OutputTransform.ControlChannelName = ControlToVolumeTransform.ControlChannelName
                OutputTransform.ControlFilterName = ControlToVolumeTransform.ControlFilterName
                _set_slice_to_volume_stos_path(
                    OutputTransform, mappedSectionNumber,
                    ControlToVolumeTransform.ControlSectionNumber)

                needs_rebuild = not os.path.exists(OutputTransform.FullPath)
                if not OutputTransform.IsInputTransformMatched(MappedToControlTransform):
                    needs_rebuild = True
                if hasattr(OutputTransform, "ControlToVolumeTransformChecksum"):
                    if OutputTransform.ControlToVolumeTransformChecksum != ControlToVolumeTransform.Checksum:
                        Logger.info(" %s: ControlToVolumeTransformChecksum mismatch" % logStr)
                        needs_rebuild = True
                else:
                    needs_rebuild = True

                if (os.path.exists(OutputTransform.FullPath)
                        and not blend.is_matched(OutputTransform, use_chain_linear)):
                    Logger.info(" %s: Linear blend parameters changed %s" % (logStr, OutputTransform.Path))
                    needs_rebuild = True

                if needs_rebuild and OutputTransform.Locked and os.path.exists(OutputTransform.FullPath):
                    Logger.info(" %s: inputs changed but output is locked, keeping %s", logStr, OutputTransform.Path)
                    needs_rebuild = False

                control_to_volume_unblended_path = (
                    SectionToUnblendedPathMap.get(ControlToVolumeTransformKey, ControlToVolumeTransform.FullPath)
                    if SectionToUnblendedPathMap is not None
                    else ControlToVolumeTransform.FullPath)

                if needs_rebuild:
                    compose_succeeded = False
                    for compose_attempt in (1, 2):
                        try:
                            prettyoutput.Log("\tCalculating new .stos")
                            _raise_if_stos_path_nonfinite(
                                MappedToControlTransform.FullPath, role="mapped→control")
                            _raise_if_stos_path_nonfinite(
                                control_to_volume_unblended_path, role="control→volume")
                            rigid_ac = None
                            if use_chain_linear or use_linear_blend:
                                _, rigid_ac = _rigid_chain_for_slice_to_volume_hop(
                                    MappedToControlTransform.FullPath,
                                    IntermediateControlSection,
                                    rootNode.SectionNumber,
                                    SectionToRigidTransformMap)
                            unblended_stos, final_stos = _compose_slice_to_volume_pair(
                                MappedToControlTransform.FullPath,
                                control_to_volume_unblended_path,
                                enrich_tolerance=EnrichTolerance,
                                blend=blend,
                                rigid_ac=rigid_ac)
                            tmp_output_path = OutputTransform.FullPath + '.tmp'
                            final_stos.Save(tmp_output_path)
                            os.replace(tmp_output_path, OutputTransform.FullPath)
                            if use_linear_blend:
                                unblended_stos.Save(_unblended_sidecar_path(OutputTransform.FullPath))
                            else:
                                sidecar_path = _unblended_sidecar_path(OutputTransform.FullPath)
                                if os.path.exists(sidecar_path):
                                    os.remove(sidecar_path)

                            OutputTransform.ControlToVolumeTransformChecksum = ControlToVolumeTransform.Checksum
                            blend.stamp(OutputTransform, use_chain_linear)
                            OutputTransform.ResetChecksum()
                            OutputTransform.SetTransform(MappedToControlTransform)
                            compose_succeeded = True
                            break
                        except (ValueError, FileNotFoundError, OSError) as e:
                            prettyoutput.LogErr(str(e))
                            Logger.error(str(e))
                            tmp_output_path = OutputTransform.FullPath + '.tmp'
                            if os.path.exists(tmp_output_path):
                                try:
                                    os.remove(tmp_output_path)
                                except OSError:
                                    pass
                            _remove_stos_output_files(OutputTransform.FullPath)
                            if compose_attempt == 1:
                                Logger.warning(
                                    " %s: compose failed; deleted output and retrying once",
                                    logStr)
                                continue
                            OutputTransform.Clean()
                            raise NornirUserException(
                                f"{logStr}: slice-to-volume compose failed after retry. {e}"
                            ) from e

                    if not compose_succeeded:
                        continue

                    if progress_callback is not None:
                        progress_callback()
                    (yield OutputSectionMappingsNode)
                else:
                    Logger.info(" %s: is still valid" % logStr)
                    if not use_linear_blend:
                        sidecar_path = _unblended_sidecar_path(OutputTransform.FullPath)
                        if os.path.exists(sidecar_path):
                            os.remove(sidecar_path)

            newTransformKey = (OutputTransform.MappedSectionNumber, ControlToVolumeTransformKey[1])
            SectionToRootTransformMap[newTransformKey] = OutputTransform
            if SectionToUnblendedPathMap is not None:
                if ControlToVolumeTransform is None:
                    SectionToUnblendedPathMap[newTransformKey] = OutputTransform.FullPath
                else:
                    sidecar_path = _unblended_sidecar_path(OutputTransform.FullPath)
                    if os.path.exists(sidecar_path):
                        SectionToUnblendedPathMap[newTransformKey] = sidecar_path
                    else:
                        SectionToUnblendedPathMap[newTransformKey] = _ensure_unblended_sidecar(
                            OutputTransform,
                            MappedToControlTransform.FullPath,
                            control_to_volume_unblended_path,
                            enrich_tolerance=EnrichTolerance)
            if use_chain_linear:
                try:
                    _, rigid_ac = _rigid_chain_for_slice_to_volume_hop(
                        MappedToControlTransform.FullPath,
                        IntermediateControlSection,
                        rootNode.SectionNumber,
                        SectionToRigidTransformMap)
                    SectionToRigidTransformMap[newTransformKey] = rigid_ac
                except (ValueError, FileNotFoundError, OSError) as rigid_err:
                    Logger.warning("Could not update rigid chain cache for %s: %s", logStr, rigid_err)
            # print("Added key {0}".format(newTransformKey))


#                 for retval in SliceToVolumeFromRegistrationTreeNode(rt,
#                                                                     mappedNode,
#                                                                     InputGroupNode,
#                                                                     OutputGroupNode, 
#                                                                     EnrichTolerance=EnrichTolerance, 
#                                                                     ControlToVolumeTransform=OutputTransform):
#                     yield retval


def SliceToVolumeFromRegistrationTreeNodeRecursive(rt, Node, InputGroupNode, OutputGroupNode, EnrichTolerance,
                                                   ControlToVolumeTransform=None):
    ControlSection = Node.SectionNumber

    Logger = logging.getLogger(__name__ + '.SliceToVolumeFromRegistrationTreeNode')

    for MappedSectionNode in Node.Children:
        mappedSectionNumber = MappedSectionNode.SectionNumber
        mappedNode = rt.Nodes[mappedSectionNumber]

        logStr = "%s <- %s" % (str(ControlSection), str(mappedSectionNumber))

        (MappingAdded, OutputSectionMappingsNode) = OutputGroupNode.GetOrCreateSectionMapping(mappedSectionNumber)
        if MappingAdded:
            yield OutputGroupNode

        MappedToControlTransforms = InputGroupNode.TransformsForMapping(mappedSectionNumber, ControlSection)

        if MappedToControlTransforms is None or len(MappedToControlTransforms) == 0:
            Logger.error(" %s : No transform found:" % logStr)
            continue

        # In theory each iteration of this loop could be run in a seperate thread.  Useful when center is in center of volume.
        for MappedToControlTransform in MappedToControlTransforms:

            ControlSectionNumber = None
            ControlChannelName = None
            ControlFilterName = None

            if ControlToVolumeTransform is None:
                ControlSectionNumber = MappedToControlTransform.TargetSectionNumber
                ControlChannelName = MappedToControlTransform.ControlChannelName
                ControlFilterName = MappedToControlTransform.ControlFilterName
            else:
                ControlSectionNumber = ControlToVolumeTransform.TargetSectionNumber
                ControlChannelName = ControlToVolumeTransform.ControlChannelName
                ControlFilterName = ControlToVolumeTransform.ControlFilterName

            OutputTransform = OutputSectionMappingsNode.FindStosTransform(ControlSectionNumber=ControlSectionNumber,
                                                                          ControlChannelName=ControlChannelName,
                                                                          ControlFilterName=ControlFilterName,
                                                                          MappedSectionNumber=MappedToControlTransform.SourceSectionNumber,
                                                                          MappedChannelName=MappedToControlTransform.MappedChannelName,
                                                                          MappedFilterName=MappedToControlTransform.MappedFilterName)

            if OutputTransform is None:
                OutputTransform = nornir_buildmanager.volumemanager.transformnode.TransformNode(
                    attrib=MappedToControlTransform.attrib)
                OutputTransform.SetTransform(MappedToControlTransform)
                OutputTransformAdded = OutputSectionMappingsNode.AddOrUpdateTransform(OutputTransform)
                _set_slice_to_volume_stos_path(OutputTransform, mappedSectionNumber, ControlSection)

                # Remove any residual transform file just in case
                if os.path.exists(OutputTransform.FullPath):
                    os.remove(OutputTransform.FullPath)

            if not OutputTransform.IsInputTransformMatched(MappedToControlTransform):
                Logger.info(" %s: Removed outdated transform %s" % (logStr, OutputTransform.Path))
                if os.path.exists(OutputTransform.FullPath):
                    os.remove(OutputTransform.FullPath)

            if not os.path.exists(MappedToControlTransform.FullPath):
                errorStr = (
                    f" {logStr}: Missing input mapped→control .stos, removing stale node: "
                    f"{MappedToControlTransform.FullPath}")
                Logger.error(errorStr)
                prettyoutput.LogErr(errorStr)
                try:
                    MappedToControlTransform.Clean(errorStr)
                except Exception as clean_err:
                    Logger.warning("Could not clean missing transform node: %s", clean_err)
                continue

            if ControlToVolumeTransform is None:
                # This maps directly to the origin, add it to the output stos group
                # Files.RemoveOutdatedFile(MappedToControlTransform.FullPath, OutputTransform.FullPath )

                if not os.path.exists(OutputTransform.FullPath):
                    try:
                        _raise_if_stos_path_nonfinite(
                            MappedToControlTransform.FullPath, role="mapped→volume center")
                        Logger.info(
                            " %s: Copy mapped to volume center stos transform %s" % (logStr, OutputTransform.Path))
                        shutil.copy(MappedToControlTransform.FullPath, OutputTransform.FullPath)
                        OutputTransform.ResetChecksum()
                        # OutputTransform.Checksum = MappedToControlTransform.Checksum
                        OutputTransform.SetTransform(MappedToControlTransform)
                    except FileNotFoundError as e:
                        errorStr = " %s: Unable to copy mapped to volume center stos transform %s:\n%s" % (
                            logStr, OutputTransform.Path, str(e))
                        Logger.error(errorStr)
                        prettyoutput.LogErr(errorStr)
                        continue

                    yield OutputSectionMappingsNode

            else:
                if not os.path.exists(ControlToVolumeTransform.FullPath):
                    errorStr = (
                        f" {logStr}: Missing control→volume .stos, skipping: "
                        f"{ControlToVolumeTransform.FullPath}")
                    Logger.error(errorStr)
                    prettyoutput.LogErr(errorStr)
                    continue

                OutputTransform.ControlSectionNumber = ControlToVolumeTransform.TargetSectionNumber
                OutputTransform.ControlChannelName = ControlToVolumeTransform.ControlChannelName
                OutputTransform.ControlFilterName = ControlToVolumeTransform.ControlFilterName
                _set_slice_to_volume_stos_path(
                    OutputTransform, mappedSectionNumber,
                    ControlToVolumeTransform.TargetSectionNumber)

                if hasattr(OutputTransform, "ControlToVolumeTransformChecksum"):
                    if not OutputTransform.ControlToVolumeTransformChecksum == ControlToVolumeTransform.Checksum:
                        Logger.info(" %s: ControlToVolumeTransformChecksum mismatch, removing" % logStr)
                        if os.path.exists(OutputTransform.FullPath):
                            os.remove(OutputTransform.FullPath)
                elif os.path.exists(OutputTransform.FullPath):
                    os.remove(OutputTransform.FullPath)

                if not os.path.exists(OutputTransform.FullPath):
                    try:
                        Logger.info(" %s: Adding transforms" % logStr)
                        prettyoutput.Log(logStr)
                        _raise_if_stos_path_nonfinite(
                            MappedToControlTransform.FullPath, role="mapped→control")
                        _raise_if_stos_path_nonfinite(
                            ControlToVolumeTransform.FullPath, role="control→volume")
                        MToVStos = stosfile.AddStosTransforms(MappedToControlTransform.FullPath,
                                                              ControlToVolumeTransform.FullPath,
                                                              EnrichTolerance=EnrichTolerance)
                        MToVStos.Save(OutputTransform.FullPath)

                        OutputTransform.ControlToVolumeTransformChecksum = ControlToVolumeTransform.Checksum
                        OutputTransform.ResetChecksum()
                        OutputTransform.SetTransform(MappedToControlTransform)
                        # OutputTransform.Checksum = stosfile.StosFile.LoadChecksum(OutputTransform.FullPath)
                    except (ValueError, FileNotFoundError, OSError) as e:
                        _reraise_stos_nonfinite(
                            e,
                            introduced_in=OutputTransform.FullPath,
                            files=[
                                MappedToControlTransform.FullPath,
                                ControlToVolumeTransform.FullPath,
                                OutputTransform.FullPath,
                            ])
                        # Invalid or missing input transform. Skip it
                        prettyoutput.LogErr(str(e))
                        Logger.error(str(e))
                        OutputTransform.Clean()
                        OutputTransform = None
                        continue
                    yield OutputSectionMappingsNode
                else:
                    Logger.info(" %s: is still valid" % logStr)

            for retval in SliceToVolumeFromRegistrationTreeNodeRecursive(rt, mappedNode, InputGroupNode,
                                                                         OutputGroupNode,
                                                                         EnrichTolerance=EnrichTolerance,
                                                                         ControlToVolumeTransform=OutputTransform):
                yield retval


def RegistrationTreeFromStosMapNode(stos_map_node) -> registrationtree.RegistrationTree:
    rt = registrationtree.RegistrationTree()

    for mappingNode in stos_map_node.findall('Mapping'):
        for mappedSection in mappingNode.Mapped:
            rt.AddPair(mappingNode.Control, mappedSection)

    return rt


def __MappedFilterForTransform(transform_node):
    """Mapped = Source section"""
    return __GetFilterAndMaskFilter(transform_node,
                                    transform_node.MappedSectionNumber,
                                    transform_node.MappedChannelName,
                                    transform_node.MappedFilterName)


def __ControlFilterForTransform(transform_node):
    """Control = Target section"""
    return __GetFilterAndMaskFilter(transform_node,
                                    transform_node.ControlSectionNumber,
                                    transform_node.ControlChannelName,
                                    transform_node.ControlFilterName)


def __GetFilter(transform_node, section, channel, filter_name):
    block_node = transform_node.FindParent(ParentTag='Block')
    if block_node is None:
        return None
    sectionNode = block_node.GetSection(section)
    if sectionNode is None:
        return None
    channelNode = sectionNode.GetChannel(channel)
    if channelNode is None:
        return None

    filterNode = channelNode.GetFilter(filter_name)
    return filterNode


def __GetFilterAndMaskFilter(transform_node, section, channel, filter_name):
    block_node = transform_node.FindParent(ParentTag='Block')
    if block_node is None:
        return None

    sectionNode = block_node.GetSection(section)
    if sectionNode is None:
        return None, None

    channelNode = sectionNode.GetChannel(channel)
    if channelNode is None:
        return None, None

    filterNode = channelNode.GetFilter(filter_name)
    if filterNode is None:
        return None, None

    mask_filterNode = filterNode.GetMaskFilter()
    return filterNode, mask_filterNode


def __GetFirstMatchingFilter(block_node, section_number, channel_name, filter_pattern) -> FilterNode | None:
    """Return the first filter in the section matching the pattern, or None if no filter exists"""
    section_node = block_node.GetSection(section_number)

    if section_node is None:
        Logger = logging.getLogger(__name__ + '.__GetFirstMatchingFilter')
        Logger.warning("Section %s is missing" % section_number)
        return None

    channel_node = section_node.GetChannel(channel_name)
    if channel_node is None:
        Logger = logging.getLogger(__name__ + '.__GetFirstMatchingFilter')
        Logger.warning("Channel %s.%s is missing, skipping grid refinement" % (section_number, channel_name))
        return None

    # Missing filters are skipped via SearchCollection + next(..., None) below.
    # Broader "skip transforms whose filters were deleted" belongs in a dedicated
    # transform-audit helper, not inlined here.
    filter_matches = nornir_buildmanager.volumemanager.SearchCollection(channel_node.Filters,
                                                                        'Name', filter_pattern,
                                                                        CaseSensitive=True)  # type: ignore[assignment]  # type: Generator[FilterNode, None, None]

    result = next(filter_matches, None)

    if result is None:
        Logger = logging.getLogger(__name__ + '.__GetFirstMatchingFilter')
        Logger.warning("No %s.%s filters match pattern %s" % (section_number, channel_node, filter_pattern))
        return None

    return result  # type: ignore[return-value]


# def __MatchMappedFiltersForTransform(InputTransformNode, channelPattern=None, filterPattern=None):
#
#     if(filterPattern is None):
#         filterPattern = InputTransformNode.MappedFilterName
#
#     if(channelPattern is None):
#         channelPattern = InputTransformNode.MappedChannelName
#
#     sectionNumber = InputTransformNode.MappedSectionNumber
#     BlockNode = InputTransformNode.FindParent(ParentTag='Block')
#     sectionNode = BlockNode.GetSection(sectionNumber)
#     return sectionNode.MatchChannelFilterPattern(channelPattern, filterPattern)
#
#
# def __MatchControlFiltersForTransform(InputTransformNode, channelPattern=None, filterPattern=None):
#
#     if(filterPattern is None):
#         filterPattern = InputTransformNode.ControlFilterName
#
#     if(channelPattern is None):
#         channelPattern = InputTransformNode.ControlChannelName
#
#     sectionNumber = InputTransformNode.ControlSectionNumber
#     BlockNode = InputTransformNode.FindParent(ParentTag='Block')
#     sectionNode = BlockNode.GetSection(sectionNumber)
#     return sectionNode.MatchChannelFilterPattern(channelPattern, filterPattern)


def _raise_if_stos_group_failures(stage: str, output_group: StosGroupNode, failures: list[str]) -> None:
    """Raise NornirUserException listing the transforms a StosGroup stage skipped (none: return)."""
    if not failures:
        return
    shown = "\n  ".join(failures[:20])
    more = f"\n  ... and {len(failures) - 20} more" if len(failures) > 20 else ""
    message = (f"{stage} {output_group.Name}: {len(failures)} transform(s) could not be written; those sections "
               f"keep stale or no transforms in {output_group.Name}:\n  {shown}{more}")
    logging.getLogger(__name__ + '.' + stage).error(message)
    prettyoutput.LogErr(message)
    raise NornirUserException(message)


def _clean_input_transform_missing_on_disk(stage: str, input_transform_node: TransformNode,
                                           missing_inputs: typing.Container[str] | None = None) -> bool:
    """Clean ``input_transform_node`` from its group when its .stos is not on disk; return True if it is missing.

    A Transform node without its file describes nothing, so it is invalid metadata rather than a section the stage
    failed to write. TransformNode.IsValid does not catch it: its on-disk check only runs after another check has
    already failed, and the stage reads the group's transforms without validating them. RC1 SliceToVolume16 held 137
    such nodes, left by skipped SliceToVolume hops (2026-12-01), and every ScaleVolumeTransforms run failed on them.
    ``missing_inputs`` is the stage's answer from _record_edited_input_transforms; without it the file is checked.
    """
    if not _input_transform_missing(input_transform_node.FullPath, missing_inputs):
        return False
    reason = f"{stage}: input .stos is missing on disk, cleaning its Transform node: {input_transform_node.FullPath}"
    logging.getLogger(__name__ + '.' + stage).warning(reason)
    prettyoutput.Log(reason)
    input_transform_node.Clean(reason)
    return True


def _input_transform_missing(path: str, missing_inputs: typing.Container[str] | None) -> bool:
    """True when the input .stos at ``path`` is not on disk, from the stage's stat pass when it has one."""
    if missing_inputs is not None:
        return path in missing_inputs
    return not os.path.exists(path)


#: Concurrent os.stat calls on a stage's input .stos files (NAS round trips, not CPU).
_INPUT_STAT_THREADS: int = 16


def _stat_input_transforms(paths: list[str]) -> list[os.stat_result | OSError]:
    """One os.stat per path on a bounded thread pool; the OSError (FileNotFoundError: missing) where it failed."""

    def _stat(path: str) -> os.stat_result | OSError:
        try:
            return os.stat(path)
        except OSError as e:
            return e

    if not paths:
        return []
    with nornir_pools.InstrumentedThreadPoolExecutor(
            'stos-input-stat', max_workers=min(_INPUT_STAT_THREADS, len(paths))) as pool:
        return list(pool.map(_stat, paths))


def _record_edited_input_transforms(stage: str, input_group: StosGroupNode) -> tuple[bool, frozenset[str]]:
    """Store the current checksum of each input .stos modified since its node was last validated.

    Outputs record their input's ``Checksum`` attribute (InputTransformHandler.SetTransform) and are rebuilt when it
    differs (IsInputTransformMatched). That attribute is cached when the stage writing the input saves it, so an
    input edited in place (a control point moved in Pyre) kept its old value and every output built from the old
    file looked current: Docs RC, 1.7.35 (2026-12-06), SliceToVolumeLinear1 not rebuilt after a SliceToVolume1 edit.
    A file is read only when its mtime differs from the node's ValidationTime (the mtime seen at the last read), so
    a rerun without edits reads none. Equality rather than FileSystemModifiedSinceLastValidation, whose SMB skew
    deadband would miss an edit saved within seconds of the last run.

    Each input is stat'ed once, on a bounded thread pool, and the stage reuses the answer for its missing-file check
    (q001015: one NAS round trip per input per stage). Returns whether an attribute changed and
    ``input_group`` must be saved, and the paths of inputs not on disk, which the stage cleans or skips. A file
    that cannot be stat'ed for another reason is neither: it is not cleaned on a transient error.
    """
    logger = logging.getLogger(__name__ + '.' + stage)
    changed = False
    missing: set[str] = set()
    input_transform_nodes = list(iter_stos_group_transforms(input_group))
    stats = _stat_input_transforms([node.FullPath for node in input_transform_nodes])
    for input_transform_node, stat in zip(input_transform_nodes, stats):
        if isinstance(stat, FileNotFoundError):
            missing.add(input_transform_node.FullPath)
            continue
        if isinstance(stat, OSError):
            logger.warning("%s: cannot stat input .stos %s: %s", stage, input_transform_node.FullPath, stat)
            continue
        modified = datetime.datetime.fromtimestamp(stat.st_mtime, datetime.UTC)  # as LastFileSystemModificationTime
        validated = input_transform_node._as_utc_aware(input_transform_node.ValidationTime)
        if modified == validated:
            continue
        stored = input_transform_node.attrib.get('Checksum')
        input_transform_node.ResetChecksum()
        input_transform_node.ValidationTime = modified
        changed = True
        if stored is not None and stored != input_transform_node.attrib.get('Checksum'):
            message = (f"{stage}: input .stos changed since it was written, outputs built from it will be rebuilt: "
                       f"{input_transform_node.FullPath}")
            logger.info(message)
            prettyoutput.Log(message)
    return changed, frozenset(missing)


def _stos_pair_key(transform_node: TransformNode) -> tuple:
    """The mapped and control section, channel and filter a stos transform registers."""
    return (transform_node.MappedSectionNumber, transform_node.MappedChannelName, transform_node.MappedFilterName,
            transform_node.ControlSectionNumber, transform_node.ControlChannelName, transform_node.ControlFilterName)


def _clean_outputs_without_input(stage: str, input_group: StosGroupNode, output_group: StosGroupNode) -> bool:
    """Clean each output transform whose input the input group has replaced; return True if one was cleaned.

    ScaleStosGroup and LinearBlendStosGroup write one output per input transform, matched by pair, and never removed
    an output whose input was gone. After a center change SliceToVolume replaces each section's transform with one
    to the new center, and SliceToVolumeLinear1 kept the old pairs while its input group no longer had them (Docs
    RC, 2026-12-07).

    Only slice-to-volume inputs are handled: groups with a map named like the group without its downsample
    (SliceToVolume16 -> 'SliceToVolume', which SliceToVolume writes) that has a center. There each section has one
    transform, so another pair for a section the input registers is superseded. A slice-to-slice group (Grid,
    StosBrute, CMP) can hold several controls per section, and another stage can write the same output group (a
    Grid1 refined at downsample 1 and also scaled from Grid8), so nothing is cleaned for those. An output pair
    absent from the input is cleaned when the input registers its mapped section (same channel and filter) to
    another control, or when its mapped section is the center, which has no transform of its own. A section the
    input does not have is kept. Call before the stage cleans inputs missing on disk. Clean keeps locked outputs
    and honours no-delete mode.
    """
    block_node = input_group.FindParent('Block')
    stos_map = block_node.GetStosMap(re.sub(r'\d+$', '', input_group.Name)) if block_node is not None else None
    center = stos_map.CenterSection if stos_map is not None else None
    if center is None:
        return False

    input_pairs = {_stos_pair_key(t) for t in iter_stos_group_transforms(input_group)}
    input_mapped = {pair[0:3] for pair in input_pairs}
    cleaned = False
    for output_transform in list(iter_stos_group_transforms(output_group)):
        pair = _stos_pair_key(output_transform)
        if pair in input_pairs or (pair[0:3] not in input_mapped and pair[0] != center):
            continue
        reason = f"{stage}: its input group no longer has this pair, cleaning: {output_transform.FullPath}"
        logging.getLogger(__name__ + '.' + stage).info(reason)
        if output_transform.Clean(reason) is not False:  # False: locked or no-delete, so kept
            cleaned = True
    return cleaned


def ScaleStosGroup(InputStosGroupNode: StosGroupNode, OutputDownsample: int, OutputGroupName: str,
                   UseMasks: bool | None = None,
                   workers: int | None = None,
                   **kwargs):
    """Take a stos group node, scale the transforms, and save in new stosgroup.

    Every scaled .stos names the Assemble masks: ``UseMasks`` is ignored (kept so old
    callers still bind) and a filter whose Mask filter lacks the image raises
    :class:`MissingMaskError`. A pair with a filter that has no Mask filter (LM) is
    scaled full-frame, naming no masks (:func:`pair_uses_masks`).

    Cross-filter STOS creation used to live here; keep that as a separate helper
    if it returns, rather than re-expanding this scaler.
    """
    GroupParent = InputStosGroupNode.Parent
    InputDownsample = _require_finite_downsample(
        InputStosGroupNode.Downsample,
        source=f"StosGroup {InputStosGroupNode.Name!r}")

    OutputGroupNode = nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode.Create(OutputGroupName,
                                                                                           OutputDownsample)
    (SaveBlockNode, OutputGroupNode) = GroupParent.UpdateOrAddChildByAttrib(OutputGroupNode)  # type: ignore[union-attr]

    os.makedirs(OutputGroupNode.FullPath, exist_ok=True)
    # One save per transform rewrote this group's VolumeData.xml (and its SQLite shadow)
    # every time; on srv that was the whole of LinearizeVolume (2026-11-02). Save on the
    # checkpoint instead; the pipeline flushes when the block Iterate ends.
    save_throttle.throttle_saves(OutputGroupNode)

    if SaveBlockNode:
        (yield GroupParent)

    pending_jobs: list[stosgroup_workers.StosGroupPoolJob] = []
    # Transforms that could not be written; raised together at the end so the stage exits non-zero (RC1 2026-12-01).
    failures: list[str] = []

    input_cleaned = False
    if _clean_outputs_without_input("ScaleStosGroup", InputStosGroupNode, OutputGroupNode):
        (yield OutputGroupNode)

    for InputTransformNode in iter_stos_group_transforms(InputStosGroupNode):
        if _clean_input_transform_missing_on_disk("ScaleStosGroup", InputTransformNode):
            input_cleaned = True
            continue

        (SectionMappingNodeAdded, OutputSectionMapping) = OutputGroupNode.GetOrCreateSectionMapping(
            InputTransformNode.MappedSectionNumber)  # type: ignore[arg-type]
        if SectionMappingNodeAdded:
            (yield OutputGroupNode)

        try:
            (ControlFilter, ControlMaskFilter) = __ControlFilterForTransform(InputTransformNode)  # type: ignore[union-attr]
            (MappedFilter, MappedMaskFilter) = __MappedFilterForTransform(InputTransformNode)  # type: ignore[union-attr]
        except AttributeError:
            failures.append(f"{InputTransformNode.FullPath}: control or mapped filter is missing")
            prettyoutput.LogErr(
                "ScaleStosGroup missing filter for InputTransformNode " + InputTransformNode.FullPath)
            continue

        if ControlFilter is None or MappedFilter is None:
            failures.append(f"{InputTransformNode.FullPath}: control or mapped filter is missing")
            prettyoutput.LogErr(
                "ScaleStosGroup missing filter for InputTransformNode " + InputTransformNode.FullPath)
            continue

        (stosNode_added, output_stos_node) = OutputGroupNode.GetOrCreateStosTransformNode(ControlFilter,
                                                                                          MappedFilter,
                                                                                          OutputType=InputTransformNode.Type,
                                                                                          OutputPath=nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode.GenerateStosFilename(
                                                                                              ControlFilter,
                                                                                              MappedFilter))

        output_stale = _scale_stos_output_stale(InputTransformNode, output_stos_node)

        if stosNode_added or output_stale:
            try:
                os.remove(output_stos_node.FullPath)
            except FileNotFoundError:
                pass

        if not os.path.exists(output_stos_node.FullPath):
            control_image_path = ControlFilter.Imageset.GetOrPredictImageFullPath(OutputDownsample)
            mapped_image_path = MappedFilter.Imageset.GetOrPredictImageFullPath(OutputDownsample)
            control_mask_path: str | None = None
            mapped_mask_path: str | None = None
            scaled_uses_masks = pair_uses_masks(ControlFilter, MappedFilter)
            if scaled_uses_masks:
                if ControlFilter.MaskImageset is None or MappedFilter.MaskImageset is None:
                    raise MissingMaskError(
                        f"ScaleStosGroup {os.path.basename(InputTransformNode.FullPath)}: "
                        f"{ControlFilter.FullPath if ControlFilter.MaskImageset is None else MappedFilter.FullPath} "
                        "has no Assemble mask. Every .stos must name the masks; re-run Assemble for that section.")
                control_mask_path = ControlFilter.MaskImageset.GetOrPredictImageFullPath(OutputDownsample)
                mapped_mask_path = MappedFilter.MaskImageset.GetOrPredictImageFullPath(OutputDownsample)

            job_context = _ScaleStosJobContext(
                output_stos_node=output_stos_node,
                input_transform_node=InputTransformNode,
                output_group_node=OutputGroupNode,
                input_stos_path=InputTransformNode.FullPath,
            )
            pending_jobs.append(stosgroup_workers.StosGroupPoolJob(
                name=os.path.basename(output_stos_node.FullPath),
                func=stosgroup_workers.scale_stos_file,
                args=(
                    InputTransformNode.FullPath,
                    output_stos_node.FullPath,
                    InputDownsample,
                    OutputDownsample,
                    control_image_path,
                    mapped_image_path,
                    control_mask_path,
                    mapped_mask_path,
                    scaled_uses_masks,  # name the Assemble masks; full-frame (none) without a Mask filter
                ),
                kwargs={},
                context=job_context,
            ))

    if input_cleaned:
        (yield InputStosGroupNode)

    pool = _get_stos_group_pool("ScaleStosGroup", workers)
    max_in_flight = stosgroup_workers.default_max_in_flight(workers)
    total_jobs = len(pending_jobs)
    scale_track_id = f"scale:{OutputGroupName}"
    scale_label = f"ScaleStosGroup → {OutputGroupName}"
    completed_jobs = 0

    def _publish_scale_progress() -> None:
        report_stos_work_progress(
            scale_track_id, completed_jobs, total_jobs, scale_label, depth=1)

    if total_jobs:
        _publish_scale_progress()

    with _ensure_stage_pools_released():
        try:
            for job, result in stosgroup_workers.run_bounded_stos_jobs(pool,
                                                                         pending_jobs,
                                                                         max_in_flight=max_in_flight):
                context = job.context
                try:
                    _apply_scale_stos_job(context, result)
                except FileNotFoundError as e:
                    failures.append(f"{context.output_stos_node.FullPath}: {e}")
                    context.output_group_node.remove(context.output_stos_node)
                    continue
                completed_jobs += 1
                if total_jobs:
                    _publish_scale_progress()
                (yield context.output_group_node)
        except ValueError as e:
            _reraise_stos_nonfinite(
                e,
                introduced_in=str(e),
                files=[str(e)])
            raise
    _raise_if_stos_group_failures('ScaleStosGroup', OutputGroupNode, failures)


def LinearBlendStosGroup(InputStosGroupNode: StosGroupNode, OutputGroupName: str,
                         min_blend: float | None = None,
                         travel_limit: float | None = None,
                         reblend_iterations: int | None = None,
                         reblend_tolerance: float | None = None,
                         max_blend: float | None = None,
                         workers: int | None = None,
                         linear_blend_factor: float | None = None,
                         **kwargs):
    """Take a stos group node, convert each transform to a rigid linear transform, blend in the linear
       transform with the control points of the original transform to "flatten" it
    """
    min_blend = _resolve_min_blend(min_blend, linear_blend_factor)
    GroupParent = InputStosGroupNode.Parent
    OutputDownsample = InputStosGroupNode.Downsample

    if travel_limit is not None:
        travel_limit = travel_limit / float(OutputDownsample)
    blend = _LinearBlendParams(min_blend, travel_limit, reblend_iterations, reblend_tolerance, max_blend)

    OutputGroupNode = nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode.Create(OutputGroupName,
                                                                                           OutputDownsample)  # type: ignore[arg-type]
    (SaveBlockNode, OutputGroupNode) = GroupParent.UpdateOrAddChildByAttrib(OutputGroupNode)  # type: ignore[union-attr]

    os.makedirs(OutputGroupNode.FullPath, exist_ok=True)
    # One save per transform rewrote this group's VolumeData.xml (and its SQLite shadow)
    # every time; on srv that was the whole of LinearizeVolume (2026-11-02). Save on the
    # checkpoint instead; the pipeline flushes when the block Iterate ends.
    save_throttle.throttle_saves(OutputGroupNode)

    if SaveBlockNode:
        (yield GroupParent)

    pending_jobs: list[stosgroup_workers.StosGroupPoolJob] = []
    # Transforms that could not be written; raised together at the end so the stage exits non-zero (RC1 2026-12-01).
    failures: list[str] = []

    input_cleaned, missing_inputs = _record_edited_input_transforms("LinearBlendStosGroup", InputStosGroupNode)
    if _clean_outputs_without_input("LinearBlendStosGroup", InputStosGroupNode, OutputGroupNode):
        (yield OutputGroupNode)

    for InputTransformNode in iter_stos_group_transforms(InputStosGroupNode):
        if _clean_input_transform_missing_on_disk("LinearBlendStosGroup", InputTransformNode, missing_inputs):
            input_cleaned = True
            continue

        (SectionMappingNodeAdded, OutputSectionMapping) = OutputGroupNode.GetOrCreateSectionMapping(
            InputTransformNode.MappedSectionNumber)  # type: ignore[arg-type]
        if SectionMappingNodeAdded:
            (yield OutputGroupNode)

        try:
            (ControlFilter, ControlMaskFilter) = __ControlFilterForTransform(InputTransformNode)  # type: ignore[union-attr]
            (MappedFilter, MappedMaskFilter) = __MappedFilterForTransform(InputTransformNode)  # type: ignore[union-attr]
        except AttributeError:
            failures.append(f"{InputTransformNode.FullPath}: control or mapped filter is missing")
            prettyoutput.LogErr(
                "LinearBlendStosGroup missing filter for InputTransformNode " + InputTransformNode.FullPath)
            continue

        if ControlFilter is None or MappedFilter is None:
            failures.append(f"{InputTransformNode.FullPath}: control or mapped filter is missing")
            prettyoutput.LogErr(
                "LinearBlendStosGroup missing filter for InputTransformNode " + InputTransformNode.FullPath)
            continue

        (stosNode_added, output_stos_node) = OutputGroupNode.GetOrCreateStosTransformNode(ControlFilter,
                                                                                          MappedFilter,
                                                                                          OutputType=InputTransformNode.Type,
                                                                                          OutputPath=nornir_buildmanager.volumemanager.stosgroupnode.StosGroupNode.GenerateStosFilename(
                                                                                              ControlFilter,
                                                                                              MappedFilter))

        if not stosNode_added:
            if not (output_stos_node.IsInputTransformMatched(InputTransformNode)
                    and _linear_blend_params_matched(output_stos_node, blend)):
                if output_stos_node.Locked and os.path.exists(output_stos_node.FullPath):
                    prettyoutput.Log(f'LinearBlendStosGroup: input changed but output is locked, keeping: '
                                     f'{output_stos_node.FullPath}')
                elif _no_delete_mod.is_no_delete():
                    if os.path.exists(output_stos_node.FullPath):
                        prettyoutput.Log(
                            f'NO-DELETE WOULD_HAVE_REGENERATED: {output_stos_node.FullPath} '
                            f'(checksum or blend-params mismatch); keeping stale output.')
                else:
                    try:
                        os.remove(output_stos_node.FullPath)
                    except FileNotFoundError:
                        pass
            else:
                if _no_delete_mod.is_no_delete() and os.path.exists(output_stos_node.FullPath):
                    prettyoutput.Log(f'NO-DELETE KEEP: {output_stos_node.FullPath}')
        else:
            if _no_delete_mod.is_no_delete():
                if os.path.exists(output_stos_node.FullPath):
                    prettyoutput.Log(
                        f'NO-DELETE WOULD_HAVE_REGENERATED: {output_stos_node.FullPath} '
                        f'(newly added node, existing file kept); skipping rebuild.')
            else:
                try:
                    os.remove(output_stos_node.FullPath)
                except FileNotFoundError:
                    pass

        if not os.path.exists(output_stos_node.FullPath):
            job_context = _LinearBlendJobContext(
                output_stos_node=output_stos_node,
                input_transform_node=InputTransformNode,
                output_group_node=OutputGroupNode,
            )
            pending_jobs.append(stosgroup_workers.StosGroupPoolJob(
                name=os.path.basename(output_stos_node.FullPath),
                func=stosgroup_workers.linear_blend_stos_file,
                args=(
                    InputTransformNode.FullPath,
                    output_stos_node.FullPath,
                    min_blend,
                    travel_limit,
                    reblend_iterations or 1,
                    reblend_tolerance,
                    max_blend,
                ),
                kwargs={},
                context=job_context,
            ))

    if input_cleaned:
        (yield InputStosGroupNode)

    pool = _get_stos_group_pool("LinearBlendStosGroup", workers)
    max_in_flight = stosgroup_workers.default_max_in_flight(workers)
    total_jobs = len(pending_jobs)
    blend_track_id = f"blend:{OutputGroupName}"
    blend_label = f"LinearBlendStosGroup → {OutputGroupName}"
    completed_jobs = 0

    def _publish_blend_progress() -> None:
        report_stos_work_progress(
            blend_track_id, completed_jobs, total_jobs, blend_label, depth=1)

    if total_jobs:
        _publish_blend_progress()

    with _ensure_stage_pools_released():
        for job, result in stosgroup_workers.run_bounded_stos_jobs(pool,
                                                                     pending_jobs,
                                                                     max_in_flight=max_in_flight):
            context = job.context
            try:
                _apply_linear_blend_job(context, result, blend)
            except FileNotFoundError as e:
                failures.append(f"{context.output_stos_node.FullPath}: {e}")
                context.output_group_node.remove(context.output_stos_node)
                continue
            completed_jobs += 1
            if total_jobs:
                _publish_blend_progress()
            (yield context.output_group_node)
    _raise_if_stos_group_failures('LinearBlendStosGroup', OutputGroupNode, failures)


def __RemoveStosFileIfOutdated(OutputStosNode, InputStosNode):
    """Removes the .stos file from the file system but leaves the meta data alone for reuse.
       Always removes the file if the meta-data does not have an InputTransformChecksum property"""

    if hasattr(OutputStosNode, "InputTransformChecksum"):
        if not transforms.IsValueMatched(OutputNode=OutputStosNode,
                                         OutputAttribute="InputTransformChecksum",
                                         TargetValue=InputStosNode.Checksum):
            if os.path.exists(OutputStosNode.FullPath):
                os.remove(OutputStosNode.FullPath)
                return True
        else:
            # InputTransformChecksum is equal
            return False

    elif os.path.exists(OutputStosNode.FullPath):
        os.remove(OutputStosNode.FullPath)
        return True

    return False


def _GetOrCreateStosToMosaicTransform(StosTransformNode, transform_node: TransformNode, OutputTransformName: str):
    OutputTransformNode = transform_node.Parent.GetTransform(OutputTransformName)  # type: ignore[reportAttributeAccessIssue, union-attr]
    added = False
    if OutputTransformNode is None:
        # Create transform node for the output
        OutputTransformNode = nornir_buildmanager.volumemanager.TransformNode.Create(Name=OutputTransformName,
                                                                                     Type="MosaicToVolume_Untranslated",
                                                                                     Path=OutputTransformName + '.mosaic')
        transform_node.Parent.AddChild(OutputTransformNode)  # type: ignore[union-attr]
        added = True

    return added, OutputTransformNode


@dataclass(frozen=True)
class _MosaicToVolumeJob:
    """One section mosaic to compose with its slice-to-volume transform in a worker process."""
    stos_transform_node: TransformNode
    transform_node: TransformNode
    output_transform_node: TransformNode


@dataclass(frozen=True)
class _MosaicToVolumeResult:
    """A worker's report. User errors travel as text: NornirUserException does not survive pickling."""
    tiles_written: int
    user_error: str | None = None


class _InProcessTileComposition:
    """A tile composed when collected, shaped like the pool tasks ``_gather_volume_space_tiles`` reads."""

    imagename: str

    def __init__(self, imagename: str, stov_transform, mosaic_to_section_transform) -> None:
        self.imagename = imagename
        self._stov_transform = stov_transform
        self._mosaic_to_section_transform = mosaic_to_section_transform

    def wait_return(self):
        return nornir_imageregistration.transforms.AddTransforms(self._stov_transform,
                                                                 self._mosaic_to_section_transform)


def _compose_mosaic_to_volume(stos_path: str, stos_downsample: float, mosaic_path: str,
                              output_path: str) -> _MosaicToVolumeResult:
    """Compose a section's mosaic with its slice-to-volume transform and write the output .mosaic.

    A pool task. Parsing the .stos and the section's grid .mosaic and composing its tiles
    ran on the main process one section at a time, with only the tile composition farmed
    out, so ~130 workers idled: 4.7% of 128 cores and about 2 h for 1600 sections (RC3,
    srv, 2026-11-04). ``init_pool_process`` puts workers on NumPy, so these are host
    transforms, as the tile tasks were before.
    """
    Logger = logging.getLogger(__name__ + '.MosaicToVolume')

    SToV = stosfile.StosFile.Load(stos_path)
    if stosfile.transform_text_contains_nonfinite(SToV.Transform):
        return _MosaicToVolumeResult(0, str(_stos_nonfinite_user_error(f"SliceToVolume STOS: {stos_path}",
                                                                       [stos_path])))
    # Make sure we are not using a downsampled transform
    SToV = SToV.ChangeTransformPixelSpacing(stos_downsample, 1.0,  # type: ignore[union-attr, arg-type]
                                            SToV.ControlImageFullPath,
                                            SToV.MappedImageFullPath,
                                            SToV.ControlMaskFullPath,
                                            SToV.MappedMaskFullPath,
                                            create_copy=False)
    StoVTransform = assemble.transform_for_host_assembly(
        factory.LoadTransform(SToV.Transform))  # type: ignore[arg-type]
    # Solve the RBF fallback once here; otherwise every tile re-solves it.
    assemble.precompute_forward_fallback(StoVTransform)

    MosaicTransform = mosaic.Mosaic.LoadFromMosaicFile(mosaic_path)
    if not MosaicTransform.IsOriginAtZero():
        MosaicTransform.TranslateToZeroOrigin()

    try:
        _gather_volume_space_tiles(
            MosaicTransform,
            (_InProcessTileComposition(imagename, StoVTransform, MosaicToSectionTransform)
             for imagename, MosaicToSectionTransform in list(MosaicTransform.ImageToTransform.items())),
            mosaic_path=mosaic_path,
            Logger=Logger)
    except NornirUserException as e:
        return _MosaicToVolumeResult(0, str(e))

    if len(MosaicTransform.ImageToTransform) == 0:
        return _MosaicToVolumeResult(0)

    MosaicTransform.ToMosaicFile().Save(output_path)
    return _MosaicToVolumeResult(len(MosaicTransform.ImageToTransform))


def _mosaic_to_volume_task_args(job: _MosaicToVolumeJob) -> tuple[str, float, str, str]:
    """Picklable arguments of ``_compose_mosaic_to_volume`` for *job*."""
    stos_group_node = job.stos_transform_node.FindParent('StosGroup')
    return (job.stos_transform_node.FullPath, stos_group_node.Downsample,  # type: ignore[union-attr, return-value]
            job.transform_node.FullPath, job.output_transform_node.FullPath)


def _prepare_stos_to_mosaic_output(StosTransformNode: TransformNode | None, transform_node: TransformNode,
                                   OutputTransformName: str) -> tuple[TransformNode, bool]:
    """Get or create the output node and remove its .mosaic when the inputs changed.

    :return: the output node, and True when its .mosaic must be built
    """
    (added_output_transform, OutputTransformNode) = _GetOrCreateStosToMosaicTransform(StosTransformNode, transform_node,
                                                                                      OutputTransformName)

    if added_output_transform:
        OutputTransformNode.SetTransform(StosTransformNode)
        OutputTransformNode.InputMosaicTransformChecksum = transform_node.Checksum
    else:
        OutputTransformNode.Type = "MosaicToVolume_Untranslated"

    if StosTransformNode is not None:
        if not (OutputTransformNode.IsInputTransformMatched(
                StosTransformNode) and OutputTransformNode.InputMosaicTransformChecksum == transform_node.Checksum):
            try:
                os.remove(OutputTransformNode.FullPath)
            except FileNotFoundError:
                pass
    else:
        # An output that records a stos input was composed in another frame (this section was a mapped section
        # under an earlier center), so it is not a copy of the mosaic even when the mosaic is unchanged.
        if (OutputTransformNode.HasInputTransform
                or OutputTransformNode.InputMosaicTransformChecksum != transform_node.Checksum):
            try:
                os.remove(OutputTransformNode.FullPath)
            except FileNotFoundError:
                pass

    return OutputTransformNode, not os.path.exists(OutputTransformNode.FullPath)


def _finish_mosaic_to_volume(job: _MosaicToVolumeJob, result: _MosaicToVolumeResult) -> None:
    """Record a worker's output on its node, or raise the user error it reported."""
    if result.user_error is not None:
        raise NornirUserException(result.user_error)

    if result.tiles_written > 0:
        job.output_transform_node.ResetChecksum()
        job.output_transform_node.SetTransform(job.stos_transform_node)
        job.output_transform_node.InputMosaicTransformChecksum = job.transform_node.Checksum


def BuildMosaicToVolumeTransforms(stos_map_node: StosMapNode, stos_group_node: StosGroupNode, block_node: BlockNode,
                                  ChannelsRegEx: str, InputTransformName: str, OutputTransformName: str, Logger,
                                  **kwargs):
    """Create a .mosaic file that translates a section directly into the volume.  Two .mosaics are created, a _untraslated version which may have a negative origin
       and a version with the requested OutputTransformName which will have an origin at zero

       Sections are composed in pool workers, one task per section. A section that fails is
       reported once every other section is done; its error does not stop the others.
    """
    Channels = block_node.findall('Section/Channel')

    MatchingChannelNodes = list(nornir_buildmanager.volumemanager.SearchCollection(Channels, 'Name',
                                                                              ChannelsRegEx))  # type: ignore[assignment]

    StosMosaicTransforms = []  # type: list[TransformNode]

    UntranslatedOutputTransformName = OutputTransformName + "_Untranslated"

    total_channels = len(MatchingChannelNodes)
    completed_channels = 0
    mtv_track_id = "mosaic_to_volume:sections"
    mtv_label = f"MosaicToVolume → {OutputTransformName}"
    if total_channels:
        report_iterate(mtv_track_id, 0, total_channels, mtv_label, depth=0)

    compose_jobs: list[_MosaicToVolumeJob] = []
    jobs_left: dict[int, int] = {}  # id(transform parent) -> jobs not yet finished
    for channelNode in MatchingChannelNodes:
        transform_node = channelNode.GetTransform(InputTransformName)  # type: ignore[reportAttributeAccessIssue]

        jobs = None if transform_node is None else \
            BuildChannelMosaicToVolumeTransform(stos_map_node, stos_group_node, transform_node,
                                                UntranslatedOutputTransformName, Logger, **kwargs)
        if jobs:
            compose_jobs.extend(jobs)
            jobs_left[id(transform_node.Parent)] = len(jobs)  # type: ignore[union-attr]
            continue

        if jobs is not None:
            yield transform_node.Parent  # type: ignore[union-attr]

        completed_channels += 1
        if total_channels:
            report_iterate(mtv_track_id, completed_channels, total_channels, mtv_label, depth=0)

    errors: list[str] = []
    if compose_jobs:
        # Processes, not threads: parsing and composing grid transforms holds the GIL.
        pool = nornir_pools.GetLocalMachinePool()
        # One section per worker. Each holds a section's mosaic and its slice-to-volume
        # transform, so a deeper queue would only add memory.
        max_in_flight = max(1, getattr(pool, 'max_workers', None) or os.cpu_count() or 4)

        def submit(job: _MosaicToVolumeJob):
            task = pool.add_task(job.transform_node.FullPath, _compose_mosaic_to_volume,
                                 *_mosaic_to_volume_task_args(job))
            task.job = job  # type: ignore[attr-defined]
            return task

        for task in nornir_pools.submit_bounded(submit, compose_jobs, max_in_flight=max_in_flight):
            job = task.job
            try:
                _finish_mosaic_to_volume(job, task.wait_return())
            except Exception as e:
                Logger.error("MosaicToVolume failed for %s: %s", job.transform_node.FullPath, e,
                             exc_info=not isinstance(e, NornirUserException))
                errors.append(f"{job.output_transform_node.FullPath}:\n{e}")

            parent = job.transform_node.Parent
            jobs_left[id(parent)] -= 1
            if jobs_left[id(parent)] == 0:
                # Saved even after a failure: the output node then has no file, so the next run rebuilds it.
                yield parent
                completed_channels += 1
                if total_channels:
                    report_iterate(mtv_track_id, completed_channels, total_channels, mtv_label, depth=0)

    if errors:
        raise NornirUserException(
            f"{len(errors)} of {len(compose_jobs)} section mosaics could not be moved into volume space. "
            "The other sections were built.\n\n" + "\n\n".join(errors))

    for channelNode in MatchingChannelNodes:
        output_transform_node = channelNode.GetChildByAttrib('Transform', 'Name', UntranslatedOutputTransformName)  # type: ignore[reportAttributeAccessIssue]
        if output_transform_node is not None:
            StosMosaicTransforms.append(output_transform_node)  # type: ignore[arg-type]

    if len(StosMosaicTransforms) == 0:
        return

    __MoveMosaicsToZeroOrigin(StosMosaicTransforms, OutputTransformName)

    yield block_node


def __MoveMosaicsToZeroOrigin(StosMosaicTransforms: Iterable[TransformNode], OutputStosMosaicTransformName: str):
    """Given a set of transforms, ensure they are all translated so that none have a negative coordinate for the origin.
       :param list StosMosaicTransforms: [StosTransformNode]
       :param list OutputStosMosaicTransformName: list of names for output nodes

       Every run recomputes the shift from all sections' untranslated mosaics, since one
       changed section can move the volume origin. Outputs whose content would not change
       are not rewritten: on srv (RC3, 2026-11-02) rewriting all 1598 sections took ~105
       minutes when only section 0001 had changed.
       """

    input_transform_nodes = list(StosMosaicTransforms)
    output_for_input: dict[int, TransformNode] = {}

    for input_transform_node in input_transform_nodes:
        channel_node = input_transform_node.Parent
        output_transform_node = channel_node.GetTransform(OutputStosMosaicTransformName)  # type: ignore[reportAttributeAccessIssue]
        if output_transform_node is None:
            output_transform_node = input_transform_node.Copy()
            output_transform_node.Name = OutputStosMosaicTransformName
            output_transform_node.Path = OutputStosMosaicTransformName + '.mosaic'

            channel_node.AddChild(output_transform_node)  # type: ignore[union-attr]
        else:
            if not output_transform_node.IsInputTransformMatched(input_transform_node):
                if os.path.exists(output_transform_node.FullPath):
                    os.remove(output_transform_node.FullPath)

        output_for_input[id(input_transform_node)] = typing.cast(TransformNode, output_transform_node)

        output_transform_node.Type = "MosaicToVolume"
        output_transform_node.SetTransform(input_transform_node)

    # Read the untranslated inputs directly (the offset is computed from them), then let
    # each section's mosaic save to its output node.
    mosaicToVolume = mosaicvolume.MosaicVolume.Load(input_transform_nodes)
    for mosaic_obj in mosaicToVolume.SectionToVolumeTransforms.values():
        mosaic_obj.transformNode = output_for_input[id(mosaic_obj.transformNode)]

    # Translate needs to accound for the fact that the mosaics need an origin of 0,0 for assemble to work.  We also need to figure out the largest image dimension
    # and set the CropBox property so each image is the same size after assemble is used.
    translation_to_zero = mosaicToVolume.TranslateToZeroOrigin()

    if translation_to_zero is None or (translation_to_zero[0] == 0 and translation_to_zero[1] == 0):  # type: ignore[index]
        # Already at the origin: each output is a copy of its input.
        for input_transform_node in input_transform_nodes:
            output_path = output_for_input[id(input_transform_node)].FullPath
            if not (os.path.exists(output_path) and filecmp.cmp(input_transform_node.FullPath, output_path, shallow=False)):
                shutil.copy(input_transform_node.FullPath, output_path)
        return None

    new_bbox = mosaicToVolume.VolumeBounds

    (minY, minX, maxY, maxX) = new_bbox.ToTuple()

    maxX = int(math.ceil(maxX))
    maxY = int(math.ceil(maxY))

    if minX < 0 or minY < 0:
        # TranslateToZeroOrigin moves every section by the volume's origin, so a residual
        # means a section's bounds changed under the translation; shift by it.
        Logger = logging.getLogger(__name__)
        Logger.warning(
            "__MoveMosaicsToZeroOrigin: bounding box still has negative origin after first "
            "translation (minX=%.3f, minY=%.3f); applying corrective shift.", minX, minY)
        correction = np.array([-minY, -minX])
        for mosaic_obj in mosaicToVolume.SectionToVolumeTransforms.values():
            mosaic_obj.TranslateFixed(correction)
        new_bbox = mosaicToVolume.VolumeBounds
        (minY, minX, maxY, maxX) = new_bbox.ToTuple()
        maxX = int(math.ceil(maxX))
        maxY = int(math.ceil(maxY))

    for mosaic_obj in mosaicToVolume.SectionToVolumeTransforms.values():
        mosaic_obj.transformNode.CropBox = (maxX, maxY)

    mosaicToVolume.Save(skip_unchanged=True)

    return


def FetchVolumeTransforms(stos_map_node: StosMapNode, ChannelsRegEx: str | None, TransformRegEx: str | None):
    """Return the mosaic transforms, named by *TransformRegEx*, of matching channels of sections in the StosMap."""
    block_node = stos_map_node.FindParent('Block')  # type: ignore[reportAttributeAccessIssue]
    Channels = block_node.findall('Section/Channel')  # type: ignore[union-attr]
    MatchingChannelNodes = nornir_buildmanager.volumemanager.SearchCollection(Channels, 'Name', ChannelsRegEx)

    # Match the pattern against each channel's transforms; matching it against the channels again returned
    # channel nodes, which MosaicVolume.Load cannot read.
    ChannelTransforms = (t for channel in MatchingChannelNodes for t in channel.findall('Transform'))
    MatchingTransformNodes = nornir_buildmanager.volumemanager.SearchCollection(ChannelTransforms, 'Name',
                                                                                TransformRegEx)

    # StosMapNode has no SectionInMap; a section is in the map when it is a control or a mapped section.
    sections_in_map: set[int] = set()
    for mapping in stos_map_node.Mappings:
        sections_in_map.add(int(mapping.Control))
        sections_in_map.update(int(m) for m in mapping.Mapped)

    StosMosaicTransforms = []
    for transform_node in MatchingTransformNodes:
        sectionNode = transform_node.FindParent('Section')  # type: ignore[reportAttributeAccessIssue]
        if sectionNode is None:
            continue

        if sectionNode.Number not in sections_in_map:
            continue

        StosMosaicTransforms.append(transform_node)

    return StosMosaicTransforms


def ReportVolumeBounds(stos_map_node: StosMapNode, ChannelsRegEx: str, TransformName: str, Logger, **kwargs) -> None:
    """Print the bounding box the StosMap's section mosaics cover together; changes nothing.

    Raises ValueError when no section in the map has a matching channel and transform.
    """
    StosMosaicTransformNodes = FetchVolumeTransforms(stos_map_node, ChannelsRegEx, TransformName)
    if not StosMosaicTransformNodes:
        raise ValueError(
            f"ReportVolumeBounds: no section in StosMap {stos_map_node.Name} has a channel matching "
            f"'{ChannelsRegEx}' with a transform matching '{TransformName}'")

    # Load takes transform nodes, not paths: it reads FullPath itself and needs the
    # Section and Channel parents to key each section. Passing paths raised
    # AttributeError: 'str' object has no attribute 'FullPath'.
    mosaicToVolume = mosaicvolume.MosaicVolume.Load(StosMosaicTransformNodes)

    bounds = str(mosaicToVolume.VolumeBounds)
    Logger.info("Volume bounds of %d sections in %s: %s", len(StosMosaicTransformNodes), stos_map_node.Name, bounds)
    print(f"{stos_map_node.Name} ({len(StosMosaicTransformNodes)} sections) volume bounds: {bounds}")


def BuildChannelMosaicToVolumeTransform(stos_map_node: StosMapNode,
                                        stos_group_node: StosGroupNode,
                                        transform_node: TransformNode,
                                        OutputTransformName: str,
                                        Logger, **kwargs) -> list[_MosaicToVolumeJob] | None:
    """Prepare the slice-to-volume mosaic outputs of one section referenced in the StosMap.

    Outputs that need no slice-to-volume transform are copied here. The others come back as
    jobs for ``_compose_mosaic_to_volume``.

    :return: None when nothing changed, otherwise the jobs still to run (possibly none)
    """

    MappedChannelNode = transform_node.FindParent('Channel')

    section_node = transform_node.FindParent('Section')
    if section_node is None:
        Logger.error("No section found for transform: " + str(transform_node))
        return None

    MappedSectionNumber = section_node.Number

    ControlSectionNumbers = list(stos_map_node.FindAllControlsForMapped(MappedSectionNumber))
    if len(ControlSectionNumbers) == 0:
        if stos_map_node.CenterSection != MappedSectionNumber:
            Logger.info("No SectionMappings found for section: " + str(MappedSectionNumber))

    Logger.info("%d -> %s" % (MappedSectionNumber, str(ControlSectionNumbers)))

    stos_transforms: list[TransformNode | None]
    SectionMappingNode = stos_group_node.GetSectionMapping(MappedSectionNumber)
    # The center is the volume's frame: its mosaic is copied. A center that was a mapped section under an earlier
    # center can still have a section mapping here; filtering it by the (empty) controls kept no transform, so its
    # output from the old frame was never rebuilt (Docs RC, prod-1.7.36, 2026-12-07: 696, then 694, kept it).
    if SectionMappingNode is None or (len(ControlSectionNumbers) == 0
                                      and MappedSectionNumber == stos_map_node.CenterSection):
        stos_transforms = [None]
    else:
        stos_transforms = [stostransform for stostransform in SectionMappingNode.Transforms
                           if stostransform.MappedChannelName == MappedChannelNode.Name  # type: ignore[union-attr]
                           and int(stostransform.ControlSectionNumber) in ControlSectionNumbers]  # type: ignore[arg-type]

    if len(stos_transforms) == 0:
        return None

    jobs: list[_MosaicToVolumeJob] = []
    for stostransform in stos_transforms:
        (OutputTransformNode, needs_build) = _prepare_stos_to_mosaic_output(stostransform, transform_node,
                                                                            OutputTransformName)
        if not needs_build:
            continue

        if stostransform is None:
            # No transform, copy transform directly
            shutil.copyfile(transform_node.FullPath, OutputTransformNode.FullPath)
            OutputTransformNode.SetTransform(None)
            OutputTransformNode.ResetChecksum()
            OutputTransformNode.InputMosaicTransformChecksum = transform_node.Checksum
        else:
            jobs.append(_MosaicToVolumeJob(stostransform, transform_node, OutputTransformNode))

    return jobs


if __name__ == '__main__':
    pass
