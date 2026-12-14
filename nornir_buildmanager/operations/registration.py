"""
Created on Jun 4, 2012

@author: Jamesan
"""

import dataclasses
import os
import shutil
import subprocess

import nornir_buildmanager
from nornir_buildmanager.validation import transforms
from nornir_buildmanager.operations.transform_refine_orchestrator import TransformRefineOrchestrator
from nornir_buildmanager.operations.tile import _run_with_numpy_fallback
import nornir_buildmanager.volumemanager.datanode
import nornir_buildmanager.volumemanager.mosaicbasenode
import nornir_buildmanager.volumemanager.transformnode
import nornir_imageregistration
import nornir_imageregistration.warp_check
import nornir_pools
from nornir_shared import *


def TransformNodeToZeroOrigin(transform_node, **kwargs):
    """:return: transform_node if the mosaic was adjusted.  None if the transform_node already had a zero origin
    or is locked (a locked transform's file and checksum are never rewritten)"""
    if transform_node.Locked:
        return None

    if nornir_imageregistration.Mosaic.TranslateMosaicFileToZeroOrigin(transform_node.FullPath):
        transform_node.ResetChecksum()

        logger = kwargs.get("Logger", None)
        if not logger is None:
            logger.info("Moved %s to zero origin" % transform_node.FullPath)

        return transform_node

    return None


def TranslateTransform(Parameters, TransformNode, FilterNode,
                       RegistrationDownsample,
                       min_overlap: float | None = None,
                       excess_scalar: float | None = None,
                       feature_score_threshold: float | None = None,
                       min_translate_iterations: int | None = None,
                       max_translate_iterations: int | None = None,
                       offset_acceptance_threshold: float | None = None,
                       max_relax_iterations: int | None = None,
                       max_relax_tension_cutoff: float | None = None,
                       first_pass_inter_tile_distance_scale: float | None = None,
                       min_offset_weight=None,
                       max_offset_weight=None,
                       inter_tile_distance_scale: float | None = None,
                       scale_weight_by_feature_score: bool | None = None,
                       exclude_diagonal_overlaps: bool | None = None,
                       Logger=None, **kwargs):
    # Floats, so the settings file writes 1.0 (as before these options were wired, q001170), not the "1" default
    # Pipelines.xml keeps for the transform's mangled name.
    if inter_tile_distance_scale is not None:
        inter_tile_distance_scale = float(inter_tile_distance_scale)
    if first_pass_inter_tile_distance_scale is not None:
        first_pass_inter_tile_distance_scale = float(first_pass_inter_tile_distance_scale)
    settings = nornir_imageregistration.settings.TranslateSettings(
        min_overlap=min_overlap,
        max_relax_iterations=max_relax_iterations,
        max_relax_tension_cutoff=max_relax_tension_cutoff,
        feature_score_threshold=feature_score_threshold,
        offset_acceptance_threshold=offset_acceptance_threshold,
        min_translate_iterations=min_translate_iterations,
        max_translate_iterations=max_translate_iterations,
        inter_tile_distance_scale=inter_tile_distance_scale,
        first_pass_inter_tile_distance_scale=first_pass_inter_tile_distance_scale,
        first_pass_excess_scalar=None,
        min_offset_weight=min_offset_weight,
        max_offset_weight=max_offset_weight,
        excess_scalar=excess_scalar,
        use_feature_score=scale_weight_by_feature_score,
        exclude_diagonal_overlaps=exclude_diagonal_overlaps,
        known_offsets=None
    )

    '''@ChannelNode'''
    OutputTransformName = kwargs.get('OutputTransform', 'Translated_' + TransformNode.Name)
    InputTransformNode = TransformNode

    [added_level, LevelNode] = FilterNode.TilePyramid.GetOrCreateLevel(RegistrationDownsample)

    MangledName = misc.GenNameFromDict(Parameters)

    # Check if there is an existing prune map, and if it exists if it is out of date
    TransformParentNode = InputTransformNode.Parent

    SaveRequired = added_level
    OutputTransformPath = nornir_buildmanager.volumemanager.mosaicbasenode.MosaicBaseNode.GetFilename(
        OutputTransformName, "_Max0.5")  # The hardcoded string is legacy to prevent duplicate transform elements
    OutputTransformNode = transforms.LoadOrCleanExistingTransformForInputTransform(channel_node=TransformParentNode,
                                                                                   InputTransformNode=InputTransformNode,
                                                                                   OutputTransformPath=OutputTransformPath)

    OutputTransformSettingsPath = nornir_buildmanager.volumemanager.mosaicbasenode.MosaicBaseNode.GetFilename(
        OutputTransformName, "_Settings", Ext=".json")
    settings_data_node = nornir_buildmanager.volumemanager.datanode.DataNode.Create(Name="Translate Mosaic Settings",
                                                                                    Path=OutputTransformSettingsPath)
    [added_transform_settings_node, settings_data_node] = TransformParentNode.UpdateOrAddChildByAttrib(
        settings_data_node, 'Name')

    ManualOffsetsPath = nornir_buildmanager.volumemanager.mosaicbasenode.MosaicBaseNode.GetFilename(OutputTransformName,
                                                                                                    "_ManualOffsets",
                                                                                                    Ext=".csv")
    manual_offsets_data_node = nornir_buildmanager.volumemanager.datanode.DataNode.Create(Name="Manual Offsets",
                                                                                          Path=ManualOffsetsPath)
    [added_manual_offsets_node, manual_offsets_data_node] = TransformParentNode.UpdateOrAddChildByAttrib(
        manual_offsets_data_node, 'Name')

    settings = nornir_imageregistration.settings.GetOrSaveTranslateSettings(settings, settings_data_node.FullPath)

    TranslateReportPath = nornir_buildmanager.volumemanager.mosaicbasenode.MosaicBaseNode.GetFilename(
        OutputTransformName, "_TranslateReport", Ext=".json")
    translate_report_full_path = os.path.join(TransformParentNode.FullPath, TranslateReportPath)
    # The final relaxed graph translate used: one tab-separated row per edge (TranslateReport.save_graph).
    TranslateGraphPath = nornir_buildmanager.volumemanager.mosaicbasenode.MosaicBaseNode.GetFilename(
        OutputTransformName, "_Graph", Ext=".tsv")
    # Translate wrote a warp overlay here until the warp test became its own pipeline (WarpCheck, 2026-12-12).
    TranslateWarpPath = nornir_buildmanager.volumemanager.mosaicbasenode.MosaicBaseNode.GetFilename(
        OutputTransformName, "_Warp", Ext=".png")

    # Now that the settings file exists, check if we have offsets to load
    if not os.path.exists(manual_offsets_data_node.FullPath) and \
            not _RestoreManualOffsets(manual_offsets_data_node.FullPath, translate_report_full_path,
                                      OutputTransformNode, Logger):
        # The mosaic was built with manual offsets that are now gone and cannot be restored.
        # Rebuilding would silently drop them, so leave the existing mosaic alone.
        return None

    mosaic_offsets = _LoadManualOffsetsIfPresent(manual_offsets_data_node.FullPath)
    if mosaic_offsets is None:
        # Gone between the check and the open (a rename seen late over CIFS; Dominic 2616563, 2026-12-11): take
        # the missing-file path again rather than crash, so recorded offsets are restored, not dropped.
        if not _RestoreManualOffsets(manual_offsets_data_node.FullPath, translate_report_full_path,
                                     OutputTransformNode, Logger):
            return None
        mosaic_offsets = _LoadManualOffsetsIfPresent(manual_offsets_data_node.FullPath)

    if mosaic_offsets is not None:
        settings.known_offsets = mosaic_offsets
    else:
        nornir_imageregistration.settings.SaveMosaicOffsets(None, manual_offsets_data_node.FullPath)

    manual_offsets_checksum = nornir_imageregistration.settings.MosaicOffsetsChecksum(settings.known_offsets)

    if OutputTransformNode is not None:
        if OutputTransformNode.Locked:
            if Logger is not None:
                Logger.info("Skipping locked transform %s" % OutputTransformNode.FullPath)
            return None
        else:
            recorded_offsets_checksum = OutputTransformNode.attrib.get('ManualOffsetsChecksum')
            if recorded_offsets_checksum is not None:
                # Compare content, not timestamps: a restored or copied offsets file is newer
                # than the mosaic without being different from what built it.
                if recorded_offsets_checksum != manual_offsets_checksum:
                    OutputTransformNode.Clean(f"{manual_offsets_data_node.FullPath} manual offsets changed")
                    OutputTransformNode = None
            elif files.RemoveOutdatedFile(manual_offsets_data_node.FullPath, OutputTransformNode.FullPath):  # type: ignore[union-attr]
                # Mosaics built before the checksum was recorded fall back to the timestamp test.
                OutputTransformNode.Clean(f"{manual_offsets_data_node.FullPath} settings file was updated")
                OutputTransformNode = None

            if OutputTransformNode is not None and \
                    files.RemoveOutdatedFile(settings_data_node.FullPath, OutputTransformNode.FullPath):  # type: ignore[union-attr]
                OutputTransformNode.Clean(f"{settings_data_node.FullPath} settings file was updated")
                OutputTransformNode = None

    if OutputTransformNode is None:
        OutputTransformNode = nornir_buildmanager.volumemanager.transformnode.TransformNode.Create(
            Name=OutputTransformName, Path=OutputTransformPath, Type=MangledName,
            attrib={'InputImageDir': LevelNode.FullPath})
        OutputTransformNode.SetTransform(InputTransformNode)
        (SaveRequired, OutputTransformNode) = TransformParentNode.UpdateOrAddChildByAttrib(OutputTransformNode, 'Path')

    if not os.path.exists(OutputTransformNode.FullPath):
        # Tired of dealing with ir-refine-translate crashing when a tile is missing, load the mosaic and ensure the tile names are correct before running ir-refine-translate

        haveTempFile = False
        try:
            # Still strip missing tiles before ArrangeTilesWithTranslate; a mosaic that
            # names deleted images otherwise fails mid-arrange.
            tempMosaicFullPath = os.path.join(InputTransformNode.Parent.FullPath, "Temp" + InputTransformNode.Path)
            mfileObj = nornir_imageregistration.MosaicFile.Load(InputTransformNode.FullPath)
            if mfileObj is None:
                if Logger is not None:
                    Logger.warning("Could not load %s" % InputTransformNode.FullPath)
                return None

            invalidFiles = mfileObj.RemoveInvalidMosaicImages(LevelNode.FullPath)

            mosaicToLoadPath = InputTransformNode.FullPath
            if invalidFiles:
                haveTempFile = True
                mfileObj.Save(tempMosaicFullPath)
                mosaicToLoadPath = tempMosaicFullPath

            mosaicObj = nornir_imageregistration.Mosaic.LoadFromMosaicFile(mosaicToLoadPath)
            tileset = nornir_imageregistration.mosaic_tileset.CreateFromMosaic(mosaicObj,
                                                                               image_folder=LevelNode.FullPath,
                                                                               image_to_source_space_scale=LevelNode.Downsample)
            translate_report = nornir_imageregistration.TranslateReport()
            firstpass_translated_mosaicObj_tileset = tileset.ArrangeTilesWithTranslate(settings,
                                                                                       report=translate_report)

            firstpass_translated_mosaicObj_tileset.SaveMosaic(OutputTransformNode.FullPath)

            SaveRequired = SaveRequired or os.path.exists(OutputTransformNode.FullPath)

            # Settings staleness is handled by RemoveOutdatedFile above, manual offsets by this
            # content checksum. Do not write path-string DataChecksums as
            # TranslateSettingsChecksum / ManualMosaicOffsetsChecksum: they never change when
            # file contents change (#219).
            OutputTransformNode.attrib['ManualOffsetsChecksum'] = manual_offsets_checksum
            OutputTransformNode.attrib['ManualOffsetsCount'] = str(len(settings.known_offsets))
            OutputTransformNode.ResetChecksum()

            _SaveTranslateReport(translate_report, translate_report_full_path, TranslateReportPath,
                                 TransformParentNode, OutputTransformNode, Logger,
                                 graph_path=TranslateGraphPath, stale_warp_path=TranslateWarpPath)

            print("%s -> %s" % (OutputTransformNode.FullPath,
                                nornir_imageregistration.MosaicFile.LoadChecksum(OutputTransformNode.FullPath)))
        except Exception as e:
            OutputTransformNode.Clean(f"Exception generating mosaic tile translations:\n{e}")
            raise
        finally:
            try:
                if haveTempFile:
                    os.remove(tempMosaicFullPath)
            except FileNotFoundError:
                pass

    if SaveRequired or added_transform_settings_node or added_manual_offsets_node:
        nornir_pools.ReleaseStagePools()
        return TransformParentNode
    else:
        return None


def _LoadManualOffsetsIfPresent(offsets_path: str) -> list | None:
    """The offsets in *offsets_path*, or ``None`` when the file does not exist (checked by opening it)."""
    try:
        return nornir_imageregistration.settings.LoadMosaicOffsets(offsets_path)
    except FileNotFoundError:
        return None


def _RestoreManualOffsets(offsets_path: str, report_path: str, output_transform_node, Logger) -> bool:
    """Recreate a missing manual offsets file from the last translate report.

    :return: False when the existing mosaic was built with manual offsets that cannot be
        restored, so the caller must not rebuild it; True otherwise.
    """
    if os.path.exists(report_path):
        restored = nornir_imageregistration.translate_report.load_known_offsets(report_path)
        if restored:
            nornir_imageregistration.settings.SaveMosaicOffsets(restored, offsets_path)
            message = (f"Manual offsets file {offsets_path} was missing; restored {len(restored)} offsets "
                       f"from {report_path}")
            # A successful restore is routine (e.g. a copied volume without the offsets file), not an error.
            prettyoutput.Log(message)
            if Logger is not None:
                Logger.info(message)
            return True

    if output_transform_node is None:
        return True

    built_with = int(output_transform_node.attrib.get('ManualOffsetsCount', '0'))
    if built_with == 0:
        return True

    message = (f"Manual offsets file {offsets_path} is missing, and {output_transform_node.FullPath} was built "
               f"with {built_with} manual offsets that cannot be restored. Not rebuilding it; restore the "
               f"offsets file, or delete the mosaic to rebuild without them.")
    prettyoutput.LogErr(message)
    if Logger is not None:
        Logger.error(message)
    return False


def _SaveTranslateReport(report, report_full_path: str, report_path: str, transform_parent_node,
                         output_transform_node, Logger, *, graph_path: str, stale_warp_path: str | None = None) -> None:
    """Write the translate report and its graph beside the mosaic and surface a join that needs review.

    :param graph_path: File name of the graph (report.save_graph), in the report's folder.
    :param stale_warp_path: File name of the warp overlay translate wrote before the warp test moved to the
        WarpCheck pipeline; deleted, with its node, since it describes an older layout.
    """
    if stale_warp_path is not None:
        stale_full_path = os.path.join(os.path.dirname(report_full_path), stale_warp_path)
        if os.path.exists(stale_full_path):
            os.remove(stale_full_path)
        stale = transform_parent_node.GetChildByAttrib('Data', 'Name', 'Translate Warp')
        if stale is not None:
            transform_parent_node.remove(stale)

    report.save(report_full_path)
    report_node = nornir_buildmanager.volumemanager.datanode.DataNode.Create(Name="Translate Report",
                                                                             Path=report_path)
    transform_parent_node.UpdateOrAddChildByAttrib(report_node, 'Name')

    report.save_graph(os.path.join(os.path.dirname(report_full_path), graph_path))
    graph_node = nornir_buildmanager.volumemanager.datanode.DataNode.Create(Name="Translate Graph",
                                                                            Path=graph_path)
    transform_parent_node.UpdateOrAddChildByAttrib(graph_node, 'Name')

    if report.needs_review:
        output_transform_node.attrib['NeedsReview'] = '1'
        for reason in report.review_reasons:
            # A review flag, not a failure: the mosaic is written and NeedsReview marks it (a logged ERROR
            # turns the run FAILED for users; Dominic capture, 2026-12-10).
            message = f"{output_transform_node.FullPath} needs review: {reason}"
            prettyoutput.Log(message)
            if Logger is not None:
                Logger.warning(message)
    elif 'NeedsReview' in output_transform_node.attrib:
        del output_transform_node.attrib['NeedsReview']


def CheckTranslateWarping(TransformNode, FilterNode, Downsample: int, Logger=None,
                          seam_index_gap_fraction: float | None = None, sample_fraction: float | None = None,
                          min_sample_pairs: int | None = None, excess_scalar: float | None = None,
                          min_overlap: float | None = None, **kwargs):
    """Spot-check a translate mosaic for tissue warping between captures (nornir_imageregistration.warp_check).

    Writes ``<Transform>_WarpCheck.json`` beside the mosaic, and ``<Transform>_WarpCheck.png`` (the worst warped
    pair) when a pair is warped; the capture watcher posts their capture_warnings. Skipped when the report
    was made from the same mosaic (its checksum) with the same settings.
    """
    defaults = nornir_imageregistration.warp_check.WarpCheckSettings()
    settings = nornir_imageregistration.warp_check.WarpCheckSettings(
        seam_index_gap_fraction=defaults.seam_index_gap_fraction if seam_index_gap_fraction is None else float(seam_index_gap_fraction),
        sample_fraction=defaults.sample_fraction if sample_fraction is None else float(sample_fraction),
        min_sample_pairs=defaults.min_sample_pairs if min_sample_pairs is None else int(min_sample_pairs),
        excess_scalar=defaults.excess_scalar if excess_scalar is None else float(excess_scalar),
        min_overlap=min_overlap if min_overlap is None else float(min_overlap))
    level_node = FilterNode.TilePyramid.GetLevel(int(Downsample))
    if level_node is None:
        prettyoutput.Log(f"WarpCheck: {FilterNode.FullPath} has no tile level {Downsample}; skipped")
        return None

    parent = TransformNode.Parent
    report_path = nornir_buildmanager.volumemanager.mosaicbasenode.MosaicBaseNode.GetFilename(
        TransformNode.Name, "_WarpCheck", Ext=".json")
    image_path = nornir_buildmanager.volumemanager.mosaicbasenode.MosaicBaseNode.GetFilename(
        TransformNode.Name, "_WarpCheck", Ext=".png")
    stamp = f"{TransformNode.Checksum};{FilterNode.Name};{int(Downsample)};{dataclasses.astuple(settings)}"
    report_node = parent.GetChildByAttrib('Data', 'Name', 'Warp Check')
    if report_node is not None and report_node.attrib.get('InputStamp') == stamp and os.path.exists(report_node.FullPath):
        return None

    report_full_path = os.path.join(parent.FullPath, report_path)
    report = nornir_imageregistration.warp_check.check_mosaic(
        TransformNode.FullPath, level_node.FullPath, level_node.Downsample, report_full_path,
        warp_image_path=os.path.join(parent.FullPath, image_path), settings=settings)

    report_node = nornir_buildmanager.volumemanager.datanode.DataNode.Create(Name="Warp Check", Path=report_path)
    (_, report_node) = parent.UpdateOrAddChildByAttrib(report_node, 'Name')
    report_node.attrib['InputStamp'] = stamp
    image_node = parent.GetChildByAttrib('Data', 'Name', 'Warp Check Image')
    if report.warp_image is not None:
        if image_node is None:
            parent.UpdateOrAddChildByAttrib(
                nornir_buildmanager.volumemanager.datanode.DataNode.Create(Name="Warp Check Image", Path=image_path),
                'Name')
    elif image_node is not None:
        parent.remove(image_node)

    for warning in report.capture_warnings:
        # About the capture, not the layout: logged as a warning, no NeedsReview.
        message = f"{TransformNode.FullPath}: {warning}"
        prettyoutput.Log(message)
        if Logger is not None:
            Logger.warning(message)
    return parent


#
# def TranslateTransform_IrTools(Parameters, TransformNode, FilterNode, RegistrationDownsample, Logger, **kwargs):
#     '''@ChannelNode'''
#     MaxOffsetX = Parameters.get('MaxOffsetX', 0.1)
#     MaxOffsetY = Parameters.get('MaxOffsetY', 0.1)
#     BlackMaskX = Parameters.get('BlackMaskX', None)
#     BlackMaskY = Parameters.get('BlackMaskY', None)
# 
#     OutputTransformName = kwargs.get('OutputTransform', 'Translated_' + TransformNode.Name)
#     InputTransformNode = TransformNode
# 
#     [added_level, LevelNode] = FilterNode.TilePyramid.GetOrCreateLevel(RegistrationDownsample)
# 
#     MangledName = misc.GenNameFromDict(Parameters)
# 
#     if MaxOffsetX < 1:
#         MaxOffsetX = MaxOffsetX * 100
# 
#     if MaxOffsetY < 1:
#         MaxOffsetY = MaxOffsetY * 100
# 
#     MaxOffsetString = ''
#     if (not MaxOffsetX is None) and (not MaxOffsetY is None):
#         MaxOffsetString = ' -max_offset ' + str(MaxOffsetX) + '%% ' + str(MaxOffsetY) + '%% '
# 
#     BlackMaskString = ''
#     if (not BlackMaskX is None) and (not BlackMaskY is None):
#         BlackMaskString = '-black_mask ' + str(BlackMaskX) + '%% ' + str(BlackMaskY) + '%% '
# 
#     # Check if there is an existing prune map, and if it exists if it is out of date
#     TransformParentNode = TransformNode.Parent
# 
#     SaveRequired = added_level
# 
#     OutputTransformNode = TransformParentNode.GetChildByAttrib('Transform', 'Path', VolumeManagerETree.MosaicBaseNode.GetFilename(OutputTransformName, MangledName))
#     if OutputTransformNode is None:
#         OutputTransformNode = VolumeManagerETree.TransformNode.Create(Name=OutputTransformName, Path=OutputTransformPath, Type=MangledName, attrib={'InputImageDir' : LevelNode.FullPath})
#         OutputTransformNode.SetTransform(InputTransformNode)
#         (SaveRequired, OutputTransformNode) = TransformParentNode.UpdateOrAddChildByAttrib(OutputTransformNode, 'Path')
#     elif OutputTransformNode.Locked:
#         Logger.info("Skipping locked transform %s" % OutputTransformNode.FullPath)
#         return None
# 
#     if not os.path.exists(OutputTransformNode.FullPath):
# 
#         # Tired of dealing with ir-refine-translate crashing when a tile is missing, load the mosaic and ensure the tile names are correct before running ir-refine-translate
#         try:
#             mosaicFullPath = os.path.join(InputTransformNode.Parent.FullPath, "Temp" + InputTransformNode.Path)
#             mfileObj = nornir_imageregistration.MosaicFile.Load(InputTransformNode.FullPath)
#             invalidFiles = mfileObj.RemoveInvalidMosaicImages(LevelNode.FullPath)
#             if invalidFiles:
#                 mfileObj.Save(mosaicFullPath)
#             else:
#                 shutil.copy(InputTransformNode.FullPath, mosaicFullPath)
# 
#             CmdLineTemplate = "ir-refine-translate -load %(InputMosaic)s -save %(OutputMosaic)s -image_dir %(ImageDir)s -noclahe  -sp " + str(LevelNode.Downsample) + MaxOffsetString + BlackMaskString
#             cmd = CmdLineTemplate % {'InputMosaic' : mosaicFullPath, 'OutputMosaic' : OutputTransformNode.FullPath, 'ImageDir' : LevelNode.FullPath}
#             prettyoutput.CurseString('Cmd', cmd)
#             NewP = subprocess.Popen(cmd + " && exit", shell=True, stdout=subprocess.PIPE)
#             ProcessOutputInterceptor.Intercept(ProgressOutputInterceptor(NewP))
#             OutputTransformNode.cmd = cmd
# 
#             if os.path.exists(OutputTransformNode.FullPath):
#                 stats = os.stat(OutputTransformNode.FullPath)
#                 if stats.st_size == 0:
#                     os.remove(OutputTransformNode.FullPath)
#                     errmsg = "ir-refine-translate output zero size translate file.  Output deleted: " + OutputTransformNode.FullPath
#                     Logger.error(errmsg)
# 
#                     # raise Exception(errmsg)
#                 else:
#                     # Thigs are OK, translate to a zero origin.
#                     TransformNodeToZeroOrigin(OutputTransformNode)
# 
#             SaveRequired = os.path.exists(OutputTransformNode.FullPath)
# 
#         finally:
#             if os.path.exists(mosaicFullPath):
#                 os.remove(mosaicFullPath)
# 
#     if SaveRequired:
#         return TransformParentNode
#     else:
#         return None


#: The pipeline argument (dest) behind each GridTransform setting.  A setting whose argument the command line did not
#: give is read back from the existing output transform's Type, so a re-run keeps it (q001169).
_GRID_SETTING_ARGUMENTS = {'Cell': 'CellArea', 'MeshWidth': 'MeshSize', 'MeshHeight': 'MeshSize',
                           'Threshold': 'DisplacementThreshold', 'it': 'RefineIterations', 'sp': 'Downsample'}


def _ParseSettingValue(text: str) -> int | float | str | None:
    """Convert one value written by ``misc.GenNameFromDict`` back to a number, None or string."""
    if text == 'None':
        return None
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return text


def _SettingsFromType(transform_type: str, keys) -> dict | None:
    """Read the settings ``misc.GenNameFromDict`` wrote into a transform Type back into a dict.

    ``keys`` are the setting names; the Type holds them sorted, each as its first three letters and the value.
    Returns None when the Type does not hold exactly those keys (another settings layout).
    """
    if transform_type is None or not transform_type.startswith('_'):
        return None
    tokens = transform_type[1:].split('_')
    sorted_keys = sorted(keys)
    if len(tokens) != len(sorted_keys):
        return None
    settings = {}
    for key, token in zip(sorted_keys, tokens):
        prefix = key[:3]
        if not token.startswith(prefix):
            return None
        settings[key] = _ParseSettingValue(token[len(prefix):])
    return settings


def GridTransform(Parameters, TransformNode, FilterNode, RegistrationDownsample, Logger, **kwargs):
    """@ChannelNode

    One ``<Transform Name=OutputTransform>`` per channel (q001169, James: locked-wins):

    - A locked transform of that name is kept whatever settings were passed; no sibling with another Type is made.
    - Settings whose arguments the command line did not give (``ExplicitArguments``) are read from an existing
      transform of that name, so a re-run with defaults refines that one instead of adding a default sibling.
      ``ExplicitArguments`` None (unknown) uses the passed settings as given.
    - Explicit settings that differ from an unlocked transform of that name replace it (q001263, James: "replace"):
      once the new transform's file is written, the old node and its .mosaic are cleaned. Stages built from the old
      transform rebuild through their recorded input checksums. ``ExplicitArguments`` None counts as explicit.
    """
    Parameters = dict(Parameters)
    OutputTransformName = kwargs.get('OutputTransform', 'Refined_' + TransformNode.Name)
    TransformParentNode = TransformNode.Parent
    existing_outputs = list(TransformParentNode.GetChildrenByAttrib('Transform', 'Name', OutputTransformName))

    locked_output = next((t for t in existing_outputs if t.Locked), None)
    if locked_output is not None:
        prettyoutput.Log(f"Keeping locked transform {locked_output.FullPath} with its settings {locked_output.Type}; "
                         f"settings passed to this run are not used")
        return None

    explicit_arguments = kwargs.get('ExplicitArguments', None)
    replace_existing = explicit_arguments is None or not set(explicit_arguments).isdisjoint(
        _GRID_SETTING_ARGUMENTS.values())
    if explicit_arguments is not None and existing_outputs:
        existing_output = existing_outputs[0]
        Parameters['sp'] = int(RegistrationDownsample)
        existing_settings = _SettingsFromType(existing_output.Type, Parameters.keys())
        if existing_settings is None:
            Logger.warning("Cannot read the settings of %s from its Type %s; using the settings passed",
                           existing_output.FullPath, existing_output.Type)
        else:
            for key, value in existing_settings.items():
                if _GRID_SETTING_ARGUMENTS.get(key) not in explicit_arguments:
                    Parameters[key] = value
            RegistrationDownsample = Parameters['sp']

    Iterations = Parameters.get('it', 10)
    Cell = Parameters.get('Cell', None)
    MeshWidth = Parameters.get('MeshWidth',
                               8)  # These should be large enough numbers that there is overlap between cells, ~50% though 25% is often used for speed.
    MeshHeight = Parameters.get('MeshHeight', 8)
    Threshold = Parameters.get('Threshold', None)

    InputTransformNode = TransformNode

    (Valid, Reason) = InputTransformNode.IsValid()
    if not Valid:
        Logger.warning("Skipping refinement of invalid transform %s\n%s" % (InputTransformNode.FullPath, Reason))
        return None

    [added_level, LevelNode] = FilterNode.TilePyramid.GetOrCreateLevel(RegistrationDownsample)

    Parameters['sp'] = int(RegistrationDownsample)

    OutputTransformName = kwargs.get('OutputTransform', 'Refined_' + InputTransformNode.Name)

    MangledName = misc.GenNameFromDict(Parameters)

    PixelSpacing = int(LevelNode.Downsample)

    # Check if there is an existing prune map, and if it exists if it is out of date
    TransformParentNode = InputTransformNode.Parent

    SaveRequired = added_level

    OutputTransformPath = nornir_buildmanager.volumemanager.mosaicbasenode.MosaicBaseNode.GetFilename(
        OutputTransformName, MangledName)
    OutputTransformNode = transforms.LoadOrCleanExistingTransformForInputTransform(channel_node=TransformParentNode,
                                                                                   InputTransformNode=InputTransformNode,
                                                                                   OutputTransformPath=OutputTransformPath)
    if OutputTransformNode is None:
        OutputTransformNode = nornir_buildmanager.volumemanager.transformnode.TransformNode.Create(
            Name=OutputTransformName, Path=OutputTransformPath, Type=MangledName,
            attrib={'InputImageDir': LevelNode.FullPath})
        OutputTransformNode.SetTransform(InputTransformNode)
        (SaveRequired, OutputTransformNode) = TransformParentNode.UpdateOrAddChildByAttrib(OutputTransformNode, 'Path')
    elif OutputTransformNode.Locked:
        Logger.info("Skipping locked transform %s" % OutputTransformNode.FullPath)
        return None

    orchestrator = TransformRefineOrchestrator(logger=Logger)
    decision = orchestrator.should_skip_refine(InputTransformNode, OutputTransformNode)
    if decision.skip and os.path.exists(OutputTransformNode.FullPath):
        Logger.info("Skipping mosaic grid refine; %s: %s", decision.reason, OutputTransformNode.FullPath)
    elif not decision.skip and os.path.exists(OutputTransformNode.FullPath):
        orchestrator.invalidate_stale_output(OutputTransformNode, decision.reason)
        OutputTransformNode = transforms.LoadOrCleanExistingTransformForInputTransform(
            channel_node=TransformParentNode,
            InputTransformNode=InputTransformNode,
            OutputTransformPath=OutputTransformPath)
        if OutputTransformNode is None:
            OutputTransformNode = nornir_buildmanager.volumemanager.transformnode.TransformNode.Create(
                Name=OutputTransformName, Path=OutputTransformPath, Type=MangledName,
                attrib={'InputImageDir': LevelNode.FullPath})
            OutputTransformNode.SetTransform(InputTransformNode)
            (SaveRequired, OutputTransformNode) = TransformParentNode.UpdateOrAddChildByAttrib(
                OutputTransformNode, 'Path')

    if not os.path.exists(OutputTransformNode.FullPath):
        try:
            cell_size = None if Cell is None else (int(Cell), int(Cell))
            # RefineGridMosaic expects (rows, cols)
            mesh_shape = (int(MeshHeight), int(MeshWidth))
            displacement_threshold = 1.0 if Threshold is None else float(Threshold)
            image_scale = 1.0 / float(PixelSpacing)

            # Another pipeline can fill the shared GPU for hours (Dominic 2616567 on build2, 2026-12-12: RC lanes held
            # 23.6 of 24 GB and refine's prewarp upload failed). RefineGridMosaic loads its own inputs from the
            # paths, so on GPU out of memory it is run again on NumPy, as Assemble and CreateBlobFilter are.
            refined_mosaic, diagnostics = _run_with_numpy_fallback(
                lambda: nornir_imageregistration.RefineGridMosaic(
                    InputTransformNode.FullPath,
                    LevelNode.FullPath,
                    iterations=int(Iterations),
                    cell_size=cell_size,
                    mesh_shape=mesh_shape,
                    displacement_threshold=displacement_threshold,
                    imageScale=image_scale,
                    return_diagnostics=True,
                ),
                f"RefineGridMosaic {InputTransformNode.FullPath}", Logger)

            refined_mosaic.SaveToMosaicFile(OutputTransformNode.FullPath)

            OutputTransformNode.cmd = (
                "python:nornir_imageregistration.RefineGridMosaic("
                f"input='{InputTransformNode.FullPath}', image_dir='{LevelNode.FullPath}', "
                f"iterations={int(Iterations)}, cell_size={cell_size}, mesh_shape={mesh_shape}, "
                f"displacement_threshold={displacement_threshold:g}, imageScale={image_scale:g})"
            )
            OutputTransformNode.SetTransform(InputTransformNode)
            SaveRequired = True

            last_displacement = (
                diagnostics.average_displacement_per_iteration[-1]
                if diagnostics.average_displacement_per_iteration
                else 0.0
            )
            last_max = (
                diagnostics.max_displacement_per_iteration[-1]
                if diagnostics.max_displacement_per_iteration
                else 0.0
            )
            section_node = TransformParentNode.FindParent('Section')
            section_number = section_node.Number if section_node is not None else '?'
            # prettyoutput.Log prints the summary without -debug too (Docs RC round 40, 2026-12-07).
            prettyoutput.Log(
                f"Section {section_number}: RefineGridMosaic completed {diagnostics.iterations_completed} pass(es), "
                f"converged={diagnostics.converged}, last mean displacement={last_displacement:g}, "
                f"max={last_max:g}: {OutputTransformNode.FullPath}")

            TransformNodeToZeroOrigin(OutputTransformNode)
        except Exception as e:
            OutputTransformNode.Clean(f"Exception generating mosaic grid transform:\n{e}")
            raise

    if replace_existing and os.path.exists(OutputTransformNode.FullPath):
        for replaced in existing_outputs:
            if replaced is OutputTransformNode or replaced.Path == OutputTransformNode.Path:
                continue
            Logger.info("Replacing %s (settings %s) with %s (settings %s): new settings replace an unlocked %s",
                        replaced.FullPath, replaced.Type, OutputTransformNode.FullPath, OutputTransformNode.Type,
                        OutputTransformName)
            replaced.Clean(f"Replaced by {OutputTransformNode.Path}, refined with the settings passed (q001263)")
            SaveRequired = True

    if SaveRequired:
        nornir_pools.ReleaseStagePools()
        return TransformParentNode
    else:
        return None


def CompressTransforms(Parameters, TransformNode, **kwargs):
    """Rewrite the provided transform node to represent the same data with less text
       This will change the checksum of the transform, so it may cause portions of the
       pipeline to execute again if used unwisely"""

    if TransformNode is None:
        return

    if 'Compressed' in TransformNode.attrib:
        return

    # A locked transform stays byte-identical: %g compression moves coordinates of 100000 px or more (C13-B001).
    if TransformNode.Locked:
        prettyoutput.Log("Skipping compression of locked transform: " + TransformNode.FullPath)
        return

    prettyoutput.CurseString('Stage', "CompressTransform")

    if not os.path.exists(TransformNode.FullPath):
        prettyoutput.Log("Input transform file not found: " + TransformNode.FullPath)
        return

    InputFileFullPath = TransformNode.FullPath
    MosaicBaseName = os.path.basename(InputFileFullPath)
    TempMosaicFilename = 'Temp_' + MosaicBaseName
    TempMosaicFileFullPath = os.path.join(os.path.dirname(InputFileFullPath), TempMosaicFilename)

    mFile = nornir_imageregistration.MosaicFile.Load(InputFileFullPath)
    mFile.CompressTransforms()
    mFile.Save(TempMosaicFileFullPath)

    if os.path.exists(TempMosaicFileFullPath):
        shutil.move(TempMosaicFileFullPath, InputFileFullPath)
        TransformNode.ResetChecksum()
        TransformNode.Compressed = True

    return TransformNode.Parent
