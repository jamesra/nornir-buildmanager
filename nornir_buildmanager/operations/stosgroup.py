'''
Created on Dec 15, 2016

@author: James Anderson

Operations to manipulate or report on the volume.

'''
import os
import shutil

import nornir_buildmanager.volumemanager
from nornir_buildmanager.exceptions import NornirUserException
from nornir_imageregistration.files import stosfile


def CreateStosGroup(GroupName, BlockNode, Downsample, **kwargs):
    (created, stos_group) = BlockNode.GetOrCreateStosGroup(GroupName, Downsample)
    if created:
        print("Created stos group {0} with transforms downsampled by {1}".format(GroupName, str(Downsample)))
        return BlockNode
    else:
        print("Stos group {0} already exists".format(GroupName))
        return None


def RemoveStosGroup(GroupName: str, BlockNode, Downsample, **kwargs):
    """Remove the stos group named ``GroupName`` at ``Downsample``.

    The pipeline builds ``GroupName`` from ``-StosGroup`` and ``-Downsample`` (Grid + 16 = Grid16). A name that
    matches no group raises, listing the groups that exist, so a wrong ``-Downsample`` does not pass silently.
    """
    removed = BlockNode.RemoveStosGroup(GroupName, Downsample)
    if removed:
        print("Removed Stos group {0} with transforms downsampled by {1}".format(GroupName, str(Downsample)))
        return BlockNode

    existing = sorted(f"{sg.Name} (-Downsample {sg.Downsample:g})" for sg in BlockNode.StosGroups)
    raise NornirUserException(
        f"Stos group {GroupName} with downsample {Downsample} does not exist in block {BlockNode.Name}. "
        "The group name is -StosGroup followed by -Downsample (e.g. -StosGroup Grid -Downsample 16 removes Grid16). "
        f"Existing stos groups: {', '.join(existing) if existing else 'none'}")


def _require_stos_group(BlockNode, GroupName: str, Downsample: float):
    """The block's stos group named ``GroupName`` at ``Downsample``; a missing group raises, listing those that exist.

    Docs RC (2026-12-06): a mistyped group name printed a line (or created the group) and exited 0.
    """
    stos_group = BlockNode.GetStosGroup(GroupName, Downsample)
    if stos_group is not None:
        return stos_group

    existing = sorted(f"{sg.Name} (-Downsample {sg.Downsample:g})" for sg in BlockNode.StosGroups)
    raise NornirUserException(
        f"Stos group {GroupName} with downsample {Downsample} does not exist in block {BlockNode.Name}. "
        f"Existing stos groups: {', '.join(existing) if existing else 'none'}")


def ListStosGroups(BlockNode, **kwargs):
    print("Slice-to-Slice Transform Groups")
    print("")
    sortedGroups = sorted(BlockNode.StosGroups, key=lambda sg: sg.Name)

    for group in sortedGroups:
        print(group.SummaryString)
    print("")


def ListGroupSectionMappings(BlockNode, GroupName, Downsample, **kwargs):
    """Print each transform of a stos group; a transform whose .stos file is gone is marked MISSING FILE.

    The listing reads the metadata only and does not validate it. The registration stages rebuild a pair whose
    .stos is missing on their next run.
    """
    print("Slice-to-Slice Transform Groups")
    print("")
    StosGroup = _require_stos_group(BlockNode, GroupName, Downsample)

    print("{0:s}{1:s}{2:s}".format('Mapped'.ljust(30), 'Control'.ljust(30), 'Type'.ljust(10)))
    print("{0:s}{1:s}{2:s}{3:s}{4:s}{5:s}".format('Section'.ljust(10), 'Channel'.ljust(10), 'Filter'.ljust(10),
                                                  'Section'.ljust(10), 'Channel'.ljust(10), 'Filter'.ljust(10)))

    for transforms in [sm.Transforms for sm in
                       sorted(StosGroup.SectionMappings, key=lambda sm: sm.MappedSectionNumber)]:
        for t in transforms:
            missing = '' if os.path.exists(t.FullPath) else f"MISSING FILE {t.FullPath}"
            print("{0:s}{1:s}{2:s}{3:s}{4:s}{5:s}{6:s}{7:s}".format(repr(t.MappedSectionNumber).ljust(10),
                                                                    t.MappedChannelName.ljust(10),
                                                                    t.MappedFilterName.ljust(10),
                                                                    repr(t.ControlSectionNumber).ljust(10),
                                                                    t.ControlChannelName.ljust(10),
                                                                    t.ControlFilterName.ljust(10),
                                                                    t.Type.ljust(10),
                                                                    missing).rstrip())

    print("")


def CopyStosGroup(BlockNode, SourceGroupName, TargetGroupName, Downsample, **kwargs):
    '''
    @param Downsample int: The downsample level to copy
    
    Copy the transforms from one stos group to another.  If the target group does not exist it is created.
    A source group that does not exist raises, listing the groups that do; it is never created.
    :param BlockNode:
    :param SourceGroupName:
    :param TargetGroupName:
    :param Downsample:
    '''
    SourceGroup = _require_stos_group(BlockNode, SourceGroupName, Downsample)
    (created_target, TargetGroup) = BlockNode.GetOrCreateStosGroup(TargetGroupName, Downsample)

    for sourceSectionMapping in SourceGroup.SectionMappings:
        (created_mapping, targetSectionMapping) = TargetGroup.GetOrCreateSectionMapping(
            sourceSectionMapping.MappedSectionNumber)
        CopySectionMappingTransforms(sourceSectionMapping, targetSectionMapping)

    return TargetGroup


def CopySectionMappingTransforms(SourceMapping, TargetMapping):
    '''
    Copy the transforms from the source mapping to the target mapping
    '''
    SourceGroup = SourceMapping.Parent
    TargetGroup = TargetMapping.Parent
    BlockNode = SourceGroup.FindParent('Block')

    for source_transform in SourceMapping.Transforms:
        # Copy the file that 
        ControlFilter = BlockNode.GetSection(source_transform.ControlSectionNumber).GetChannel(
            source_transform.ControlChannelName).GetFilter(source_transform.ControlFilterName)
        MappedFilter = BlockNode.GetSection(source_transform.MappedSectionNumber).GetChannel(
            source_transform.MappedChannelName).GetFilter(source_transform.MappedFilterName)

        # Remove the existing transform and replace it
        TargetTransform = TargetGroup.GetStosTransformNode(ControlFilter, MappedFilter)
        if not TargetTransform is None:
            TargetTransform.Clean()
            TargetTransform = None

        # Copy the transform file itself
        SourceStosFullpath = source_transform.FullPath
        TargetStosFilename = os.path.basename(SourceStosFullpath)
        os.makedirs(TargetGroup.FullPath, exist_ok=True)
        shutil.copy(SourceStosFullpath, os.path.join(TargetGroup.FullPath, TargetStosFilename))

        # The node's Path is relative to the group folder, as in ImportStos; a full path would be stored as-is.
        TargetGroup.GetOrCreateStosTransformNode(ControlFilter, MappedFilter, source_transform.Type, TargetStosFilename)


def ImportStos(InputStosFullpath, BlockNode, GroupName,
               ControlSectionNumber, ControlChannelName, ControlFilterName, ControlDownsample,
               MappedSectionNumber, MappedChannelName, MappedFilterName, MappedDownsample, Type, **kwargs):
    '''
    Import a .stos file into the stos group.
    
    Corrects any difference between downsampling of control and mapped images in the transform.  The control downsample level 
    is maintained, and the mapped points are transformed to match the control space.
    '''

    StosGroup = _require_stos_group(BlockNode, GroupName, ControlDownsample)

    # Copy the original stos file to a subdirectory under the StosGroup
    OriginalsFullPath = os.path.join(StosGroup.FullPath, 'Originals')
    os.makedirs(OriginalsFullPath, exist_ok=True)

    OriginalCopyFullPath = os.path.join(OriginalsFullPath, os.path.basename(InputStosFullpath))
    shutil.copy(InputStosFullpath, OriginalCopyFullPath)

    # Create the Transform meta-data and copy the file into the StosGroup
    ControlFilter = BlockNode.GetSection(ControlSectionNumber).GetChannel(ControlChannelName).GetFilter(
        ControlFilterName)
    MappedFilter = BlockNode.GetSection(MappedSectionNumber).GetChannel(MappedChannelName).GetFilter(MappedFilterName)

    OutputFilename = nornir_buildmanager.volumemanager.StosGroupNode.GenerateStosFilename(ControlFilter, MappedFilter)
    OutputFileFullPath = os.path.join(StosGroup.FullPath, OutputFilename)

    # Copy the STOS file into the StosGroup directory
    if ControlDownsample != MappedDownsample:
        # Adjust the mappedDownsample to match the control downsample
        stos = stosfile.StosFile.Load(InputStosFullpath)
        adjustedStos = stos.EqualizeStosGridPixelSpacing(ControlDownsample, MappedDownsample,
                                                         MappedFilter.GetOrCreateImage(ControlDownsample).FullPath,
                                                         MappedFilter.GetOrCreateMaskImage(ControlDownsample).FullPath,
                                                         False)
        adjustedStos.Save(OutputFileFullPath, True)
    else:
        shutil.copy(InputStosFullpath, OutputFileFullPath)

    _PointStosAtFilterImages(OutputFileFullPath, ControlFilter, MappedFilter, ControlDownsample)

    StosGroup.GetOrCreateSectionMapping(MappedSectionNumber)
    stosTransformNode = StosGroup.GetOrCreateStosTransformNode(ControlFilter, MappedFilter, Type, OutputFilename)

    return StosGroup


def _PointStosAtFilterImages(StosFullPath: str, ControlFilter, MappedFilter, Downsample: int) -> bool:
    """Rewrite the image and mask lines of an imported .stos to name the group's filter images at *Downsample*.

    A copied .stos keeps the paths it was saved with, which are relative to the folder it was saved in; from the
    StosGroup folder they name missing files (RC1_Crush Brute32, 2026-11-12). Masks are rewritten only when the
    .stos has mask lines and both filters have a mask imageset. Returns True when the file changed.
    """
    from nornir_buildmanager.operations.block import UpdateStosImagePaths

    control_mask = mapped_mask = None
    if ControlFilter.MaskImageset is not None and MappedFilter.MaskImageset is not None:
        control_mask = ControlFilter.MaskImageset.GetOrPredictImageFullPath(Downsample)
        mapped_mask = MappedFilter.MaskImageset.GetOrPredictImageFullPath(Downsample)
    return UpdateStosImagePaths(StosFullPath,
                                ControlFilter.Imageset.GetOrPredictImageFullPath(Downsample),
                                MappedFilter.Imageset.GetOrPredictImageFullPath(Downsample),
                                control_mask, mapped_mask)


if __name__ == '__main__':
    pass
