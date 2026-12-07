'''
Created on May 15, 2015

@author: u0490822

All the code, often throwaway, to migrate from one version to another.
'''

from __future__ import annotations

import datetime
import glob
import logging
import os
import re
from typing import Iterator

import nornir_buildmanager.volumemanager as volumemanager
import nornir_buildmanager.volumemanager.inputtransformhandler
import nornir_imageregistration
import nornir_imageregistration.files
import nornir_shared.files
from nornir_shared import prettyoutput

from nornir_buildmanager.exceptions import NornirUserException

from nornir_buildmanager.volumemanager.xcontainerelementwrapper import XContainerElementWrapper
from nornir_buildmanager.volumemanager.xresourceelementwrapper import XResourceElementWrapper


def GetTileNumber(filename: str) -> int:
    (tile_number_str, ext) = os.path.splitext(os.path.basename(filename))
    return int(tile_number_str)


def GetTileFormatString(tilefilename: str) -> str:
    basename = os.path.basename(tilefilename)
    (basename, extension) = os.path.splitext(basename)

    min_digits = len(basename)
    file_format = '%' + '0%dd%s' % (min_digits, extension)
    return file_format


def GetListOfTileNumbers(tile_filenames: list[str]) -> list[int]:
    tile_number_list = []
    for tile_filename in tile_filenames:
        tile_number = GetTileNumber(tile_filename)
        tile_number_list.append(tile_number)

    tile_number_list.sort()
    return tile_number_list


# -------------------------------------
# Begin Fix transform numbering section

def RenumberTransformTilesToStartAtZero(transform_node, **kwargs):
    '''
    
    '''
    (junk, ext) = os.path.splitext(transform_node.FullPath)
    if ext != '.mosaic':
        return

    mFile = nornir_imageregistration.files.MosaicFile.Load(transform_node.FullPath)
    sorted_keys = sorted(mFile.ImageToTransformString.keys())

    firstTileNumber = GetTileNumber(sorted_keys[0])
    # We only make the first number zero if the the first tile is 1
    if firstTileNumber != 1:
        return

    tile_format = GetTileFormatString(sorted_keys[0])

    tile_number_list = GetListOfTileNumbers(sorted_keys)

    for tile_number in tile_number_list:
        original_key = tile_format % tile_number
        new_tile_name = tile_format % (tile_number - 1)

        transform = mFile.ImageToTransformString[original_key]
        del mFile.ImageToTransformString[original_key]
        if new_tile_name in mFile.ImageToTransformString:
            print("Tile %s already exists in mosaic %s" % (new_tile_name, transform_node.FullPath))

        mFile.ImageToTransformString[new_tile_name] = transform

    mFile.Save(transform_node.FullPath)
    print("Updated tile numbering for %s" % transform_node.FullPath)

    # return transform_node.Parent


# End fix transform numbering section
# -----------------------------------

# -------------------------------------------------------
# Begin Fix tile numbering section

def FixFileNumbering(files_list):
    '''
    Ensure filenames start at zero
    '''

    sorted_files = sorted(files_list)
    tile_number = GetTileNumber(sorted_files[0])
    if tile_number == 0:
        return

    dirname = os.path.dirname(sorted_files[0])
    file_format = GetTileFormatString(sorted_files[0])

    tile_number_list = GetListOfTileNumbers(sorted_files)

    # OK, we need to decrement every tile number by one.
    First = True
    for tile_number in tile_number_list:
        InputFilename = os.path.join(dirname, file_format % tile_number)
        adjusted_tile_number = tile_number - 1

        OutputFilename = os.path.join(dirname, file_format % adjusted_tile_number)
        if First:
            print("%s -> %s" % (InputFilename, OutputFilename))
            First = False

        if os.path.exists(OutputFilename):
            print("Cannot rename files %s -> %s" % (InputFilename, OutputFilename))
            return
        else:
            os.rename(InputFilename, OutputFilename)


def MoveTilesToStartAtZero(tile_pyramid_node, **kwargs):
    for level_node in tile_pyramid_node.Levels:
        tile_list = glob.glob(os.path.join(level_node.FullPath, '*' + tile_pyramid_node.ImageFormatExt))

        FixFileNumbering(tile_list)


# End Fix tile numbering section
# -------------------------------------------------------


def _MapTransformToCurrentType(transform_node, name, old_type, new_type):
    '''Rename a transform if it matches the name parameter.  Adjust both the path and type attributes'''

    if transform_node.Name != name:
        return False

    if transform_node.Type != old_type:
        return False

    (filename, ext) = os.path.splitext(transform_node.Path)
    transform_node.Type = new_type
    new_path = transform_node.Name + new_type + ext

    if os.path.exists(transform_node.FullPath):
        output_transform_path = os.path.join(transform_node.Parent.FullPath, new_path)
        if os.path.exists(output_transform_path):
            os.remove(transform_node.FullPath)
        else:
            os.rename(transform_node.FullPath, os.path.join(transform_node.Parent.FullPath, new_path))
            transform_node.Path = new_path

    return True


def MigrateChannel_1p2_to_1p3(channel_node, **kwargs):
    for transform_node in channel_node.findall('Transform'):
        MigrateTransforms_1p2_to_1p3(transform_node)

    print("Saving %s" % channel_node.Parent.FullPath)
    return channel_node


def MigrateTransforms_1p2_to_1p3(transform_node, **kwargs):
    '''Update the checksums to use the new algorithm.  Then rename grid transforms to use the sorted type name'''

    if not os.path.exists(transform_node.FullPath):
        transform_node.Clean()
        return transform_node.Parent

    original_checksum = transform_node.Checksum
    original_type = transform_node.Type

    transform_node.ResetChecksum()
    transform_node.Locked = True

    _MapTransformToCurrentType(transform_node, name='Grid', old_type='_Cel128_Mes8_sp4_Mes8_Thr0.25',
                               new_type='_Cel128_Mes8_Mes8_Thr0.25_it10_sp4')
    _MapTransformToCurrentType(transform_node, name='Grid', old_type='_Cel96_Mes8_sp4_Mes8_Thr0.5',
                               new_type='_Cel128_Mes8_Mes8_Thr0.25_it10_sp4')

    # All done changing the transforms meta-data.  Now update transforms which depend on us with correct information
    for dependent in nornir_buildmanager.volumemanager.inputtransformhandler.InputTransformHandler.EnumerateTransformDependents(
            transform_node.Parent, original_checksum, original_type, recursive=True):
        if dependent.HasInputTransform:
            dependent.SetTransform(transform_node)

    return transform_node.Parent


#-------------------------------------------------------------------

#: Rigid .stos files written before this date store the angle with the opposite sign.
ANGLE_CONVENTION_CUTOFF: datetime.datetime = datetime.datetime(2023, 11, 28)


def RequireStosGroupMatch(block_node: volumemanager.BlockNode, StosGroupRegEx: str, **kwargs) -> None:
    """Raise, listing the block's stos groups, when no group name matches *StosGroupRegEx*.

    Matches the way RequireMatch does: ``*`` is every group, anything else is ``re.match`` on the name.
    """
    names = [str(group.Name) for group in block_node.findall('StosGroup')]
    if StosGroupRegEx == '*' or any(re.match(StosGroupRegEx, name) for name in names):
        return

    raise NornirUserException(
        f"No stos group in block {block_node.Name} matches '{StosGroupRegEx}'. "
        f"Existing groups: {', '.join(sorted(names)) or '(none)'}")


def _created_after_angle_change(transform_node: volumemanager.TransformNode) -> bool:
    """True when the node's CreationDate shows it was made with the current angle convention."""
    datestr = transform_node.attrib.get('CreationDate', None)
    if datestr is None:
        return False
    try:
        created = datetime.datetime.fromisoformat(str(datestr))
    except ValueError:
        return False
    return created.replace(tzinfo=None) >= ANGLE_CONVENTION_CUTOFF


def _is_rigid_stos(filename: str) -> bool:
    """True when the .stos file holds a rigid transform (the only kind the angle migration changes)."""
    obj = nornir_imageregistration.files.StosFile.Load(filename)
    if obj.Transform is None:
        return False
    transform = nornir_imageregistration.transforms.LoadTransform(obj.Transform, pixelSpacing=1)
    return isinstance(transform, nornir_imageregistration.transforms.Rigid)


def RefuseUnprovenAngleReversal(stos_group_node: volumemanager.StosGroupNode, Type: str, **kwargs) -> None:
    """Refuse the angle migration for a group holding a rigid .stos the stage would flip but cannot prove unmigrated.

    reverse_angle_for_rigid_transforms decides by file mtime only, so a migrated file restored with an old mtime
    would be negated a second time. Neither the .stos file nor its XML node records that the angle was already
    negated (the migration rewrites the file and its Checksum; CreationDate is kept), so no file the mtime rule
    would flip can be proven unmigrated. A node whose CreationDate is on or after the cutoff was written with the
    current convention and is skipped.
    """
    cutoff = ANGLE_CONVENTION_CUTOFF.timestamp()
    unproven: list[str] = []
    for transform_node in stos_group_node.findall(f"SectionMappings/Transform[@Type='{Type}']"):
        if _created_after_angle_change(transform_node):
            continue
        path = transform_node.FullPath
        try:
            if os.stat(path).st_mtime >= cutoff:
                continue
        except FileNotFoundError:
            continue
        if _is_rigid_stos(path):
            unproven.append(path)

    if not unproven:
        return

    raise NornirUserException(
        f"RepairStosAngles refused, nothing was changed: {len(unproven)} rigid .stos file(s) in stos group "
        f"{stos_group_node.Name} were last modified before {ANGLE_CONVENTION_CUTOFF:%Y-%m-%d}, but nothing records "
        "whether their angle was already negated, so negating them could flip a migrated file back. "
        "Check each file by hand (e.g. overlay the pair) before migrating:\n  " + "\n  ".join(unproven))


def reverse_angle_for_rigid_transforms(filename: str) -> tuple[bool, nornir_imageregistration.transforms.Rigid | None]:
    """"If the transform is a rigid transform, then we need to invert the angle if it is older than 11/28/2023"""

    cutoff_date = datetime.datetime(2023, 11, 28)
    cutoff_value = cutoff_date.timestamp()

    stos_stats = os.stat(filename)
    if stos_stats.st_mtime >= cutoff_value: #Check if the file has been modified after the cutoff date
        return False, None

    obj = nornir_imageregistration.files.StosFile.Load(filename)
    if obj.Transform is None:
        return False, None
    transform = nornir_imageregistration.transforms.LoadTransform(obj.Transform, pixelSpacing=1)
    #This patch only applies to rigid transforms
    if not isinstance(transform, nornir_imageregistration.transforms.Rigid):
        return False, None

    if isinstance(transform, nornir_imageregistration.transforms.CenteredSimilarity2DTransform):
        updated_transform = nornir_imageregistration.transforms.CenteredSimilarity2DTransform(target_offset=transform.target_offset,
                                                                                 source_rotation_center=transform.source_space_center_of_rotation,
                                                                                 angle=-transform.angle,
                                                                                 scalar=transform.scalar,
                                                                                 flip_ud=transform.flip_ud)
    elif isinstance(transform, nornir_imageregistration.transforms.Rigid):
        updated_transform = nornir_imageregistration.transforms.Rigid(target_offset=transform.target_offset,
                                                         source_rotation_center=transform.source_space_center_of_rotation,
                                                         angle=-transform.angle,
                                                         flip_ud=transform.flip_ud)
    else:
        raise NotImplementedError("Unknown transform type")

    obj.Transform = updated_transform
    obj.Save(filename) #Replace the file we just loaded
    return True, updated_transform

def ReverseRigidTransformAngles(transform_node: nornir_buildmanager.volumemanager.TransformNode, **kwargs):
    """
    Negate the angle value stored in .stos files for .stos files made before 11/28/2023.
    Then update InputTransformChecksum for any dependent transforms
    :param transform_node:
    :param kwargs:
    :return:
    """
    if _created_after_angle_change(transform_node):
        return None  # Written with the current convention, whatever its file's mtime says

    original_checksum = transform_node.Checksum

    try:
        updated, updated_transform = reverse_angle_for_rigid_transforms(transform_node.FullPath)
    except FileNotFoundError:
        transform_node.Clean("File not found")
        return transform_node.Parent
        pass

    if not updated:
        return None

    if updated:
        transform_node.ResetChecksum()

    # All done changing the transforms meta-data.  Now update transforms which depend on us with correct information
    block_node = transform_node.FindParent('Block')
    if block_node is None:
        raise ValueError("Transform node %s is not in a block" % transform_node.FullPath)

    save_block = False
    for dependent in nornir_buildmanager.volumemanager.inputtransformhandler.InputTransformHandler.EnumerateTransformDependents(
            block_node, original_checksum, transform_node.Type, recursive=False, child_element_name='StosGroup/SectionMappings/Transform'):
        if dependent.HasInputTransform and dependent.InputTransformChecksum == original_checksum:
            dependent.SetTransform(transform_node)
            save_block = True
            
    if save_block:
        return block_node
    else:
        return transform_node.Parent


    #-----------------------------------------------------------------------------

def RepairCroppedXMLFilesInElement(volume_element: nornir_buildmanager.volumemanager.VolumeNode, **kwargs):
    for child_folder, matches in nornir_shared.files.RecurseSubdirectoriesGenerator(volume_element.FullPath,
                                                                                    ExcludedFiles=[],
                                                                                    ExcludeNames=list(nornir_shared.files.DefaultLevelStrings)):
        #print(child_folder)
        TryRepairXMLFileAppendError(os.path.join(child_folder, "VolumeData.xml"))

_XMLHeadTagParser = re.compile(r'''
                                   (<[?].+[?]>)? # Ignore standard header if it exists 
                                   \s*<\s* #Ignore whitespace and opening
                                   (?P<Tag>[a-zA-Z0-9]+) # Tag name
                                   \s* # Optional whitespace
                                   (?P<Attributes>[a-zA-Z0-9]+\s*=\s*".*"\s*)? 
                                   (/>|>)  # closing
                                   (?P<Remaining>.+)? # Remaining text
                                   ''', re.VERBOSE)

def _WriteNewBackup(filename: str, data: str) -> str:
    """Write *data* to a backup beside *filename* that does not exist yet, and return its path.

    The first backup is ``<name>.bak`` as before. When that is taken (an earlier repair), the next is
    ``<name>.<UTC time>.bak``, with ``-2``, ``-3``... added if needed, so an older backup is never overwritten.
    """
    name = os.path.splitext(filename)[0]
    stamp = datetime.datetime.now(datetime.UTC).strftime('%Y%m%dT%H%M%SZ')
    candidates = [f'{name}.bak', f'{name}.{stamp}.bak']
    candidates.extend(f'{name}.{stamp}-{i}.bak' for i in range(2, 1000))
    for candidate in candidates:
        try:
            # 'x' fails when the file exists, so a backup is never replaced, even by a concurrent repair.
            with open(candidate, 'x', encoding='utf-8', errors='surrogateescape', newline='') as f:
                f.write(data)
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError(f'No unused backup name for {filename}; {name}.bak and its timestamped variants exist')


def TryRepairXMLFileAppendError(filename: str) -> bool:
    """Attempt to repair an XML file that has excess text after the closing element"""

    try:
        # newline='' and surrogateescape keep the bytes as they are: text mode used to turn LF into CRLF on
        # Windows, in the repaired file and in its backup.
        with open(filename, 'r', encoding='utf-8', errors='surrogateescape', newline='') as f:
            data = f.read()

        match = _XMLHeadTagParser.match(data)
        if match is None:
            print(f'File {filename} does not appear to be an XML file')
            return False

        tag_name = match['Tag']
        #Find where the end tag is
        end_tag = '</' + tag_name + '>'
        end_tag_index = data.find(end_tag)
        if end_tag_index < 0:
            print(f'File {filename} does not appear to have an endtag')
            return False

        #Find where the remaining text is
        expected_length = end_tag_index + len(end_tag)
        if expected_length == len(data):
            return False #No data to crop
        
        remaining_text = data[expected_length:]

        #trim the excess text after the endtag
        fixed_data = data[0:expected_length]
        
        backup_filename = _WriteNewBackup(filename, data)

        with open(filename, 'w', encoding='utf-8', errors='surrogateescape', newline='') as f:
            f.write(fixed_data)

        print(f'Removed excess text in {filename}: {remaining_text} (original kept as {backup_filename})')
        return True

    except FileNotFoundError:
        return False


def _ResourceUsesFilesystemValidation(node: object) -> bool:
    """Return True if *node* may use directory/file mtime for validation.

    Linked container elements save meta-data into the same directory they
    represent, so their directory mtime is not a reliable change signal
    (see ``XResourceElementWrapper.NeedsValidation``).
    """
    if not isinstance(node, XResourceElementWrapper):
        return False
    if isinstance(node, XContainerElementWrapper) and node.SaveAsLinkedElement:
        return False
    return True


def _iter_element_tree(root: volumemanager.XElementWrapper) -> Iterator[volumemanager.XElementWrapper]:
    """Yield *root* and every descendant element."""
    yield root
    for child in list(root):
        if isinstance(child, volumemanager.XElementWrapper):
            yield from _iter_element_tree(child)


def SyncValidationTimes(VolumeElement: volumemanager.VolumeNode | None = None,
                        dryrun: bool = False,
                        **kwargs) -> volumemanager.VolumeNode | None:
    """Realign ``ValidationTime`` on filesystem-backed nodes to current mtimes.

    After a volume copy, file timestamps often post-date stored ValidationTime
    values, which makes levels look modified and triggers unnecessary pyramid
    rebuilds. This stage updates ValidationTime to match the filesystem for
    nodes that use that check.

    It does not change file timestamps, so checks that compare one file's mtime with
    another's (Translate settings vs the translated mosaic, a ``.stos`` vs its input
    images, pyramid tiles vs their inputs) still see the order a non-preserving copy
    left. Copy volumes with ``cp -a`` or ``rsync -a`` to keep those.

    Each node is reported on the console (the default log level hides info records),
    followed by a count.

    :param VolumeElement: Root volume node to walk (linked children are loaded).
    :param dryrun: When True, report what would change but do not modify nodes.
    :return: *VolumeElement* if any nodes were (or would be) updated; otherwise None.
    """
    if VolumeElement is None:
        return None

    logger = logging.getLogger(__name__ + '.SyncValidationTimes')
    VolumeElement.LoadAllLinkedNodes()

    updates = 0
    for node in _iter_element_tree(VolumeElement):
        if not _ResourceUsesFilesystemValidation(node):
            continue
        if not node.ChangesSinceLastValidation:
            continue

        updates += 1
        node_path = getattr(node, 'FullPath', node.tag)
        if dryrun:
            # prettyoutput prints to the console; logger.info alone is hidden at nornir-build's default WARN level.
            prettyoutput.Log(f'Would sync ValidationTime for {node_path}', logger_name=logger.name)
            continue

        node.UpdateValidationTime()
        prettyoutput.Log(f'Synced ValidationTime for {node_path}', logger_name=logger.name)

    verb = 'would be synced' if dryrun else 'synced'
    prettyoutput.Log(f'SyncValidationTimes: ValidationTime {verb} on {updates} node(s). File-to-file timestamp '
                     f'checks are not changed; copy volumes with cp -a or rsync -a to keep them.',
                     logger_name=logger.name)

    if updates == 0 or dryrun:
        return None
    return VolumeElement
