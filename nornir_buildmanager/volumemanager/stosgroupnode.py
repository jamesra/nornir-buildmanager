from __future__ import annotations

import logging
import os
import shutil

import nornir_buildmanager
from nornir_buildmanager.validation.stos_image_check import (
    ImageCheckSnapshot,
    is_stos_input_image_outdated,
)
from nornir_buildmanager.volumemanager import *
from nornir_shared import prettyoutput as prettyoutput

#: Manual .stos paths already reported by StosGroupNode._WarnMisnamedManualTransforms in this process.
_warned_misnamed_manual_transforms: set[str] = set()

#: File names in each StosGroup Manual folder, keyed by the folder's absolute path, listed once per process for
#: the misnamed-override warning (one NAS round trip per group instead of one per pair). Code in this process that
#: writes, renames or deletes a file in a Manual folder calls invalidate_manual_folder_listing.
_manual_folder_listings: dict[str, frozenset[str]] = {}


def invalidate_manual_folder_listing(manual_directory: str) -> None:
    """Forget the cached listing of *manual_directory* after this process changed a file in it."""
    _manual_folder_listings.pop(os.path.abspath(manual_directory), None)


def _manual_folder_names(manual_directory: str) -> frozenset[str]:
    """File names in *manual_directory*, listed once per process; empty when it cannot be listed."""
    key = os.path.abspath(manual_directory)
    names = _manual_folder_listings.get(key)
    if names is None:
        try:
            names = frozenset(os.listdir(key))
        except OSError:
            names = frozenset()
        _manual_folder_listings[key] = names
    return names


class StosGroupNode(XNamedContainerElementWrapped):

    def __init__(self, tag=None, attrib=None, **extra):
        if tag is None:
            tag = 'StosGroup'

        super(StosGroupNode, self).__init__(tag=tag, attrib=attrib, **extra)

    @classmethod
    def Create(cls, Name: str, Downsample: int, **extra) -> StosGroupNode:
        Path = Name

        obj = super(StosGroupNode, cls).Create(tag='StosGroup', Name=Name, attrib=None, Path=Path, **extra)
        obj.Downsample = Downsample
        return obj  # type: ignore[return-value]

    @property
    def Downsample(self) -> float:
        return float(self.attrib.get('Downsample', 'NaN'))

    @Downsample.setter
    def Downsample(self, val: float | int):
        """The default key used for sorting elements"""
        self.attrib['Downsample'] = '%g' % val

    @property
    def ManualInputDirectory(self) -> str:
        """Directory that manual override stos files are placed in"""
        return os.path.join(self.FullPath, 'Manual')

    def CreateDirectories(self):
        """Ensures the manual input directory exists"""
        os.makedirs(self.FullPath, exist_ok=True)
        os.makedirs(self.ManualInputDirectory, exist_ok=True)

    def PathToManualTransform(self, InputTransformFullPath: str) -> str | None:
        """Return ``Manual/<basename>`` under this StosGroup if that override exists.

        Manual under the group that *owns* the product replaces Automatic/refine
        output for that pair (checksums must match after copy). Downstream groups
        scale the group-root file into their ``Automatic/`` folder. A Manual file for the same section pair under
        another name is not used; a warning names it and the expected name.
        """

        transform_filename = os.path.basename(InputTransformFullPath)
        ManualInputStosFullPath = os.path.join(self.ManualInputDirectory, transform_filename)
        if os.path.exists(ManualInputStosFullPath):
            return ManualInputStosFullPath

        self._WarnMisnamedManualTransforms(transform_filename)
        return None

    def _WarnMisnamedManualTransforms(self, expected_filename: str) -> None:
        """Warn about ``Manual/<mapped>-<control>_*.stos`` files for this pair that are ignored because of their name.

        Only the exact group-root basename is used as an override, so a hand fix saved under another channel or
        filter name (e.g. left behind by a filter rename) is silently skipped. Files another transform of this
        group uses under their own name are not reported. Each file is reported once per process, and the Manual
        folder is listed once per process (_manual_folder_names).
        """
        pair_prefix, separator, _ = expected_filename.partition('_')
        if not separator:
            return
        pair_prefix += '_'
        names = _manual_folder_names(self.ManualInputDirectory)

        candidates = [n for n in names
                      if n != expected_filename and n.startswith(pair_prefix) and n.lower().endswith('.stos')]
        if not candidates:
            return

        used_names = {os.path.basename(t.Path) for t in self.findall('SectionMappings/Transform') if t.Path}
        logger = logging.getLogger(__name__ + '.PathToManualTransform')
        for name in candidates:
            ignored = os.path.join(self.ManualInputDirectory, name)
            if name in used_names or ignored in _warned_misnamed_manual_transforms:
                continue
            _warned_misnamed_manual_transforms.add(ignored)
            logger.warning('Manual override %s is ignored: StosGroup %s uses Manual/%s for section pair %s',
                           ignored, self.Name, expected_filename, pair_prefix[:-1])

    @property
    def SectionMappings(self) -> Generator[SectionMappingsNode]:
        return self.findall('SectionMappings')  # type: ignore[return-value]

    def GetSectionMapping(self, MappedSectionNumber: int) -> SectionMappingsNode:
        return self.GetChildByAttrib('SectionMappings', 'MappedSectionNumber', MappedSectionNumber)  # type: ignore[return-value]

    def GetOrCreateSectionMapping(self, MappedSectionNumber: int) -> tuple[bool, SectionMappingsNode]:
        (added, sectionMappings) = self.UpdateOrAddChildByAttrib(
            nornir_buildmanager.volumemanager.SectionMappingsNode.Create(MappedSectionNumber=MappedSectionNumber),
            'MappedSectionNumber')
        return added, sectionMappings

    def TransformsForMapping(self, MappedSectionNumber: int, ControlSectionNumber: int) -> list[TransformNode]:
        sectionMapping = self.GetSectionMapping(MappedSectionNumber)
        if sectionMapping is None:
            return []

        return list(sectionMapping.TransformsToSection(ControlSectionNumber))

    @property
    def NeedsValidation(self) -> bool:
        return True

    def GetStosTransformNode(self,
                             ControlFilter: FilterNode,
                             MappedFilter: FilterNode) -> TransformNode | None:
        MappedSectionNode = MappedFilter.FindParent("Section")
        MappedChannelNode = MappedFilter.FindParent("Channel")
        ControlSectionNode = ControlFilter.FindParent("Section")
        ControlChannelNode = ControlFilter.FindParent("Channel")

        section_mappings_node = self.GetSectionMapping(MappedSectionNode.Number)  # type: ignore[union-attr]
        if section_mappings_node is None:
            return None

        # assert(not nornir_buildmanager.volumemanager.SectionMappingsNode is None) #We expect the caller to arrange for a section mappings node in advance

        stosNode = section_mappings_node.FindStosTransform(ControlSectionNode.Number,  # type: ignore[union-attr]
                                                           ControlChannelNode.Name,  # type: ignore[union-attr]
                                                           ControlFilter.Name,
                                                           MappedSectionNode.Number,  # type: ignore[union-attr]
                                                           MappedChannelNode.Name,  # type: ignore[union-attr]
                                                           MappedFilter.Name)

        return stosNode

    def GetOrCreateStosTransformNode(self, ControlFilter: FilterNode, MappedFilter: FilterNode,
                                     OutputType: str, OutputPath: str) -> tuple[bool, TransformNode]:
        added = False
        stosNode = self.GetStosTransformNode(ControlFilter, MappedFilter)

        if stosNode is None:
            added = True
            stosNode = self.CreateStosTransformNode(ControlFilter, MappedFilter, OutputType, OutputPath)
        else:
            self.__LegacyUpdateStosNode(stosNode, ControlFilter, MappedFilter, OutputPath)
            self.EnsureConventionalStosPath(stosNode, OutputPath)

        return added, stosNode

    def AddChecksumsToStos(self, stosNode, ControlFilter: FilterNode, MappedFilter: FilterNode):

        stosNode._AttributesChanged = True
        if MappedFilter.Imageset.HasImage(self.Downsample) or MappedFilter.Imageset.CanGenerate(self.Downsample):
            stosNode.attrib['MappedImageChecksum'] = MappedFilter.Imageset.GetOrCreateImage(self.Downsample).Checksum
        else:
            stosNode.attrib['MappedImageChecksum'] = ""

        if ControlFilter.Imageset.HasImage(self.Downsample) or ControlFilter.Imageset.CanGenerate(self.Downsample):
            stosNode.attrib['ControlImageChecksum'] = ControlFilter.Imageset.GetOrCreateImage(self.Downsample).Checksum
        else:
            stosNode.attrib['ControlImageChecksum'] = ""

        if MappedFilter.HasMask and ControlFilter.HasMask:
            if MappedFilter.MaskImageset.HasImage(self.Downsample) or MappedFilter.MaskImageset.CanGenerate(  # type: ignore[union-attr]
                    self.Downsample):
                stosNode.attrib['MappedMaskImageChecksum'] = MappedFilter.MaskImageset.GetOrCreateImage(  # type: ignore[union-attr]
                    self.Downsample).Checksum
            else:
                stosNode.attrib['MappedMaskImageChecksum'] = ""

            if ControlFilter.MaskImageset.HasImage(self.Downsample) or ControlFilter.MaskImageset.CanGenerate(  # type: ignore[union-attr]
                    self.Downsample):
                stosNode.attrib['ControlMaskImageChecksum'] = ControlFilter.MaskImageset.GetOrCreateImage(  # type: ignore[union-attr]
                    self.Downsample).Checksum
            else:
                stosNode.attrib['ControlMaskImageChecksum'] = ""

    def CreateStosTransformNode(self,
                                ControlFilter: FilterNode,
                                MappedFilter: FilterNode,
                                OutputType: str,
                                OutputPath: str):
        """
        :param OutputPath:
        :param FilterNode ControlFilter: Filter for control image
        :param FilterNode MappedFilter: Filter for mapped image
        :param str OutputType: Type of stosNode
        :Param str OutputPath: Full path to .stos file
        """

        MappedSectionNode = MappedFilter.FindParent("Section")
        MappedChannelNode = MappedFilter.FindParent("Channel")
        ControlSectionNode = ControlFilter.FindParent("Section")
        ControlChannelNode = ControlFilter.FindParent("Channel")

        section_mappings_node = self.GetSectionMapping(MappedSectionNode.Number)  # type: ignore[union-attr]
        assert (
                section_mappings_node is not None)  # We expect the caller to arrange for a section mappings node in advance

        stosNode = nornir_buildmanager.volumemanager.TransformNode.Create(str(ControlSectionNode.Number),  # type: ignore[union-attr]
                                                                          OutputType,
                                                                          OutputPath,
                                                                          {'ControlSectionNumber': str(
                                                                              ControlSectionNode.Number),  # type: ignore[union-attr]
                                                                              'MappedSectionNumber': str(
                                                                                  MappedSectionNode.Number),  # type: ignore[union-attr]
                                                                              'MappedChannelName': str(
                                                                                  MappedChannelNode.Name),  # type: ignore[union-attr]
                                                                              'MappedFilterName': str(
                                                                                  MappedFilter.Name),
                                                                              'ControlChannelName': str(
                                                                                  ControlChannelNode.Name),  # type: ignore[union-attr]
                                                                              'ControlFilterName': str(
                                                                                  ControlFilter.Name)})

        self.AddChecksumsToStos(stosNode, ControlFilter, MappedFilter)
        #        WORKAROUND: The etree implementation has a serious shortcoming in that it cannot handle the 'and' operator in XPath queries.
        #        (added, stosNode) = nornir_buildmanager.volumemanager.SectionMappingsNode.UpdateOrAddChildByAttrib(stosNode, ['ControlSectionNumber',
        #                                                                                    'ControlChannelName',
        #                                                                                    'ControlFilterName',
        #                                                                                    'MappedSectionNumber',
        #                                                                                    'MappedChannelName',
        #                                                                                    'MappedFilterName'])

        section_mappings_node.append(stosNode)

        return stosNode

    @staticmethod
    def GenerateStosFilenameFromParts(
            mapped_section: int | str,
            control_section: int | str,
            control_channel: str,
            control_filter: str,
            mapped_channel: str,
            mapped_filter: str) -> str:
        """Return the conventional STOS basename used by Grid / SliceToVolume groups."""
        return (
            f'{mapped_section}-{control_section}'
            f'_ctrl-{control_channel}_{control_filter}'
            f'_map-{mapped_channel}_{mapped_filter}.stos'
        )

    @staticmethod
    def GenerateStosFilename(ControlFilter: FilterNode, MappedFilter: FilterNode) -> str:

        ControlSectionNode = ControlFilter.FindParent('Section')  # type: ignore[assignment]
        MappedSectionNode = MappedFilter.FindParent('Section')  # type: ignore[assignment]

        return StosGroupNode.GenerateStosFilenameFromParts(
            MappedSectionNode.Number,  # type: ignore[union-attr]
            ControlSectionNode.Number,  # type: ignore[union-attr]
            ControlFilter.Parent.Name,  # type: ignore[union-attr]
            ControlFilter.Name,
            MappedFilter.Parent.Name,  # type: ignore[union-attr]
            MappedFilter.Name)

    def EnsureConventionalStosPath(self, stosNode: TransformNode, OutputPath: str) -> None:
        """Rename an on-disk STOS and node Path to the conventional basename when they differ."""
        desired = os.path.basename(OutputPath)
        if not desired or stosNode.Path == desired:
            return
        old_full = stosNode.FullPath
        stosNode.Path = desired
        new_full = stosNode.FullPath
        if old_full == new_full:
            return
        if os.path.exists(old_full):
            os.makedirs(os.path.dirname(new_full), exist_ok=True)
            if not os.path.exists(new_full):
                shutil.move(old_full, new_full)
            else:
                os.remove(old_full)

    @classmethod
    def _IsStosInputImageOutdated(cls, stosNode, ChecksumAttribName: str, imageNode: ImageNode | None):
        """
        :param nornir_buildmanager.volumemanager.TransformNode stosNode: Stos Transform Node to test
        :param str ChecksumAttribName: Name of attribute with checksum value on image node
        :param ImageNode imageNode: Image node to test
        """
        if imageNode is None:
            check = ImageCheckSnapshot('', None, None)
        else:
            check = ImageCheckSnapshot(
                stored_checksum=stosNode.attrib.get(ChecksumAttribName, '') or '',
                image_checksum=getattr(imageNode, 'Checksum', None),
                image_path=getattr(imageNode, 'FullPath', None),
            )
        return is_stos_input_image_outdated(check, stosNode.FullPath)

    def AreStosInputImagesOutdated(self,
                                   stosNode: TransformNode,
                                   ControlFilter: FilterNode,
                                   MappedFilter: FilterNode,
                                   MaskRequired: bool) -> bool:
        """
        :param TransformNode stosNode: Stos Transform Node to test
        :param FilterNode ControlFilter: Filter for control image
        :param FilterNode MappedFilter: Filter for mapped image
        :param bool MaskRequired: Require the use of masks
        """

        if stosNode is None or ControlFilter is None or MappedFilter is None:
            return True

        ControlImageNode = None
        MappedImageNode = None
        try:
            ControlImageNode = ControlFilter.GetOrCreateImage(self.Downsample)
            MappedImageNode = MappedFilter.GetOrCreateImage(self.Downsample)
        except nornir_buildmanager.NornirUserException as e:
            logger = logging.getLogger(__name__ + '.' + 'AreStosInputImagesOutdated')
            logger.warning(
                "Reporting .stos file {0} is outdated after exception raised when finding images:\n{0}".format(
                    stosNode.FullPath, str(e)))
            prettyoutput.LogErr(
                "Reporting {0} is outdated after exception raised when finding images:\n{0}".format(stosNode.FullPath,
                                                                                                    str(e)))
            return True

        is_invalid = False

        is_invalid = is_invalid or StosGroupNode._IsStosInputImageOutdated(stosNode,
                                                                           ChecksumAttribName='ControlImageChecksum',
                                                                           imageNode=ControlImageNode)
        is_invalid = is_invalid or StosGroupNode._IsStosInputImageOutdated(stosNode,
                                                                           ChecksumAttribName='MappedImageChecksum',
                                                                           imageNode=MappedImageNode)

        if MaskRequired:
            ControlMaskImageNode = ControlFilter.GetMaskImage(self.Downsample)
            MappedMaskImageNode = MappedFilter.GetMaskImage(self.Downsample)
            is_invalid = is_invalid or StosGroupNode._IsStosInputImageOutdated(stosNode,
                                                                               ChecksumAttribName='ControlMaskImageChecksum',
                                                                               imageNode=ControlMaskImageNode)
            is_invalid = is_invalid or StosGroupNode._IsStosInputImageOutdated(stosNode,
                                                                               ChecksumAttribName='MappedMaskImageChecksum',
                                                                               imageNode=MappedMaskImageNode)

        return is_invalid

    @classmethod
    def __LegacyUpdateStosNode(cls, stosNode, ControlFilter: FilterNode, MappedFilter: FilterNode, OutputPath: str):

        if stosNode is None:
            return

        if not hasattr(stosNode, "ControlChannelName") or not hasattr(stosNode, "MappedChannelName"):
            MappedChannelNode = MappedFilter.FindParent("Channel")
            ControlChannelNode = ControlFilter.FindParent("Channel")

            renamedPath = os.path.join(os.path.dirname(stosNode.FullPath), stosNode.Path)
            XElementWrapper.logger.warning("Renaming stos transform for backwards compatability")
            XElementWrapper.logger.warning(renamedPath + " -> " + stosNode.FullPath)
            shutil.move(renamedPath, stosNode.FullPath)
            stosNode.Path = OutputPath
            stosNode.MappedChannelName = MappedChannelNode.Name  # type: ignore[union-attr]
            stosNode.MappedFilterName = MappedFilter.Name
            stosNode.ControlChannelName = ControlChannelNode.Name  # type: ignore[union-attr]
            stosNode.ControlFilterName = ControlFilter.Name
            stosNode.ControlImageChecksum = str(ControlFilter.Imageset.Checksum)
            stosNode.MappedImageChecksum = str(MappedFilter.Imageset.Checksum)

    @property
    def SummaryString(self) -> str:
        """
            :return: Name of the group and the downsample level
            :rtype str:
        """
        return "{0:s} {1:3d}".format(self.Name.ljust(20), int(self.Downsample))

    def CleanIfInvalid(self) -> tuple[bool, str]:
        cleaned, reason = super(StosGroupNode, self).CleanIfInvalid()

        # Guard: do not recurse into SectionMappings here. ValidateSectionMapping
        # (block) calls CleanIfInvalid on each mapping during pipeline validation;
        # group-level recursion was deferred until that path is covered in tests.

        return cleaned, reason
