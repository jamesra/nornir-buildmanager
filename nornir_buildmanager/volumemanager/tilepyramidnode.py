from __future__ import annotations

import os

import nornir_buildmanager
from nornir_buildmanager.volumemanager import LevelNode, PyramidLevelHandler, XContainerElementWrapper
from nornir_shared import prettyoutput as prettyoutput


class TilePyramidNode(XContainerElementWrapper, PyramidLevelHandler):
    """A collection of images, all downsampled for each levels"""

    DefaultName = 'TilePyramid'
    DefaultPath = 'TilePyramid'

    @property
    def LevelFormat(self) -> str:
        return self.attrib.get('LevelFormat', None)  # type: ignore[return-value]

    @LevelFormat.setter
    def LevelFormat(self, val: str):
        assert (isinstance(val, str))
        self.attrib['LevelFormat'] = val

    @property
    def NumberOfTiles(self) -> int:
        return int(self.attrib.get('NumberOfTiles', 0))

    @NumberOfTiles.setter
    def NumberOfTiles(self, val: int):
        self.attrib['NumberOfTiles'] = '%d' % val

    @property
    def ImageFormatExt(self) -> str:
        return self.attrib.get('ImageFormatExt', None)  # type: ignore[return-value]

    @ImageFormatExt.setter
    def ImageFormatExt(self, val: str):
        assert (isinstance(val, str))
        self.attrib['ImageFormatExt'] = val

    @property
    def Type(self) -> str:
        """The default mask to use for this filter"""
        m = self.attrib.get("Type", None)
        if m is not None:
            if len(m) == 0:
                m = None

        return m  # type: ignore[return-value]

    @Type.setter
    def Type(self, val: str | None):
        if val is None:
            if 'Type' in self.attrib:
                del self.attrib['Type']
        else:
            self.attrib['Type'] = val

    def ImagesInLevel(self, level_node: LevelNode) -> tuple[bool, list[str]]:
        """
        :return: A list of all images contained in the level directory
        :rtype: list
        """

        level_full_path = level_node.FullPath
        expectedExtension = self.ImageFormatExt

        try:
            images = []
            with os.scandir(level_full_path) as pathscan:
                for item in pathscan:
                    if item.is_file() is False:
                        continue

                    if item.name[0] == '.':  # Avoid the .desktop_ini files of the world
                        continue

                    (root, ext) = os.path.splitext(item.name)
                    if ext != expectedExtension:
                        continue

                    images.append(item.path)

            return True, images

        except FileNotFoundError:
            return False, []

    @property
    def NeedsValidation(self) -> bool:
        return True

    def IsValid(self) -> tuple[bool, str]:
        """Remove level directories without files, or with more files than they should have"""

        (valid, reason) = super(TilePyramidNode, self).IsValid()
        if not valid:
            return valid, reason

        return valid, reason

        # Starting with the highest resolution level, we need to check that all
        # of the levels are valid

    def CheckIfLevelTilesExistViaMetaData(self, level_node: LevelNode) -> tuple[bool, str]:
        """
        Using the meta-data, returns whether there is a reasonable belief that
        the passed level has all of the tiles and that they are valid
        :return: True if the level should not have its contents validated
        """
        level_full_path = level_node.FullPath

        if self.Parent is None:  # Don't check for validity if our node has not been added to the tree yet
            if not os.path.isdir(level_full_path):
                return False, '{0} directory does not exist'.format(level_full_path)
            else:
                return True, 'Element has not been added to the tree'

        level_has_changes = level_node.ChangesSinceLastValidation

        if level_has_changes is None:
            return (False, '{0} directory does not exist'.format(level_full_path))

        if level_has_changes:
            prettyoutput.Log('Validating tiles in {0}, directory was modified since last check'.format(level_full_path))
            nornir_buildmanager.operations.tile.VerifyTiles(level_node)
        elif level_node.TilesValidated is None:
            # Never validated, e.g. a level from an older volume: count its tiles rather than report it invalid.
            # An invalid level is regenerated and then cleaned, and level 1 cannot be regenerated, so reporting
            # it invalid deleted the source tiles.
            prettyoutput.Log('Validating tiles in {0}, tiles were never validated'.format(level_full_path))
            nornir_buildmanager.operations.tile.VerifyTiles(level_node)

        if level_node.TilesValidated is None:
            return False, 'TilesValidated is not set'

        # The "No modifications since last validation case"
        if self.NumberOfTiles == level_node.TilesValidated:
            return (
                True, "Tiles validated previously, directory has not been modified, and # validated == # in Pyramid")
        elif self.NumberOfTiles < level_node.TilesValidated:  # type: ignore[operator]
            return True, "More tiles validated than expected in level"
        else:
            return False, "Fewer tiles validated than expected in level"

    def IsImportedSourceLevel(self, level_node: LevelNode) -> bool:
        """True for level 1 of a filter an importer created (Raw8, Raw16, ...): nothing can regenerate it.

        AdjustContrast stamps ``HistogramChecksum`` on the filter it derives (Leveled, since 2014); importers never
        write it. A filter without it counts as imported, so a derived filter that records no marker (shading
        correction, Invert) also keeps its level 1: a missed clean is reported, a wrong one loses data (James,
        q001250). Reads only metadata already loaded.
        """
        if level_node.Downsample != 1:
            return False
        filter_node = self.Parent
        if filter_node is None or filter_node.tag != 'Filter':
            return False
        return 'HistogramChecksum' not in filter_node.attrib

    def ReportInvalidImportedSourceLevel(self, level_node: LevelNode, reason: str) -> None:
        """Log an invalid imported level 1 that is kept: section, channel, filter, level, reason and tile counts."""
        section = self.FindParent('Section')
        channel = self.FindParent('Channel')
        filter_node = self.Parent
        prettyoutput.LogErr(
            f"Not cleaning level {level_node.Downsample:g} of imported filter: section "
            f"{section.attrib.get('Number') if section is not None else '?'}, channel "
            f"{channel.attrib.get('Name') if channel is not None else '?'}, filter "
            f"{filter_node.attrib.get('Name') if filter_node is not None else '?'}: {reason}. "
            f"Pyramid expects {self.NumberOfTiles} tiles, {level_node.TilesValidated} validated. "
            f"Files kept: {level_node.FullPath}")

    def TryToMakeLevelValid(self, level_node: LevelNode) -> tuple[bool, str]:
        """
        :param level_node:
    """

        (ProbablyGood, Reason) = self.CheckIfLevelTilesExistViaMetaData(level_node)

        if ProbablyGood:
            return True, Reason

        # Attempt to regenerate the level, then we'll check again for validity
        self.GenerateLevels(level_node.Downsample)
        # if output is not None:
        #    output.Save()

        (ProbablyGood, Reason) = self.CheckIfLevelTilesExistViaMetaData(level_node)

        if ProbablyGood:
            return True, Reason

        return ProbablyGood, Reason

    #
    #         globfullpath = os.path.join(level_full_path, '*' + self.ImageFormatExt)
    #
    #         files = glob.glob(globfullpath)
    #
    #         if(len(files) == 0):
    #             return [False, "No files in level"]
    #
    #         FileNumberMatch = len(files) <= self.NumberOfTiles
    #
    #         if not FileNumberMatch:
    #             return [False, "File count mismatch for level"]
    #
    #         return [True, None]

    def __init__(self, tag=None, attrib=None, **extra):
        if tag is None:
            tag = 'TilePyramid'

        super(TilePyramidNode, self).__init__(tag=tag, attrib=attrib, **extra)

    @classmethod
    def Create(cls, NumberOfTiles: int = 0, LevelFormat: str | None = None, ImageFormatExt: str | None = None, attrib=None, **extra) -> TilePyramidNode:
        if LevelFormat is None:
            LevelFormat = nornir_buildmanager.templates.Current.LevelFormat

        if ImageFormatExt is None:
            ImageFormatExt = '.png'

        obj = cls(tag='TilePyramid',
                  Path=TilePyramidNode.DefaultPath,
                  attrib=attrib,
                  NumberOfTiles=str(NumberOfTiles),
                  ImageFormatExt=ImageFormatExt,
                  LevelFormat=LevelFormat,
                  **extra)

        return obj

    def GenerateLevels(self, Levels):
        node = nornir_buildmanager.operations.tile.BuildTilePyramids(self, Levels)
        if node is not None:
            node.Save()
