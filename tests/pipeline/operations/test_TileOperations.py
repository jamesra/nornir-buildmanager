'''
Created on Feb 22, 2013

@author: u0490822
'''
import unittest

from ..setup_pipeline import *

import nornir_buildmanager as nb
import nornir_buildmanager.operations.setters as setters
from nornir_buildmanager.operations.tile import *
import nornir_buildmanager.volumemanager.datanode
import nornir_buildmanager.volumemanager.imagenode


# class EvaluateFilterTest(ImportOnlySetup):
#    Deprecated by changes to CorrectTiles function
#
#     def runTest(self):
#         self.FilterNode = self.VolumeObj.find("Block/Section[@Number='2']/Channel/Filter")
#         self.assertIsNotNone(self.FilterNode)
#
#         OutputFilterNode = Evaluate(Parameters={}, FilterNode=self.FilterNode, OutputImageName='min', Level=1, EvaluateSequenceArg='min')
#         self.assertIsNotNone(OutputFilterNode)
#
#         MinImageNode = OutputFilterNode.GetChildByAttrib('Image', 'Name', 'min')
#         self.assertIsNotNone(MinImageNode)
#
#         self.assertTrue(os.path.exists(MinImageNode.FullPath))
#
#         # Do not run twice
#         OutputFilterNode = Evaluate(Parameters={}, FilterNode=self.FilterNode, OutputImageName='min', Level=1, EvaluateSequenceArg='min')
#         self.assertIsNone(OutputFilterNode)
#
#         OutputFilterNode = Evaluate(Parameters={}, FilterNode=self.FilterNode, OutputImageName='max', Level=1, EvaluateSequenceArg='max')
#         self.assertIsNotNone(OutputFilterNode)
#
#         MaxImageNode = OutputFilterNode.GetChildByAttrib('Image', 'Name', 'max')
#         self.assertIsNotNone(MaxImageNode)
#
#         self.assertTrue(os.path.exists(MaxImageNode.FullPath))
#
#         # Try correcting the tiles and creating a new filter
#         ChannelNode = _CorrectTilesDeprecated(Parameters={}, FilterNode=self.FilterNode, ImageNode=MaxImageNode, OutputFilterName='DeprecatedShadingCorrected', InvertSource=True, ComposeOperator=None)
#         self.assertIsNotNone(ChannelNode)
class ShadeCorrectionTest(ImportOnlySetup):

    @property
    def VolumePath(self):
        return "6750"

    @property
    def Platform(self):
        return "PMG"

    def test_shade_correction_test(self):
        self.FilterNode = self.VolumeObj.find("Block/Section[@Number='2']/Channel/Filter")
        self.assertIsNotNone(self.FilterNode)

        SourceFilter = self.FilterNode
        self.assertIsNotNone(SourceFilter)

        SourceLevel = SourceFilter.TilePyramid.GetLevel(Downsample=1)
        self.assertIsNotNone(SourceLevel)

        ChannelNode = CorrectTiles(Parameters={}, CorrectionType='brightfield', filter_node=self.FilterNode,
                                   OutputFilterName='ShadingCorrected')
        self.assertIsNotNone(ChannelNode)

        FilterNode = ChannelNode.GetFilter("ShadingCorrected")
        self.assertIsNotNone(FilterNode)

        LevelNode = FilterNode.TilePyramid.GetLevel(Downsample=1)
        self.assertIsNotNone(LevelNode)

        SourceTiles = glob.glob(os.path.join(SourceLevel.FullPath, '*.png'))
        OutputTiles = glob.glob(os.path.join(LevelNode.FullPath, '*.png'))
        self.assertEqual(len(SourceTiles), len(OutputTiles),
                         "Number of shading corrected tiles does not match number of input tiles")

        # image = tiles.CalculateShadeImage(OutputTiles, correction_type=tiles.ShadeCorrectionTypes.BRIGHTFIELD)

        # self.assertEqual(np.max(image), 0, "We already corrected shading, the next shading corrected image should be all zeros")


class HistogramFilterTest(ImportOnlySetup):

    @property
    def VolumePath(self):
        return "6750"

    @property
    def Platform(self):
        return "PMG"

    def test_histogram_filter_test(self):
        self.ChannelData = self.VolumeObj.find("Block/Section[@Number='2']/Channel")
        self.assertIsNotNone(self.ChannelData)

        # Change the AutoLevelHint for a section and check that it regenerates
        self.InputFilterNode = self.ChannelData.find("Filter[@Name='Raw8']")
        self.assertIsNotNone(self.InputFilterNode)

        self.InputPyramidNode = self.InputFilterNode.find("TilePyramid")
        self.assertIsNotNone(self.InputPyramidNode)

        self.InputLevelNode = self.InputPyramidNode.find("Level[@Downsample='1']")
        self.assertIsNotNone(self.InputLevelNode)

        # Make sure the reported number of images matches the actual number of tiles on the disk
        ImagesOnDisk = glob.glob(os.path.join(self.InputLevelNode.FullPath, '*.png'))

        self.assertEqual(self.InputPyramidNode.NumberOfTiles, len(ImagesOnDisk),
                         "Number of images on disk do not match meta-data")

        OutputPyramidNode = BuildTilePyramids(PyramidNode=self.InputPyramidNode, Levels=[2, 8, 64])
        self.assertIsNotNone(self.InputLevelNode)

        # Make sure the expected levels exist
        self.CheckThatLevelsExist(OutputPyramidNode, [1, 2, 8, 64])

        OutputPyramidNode = BuildTilePyramids(PyramidNode=self.InputPyramidNode, Levels=[2, 8, 64])
        self.assertIsNone(OutputPyramidNode)

        OutputPyramidNode = BuildTilePyramids(PyramidNode=self.InputPyramidNode, Levels=[4])
        self.assertIsNotNone(OutputPyramidNode)

        self.CheckThatLevelsExist(OutputPyramidNode, [1, 2, 4, 8, 64])

    def CheckThatLevelsExist(self, PyramidNode, ExpectedLevels):
        # Make sure the expected levels exist
        LevelNodes = PyramidNode.Levels

        self.assertEqual(len(LevelNodes), len(ExpectedLevels))

        for LNode in LevelNodes:
            # Make sure this level should exist
            self.assertTrue(LNode.Downsample in ExpectedLevels)

            ImagesOnDisk = glob.glob(os.path.join(LNode.FullPath, '*.png'))
            self.assertEqual(self.InputPyramidNode.NumberOfTiles, len(ImagesOnDisk),
                             "Number of images on disk do not match meta-data")


class HistogramFilterTest2(ImportOnlySetup):

    @property
    def VolumePath(self):
        return "6750"

    @property
    def Platform(self):
        return "PMG"

    def test_histogram_filter_test2(self):
        self.ChannelData = self.VolumeObj.find("Block/Section[@Number='2']/Channel")
        self.assertIsNotNone(self.ChannelData)

        self.TransformNode = self.ChannelData.find("Transform[@Name='Stage']")
        self.assertIsNotNone(self.TransformNode)

        # Change the AutoLevelHint for a section and check that it regenerates
        self.InputFilterNode = self.ChannelData.find("Filter[@Name='Raw8']")
        self.assertIsNotNone(self.InputFilterNode)

        self.InputLevelNode = self.InputFilterNode.find("TilePyramid/Level[@Downsample='1']")
        self.assertIsNotNone(self.InputLevelNode)

        # The first time it is run we should get a filter node with a histogram
        OutputFilterNodes = HistogramFilter(Parameters={}, filter_node=self.InputFilterNode,
                                            Downsample=self.InputLevelNode.Downsample, transform_node=self.TransformNode)
        self.assertIsNotNone(OutputFilterNodes)

        OutputFilterNodes = list(OutputFilterNodes)
        OutputFilterNode = OutputFilterNodes[-1]

        HistogramNode = OutputFilterNode.find("Histogram")
        self.assertIsNotNone(HistogramNode)
        self.assertIsNotNone(nornir_buildmanager.volumemanager.datanode.DataNode)
        self.assertIsNotNone(nornir_buildmanager.volumemanager.imagenode.ImageNode)

        self.assertTrue(os.path.exists(HistogramNode.DataFullPath))
        self.assertTrue(os.path.exists(HistogramNode.ImageFullPath))

        # The second time it is run we should not regenerate a histogram and None should be returned
        SecondOutputFilterNodes = HistogramFilter(Parameters={}, filter_node=self.InputFilterNode,
                                                  Downsample=self.InputLevelNode.Downsample,
                                                  transform_node=self.TransformNode)
        self.assertIsNotNone(SecondOutputFilterNodes)

        SecondOutputFilterNodesList = list(SecondOutputFilterNodes)
        self.assertEqual(len(SecondOutputFilterNodesList), 0,
                         "No elements should require saving after an identical call")

        self.assertIsNotNone(HistogramNode)
        self.assertIsNotNone(nornir_buildmanager.volumemanager.datanode.DataNode)
        self.assertIsNotNone(nornir_buildmanager.volumemanager.imagenode.ImageNode)


class BuildTilePyramidTest(PrepareSetup):

    def setUp(self):
        # AdjustContrast building Leveled tile pyramids is the legacy chain: Raw8 tiles, Prune and Histogram on Raw8.
        # A crushed import (the default since 7c12735) writes Quantized, and its build makes Leveled from the
        # assembled images (AdjustAssembledContrast), so Leveled has no tile pyramid to rebuild.
        self.IDocImportExtraArgs = ['-NoCrush']
        super().setUp()

    @property
    def VolumePath(self):
        return "RC2_4Square"

    @property
    def Platform(self):
        return "IDOC"

    def test_build_tile_pyramid_test(self):
        volumeNode = self.RunAdjustContrast(Sections=690)

        # Remove a tile from the tile pyramid and ensure that it is rebuilt if a tile is removed
        self.RemoveAndRegenerateTile(RegenFunction=self.RunAdjustContrast, RegenKwargs={'Sections': 690},
                                     section_number=690, channel='TEM', filter_name='Leveled', level=4)


class AutoLevelHistogramTest(PrepareSetup):

    @property
    def VolumePath(self):
        return "6750"

    @property
    def Platform(self):
        return "PMG"

    def LoadInputMetaData(self):

        self.ChannelData = self.VolumeObj.find("Block/Section[@Number='2']/Channel")

        self.TransformNode = self.ChannelData.find("Transform[@Name='Prune']")
        self.assertIsNotNone(self.TransformNode)

        # Change the AutoLevelHint for a section and check that it regenerates
        self.InputFilterNode = self.ChannelData.find("Filter[@Name='Raw8']")
        self.assertIsNotNone(self.InputFilterNode)

        self.InputLevelNode = self.InputFilterNode.find("TilePyramid/Level[@Downsample='1']")
        self.assertIsNotNone(self.InputLevelNode)

        self.HistogramNode = self.InputFilterNode.find("Histogram")
        self.assertIsNotNone(self.HistogramNode)

        self.AutoLevelHintNode = self.HistogramNode.find("AutoLevelHint")
        self.assertIsNotNone(self.AutoLevelHintNode)

    def LoadOutputMetaData(self, OutputFilterName):

        self.OutputFilterNode = self.ChannelData.find("Filter[@Name='" + OutputFilterName + "']")
        self.assertIsNotNone(self.OutputFilterNode)

        self.OutputLevelNode = self.OutputFilterNode.find("TilePyramid/Level[@Downsample='1']")
        self.assertIsNotNone(self.OutputLevelNode)

    def test_auto_level_histogram_test(self):
        '''This test determines whether the userrequested attributes of the AutoLevelHint element are functioning'''
        OutputFilterName = 'LeveledTest'

        ManualMinValue = 40.0
        ManualMaxValue = 250.0

        self.LoadInputMetaData()

        # Calling the first time should generate tiles
        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNotNone(ChannelOutput)

        self.VolumeObj.Save()
        self.LoadOutputMetaData(OutputFilterName)
        OriginalMaxIntensity = self.OutputFilterNode.MaxIntensityCutoff
        OriginalMinIntensity = self.OutputFilterNode.MinIntensityCutoff

        # Calling again with the same output should not regenerate the tiles
        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNone(ChannelOutput[0])

        self.LoadOutputMetaData(OutputFilterName)
        AutoMaxCutoff = self.OutputFilterNode.MaxIntensityCutoff
        AutoMinCutoff = self.OutputFilterNode.MinIntensityCutoff

        self.assertEqual(AutoMaxCutoff, OriginalMaxIntensity, "Expected values for histogram have changed")
        self.assertEqual(AutoMinCutoff, OriginalMinIntensity, "Expected values for histogram have changed")

        AutoGamma = self.OutputFilterNode.Gamma

        # Test a max < min
        self.AutoLevelHintNode.UserRequestedMaxIntensityCutoff = ManualMinValue
        try:
            ChannelOutput = list(AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode,
                                                Downsample=self.InputLevelNode.Downsample,
                                                transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
            self.fail("Should have raised exception for invalid manual histogram setting")
        except nb.NornirUserException as e:
            pass

        # Test the Max Cutoff value
        self.AutoLevelHintNode.UserRequestedMaxIntensityCutoff = ManualMaxValue

        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNotNone(ChannelOutput)

        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNone(ChannelOutput[0])

        self.LoadOutputMetaData(OutputFilterName)
        self.assertEqual(self.OutputFilterNode.MaxIntensityCutoff, ManualMaxValue)

        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNone(ChannelOutput[0])

        # Calling again with new parameters but the filter locked should not regenerate tiles
        setters.SetFilterContrastLocked(self.OutputFilterNode, Locked=True)

        self.AutoLevelHintNode.UserRequestedMaxIntensityCutoff = None
        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertEqual(len(ChannelOutput), 0, "Locked filter should not regenerate")

        # Calling again with new parameters but the filter locked should not regenerate tiles
        setters.SetFilterContrastLocked(self.OutputFilterNode, Locked=False)
        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNotNone(ChannelOutput, "Unlocked filter should regenerate")

        self.LoadOutputMetaData(OutputFilterName)

        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNone(ChannelOutput[0])

        self.assertEqual(self.OutputFilterNode.MaxIntensityCutoff, AutoMaxCutoff)

        # Test the Min Cutoff value

        self.AutoLevelHintNode.UserRequestedMinIntensityCutoff = ManualMinValue
        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNotNone(ChannelOutput)

        self.LoadOutputMetaData(OutputFilterName)
        self.assertEqual(self.OutputFilterNode.MinIntensityCutoff, ManualMinValue)

        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNone(ChannelOutput[0])

        self.AutoLevelHintNode.UserRequestedMinIntensityCutoff = None
        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNotNone(ChannelOutput)

        self.LoadOutputMetaData(OutputFilterName)
        self.assertEqual(self.OutputFilterNode.MinIntensityCutoff, AutoMinCutoff)

        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNone(ChannelOutput[0])

        # Test the gamma value

        self.AutoLevelHintNode.UserRequestedGamma = 1.2
        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNotNone(ChannelOutput)

        self.LoadOutputMetaData(OutputFilterName)
        self.assertEqual(self.OutputFilterNode.Gamma, self.AutoLevelHintNode.UserRequestedGamma)

        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNone(ChannelOutput[0])

        self.AutoLevelHintNode.UserRequestedGamma = None
        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNotNone(ChannelOutput)

        self.LoadOutputMetaData(OutputFilterName)
        self.assertAlmostEqual(self.OutputFilterNode.Gamma, AutoGamma, places=4)

        ChannelOutput = list(
            AutolevelTiles(Parameters={}, InputFilter=self.InputFilterNode, Downsample=self.InputLevelNode.Downsample,
                           transform_node=self.TransformNode, OutputFilterName=OutputFilterName))
        self.assertIsNone(ChannelOutput[0])

        self.VolumeObj.Save()


if __name__ == "__main__":
    # import syssys.argv = ['', 'Test.testName']
    unittest.main()
