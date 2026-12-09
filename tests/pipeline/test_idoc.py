'''
Created on Feb 13, 2013

@author: u0490822
'''
import datetime
import glob
import os
import unittest
import typing
from typing import Any, Callable
import shutil

import nornir_shared
import nornir_buildmanager
import nornir_buildmanager.exceptions
import nornir_buildmanager.importers.idoc as idoc
import nornir_buildmanager.importers.serialemlog as serialemlog
import nornir_imageregistration.files.stosfile as stosfile
from nornir_imageregistration import noise_crush
from nornir_imageregistration.noise_crush import CrushParams
from . import setup_pipeline
from nornir_buildmanager.volumemanager import VolumeNode, TransformNode, SectionNode, ChannelNode, FilterNode


class IDocTest(setup_pipeline.PlatformTest):

    @property
    def classname(self) -> str:
        return str(self.__class__.__name__)

    @property
    def VolumePath(self) -> str:
        return "RC2_4Square"

    @property
    def Platform(self) -> str:
        return "IDOC"

    @property
    def Grid32ManualStosFullPath(self) -> str:
        return os.path.join(self.PlatformFullPath, "IDocBuildTest_Grid32Manual")


class StosRebuildHelper(setup_pipeline.NornirBuildTestBase):

    @property
    def Grid32ManualStosFullPath(self) -> str:
        return os.path.join(self.PlatformFullPath, "IDocBuildTest_Grid32Manual")

    def FetchStosTransformsByInputTransformChecksum(self, input_transform_list, stos_group_name: str) -> list[
        TransformNode]:
        '''Find all of the transforms from a stos group with a matching path'''

        volumeObj = self.LoadVolume()
        stosGroup = volumeObj.find("Block/StosGroup[@Name='%s']" % stos_group_name)
        self.assertIsNotNone(stosGroup, "Stos group not found %s" % stos_group_name)

        outputTransformList = []
        for originalTransform in input_transform_list:
            updatedTransform = stosGroup.find(
                "SectionMappings/Transform[@InputTransformChecksum='%s']" % originalTransform.Checksum)
            self.assertIsNotNone(updatedTransform,
                                 "No transform found with input transform checksum %s" % originalTransform.Checksum)

            outputTransformList.append(updatedTransform)

        return outputTransformList

    def FetchMosaicToVolumeTransformsByInputTransformChecksum(self, input_transform_list) -> list[TransformNode]:
        '''Find all of the transforms from a stos group with a matching path'''

        volumeObj = self.LoadVolume()
        stosBlock = volumeObj.find("Block")
        self.assertIsNotNone(stosBlock, "Stos block not found %s")

        outputTransformList = []
        for originalTransform in input_transform_list:
            updatedTransform = stosBlock.find(
                "Section/Channel/Transform[@InputTransformChecksum='%s']" % originalTransform.Checksum)
            self.assertIsNotNone(updatedTransform,
                                 "No transform found with input transform checksum %s" % originalTransform.Checksum)

            outputTransformList.append(updatedTransform)

        return outputTransformList

    def FetchMosaicToVolumeTransforms(self, input_transform_list: list[TransformNode]) -> list[TransformNode]:
        '''Find all of the transforms from a stos group with a matching path'''

        volume_obj = self.LoadVolume()

        outputTransformList = []
        for originalTransform in input_transform_list:
            updatedTransform = self._FetchMosaicToVolumeTransform(volume_obj, originalTransform)
            outputTransformList.append(updatedTransform)

        return outputTransformList

    def _FetchMosaicToVolumeTransform(self,
                                      volume_obj: VolumeNode,
                                      input_transform: TransformNode):

        stosBlock = volume_obj.find("Block")
        self.assertIsNotNone(stosBlock, "Stos block not found %s")

        section_number = input_transform.FindParent('Section').Number
        channel_name = input_transform.FindParent('Channel').Name

        updatedTransform = stosBlock.find("Section[@Number='%d']/Channel[@Name='%s']/Transform[@Name='%s']" % (
            int(section_number), channel_name, input_transform.Name))
        self.assertIsNotNone(updatedTransform,
                             "No transform found with input transform checksum %s" % input_transform.InputTransform)

        return updatedTransform

    def _stos_checksum_map_for_transforms(self, transform_list: list[TransformNode]) -> dict[str, str]:
        """Return on-disk stos checksums for transforms that currently have an output file."""
        checksum_by_path: dict[str, str] = {}
        for transform in transform_list:
            if os.path.exists(transform.FullPath):
                checksum_by_path[transform.FullPath] = stosfile.StosFile.LoadChecksum(transform.FullPath)
        return checksum_by_path

    def ForceStosRebuildFromBruteLevel(self,
                                       manual_stos_file_path: str,
                                       BruteLevel: int,
                                       GridOneLevel: int | None = None,
                                       GridTwoLevel: int | None = None,
                                       StosGroupName: str | None = None):
        '''Add a manual transform to the brute level.  Ensure the entire stack is regenerated'''

        if GridOneLevel is None:
            GridOneLevel = 32

        if GridTwoLevel is None:
            GridTwoLevel = 8

        if StosGroupName is None:
            StosGroupName = f'StosBrute{BruteLevel}'

        # OK, part two is to change a mosaic, and ensure that every file downstream is updated
        transformList = self.CopyManualStosFiles(manual_stos_file_path, StosGroupName=f'Grid{GridOneLevel}')
        self.assertGreater(len(transformList), 0, "Transform list should not be empty")

        grid32TransformList = self.RunPipelineToRefreshStosGroupTransforms(transformList,
                                                                           stos_group_name=f'Grid{GridOneLevel}',
                                                                           func=self.RunRefineSectionAlignment,
                                                                           func_args_dict={
                                                                               'InputGroup': "StosBrute",
                                                                               'InputLevel': BruteLevel,
                                                                               'OutputGroup': "Grid",
                                                                               'OutputLevel': GridOneLevel,
                                                                               'Filter': "Leveled"}
                                                                           )

        originalGrid8TransformList = self.FetchStosTransformsByInputTransformChecksum(transformList,
                                                                                      stos_group_name="Grid8")
        self.assertGreater(len(originalGrid8TransformList), 0, "Transform list should not be empty")

        grid8TransformList = self.RunPipelineToRefreshStosGroupTransforms(originalGrid8TransformList,
                                                                          stos_group_name=f'Grid{GridTwoLevel}',
                                                                          func=self.RunRefineSectionAlignment,
                                                                          func_args_dict={
                                                                              'InputGroup': "Grid",
                                                                              'InputLevel': GridOneLevel,
                                                                              'OutputGroup': "Grid",
                                                                              'OutputLevel': GridTwoLevel,
                                                                              'Filter': "Leveled"}
                                                                          )

        originalGrid1TransformList = self.FetchStosTransformsByInputTransformChecksum(originalGrid8TransformList,
                                                                                      stos_group_name="Grid1")
        self.assertGreater(len(originalGrid1TransformList), 0, "Transform list should not be empty")

        grid1TransformList = self.RunPipelineToRefreshStosGroupTransforms(originalGrid1TransformList,
                                                                          stos_group_name='Grid1',
                                                                          func=self.RunScaleVolumeTransforms,
                                                                          func_args_dict={
                                                                              'InputGroup': "Grid",
                                                                              'InputLevel': GridTwoLevel,
                                                                              'OutputLevel': 1}
                                                                          )

        originalsliceToVolume1TransformList = self.FetchStosTransformsByInputTransformChecksum(
            originalGrid1TransformList, stos_group_name="SliceToVolume1")
        self.assertGreater(len(originalsliceToVolume1TransformList), 0, "Transform list should not be empty")

        sliceToVolume1 = self.RunPipelineToRefreshStosGroupTransforms(originalsliceToVolume1TransformList,
                                                                      stos_group_name='SliceToVolume1',
                                                                      func=self.RunSliceToVolume,
                                                                      func_args_dict={})

        originalChannelToMosaicUntranslatedTransformList = self.FetchMosaicToVolumeTransformsByInputTransformChecksum(
            originalsliceToVolume1TransformList)
        self.assertGreater(len(originalChannelToMosaicUntranslatedTransformList), 0,
                           "Transform list should not be empty")

        originalChannelToMosaicTransformList = self.FetchMosaicToVolumeTransformsByInputTransformChecksum(
            originalChannelToMosaicUntranslatedTransformList)
        self.assertGreater(len(originalChannelToMosaicTransformList), 0, "Transform list should not be empty")

        sliceToVolume1 = self.RunPipelineToRefreshChannelToMosaicTransforms(
            originalChannelToMosaicUntranslatedTransformList,
            originalChannelToMosaicTransformList,
            func=self.RunMosaicToVolume,
            func_args_dict={})

    def RunPipelineToRefreshStosGroupTransforms(self, transformList: list[TransformNode],
                                                stos_group_name: str,
                                                func: Callable,
                                                func_args_dict: dict[str, typing.Any]):
        '''Run a pipeline that should update every transform in the transform list.
           Returns the updated transforms'''

        full_transform_paths = setup_pipeline.FullPathsForNodes(transformList)
        existing_transform_paths = [path for path in full_transform_paths if os.path.exists(path)]
        last_modified_dict = setup_pipeline.BuildPathToModifiedDateMap(existing_transform_paths)
        original_checksum_by_path = self._stos_checksum_map_for_transforms(transformList)

        updatedVolumeObj = func(**func_args_dict)

        return self._EnsureStosGroupTransformsRefreshed(volumeObj=updatedVolumeObj,
                                                        stos_group_name=stos_group_name,
                                                        originalTransformList=transformList,
                                                        last_modified_dict=last_modified_dict,
                                                        original_checksum_by_path=original_checksum_by_path)

    def _EnsureStosGroupTransformsRefreshed(self,
                                            volumeObj: VolumeNode,
                                            stos_group_name: str,
                                            originalTransformList: list[TransformNode],
                                            last_modified_dict: dict[str, int],
                                            original_checksum_by_path: dict[str, str]) -> list[TransformNode]:
        '''Given a list of transforms, ensure that each transform has been updated'''

        stosGroup = volumeObj.find("Block/StosGroup[@Name='%s']" % stos_group_name)
        self.assertIsNotNone(stosGroup, "Stos group not found %s" % stos_group_name)

        self.VerifyFilesLastModifiedDateChanged(last_modified_dict)

        updatedTransforms = []
        for originalTransform in originalTransformList:
            updatedTransform = stosGroup.find("SectionMappings/Transform[@Path='%s']" % originalTransform.Path)
            self.assertIsNotNone(updatedTransform, "Updated transform is None, should match manual transform info")

            original_path = originalTransform.FullPath
            updated_checksum = stosfile.StosFile.LoadChecksum(updatedTransform.FullPath)
            if original_path in original_checksum_by_path:
                self.assertNotEqual(updated_checksum, original_checksum_by_path[original_path],
                                    "Checksums should not match after being replaced by a manual stos file")
            else:
                self.assertTrue(os.path.exists(updatedTransform.FullPath),
                                "Transform output was not regenerated for %s" % original_path)

            updatedTransforms.append(updatedTransform)

        return updatedTransforms

    def RunPipelineToRefreshChannelToMosaicTransforms(self,
                                                      transform_untranslated_list: list[TransformNode],
                                                      transform_translated_list: list[TransformNode],
                                                      func: Callable, func_args_dict: dict[str, Any]):
        '''Run a pipeline that should update every transform in the transform list.
           Returns the updated transforms'''

        full_untranslated_transform_paths = setup_pipeline.FullPathsForNodes(transform_untranslated_list)
        last_untranslated_modified_dict = setup_pipeline.BuildPathToModifiedDateMap(full_untranslated_transform_paths)

        full_translated_transform_paths = setup_pipeline.FullPathsForNodes(transform_translated_list)
        last_translated_modified_dict = setup_pipeline.BuildPathToModifiedDateMap(full_translated_transform_paths)

        updatedVolumeObj = func(**func_args_dict)

        self._EnsureChannelToMosaicTransformsRefreshed(volumeObj=updatedVolumeObj,
                                                       originalTransformList=transform_untranslated_list,
                                                       last_modified_dict=last_untranslated_modified_dict)

        return self._EnsureChannelToMosaicTransformsRefreshed(volumeObj=updatedVolumeObj,
                                                              originalTransformList=transform_translated_list,
                                                              last_modified_dict=last_translated_modified_dict)

    def _EnsureChannelToMosaicTransformsRefreshed(self, volumeObj: VolumeNode,
                                                  originalTransformList: list[TransformNode],
                                                  last_modified_dict: dict[str, int]) -> list[TransformNode]:

        self.VerifyFilesLastModifiedDateChanged(last_modified_dict)

        updatedTransforms = []
        for originalTransform in originalTransformList:
            updatedTransform = self._FetchMosaicToVolumeTransform(volumeObj, originalTransform)

            self.assertNotEqual(updatedTransform.Checksum, originalTransform.Checksum,
                                "Checksums should not match after being replaced by a manual stos file")

            updatedTransforms.append(updatedTransform)

        return updatedTransforms


class TestIDocSingleSectionImport(IDocTest):

    _import_source_cache_path: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        """Stage read-only import input once; each test copies from this cache."""
        super(TestIDocSingleSectionImport, cls).setUpClass()
        section_number = 17
        source_path = os.path.join(
            os.environ["TESTINPUTPATH"],
            "PlatformRaw",
            "IDOC",
            "RC2_Micro",
            str(section_number),
        )
        if not os.path.exists(source_path):
            raise unittest.SkipTest(f"Missing source import data: {source_path}")
        cache_root = os.path.join(os.environ.get("TESTOUTPUTPATH", "/tmp/nornir-test-output"), "_ImportSourceCache")
        cls._import_source_cache_path = os.path.join(cache_root, str(section_number))
        if not os.path.isdir(cls._import_source_cache_path):
            os.makedirs(os.path.dirname(cls._import_source_cache_path), exist_ok=True)
            shutil.copytree(source_path, cls._import_source_cache_path)

    @property
    def SourceImportedDataPath(self) -> str:
        return os.path.join(self.PlatformFullPath, self.VolumePath)

    @property
    def ImportedDataPath(self) -> str:
        # Keep this test fully writable by importing from a staged copy
        # under TESTOUTPUTPATH rather than the read-only TESTINPUTPATH mount.
        return os.path.join(self.TestOutputPath, "ImportSource", str(self.SectionNumber))

    @property
    def VolumePath(self):
        return os.path.join("RC2_Micro", f"{self.SectionNumber}")

    @property
    def SectionNumber(self):
        return 17

    @property
    def HistogramFullPath(self):
        return os.path.join(self.ImportedDataPath, nornir_buildmanager.importers.DefaultHistogramFilename)

    def setUp(self):
        super(TestIDocSingleSectionImport, self).setUp()
        self.assertIsNotNone(self._import_source_cache_path)
        os.makedirs(os.path.dirname(self.ImportedDataPath), exist_ok=True)
        if os.path.exists(self.ImportedDataPath):
            shutil.rmtree(self.ImportedDataPath)
        # Must be a real copy, not hardlinks: import/histogram metadata is written here during the test.
        shutil.copytree(self._import_source_cache_path, self.ImportedDataPath)

    def LoadMetaData(self):
        '''Updates the object's meta-data variables from disk'''

        # Load the meta-data from the volumedata.xml file
        self.VolumeObj = nornir_buildmanager.volumemanager.volumemanager.VolumeManager.Load(self.TestOutputPath)

        self.ChannelData = self.VolumeObj.find("Block/Section[@Number='17']/Channel")
        self.assertIsNotNone(self.ChannelData, "Could not locate channel meta-data")
        self.RawFilterObj = self._getRawDataFilterNode(self.SectionNumber)

        # OK, by default the transforms should be correct
        self.StageTransform = self.ChannelData.GetChildByAttrib('Transform', 'Name', 'Stage')
        #        self.PruneTransform = self.ChannelData.GetChildByAttrib('Transform', 'Name', 'Prune')
        #        self.TranslateTransform = self.ChannelData.GetChildByAttrib('Transform', 'Name', 'Translate')
        self.GridTransform = self.ChannelData.GetChildByAttrib('Transform', 'Name', 'Grid')
        #        self.ZeroGridTransform = self.ChannelData.GetChildByAttrib('Transform', 'Name', 'ZeroGrid')

        self.assertIsNotNone(self.StageTransform)

    #        self.assertIsNotNone(self.PruneTransform)
    #        self.assertIsNotNone(self.TranslateTransform)
    #        self.assertIsNotNone(self.GridTransform)
    #        self.assertIsNotNone(self.ZeroGridTransform)

    @property
    def Block(self):
        block = self.VolumeObj.find('Block')
        self.assertIsNotNone(block)
        return block

    def _getRawDataFilterNode(self, SectionNumber):
        SectionNode = self.Block.GetSection(SectionNumber)
        self.assertIsNotNone(SectionNode)

        ChannelNode = SectionNode.GetChannel('TEM')
        self.assertIsNotNone(ChannelNode)

        # Legacy (-NoCrush) imports write Raw8, crushed imports Quantized.
        FilterNode = ChannelNode.GetFilter('Raw8')
        if FilterNode is None:
            FilterNode = ChannelNode.GetFilter('Quantized')
        self.assertIsNotNone(FilterNode)

        return FilterNode

    def CreateImportContrastOverrideMapping(self, sectionNumber, MinVal, MaxVal, Gamma) -> dict[
        int, nornir_buildmanager.importers.ContrastValue]:
        ContrastMap = {
            sectionNumber: nornir_buildmanager.importers.ContrastValue(sectionNumber, MinVal, MaxVal, Gamma)}
        return ContrastMap

    def VerifyFilterContrast(self, MinVal, MaxVal, Gamma):
        FilterObj = self._getRawDataFilterNode(self.SectionNumber)
        self.assertIsNotNone(FilterObj)

        self.assertFalse(FilterObj.IsContrastMismatched(MinVal, MaxVal, Gamma))

    def test_i_doc_single_section_import_test(self):
        # Contrast overrides only change pixels of legacy contrast-stretched tiles.
        self.IDocImportExtraArgs = ['-NoCrush']
        self.RunImport()
        self.LoadMetaData()

        SectionNodes = list(self.VolumeObj.findall("Block/Section"))
        self.assertEqual(len(SectionNodes), 1)

        IDocData = self.ChannelData.GetChildByAttrib('Data', 'Name', 'IDoc')
        self.assertIsNotNone(IDocData)

        LogData = self.ChannelData.GetChildByAttrib('Data', 'Name', 'Log')
        self.assertIsNotNone(LogData)

        BlockNode = self.VolumeObj.find('Block')
        self.assertIsNotNone(BlockNode)

        FilterObj = self._getRawDataFilterNode(self.SectionNumber)
        self.assertIsNotNone(FilterObj)

        OriginalMaxIntensity = FilterObj.MaxIntensityCutoff
        OriginalMinIntensity = FilterObj.MinIntensityCutoff
        OriginalGamma = FilterObj.Gamma

        TargetMinIntensity = 1500
        TargetMaxIntensity = 6000
        TargetGamma = 1.0

        ContrastMap = self.CreateImportContrastOverrideMapping(self.SectionNumber, TargetMinIntensity,
                                                               TargetMaxIntensity, Gamma=TargetGamma)

        # Make sure we have images and mosaics for the original imported data.  We want to make sure these are regenerated after the second import.
        self.RunHistogram(Transform='Stage')
        self.LoadMetaData()

        # histogramNode = self.RawFilterObj.GetHistogram()
        # self.assertFalse(histogramNode.IsContrastMismatched(OriginalMinIntensity, OriginalMaxIntensity, OriginalGamma))
        self.RunAdjustContrast(Transform='Stage')

        # I do not run mosaic based on the prune transform both to save time and to ensure that rebuilding the prune transform is not rebuilding the mosaic and images by some side-effect
        self.RunMosaic(Filter='Leveled', Transform='Stage')
        self.RunAssemble(Channels='TEM', Filter='Leveled', TransformName='Grid', Levels=[2,8])
        self.LoadMetaData()

        # self.assertFalse(self.RawFilterObj.TilePyramid.IsContrastMismatched(OriginalMinIntensity, OriginalMaxIntensity, OriginalGamma))
        # self.assertFalse(self.RawFilterObj.Imageset.IsContrastMismatched(OriginalMinIntensity, OriginalMaxIntensity, OriginalGamma))
        self.EnsureTilePyramidIsFull(self.RawFilterObj, 25)

        self.RunSetFilterLocked(str(self.SectionNumber), Channels="TEM", Filters="Raw8", Locked="1")

        nornir_buildmanager.importers.SaveHistogramCutoffs(self.HistogramFullPath, ContrastMap)

        self.RunImport()
        self.LoadMetaData()
        self.VerifyFilterContrast(OriginalMinIntensity, OriginalMaxIntensity, OriginalGamma)

        self.RunSetFilterLocked(str(self.SectionNumber), Channels="TEM", Filters="Raw8", Locked="0")

        self.RunImport()
        self.LoadMetaData()
        self.VerifyFilterContrast(TargetMinIntensity, TargetMaxIntensity, Gamma=TargetGamma)

        # Check that the histogram has the new target values
        self.RunHistogram(Transform='Stage')
        self.LoadMetaData()
        # self.assertFalse(self.RawFilterObj.GetHistogram().IsContrastMismatched(TargetMinIntensity, TargetMaxIntensity, TargetGamma))

        self.RunAdjustContrast(Transform='Stage')
        self.RunMosaic(Filter='Leveled', Transform='Stage')

        self.LoadMetaData()
        # self.assertFalse(self.RawFilterObj.Imageset.IsContrastMismatched(TargetMinIntensity, TargetMaxIntensity, TargetGamma))

    def test_crushed_import_ignores_contrast_overrides(self):
        """The default import crushes tiles; a contrast override changes neither the tiles nor CrushCodeSpan."""
        self.RunImport()
        self.LoadMetaData()

        FilterObj = self._getRawDataFilterNode(self.SectionNumber)
        params = CrushParams.from_attributes(FilterObj.attrib)
        assert params is not None, "Quantized has no crush attributes"
        self.assertEqual(FilterObj.BitsPerPixel, params.bits)
        self.EnsureTilePyramidIsFull(FilterObj, 25)

        tiles = sorted(glob.glob(os.path.join(FilterObj.TilePyramid.GetLevel(1).FullPath, '*.png')))
        self.assertEqual(noise_crush.read_crush_params(tiles[0]), params)
        for tile in tiles:
            self.assertLess(os.path.getsize(tile), 8 * 1024 * 1024)  # raw 4080x4080 uint16 is 33 MB
        tile_mtimes = {tile: os.path.getmtime(tile) for tile in tiles}
        histogram_span = FilterObj.CrushCodeSpan
        self.assertIsNotNone(histogram_span, "A crushed import records CrushCodeSpan from its code histogram")

        TargetMinIntensity = 1500
        TargetMaxIntensity = 6000
        ContrastMap = self.CreateImportContrastOverrideMapping(self.SectionNumber, TargetMinIntensity,
                                                               TargetMaxIntensity, Gamma=1.0)
        nornir_buildmanager.importers.SaveHistogramCutoffs(self.HistogramFullPath, ContrastMap)

        self.RunImport()
        self.LoadMetaData()
        FilterObj = self._getRawDataFilterNode(self.SectionNumber)
        self.assertTrue(params.same_quantization(CrushParams.from_attributes(FilterObj.attrib)))
        # Crushed filters carry no contrast (ClearCrushedFilterContrast, 2026-11-05), and crushed imports do not read
        # the contrast-overrides file at all (be271ac, 2026-11-18): CrushCodeSpan stays the code-histogram span.
        self.assertIsNone(FilterObj.MinIntensityCutoff)
        self.assertIsNone(FilterObj.MaxIntensityCutoff)
        self.assertEqual(FilterObj.CrushCodeSpan, histogram_span)
        self.assertNotAlmostEqual(FilterObj.CrushCodeSpan, (TargetMaxIntensity - TargetMinIntensity) / params.step,
                                  delta=0.01, msg="CrushCodeSpan came from the contrast override")
        self.assertEqual({tile: os.path.getmtime(tile) for tile in tiles}, tile_mtimes)

        # The TEMBuild chain: mosaic and assemble on the codes, then Leveled from the assembled images.
        self.RunMosaic(Filter='Quantized', Transform='Stage')
        self.RunAssemble(Channels='TEM', Filter='Quantized', TransformName='Grid', Levels=[8, 16])
        self.RunAdjustAssembledContrast(Levels=[8, 16])
        self.LoadMetaData()
        leveled = self.ChannelData.GetFilter('Leveled')
        self.assertFalse(leveled.HasTilePyramid)
        self.assertEqual(leveled.MinIntensityCutoff, FilterObj.CrushDisplayRange[0])

    def tearDown(self):
        IDocTest.tearDown(self)
        if os.path.exists(self.HistogramFullPath):
            os.remove(self.HistogramFullPath)


# class IDocAlignOutputTest(setup_pipeline.CopySetupTestBase):
#     '''Attemps an alignment on a cached copy of the output from IDocBuildTest'''
#
#     @property
#     def VolumePath(self):
#         return "RC2_4Square_Aligned"
#
#     @property
#     def Platform(self):
#         return "IDOC"
#
#     def runTest(self):
#         # Doesn't need to run if IDocBuildTest is run, here for debugging convienience if it fails
#
#         BruteLevel = 32
#         self.RunScaleVolumeTransforms(InputGroup="Grid", InputLevel=BruteLevel / 4, OutputLevel=1)
#         self.RunSliceToVolume()
#         self.RunMosaicToVolume()
#         self.RunCreateVikingXML("SliceToVolume")
#         self.RunAssembleMosaicToVolume(Channels="TEM")


class TestIDocBuild(IDocTest, StosRebuildHelper):

    def StosGridManualStosPath(self, level):
        """Name of the folder containing manual stos file overrides"""
        return f"IDocBuildTest_Grid{level}Manual"

    def StosGridManualStosFullPath(self, level: int) -> str:
        """Full path of the folder containing manual stos file overrides"""
        return os.path.join(self.PlatformFullPath, self.StosGridManualStosPath(level))

    @property
    def repro_directory(self) -> str:
        """If this test fails, move the current state of the output here so that
        IDocBuildTestBootstrapDebugging can skip successful steps and focus on the failing one."""
        return os.path.join(os.environ["TESTOUTPUTPATH"], "Repros", "IDocBuildTest")

    @property
    def repro_directory_before_force_stos_rebuild(self) -> str:
        """Volume state immediately before ForceStosRebuildFromBruteLevel (used by the repro harness)."""
        return os.path.join(os.environ["TESTOUTPUTPATH"], "Repros", "IDocBuildTest_BeforeForceStosRebuild")

    def _save_repro_copy(self, repro_path: str) -> None:
        """Copy the current test output tree to a repro snapshot path."""
        if os.path.exists(repro_path):
            nornir_shared.files.rmtree(repro_path)
        os.makedirs(os.path.dirname(repro_path), exist_ok=True)
        shutil.copytree(self.TestOutputPath, repro_path, copy_function=shutil.copy2)

    def test_i_doc_build_test(self):
        # The legacy chain: contrast-stretched Raw8 tiles, AdjustContrast to Leveled tiles, Mosaic on Leveled.
        self.IDocImportExtraArgs = ['-NoCrush']
        try:
            BruteLevel = 16
            GridLevelOne = 16
            GridLevelTwo = 8

            self.RunImport()
            self.RunPrune()

            self.RunSetPruneCutoff(Value="7.5", Section="693", Channels="*", Filters="Raw8")

            self.RunHistogram()

            self.RunSetContrast(MinValue="125", MaxValue="NaN", GammaValue="NaN", Section="693", Channels="*",
                                Filters="Raw8")

            self.RunAdjustContrast()

            self.RemoveAndRegenerateTile(RegenFunction=self.RunAdjustContrast, RegenKwargs={'Sections': 691},
                                         section_number=691, channel='TEM', filter_name='Leveled', level=1)
            self.RemoveAndRegenerateTile(RegenFunction=self.RunAdjustContrast, RegenKwargs={'Sections': 691},
                                         section_number=691, channel='TEM', filter_name='Leveled', level=2)
            self.RemoveAndRegenerateTile(RegenFunction=self.RunAdjustContrast, RegenKwargs={'Sections': 691},
                                         section_number=691, channel='TEM', filter_name='Leveled', level=4)

            self.RunSetFilterLocked('693', Channels="TEM", Filters="Leveled", Locked="1")
            self.RunSetFilterLocked('693', Channels="TEM", Filters="Leveled", Locked="0")

            self.RunMosaic(Filter="Leveled")
            self.RunMosaicReport()
            self.RunAssemble(Channels='TEM', Levels=[8, 16])

            self.RunCreateVikingXML(StosGroup=None, StosMap=None, OutputFile="Mosaic")
            self.RunMosaicReport()

            # Copy output here to run IDocAlignTest

            self.RunCreateBlobFilter(Channels="TEM", Filter="Leveled", Levels="8,16,%d" % (BruteLevel))
            # These sections are about 485 px on their shorter side at downsample 16, so the pairs register at Blob
            # level 8 (James, q001270) and every pose there weighs under 3 (1.68-2.80 on 2026-12-08; two pairs reached
            # 3.0 and 3.1 at 16), so AlignSections stops after writing them (James, q001269). The test goes on from
            # the written .stos files to exercise the later stages, as test_pmg does.
            with self.assertRaises(nornir_buildmanager.exceptions.AllBrutePosesAmbiguousError):
                self.RunAlignSections(Channels="TEM", Filters="Blob", Levels=BruteLevel, Center=693)

            self.RunAssembleStosOverlays(Group="StosBrute", Downsample=BruteLevel, StosMap='PotentialRegistrationChain')
            self.RunSelectBestRegistrationChain(Group="StosBrute", Downsample=BruteLevel,
                                                InputStosMap='PotentialRegistrationChain', OutputStosMap='FinalStosMap')

            self.RunRefineSectionAlignment(InputGroup="StosBrute", InputLevel=BruteLevel, OutputGroup="Grid",
                                           OutputLevel=GridLevelOne, Filter="Leveled")
            self.RunRefineSectionAlignment(InputGroup="Grid", InputLevel=GridLevelOne, OutputGroup="Grid",
                                           OutputLevel=GridLevelTwo, Filter="Leveled")

            # Copy output here to run IDocAlignOutputTest

            self.RunScaleVolumeTransforms(InputGroup="Grid", InputLevel=GridLevelTwo, OutputLevel=1)
            self.RunSliceToVolume()
            self.RunMosaicToVolume()
            self.RunCreateVikingXML(StosGroup='SliceToVolume1', StosMap='SliceToVolume', OutputFile="SliceToVolume")
            self.RunAssembleMosaicToVolume(Channels="TEM")
            self.RunMosaicReport(OutputFile='VolumeReport')
            self.RunExportImages(Channels="Registered_TEM", Filters="Leveled", AssembleLevel=GridLevelOne)

            self.RunAssemble(Channels='TEM', Levels=[1])
            self.RunExportImages(Channels="TEM", Filters="Leveled", AssembleLevel=1, Output="MosaicExport")

            # TODO, this failed.  Fix it
            self._save_repro_copy(self.repro_directory_before_force_stos_rebuild)
            self.ForceStosRebuildFromBruteLevel(self.StosGridManualStosFullPath(GridLevelOne), BruteLevel, GridLevelOne)

            self.RunCalculateStosGroupWarpMetrics()
        except:
            try:
                repro = self.repro_directory
                if os.path.exists(repro):
                    nornir_shared.files.rmtree(repro)
                os.makedirs(os.path.dirname(repro), exist_ok=True)
                if os.path.isdir(self.TestOutputPath):
                    shutil.move(self.TestOutputPath, repro)
            except OSError as e:
                self.Logger.error(
                    f"\nCould not move test output into reproduction directory: "
                    f"{self.TestOutputPath} -> {repro}\n{e}\n\n")
            raise


@unittest.skip("Debug-only harness; enable while reproducing a TestIDocBuild failure")
class IDocBuildTestBootstrapDebugging(setup_pipeline.ReproSetupTestBase, StosRebuildHelper):
    """Debugging harness for TestIDocBuild failures.

    This class is skipped during normal test runs and must not be counted as a
    product test failure. Enable it only while actively debugging a captured
    ``TestIDocBuild`` failure.

    To use:
    1. Run TestIDocBuild until it fails.  The except block moves the test output to
       TESTOUTPUTPATH/Repros/IDocBuildTest automatically (preserving file mtimes).
       A copy is also saved to Repros/IDocBuildTest_BeforeForceStosRebuild before
       ForceStosRebuildFromBruteLevel for this harness.
    2. Temporarily comment out the @unittest.skip decorator above.
    3. Comment out every step in test_i_doc_build_repro that succeeded in the failing run,
       leaving only the step(s) that failed and those after it.
    4. Run this test to iterate quickly on the failure without repeating the long setup.
    """

    @property
    def VolumePath(self) -> str:
        return "IDocBuildTest"

    @property
    def ReproSourcePath(self) -> str:
        before_force = os.path.join(os.environ["TESTOUTPUTPATH"], "Repros",
                                    f"{self.VolumePath}_BeforeForceStosRebuild")
        if setup_pipeline.ReproSetupTestBase._repro_dir_is_populated(before_force):
            return before_force
        return super().ReproSourcePath

    def StosGridManualStosFullPath(self, level: int) -> str:
        return os.path.join(
            self.TestInputPath, "PlatformRaw", "IDOC",
            f"IDocBuildTest_Grid{level}Manual"
        )

    def _strip_grid16_manual_state_for_force_stos_rebuild(self, grid_level: int = 16) -> None:
        """Restore Grid16 to its pre-manual-override state when only the post-failure repro exists."""
        grid_path = os.path.join(self.TestOutputPath, "TEM", f"Grid{grid_level}")
        manual_dir = os.path.join(grid_path, "Manual")
        manual_files = glob.glob(os.path.join(manual_dir, "*.stos"))
        for manual_file in manual_files:
            output_path = os.path.join(grid_path, os.path.basename(manual_file))
            if os.path.exists(output_path):
                os.remove(output_path)
            os.remove(manual_file)

        backup_volumedata = os.path.join(grid_path, "VolumeData.xml.backup.xml")
        volumedata = os.path.join(grid_path, "VolumeData.xml")
        if os.path.exists(backup_volumedata):
            shutil.copy2(backup_volumedata, volumedata)

    def setUp(self):
        super().setUp()
        if not self._repro_snapshot_populated:
            return
        before_force = os.path.join(os.environ["TESTOUTPUTPATH"], "Repros",
                                  f"{self.VolumePath}_BeforeForceStosRebuild")
        if not setup_pipeline.ReproSetupTestBase._repro_dir_is_populated(before_force):
            self._strip_grid16_manual_state_for_force_stos_rebuild()

    def test_i_doc_build_repro(self):
        if self.pass_without_repro_snapshot():
            return

        BruteLevel = 16
        GridLevelOne = 16
        GridLevelTwo = 8

        # Comment out steps that already passed in the failing run so they are skipped.
        # self.RunImport()
        # self.RunPrune()
        #
        # self.RunSetPruneCutoff(Value="7.5", Section="693", Channels="*", Filters="Raw8")
        #
        # self.RunHistogram()
        #
        # self.RunSetContrast(MinValue="125", MaxValue="NaN", GammaValue="NaN", Section="693", Channels="*", Filters="Raw8")
        #
        # self.RunAdjustContrast()
        #
        # self.RemoveAndRegenerateTile(RegenFunction=self.RunAdjustContrast, RegenKwargs={'Sections': 691}, section_number=691, channel='TEM', filter_name='Leveled', level=1)
        # self.RemoveAndRegenerateTile(RegenFunction=self.RunAdjustContrast, RegenKwargs={'Sections': 691}, section_number=691, channel='TEM', filter_name='Leveled', level=2)
        # self.RemoveAndRegenerateTile(RegenFunction=self.RunAdjustContrast, RegenKwargs={'Sections': 691}, section_number=691, channel='TEM', filter_name='Leveled', level=4)
        #
        # self.RunSetFilterLocked('693', Channels="TEM", Filters="Leveled", Locked="1")
        # self.RunSetFilterLocked('693', Channels="TEM", Filters="Leveled", Locked="0")
        #
        # self.RunMosaic(Filter="Leveled")
        # self.RunMosaicReport()
        # self.RunAssemble(Channels='TEM', Levels=[8, 16])
        
        # self.RunCreateVikingXML(StosGroup=None, StosMap=None, OutputFile="Mosaic")
        # self.RunMosaicReport()
        
        # self.RunCreateBlobFilter(
        #     Channels="TEM",
        #     Filter="Leveled",
        #     Levels="8,16,%d" % BruteLevel,
        #     Radius=5,
        #     Median=3,
        #     Max=3,
        # )
        # self.RunAlignSections(Channels="TEM", Filters="Blob", Levels=BruteLevel, Center=693)
        
        # self.RunAssembleStosOverlays(Group="StosBrute", Downsample=BruteLevel, StosMap='PotentialRegistrationChain')
        # self.RunSelectBestRegistrationChain(Group="StosBrute", Downsample=BruteLevel,
        #                                     InputStosMap='PotentialRegistrationChain', OutputStosMap='FinalStosMap')

        # self.RunRefineSectionAlignment(InputGroup="StosBrute", InputLevel=BruteLevel, OutputGroup="Grid",
        #                                OutputLevel=GridLevelOne, Filter="Leveled")
        # self.RunRefineSectionAlignment(InputGroup="Grid", InputLevel=GridLevelOne, OutputGroup="Grid",
        #                                 OutputLevel=GridLevelTwo, Filter="Leveled")

        # self.RunScaleVolumeTransforms(InputGroup="Grid", InputLevel=GridLevelTwo, OutputLevel=1)
        # self.RunSliceToVolume()
        # self.RunMosaicToVolume()
        # self.RunCreateVikingXML(StosGroup='SliceToVolume1', StosMap='SliceToVolume', OutputFile="SliceToVolume")
        # self.RunAssembleMosaicToVolume(Channels="TEM")
        # self.RunMosaicReport(OutputFile='VolumeReport')
        # self.RunExportImages(Channels="Registered_TEM", Filters="Leveled", AssembleLevel=GridLevelOne)

        # self.RunAssemble(Channels='TEM', Levels=[1])
        # self.RunExportImages(Channels="TEM", Filters="Leveled", AssembleLevel=1, Output="MosaicExport")

        self.ForceStosRebuildFromBruteLevel(self.StosGridManualStosFullPath(GridLevelOne),
                                            BruteLevel=BruteLevel, GridOneLevel=GridLevelOne)

        self.RunCalculateStosGroupWarpMetrics()


# ===============================================================================
# class IDocAlignTest(setup_pipeline.CopySetupTestBase):
#     '''Attemps an alignment on a cached copy of the output from IDocBuildTest'''
#
#     @property
#     def VolumePath(self):
#         return "IDocAlignTest"
#
#     @property
#     def Platform(self):
#         return "IDOC"
#
#     def runTest(self):
#         # Doesn't need to run if IDocBuildTest is run, here for debugging convienience if it fails
#         # return
#         BruteLevel = 32
#
#         self.RunRefineSectionAlignment(InputGroup="Grid", InputLevel=BruteLevel, OutputGroup="Grid", OutputLevel=BruteLevel / 4, Filter="Leveled")
#         self.RunScaleVolumeTransforms(InputGroup="Grid", InputLevel=BruteLevel / 4, OutputLevel=1)
#         self.RunSliceToVolume()
#         self.RunMosaicToVolume()
#         self.RunCreateVikingXML(StosGroup='SliceToVolume1', StosMap='SliceToVolume', OutputFile="SliceToVolume")
#         self.RunAssembleMosaicToVolume(Channels="TEM")
#         self.RunMosaicReport(OutputFile='VolumeReport')
#         self.RunExportImages(Channels="Registered", Filters="Leveled", AssembleLevel=16)
# # ===============================================================================

class TestIdocReader(IDocTest):

    @property
    def VolumePath(self):
        return "RC2_Micro"

    def test_idoc_reader_test(self):
        NumLogTiles = 25

        idocDir = os.path.join(self.ImportedDataPath, '17', '*.idoc')
        idocFiles = glob.glob(idocDir)

        self.assertEqual(len(idocFiles), 1, "Idoc file not found")

        idocFile = idocFiles[0]
        self.assertTrue(os.path.exists(idocFile))

        IDocData = idoc.IDoc.Load(idocFile)

        self.assertEqual(IDocData.ImageSeries, 1)
        self.assertEqual(IDocData.PixelSpacing, 21.76)
        self.assertEqual(IDocData.ImageSize, [4080, 4080])
        self.assertEqual(IDocData.Montage, 1)
        self.assertEqual(IDocData.DataMode, 1)

        self.assertEqual(len(IDocData.tiles), NumLogTiles,
                         "Incorrect number of tiles found in log, expected " + str(NumLogTiles) + ", got " + str(
                             len(IDocData.tiles)))

        # From the log file we see that the tile wtih Z=6 should have a drift of 0.69 nm/sec
        TileData = IDocData.tiles[5]
        self.assertIsNotNone(TileData)
        self.assertEqual(TileData.Image, '10005.tif')
        self.assertEqual(TileData.Magnification, 5000)
        self.assertEqual(TileData.Intensity, 0.549157)
        self.assertEqual(TileData.SpotSize, 2)
        self.assertEqual(TileData.ExposureTime, 0.75)
        self.assertEqual(TileData.RotationAngle, -178.3)
        self.assertEqual(TileData.Defocus, -6.8902)
        self.assertEqual(TileData.PieceCoordinates, [3590, 7180, 0])
        return


class TestLogReader(IDocTest):

    @property
    def VolumePath(self):
        return "RC2_Micro"

    def validateLogEntries(self, LogData):
        NumLogTiles = 25

        self.assertEqual(LogData.Version, "3.1.1a,  built Nov  9 2011  14:20:16")
        self.assertEqual(LogData.StartupDateTime,
                         datetime.datetime.strptime("4/22/2012  16:03:59", '%m/%d/%Y %H:%M:%S'))
        self.assertEqual(LogData.PropertiesVersion, "Sep 30, 2011")
        self.assertEqual(LogData.MontageStart, 4719.609)
        self.assertEqual(LogData.MontageEnd, 5467.422)

        self.assertEqual(len(LogData.tileData), NumLogTiles,
                         "Incorrect number of tiles found in log, expected " + str(NumLogTiles) + ", got " + str(
                             len(LogData.tileData)))

        # From the log file we see that the tile wtih Z=6 should have a drift of 0.69 nm/sec
        TileData = LogData.tileData[6]
        self.assertIsNotNone(TileData)
        self.assertEqual(TileData.drift, 0.69)
        self.assertEqual(TileData.driftUnits, "nm/sec")
        self.assertEqual(len(TileData.driftStamps), 1)
        self.assertEqual(TileData.startAcquisitionTime, 4924.937)
        self.assertEqual(TileData.endAcquisitionTime, 4948.016)

        # From the log file we see that the tile wtih Z=22 should have two recorded drifts, 1.38, 0.9
        TileData = LogData.tileData[23]
        self.assertIsNotNone(TileData)
        self.assertEqual(TileData.drift, 0.9)
        self.assertEqual(TileData.driftUnits, "nm/sec")
        self.assertEqual(len(TileData.driftStamps), 2)
        self.assertEqual(TileData.stageStopTime, 5409.531)

        self.assertEqual(TileData.driftStamps[0], (5423.234 - TileData.stageStopTime, 1.38, -0.73))
        self.assertEqual(TileData.driftStamps[1], (5430.875 - TileData.stageStopTime, 0.9, -0.58))

        self.assertEqual(TileData.startAcquisitionTime, 5402.328)
        self.assertEqual(TileData.endAcquisitionTime, 5433.453)

    def test_log_reader_test(self):
        logDir = os.path.join(self.ImportedDataPath, '17', '*.log')
        logFiles = glob.glob(logDir)

        self.assertEqual(len(logFiles), 1)

        logFile = logFiles[0]
        self.assertTrue(os.path.exists(logFile))

        LogData = serialemlog.SerialEMLog.Load(logFile, usecache=False)
        self.validateLogEntries(LogData)

        cachedLogData = serialemlog.SerialEMLog.Load(logFile, usecache=True)
        self.validateLogEntries(cachedLogData)

        outputGrid = os.path.join(self.TestOutputPath, 'Grid_' + os.path.basename(logFile) + '.png')
        outputDrift = os.path.join(self.TestOutputPath, 'Drift_' + os.path.basename(logFile) + '.png')

        serialemlog.PlotDwellTimeGrid(cachedLogData, outputGrid)
        serialemlog.PlotDriftSettleTime(cachedLogData, outputDrift)
        return


if __name__ == "__main__":
    # import syssys.argv = ['', 'Test.testName']
    unittest.main()
