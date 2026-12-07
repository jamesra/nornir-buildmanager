'''
Created on Apr 15, 2013

@author: u0490822
'''

import os
from typing import Generator

import nornir_buildmanager.volumemanager
import nornir_shared.misc as misc
from nornir_buildmanager import no_delete


def GetOrCreateImageNodeHelper(ParentNode, OutputImageName, InputTransformNode=None):
    # Create a node in the XML records
    Created = False
    OverlayImageNode = ParentNode.GetChildByAttrib('Image', 'Path', os.path.basename(OutputImageName))
    if not OverlayImageNode is None:
        if OverlayImageNode.NeedsValidation:
            cleaned, reason = OverlayImageNode.CleanIfInvalid()
            if cleaned:
                OverlayImageNode = None

            # Check the image against its input transform. Comparing the transform with itself cleaned the
            # transform node and deleted its .stos file.
            # Under -no-delete the stale node stays in the tree, so reuse it rather than append a second one.
            if (OverlayImageNode is not None and InputTransformNode is not None
                    and OverlayImageNode.CleanIfInputTransformMismatched(InputTransformNode)
                    and not no_delete.is_no_delete()):
                OverlayImageNode = None

    if OverlayImageNode is None:
        OverlayImageNode = nornir_buildmanager.volumemanager.ImageNode.Create(os.path.basename(OutputImageName))
        OverlayImageNode.SetTransform(InputTransformNode)
        ParentNode.append(OverlayImageNode)
        Created = True

    return Created, OverlayImageNode


def GetOrCreateHistogramNodeHelper(ParentNode,
                                   DataPath: str,
                                   ImagePath: str,
                                   InputTransformNode=None,
                                   Type: str | None = None):
    """Get or create the Histogram node whose Data child is DataPath, with child elements for the data and image.

    A re-run reuses the existing node, or replaces it when its input transform changed. Under -no-delete a stale
    node is kept (Clean is a no-op), so it is reused rather than a second node being appended.
    """
    created = False
    histogramNode = _FindHistogramForData(ParentNode, DataPath)
    if histogramNode is not None:
        if histogramNode.NeedsValidation:
            cleaned, reason = histogramNode.CleanIfInvalid()
            if cleaned:
                histogramNode = None

            # Check the histogram against its input transform. Comparing the transform with itself cleaned the
            # transform node and deleted its .stos file.
            if (histogramNode is not None and InputTransformNode is not None
                    and histogramNode.CleanIfInputTransformMismatched(InputTransformNode)
                    and not no_delete.is_no_delete()):
                histogramNode = None

    if histogramNode is None:
        histogramNode = nornir_buildmanager.volumemanager.HistogramNode.Create(InputTransformNode, Type=Type)
        DataNode = nornir_buildmanager.volumemanager.DataNode.Create(os.path.basename(DataPath))
        histogramNode.append(DataNode)

        if ImagePath is not None:
            ImageNode = nornir_buildmanager.volumemanager.ImageNode.Create(os.path.basename(ImagePath))
            histogramNode.append(ImageNode)

        histogramNode.SetTransform(InputTransformNode)
        ParentNode.append(histogramNode)
        created = True

    return created, histogramNode


def _FindHistogramForData(ParentNode, DataPath: str):
    """Return the Histogram under ParentNode whose Data child names DataPath, or None.

    A SectionMappings node can hold several transforms, each with its own histogram, so the first Histogram
    child is not necessarily ours.
    """
    data_name = os.path.basename(DataPath)
    for node in ParentNode.findall('Histogram'):
        data_node = node.DataNode
        if data_node is not None and data_node.Path == data_name:
            return node

    return None


def GetOrCreateNodeHelper(ParentNode, tag, Path, InputTransformNode=None, CreateFunc=None, ReplaceFunc=None):
    '''
    This function gets or creates a node.  If the node exists and does not pass the criteria function it will be removed.
    :param Element ParentNode: Element we are creating the node under
    :param str tag: Element tag name
    :param str Path: Path to the file resource
    :param TransformNode InputTransformNode: The transform node the node we are creating is expected to refer to
    :param function CreateFunc: Function to call if a new node is created and needs to be initialized
    :param function ReplaceFunc: Function to call if an existing node is found that does not pass the test
    '''
    raise NotImplementedError()


def CreateLevelNodes(ParentNode, DownsampleLevels):
    DownsampleLevels = misc.SortedListFromDelimited(DownsampleLevels)

    LevelsCreated = []
    for level in DownsampleLevels:
        LevelNode = ParentNode.GetChildByAttrib('Level', 'Downsample', level)
        if LevelNode is None:
            LevelNode = nornir_buildmanager.volumemanager.LevelNode.Create(level)
            [added, LevelNode] = ParentNode.UpdateOrAddChildByAttrib(LevelNode, 'Downsample')
            LevelsCreated.append(LevelNode)

        os.makedirs(LevelNode.FullPath, exist_ok=True)

    return LevelsCreated


def CreateImageSetForImage(ParentNode, ImageFullPath, Downsample=1, **attribs):
    if attribs is None:
        attribs = {}

    Type = ""
    if 'Type' in attribs:
        Type = attribs['Type']
        del attribs['Type']

    ImageSetNode = nornir_buildmanager.volumemanager.ImageSetNode.Create(Type, attrib=attribs)
    [NewImageSetNode, ImageSetNode] = ParentNode.UpdateOrAddChildByAttrib(ImageSetNode, 'Path')

    os.makedirs(ImageSetNode.FullPath, exist_ok=True)

    CreateLevelNodes(ImageSetNode, Downsample)

    LevelNode = ImageSetNode.GetChildByAttrib('Level', 'Downsample', Downsample)

    imagePath = os.path.basename(ImageFullPath)

    imagenode = nornir_buildmanager.volumemanager.ImageNode.Create(imagePath)
    [nodecreated, imagenode] = LevelNode.UpdateOrAddChildByAttrib(imagenode, 'Path')

    return ImageSetNode


def FindSectionImageSet(BlockNode, SectionNumber, ImageSetName, Downsample) -> Generator[
    nornir_buildmanager.volumemanager.ImageSetNode, None, None]:
    '''Find the first image matching the criteria'''
    InputImageSetXPathTemplate = "Section[@Number='%(SectionNumber)s']/Channel/Filter/ImageSet[@Name='%(ImageSetName)s']"
    InputImageXPathTemplate = "Level[@Downsample='%(Downsample)d']/Image"

    ImageSets = BlockNode.findall(InputImageSetXPathTemplate % {'SectionNumber': SectionNumber,
                                                                'ImageSetName': ImageSetName})
    for ImageSet in ImageSets:
        ImageXPath = InputImageXPathTemplate % {'Downsample': Downsample}
        ImageNode = ImageSet.find(ImageXPath)
        yield ImageSet
        return

    return


def MaskImageNodeForImageSet(ImageSetNode, Downsample):
    '''Return a mask image for an image set/downsample combo'''

    if hasattr(ImageSetNode, 'MaskName'):
        MappedMaskSetNode = ImageSetNode.Parent.GetChildByAttrib('ImageSet', 'Name', ImageSetNode.MaskName)

        if not MappedMaskSetNode is None:
            MaskImageXPathTemplate = "Level[@Downsample='%(Downsample)d']/Image"
            MaskImageXPath = MaskImageXPathTemplate % {'Downsample': Downsample}
            return MappedMaskSetNode.find(MaskImageXPath)

    return None


if __name__ == '__main__':
    pass
