'''
Created on Apr 15, 2013

@author: u0490822
'''

'''Image files are expected to have this naming convention:
    Section#_Channel_Comments'''

import shutil

from nornir_buildmanager import metadatautils
from nornir_buildmanager.importers import filenameparser, shared
from nornir_buildmanager.volumemanager import *
import nornir_shared.files
import nornir_shared.prettyoutput as prettyoutput
from .filenameparser import mapping

imageNameMappings = [mapping('Section', typefunc=int),
                     mapping('Channel', typefunc=str),
                     mapping('Filter', typefunc=str, default=None),
                     mapping('Downsample', typefunc=int, default=1)]


def FillInMissingImageNameData(imageData):
    '''Not all image names will have the essential information on where the image belongs.
       The image name mapping system is not terribly sophisticated.  This
       function uses what is known to fill in the blanks'''

    if imageData.Filter is None:
        imageData.Filter = 'Imported'

    return imageData


def Import(VolumeElement, ImportPath, scaleValueInNm, extension=None, *args, **kwargs):
    '''Import the specified directory into the volume'''
    if extension is None:
        extension = 'png'

    matches = nornir_shared.files.RecurseSubdirectoriesGenerator(ImportPath, RequiredFiles=f"*.{extension}")
    for m in matches:
        (path, foundfiles) = m.path, m.matched_files
        foundfiles = [os.path.join(path, f) for f in (foundfiles or [])]
        for idocFullPath in foundfiles:
            result = SectionImage.ToMosaic(VolumeElement, idocFullPath, scaleValueInNm, VolumeElement.FullPath, *args,
                                           **kwargs)
            if result is not None:
                yield result


class SectionImage(object):
    '''
    Import sections represented by a single image
    '''

    def __init__(self):
        '''
        Constructor
        '''

    @classmethod
    def ToMosaic(cls, VolumeObj, InputPath, scaleValueInNm, OutputPath=None, OutputImageExt=None, TargetBpp=None,
                 debug=None, *args, **kwargs):

        '''#Converts a directory of images to sections, each represented by a single image.
           Each image should have the format Section#_ChannelText'''

        # Default to the directory above ours if an output path is not specified
        if OutputPath is None:
            OutputPath = os.path.join(InputPath, "..")

        # If the user did not supply a value, use a default
        if TargetBpp is None:
            TargetBpp = 8

        # Report the current stage to the user
        # prettyoutput.CurseString('Stage', "PMGToMosaic " + InputPath);

        # Find the files with a .pmg extension
        filename = InputPath

        if 'histogram' in filename.lower():
            prettyoutput.Log("PNG importer ignoring probable histogram file: " + filename)
            return None

        # ParseFilename prints the filename mapping usage and raises naming the file when it is badly named.
        # Strict: Section_Channel[_Filter[_Downsample]] has at most four parts, and each must fill a field.
        fileData = filenameparser.ParseFilename(filename, imageNameMappings, strict=True)
        fileData = FillInMissingImageNameData(fileData)

        imageDir = os.path.dirname(filename)
        imagebasename = os.path.basename(filename)

        BlockName = os.path.basename(imageDir)
        if BlockName is None or len(BlockName) == 0:
            BlockName = 'LM'

        BlockObj = BlockNode.Create(BlockName)
        [addedBlock, BlockObj] = VolumeObj.UpdateOrAddChild(BlockObj)

        if fileData is None:
            raise Exception("Could not parse section from PMG filename: " + filename)

        SectionNumber = fileData.Section  # type: ignore[attr-defined]
        sectionObj = SectionNode.Create(SectionNumber)

        [addedSection, sectionObj] = BlockObj.UpdateOrAddChildByAttrib(sectionObj, 'Number')

        ChannelName = fileData.Channel  # type: ignore[attr-defined]
        ChannelName = ChannelName.replace(' ', '_')
        channelObj = ChannelNode.Create(ChannelName)
        channelObj.SetScale(scaleValueInNm)
        [channelAdded, channelObj] = sectionObj.UpdateOrAddChildByAttrib(channelObj, 'Name')

        # Create a filter for the images
        # Create a filter and mosaic
        FilterName = fileData.Filter  # type: ignore[attr-defined]
        if FilterName is None:
            if TargetBpp is None:
                FilterName = 'Import'
            else:
                FilterName = 'Import' + str(TargetBpp)

        (added_filter, filterObj) = channelObj.GetOrCreateFilter(FilterName)
        filterObj.BitsPerPixel = TargetBpp

        # Create an image for the filter
        ImageSetNode = metadatautils.CreateImageSetForImage(filterObj, filename, Downsample=fileData.Downsample)  # type: ignore[attr-defined]

        # Find the image node
        levelNode = ImageSetNode.GetChildByAttrib('Level', 'Downsample', fileData.Downsample)  # type: ignore[attr-defined]
        imageNode = levelNode.GetChildByAttrib('Image', 'Path', imagebasename)

        os.makedirs(os.path.dirname(imageNode.FullPath), exist_ok=True)

        prettyoutput.Log("Copying file: " + imageNode.FullPath)
        shutil.copy(filename, imageNode.FullPath)
        shared.StampImportVersion(filterObj)  # every run copies the image again

        if addedBlock:
            return VolumeObj
        elif addedSection:
            return BlockObj
        elif channelAdded:
            return sectionObj
        else:
            return channelObj
