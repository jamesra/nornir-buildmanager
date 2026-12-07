'''
Created on Feb 25, 2014

@author: James Anderson
'''

import logging
import math

import nornir_shared.prettyoutput
from nornir_imageregistration import noise_crush

import nornir_buildmanager
import nornir_buildmanager.volumemanager
from nornir_buildmanager.exceptions import NornirUserException


def SetFilterLock(Node, Locked, **kwargs):
    LockChanged = False
    ParentFilter = Node
    if not isinstance(Node, nornir_buildmanager.volumemanager.FilterNode):
        ParentFilter = Node.FindParent('Filter')

    locked = bool(int(Locked))
    if not ParentFilter is None:
        LockChanged = ParentFilter.Locked != locked
        ParentFilter.Locked = locked
    else:
        nornir_shared.prettyoutput.LogErr("Unable to find filter for node {0}".format(str(Node)))

    if LockChanged:
        return ParentFilter.Parent

    return


def SetLocked(Node, Locked, **kwargs):
    locked = bool(int(Locked))
    LockChanged = Node.Locked != locked
    if LockChanged:
        Node.Locked = locked
        parent = Node.Parent
        if not parent is None:
            return parent
    else:
        return


def ForceUpdateInputTransformNode(Node: nornir_buildmanager.volumemanager.TransformNode, **kwargs):
    transform = Node
    parent = Node.Parent
    if transform.HasInputTransform is False:
        return

    input_transform = parent.GetChildByAttrib('Transform', 'Name', transform.InputTransform)  # type: ignore[union-attr,arg-type]
    if input_transform is not None:
        transform.SetTransform(input_transform)
        nornir_shared.prettyoutput.Log(
            f"Updated input transform for {transform.FullPath} to {input_transform.Checksum}")
        return parent

    return


def SetPruneThreshold(PruneNode, Value, **kwargs):
    logger = logging.getLogger(__name__ + '.SetPruneThreshold')

    PruneNode.UserRequestedCutoff = str(Value)

    SetFilterLock(PruneNode, False)

    logger.info("Set Prune Threshold to %g on %s" % (Value, PruneNode.Parent.FullPath))

    return PruneNode.FindParent('Filter').Parent


def SetContrastRange(HistogramElement, MinValue, MaxValue, GammaValue, **kwargs):
    logger = logging.getLogger(__name__ + '.SetContrastRange')

    # AdjustContrast reads the histogram built from its input transform. The import's RawDataHistogram has no
    # InputTransformType and records the import's own cutoffs, so leave it alone. Checked here rather than with a
    # Histogram[@InputTransformType] XPath, because Pipelines.xml XPaths use only simple steps (volume metadata port).
    if HistogramElement.attrib.get('InputTransformType') is None:
        return

    if math.isnan(MinValue):
        minStr = "Default/Unchanged"
    else:
        minStr = MinValue

    if math.isnan(MaxValue):
        maxStr = "Default/Unchanged"
    else:
        maxStr = MaxValue

    if math.isnan(GammaValue):
        gammaStr = "Default/Unchanged"
    else:
        gammaStr = GammaValue

    AutoLevelHint = HistogramElement.GetOrCreateAutoLevelHint()

    if not math.isnan(MinValue):
        AutoLevelHint.UserRequestedMinIntensityCutoff = float(MinValue)
    if not math.isnan(MaxValue):
        AutoLevelHint.UserRequestedMaxIntensityCutoff = float(MaxValue)
    if not math.isnan(GammaValue):
        AutoLevelHint.UserRequestedGamma = GammaValue

    logger.info(
        "Set contrast min: %s max: %s, gamma: %s on %s" % (minStr, maxStr, gammaStr, HistogramElement.Parent.FullPath))

    yield HistogramElement.Parent

    # AdjustContrast skips a locked output filter, so unlock the filters built from this histogram for the new values
    # to take effect. The input filter's own lock is left alone.
    channel_node = HistogramElement.Parent.Parent
    for filter_node in _FiltersBuiltFromHistogram(HistogramElement):
        filter_node.Locked = False
        logger.info(f"Unlocked {filter_node.FullPath} so AdjustContrast applies the new contrast")
        yield channel_node


def _FiltersBuiltFromHistogram(HistogramElement) -> list[nornir_buildmanager.volumemanager.FilterNode]:
    """Locked filters of the histogram's channel whose contrast was computed from it (their ``HistogramChecksum``)."""
    checksum = HistogramElement.Checksum
    channel_node = HistogramElement.Parent.Parent
    if not checksum or channel_node is None:
        return []

    return [f for f in channel_node.Filters if f.Locked and f.attrib.get('HistogramChecksum') == checksum]


def RefuseCrushedContrast(FilterNode, **kwargs) -> None:
    """Fail SetContrast on a crushed filter: its display range lives in the code histogram, not a Histogram node."""
    if noise_crush.CrushParams.from_attributes(FilterNode.attrib) is None:
        return

    raise nornir_buildmanager.NornirUserException(
        f"SetContrast does not apply to the crushed filter {FilterNode.FullPath}: crushed filters have no Histogram "
        "to hold contrast values. Set its display range with: nornir-build ComputeCodeHistograms <volume> "
        f"-Sections <sections> -Filters {FilterNode.Name} -Min <low fraction> -Max <high fraction> -Force "
        "(-Min/-Max are cumulative fractions of the code histogram, e.g. 0.0001 and 0.9999, not intensities).")


def _CrushedContrastText(FilterElement, crush: noise_crush.CrushParams) -> str:
    """A crushed filter's display range (codes) and noise step (source counts); it has no min/max/gamma cutoffs."""
    display = FilterElement.CrushDisplayRange
    if display is None:
        range_text = "no display range (run ComputeCodeHistograms)"
    else:
        range_text = f"{display[0]:g}".ljust(8) + f"{display[1]:g}".ljust(8) + "display range in codes"
    return f"{range_text}; noise step {crush.step:g} counts (k={crush.k:g} x sigma={crush.sigma:g})"


def PrintContrast(FilterElement, **kwargs):
    """Print a filter's contrast: min, max and gamma, or for a crushed filter its display range and noise step."""
    ChannelElement = FilterElement.FindParent('Channel')
    SectionElement = FilterElement.FindParent('Section')

    crush = noise_crush.CrushParams.from_attributes(FilterElement.attrib)
    if crush is not None:
        print(f"{SectionElement.Number:d}".ljust(6) + ChannelElement.Name.ljust(16) + FilterElement.Name.ljust(16) +
              _CrushedContrastText(FilterElement, crush))
        return

    minI = FilterElement.MinIntensityCutoff
    maxI = FilterElement.MaxIntensityCutoff
    gamma = FilterElement.Gamma

    if minI is None:
        minI = float('nan')

    if maxI is None:
        maxI = float('nan')

    if gamma is None:
        gamma = float('nan')

    output = ("{0:s}{1:s}{2:s}{3:s}{4:s}{5:s}".format(("{0:d}".format(SectionElement.Number)).ljust(6),
                                                      ChannelElement.Name.ljust(16), FilterElement.Name.ljust(16),
                                                      ("{0:g}".format(minI)).ljust(8),
                                                      ("{0:g}".format(maxI)).ljust(8),
                                                      ("{0:g}".format(gamma)).ljust(8)))

    print(output)
    return


def SetFilterContrastLocked(FilterNode, Locked, **kwargs):
    logger = logging.getLogger(__name__ + '.SetFilterContrastLocked')

    LockChanged = FilterNode.Locked != bool(int(Locked))
    if LockChanged:
        FilterNode.Locked = bool(int(Locked))
        logger.info("Setting filter to locked = " + str(Locked) + "  " + FilterNode.FullPath)
        return FilterNode.Parent


def SetFilterMaskName(FilterNode, MaskName: str, **kwargs):
    """Set the filter's MaskName; a mask filter the channel does not have raises, listing the channel's filters.

    Docs RC (2026-12-06): a mistyped mask name was accepted and refine then registered full-frame, against the rule
    that every registration uses the masks (James, 2026-11-20).
    """
    logger = logging.getLogger(__name__ + '.SetFilterMaskName')

    channel = FilterNode.Parent
    if channel.GetFilter(MaskName) is None:
        section = FilterNode.FindParent('Section')
        filter_names = ', '.join(sorted(f.Name for f in channel.Filters))
        raise NornirUserException(
            f"Mask filter {MaskName} does not exist in section {section.Number} channel {channel.Name}; "
            f"MaskName of filter {FilterNode.Name} not changed. Filters in that channel: {filter_names}")

    FilterNode.MaskName = MaskName

    logger.info("Setting filter MaskName to " + MaskName + "  " + FilterNode.FullPath)

    yield FilterNode.Parent


def PrintSectionsDamaged(block_node, **kwargs):
    print(','.join(list(map(str, block_node.NonStosSectionNumbers))))
    return


def MarkSectionsAsDamaged(block_node, SectionNumbers, **kwargs):
    block_node.MarkSectionsAsDamaged(SectionNumbers)
    return block_node.Parent


def MarkSectionsAsUndamaged(block_node, SectionNumbers, **kwargs):
    block_node.MarkSectionsAsUndamaged(SectionNumbers)
    return block_node.Parent


if __name__ == '__main__':
    pass
