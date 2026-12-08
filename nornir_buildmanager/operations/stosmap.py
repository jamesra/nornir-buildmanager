'''
Created on Dec 20, 2016

@author: u0490822
'''
import logging

import nornir_buildmanager.volumemanager
from nornir_buildmanager.exceptions import NornirUserException


def ListBlockStosMaps(BlockNode: nornir_buildmanager.volumemanager.BlockNode, **kwargs):
    print("")

    print('StosMaps in block {0:s}:'.format(BlockNode.Name))
    for map in BlockNode.StosMaps:
        print('    ' + map.Name)

    print("")

    return


def ListStosMap(BlockNode: nornir_buildmanager.volumemanager.BlockNode, StosMapName: str, ControlSection=None, **kwargs):
    StosMap = BlockNode.GetStosMap(StosMapName)

    print('')

    if StosMap is None:
        print("No stos map found with name {0}".format(StosMapName))
        return

    print("Stosmap Name:   {0:s}".format(StosMap.Name))
    print("Center Section: {0}".format(StosMap.CenterSection))
    print("{0:s}{1:s}".format('Control #'.ljust(10), "Mapped #'s"))

    mappings = StosMap.Mappings
    if ControlSection:
        mappings = [m for m in mappings if m.Control == ControlSection]

    for mapping in sorted(mappings, key=lambda m: m.Control or 0):
        print("{0:s}{1:s}".format(repr(mapping.Control).ljust(10),
                                  ', '.join([str(n) for n in sorted(mapping.Mapped)])))

    print('')
    return


def _require_stos_map(BlockNode: nornir_buildmanager.volumemanager.BlockNode,
                      StosMapName: str) -> nornir_buildmanager.volumemanager.StosMapNode:
    """The block's StosMap named *StosMapName*; an unknown name stops the pipeline (non-zero exit).

    RC1 (2026-11-22): AddToStosMap on a missing map printed a line and exited 0, so the next
    pipeline in the chain failed instead.
    """
    StosMap = BlockNode.GetStosMap(StosMapName)
    if StosMap is None:
        names = ', '.join(sorted(m.Name for m in BlockNode.StosMaps)) or 'none'
        raise NornirUserException(f"No stos map named {StosMapName} in block {BlockNode.Name} (maps: {names})")
    return StosMap


def require_existing_center_section(BlockNode: nornir_buildmanager.volumemanager.BlockNode,
                                    CenterSection: int | None, source: str = "Center section") -> None:
    """Raise NornirUserException when ``CenterSection`` is not a section of the block; None passes.

    ``source`` names where the center came from, e.g. "Center section" for -Center or "StosMap X's center" for a
    saved one. Docs RC (2026-12-07): AlignSections -Center 700 saved 700 as the StosMap center while the registration
    tree was built toward the nearest section; prod-1.7.35 then failed with a cycle, and 1.7.36 built the volume
    toward section 698 and exited 0.
    """
    if CenterSection is None:
        return
    numbers = sorted(int(s.Number) for s in BlockNode.Sections)
    if CenterSection in numbers:
        return
    below = max((n for n in numbers if n < CenterSection), default=None)
    above = min((n for n in numbers if n > CenterSection), default=None)
    raise NornirUserException(
        f"{source} {CenterSection} does not exist in block {BlockNode.Name}. Nearest sections: "
        f"{below if below is not None else 'none'} below, {above if above is not None else 'none'} above. "
        f"Pass -Center with an existing section number.")


def format_cycle(cycle: list[int]) -> str:
    """Return a cycle from :meth:`StosMapNode.FindCycle` as "694 <- 695 <- 696 <- 694"."""
    return ' <- '.join(str(section) for section in cycle)


def AddMapping(BlockNode: nornir_buildmanager.volumemanager.BlockNode, StosMapName: str, ControlSection: int, MappedSection: int, **kwargs):
    """Add MappedSection -> ControlSection to the stos map.

    Refuses a section the block does not have, and a mapping that would make a cycle (no section in a cycle can
    reach the center). Docs RC (2026-12-06): both were added silently.

    A leaf-section control (one in the block's NonStosSectionNumbers) is added with a warning, not refused: TEMAlign's
    ClearBannedControlMappings removes it on the next run. Docs RC round 41 (2026-12-07).
    """
    StosMap = _require_stos_map(BlockNode, StosMapName)

    for role, number in (('Control', ControlSection), ('Mapped', MappedSection)):
        if BlockNode.GetSection(number) is None:
            raise NornirUserException(f"{role} section {number} does not exist in block {BlockNode.Name}; "
                                      f"not added to stos map {StosMapName}")

    cycle = StosMap.FindCycle((ControlSection, MappedSection))
    if cycle is not None:
        raise NornirUserException(
            f"Mapping {MappedSection} -> {ControlSection} would make a cycle in stos map {StosMapName} "
            f"({format_cycle(cycle)}, each section registered onto the one before it); not added. "
            "Remove the opposite mapping with RemoveFromStosMap first.")

    if ControlSection in BlockNode.NonStosSectionNumbers:
        logging.getLogger(__name__).warning(
            f"Control section {ControlSection} is in block {BlockNode.Name}'s NonStosSectionNumbers (a leaf "
            f"section that cannot be a control). The mapping {MappedSection} -> {ControlSection} is added to stos "
            f"map {StosMapName}, but the next TEMAlign will remove it.")

    StosMap.AddMapping(ControlSection, MappedSection)

    ListStosMap(BlockNode, StosMapName, ControlSection)

    return BlockNode


def RemoveMapping(BlockNode: nornir_buildmanager.volumemanager.BlockNode, StosMapName: str, ControlSection: int, MappedSection: int, **kwargs):
    StosMap = _require_stos_map(BlockNode, StosMapName)

    removed = StosMap.RemoveMapping(ControlSection, MappedSection)

    ListStosMap(BlockNode, StosMapName, ControlSection)

    if removed:
        return BlockNode


def SetCenter(BlockNode: nornir_buildmanager.volumemanager.BlockNode, StosMapName: str, CenterSection: int):
    '''Sets the center section number for a StosMap'''
    StosMap = _require_stos_map(BlockNode, StosMapName)
    require_existing_center_section(BlockNode, CenterSection)

    print("Stosmap Name:   {0:s}".format(StosMap.Name))
    print("Old Center: {0}".format(StosMap.CenterSection))
    StosMap.CenterSection = CenterSection
    print("New Center: {0}".format(StosMap.CenterSection))

    return BlockNode


if __name__ == '__main__':
    pass
