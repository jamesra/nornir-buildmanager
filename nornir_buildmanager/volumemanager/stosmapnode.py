from __future__ import annotations

from collections import Counter
from typing import Generator, Iterable

from nornir_buildmanager.volumemanager import MappingNode, XElementWrapper
import nornir_imageregistration.transforms
from nornir_shared import misc as misc


class StosMapNode(XElementWrapper):

    @property
    def Name(self) -> str:
        return self.attrib.get('Name', '')

    @Name.setter
    def Name(self, value: str):
        self.attrib['Name'] = value

    @property
    def Type(self) -> str | None:
        """Type of Stos Map"""
        return self.attrib.get("Type", None)

    @Type.setter
    def Type(self, val: str):
        if val is None:
            if 'Type' in self.attrib:
                del self.attrib['Type']
        else:
            self.attrib['Type'] = val

    @property
    def CenterSection(self) -> int | None:
        if 'CenterSection' in self.attrib:
            val = self.attrib.get('CenterSection', None)
            if len(val) == 0:  # type: ignore[arg-type]
                return None
            else:
                return int(val)  # type: ignore[arg-type]

        return None

    @CenterSection.setter
    def CenterSection(self, val: int | None):
        if val is None:
            self.attrib['CenterSection'] = ""
        else:
            assert (isinstance(val, int))
            self.attrib['CenterSection'] = str(val)

    @property
    def Mappings(self) -> Generator[MappingNode]:
        return self.findall('Mapping')  # type: ignore[return-value]

    def MappedToControls(self) -> dict[int, dict[int, set[int]]]:
        """Return dictionary of possible control sections for a given mapped section number"""
        MappedToControlCandidateList = {}
        for mappingNode in self.Mappings:
            for mappedSection in mappingNode.Mapped:
                if mappedSection in MappedToControlCandidateList:
                    MappedToControlCandidateList[mappedSection].add(mappingNode.Control)
                else:
                    MappedToControlCandidateList[mappedSection] = {mappingNode.Control}

        return MappedToControlCandidateList

    def FindCycle(self, additional_mapping: tuple[int, int] | None = None) -> list[int] | None:
        """Return a cycle in the map, or None. A cycle means no section in it can reach the center.

        Each mapping registers a mapped section onto its control, so the result is a list of sections from a control
        to a section mapped onto it, and so on, ending where it started: [694, 695, 696, 694] reads
        694 <- 695 <- 696 <- 694. ``additional_mapping`` is a (control, mapped) pair checked as if it were already
        in the map, so a caller can test a mapping before adding it.
        """
        mapped_by_control: dict[int, set[int]] = {}
        for mapping_node in self.Mappings:
            if mapping_node.Control is not None:
                mapped_by_control.setdefault(mapping_node.Control, set()).update(mapping_node.Mapped)
        if additional_mapping is not None:
            control, mapped = additional_mapping
            mapped_by_control.setdefault(control, set()).add(mapped)

        # Iterative depth-first search; registration chains are hundreds of sections long.
        done: set[int] = set()
        for start in sorted(mapped_by_control):
            if start in done:
                continue
            path: list[int] = [start]
            on_path: set[int] = {start}
            pending: list[list[int]] = [sorted(mapped_by_control.get(start, ()), reverse=True)]
            while path:
                if not pending[-1]:
                    finished = path.pop()
                    on_path.discard(finished)
                    done.add(finished)
                    pending.pop()
                    continue
                section = pending[-1].pop()
                if section in on_path:
                    return path[path.index(section):] + [section]
                if section in done:
                    continue
                path.append(section)
                on_path.add(section)
                pending.append(sorted(mapped_by_control.get(section, ()), reverse=True))
        return None

    def GetMappingsForControl(self, Control: int) -> Generator[MappingNode]:
        return self.findall(f"Mapping[@Control='{Control}']")  # type: ignore[return-value]

    def ClearMissingSections(self, existing_section_numbers: Iterable[int]):
        """Remove any control sections that are not in the list of known sections"""
        # Callers pass a list; one set keeps membership O(1) per Mapping instead of O(sections).
        existing = frozenset(existing_section_numbers)
        missing_controls = [m for m in self.Mappings if m.Control not in existing]

        missing_section_numbers = frozenset(mc.Control for mc in missing_controls)
        for control_mapping in missing_controls:
            self.remove(control_mapping)

        missing_mappings = [m for m in self.Mappings if m.Mapped & missing_section_numbers]
        found_missing_mappings = False
        for missing_mapping in missing_mappings:
            for missing_section in missing_mapping.Mapped & missing_section_numbers:
                missing_mapping.RemoveMapping(missing_section)
                found_missing_mappings = True

        return bool(missing_section_numbers) or found_missing_mappings

    def ClearBannedControlMappings(self, numbers_to_remove: Iterable[int]):
        """Remove any control sections from a mapping which cannot be a control"""

        removed = False
        for invalid_section_number in numbers_to_remove:
            map_nodes = self.GetMappingsForControl(invalid_section_number)
            for mapNode in map_nodes:
                removed = True
                self.remove(mapNode)

        return removed

    @property
    def AllowDuplicates(self) -> bool:
        value = self.attrib.get('AllowDuplicates', '1')
        if isinstance(value, bool):
            return value
        return str(value).lower() not in ('0', 'false', '')

    @classmethod
    def _SectionNumberFromParameter(cls,
                                    input_value: nornir_imageregistration.transforms.registrationtree.RegistrationTreeNode | int) -> int:
        val: int
        if isinstance(input_value, nornir_imageregistration.transforms.registrationtree.RegistrationTreeNode):
            val = input_value.SectionNumber
        elif isinstance(input_value, int):
            val = input_value
        else:
            raise TypeError("Section Number parameter should be an integer or RegistrationTreeNode")

        return val

    def AddMapping(self, control: int, mapped: int):
        """
        Creates a mapping to a control section by Add/Update a <Mapping> element
        :param int control: Control section number
        :param int mapped: Mapped section number
        """

        val = StosMapNode._SectionNumberFromParameter(mapped)
        control = StosMapNode._SectionNumberFromParameter(control)

        child_mapping = self.GetChildByAttrib('Mapping', 'Control', control)
        if child_mapping is None:
            child_mapping = MappingNode.Create(control, val)
            self.append(child_mapping)
        else:
            if val not in child_mapping.Mapped:
                child_mapping.AddMapping(val)
        return

    def RemoveMapping(self, control: int, mapped: int | None = None) -> bool:
        """Remove a mapping
        :param int control: Control section number
        :param int mapped: Mapped section number, if none, all mappings are removed

        :return: True if mapped section is found and removed
        """

        mapped_section: int | None = None
        if mapped is not None:
            mapped_section = StosMapNode._SectionNumberFromParameter(mapped)
        control = StosMapNode._SectionNumberFromParameter(control)

        childMapping = self.GetChildByAttrib('Mapping', 'Control', control)
        if childMapping is not None:
            if mapped_section is not None:
                if mapped_section in childMapping.Mapped:
                    childMapping.RemoveMapping(mapped_section)

                    if len(childMapping.Mapped) == 0:
                        self.remove(childMapping)

                    return True
            else:
                self.remove(childMapping)
                return True

        return False

    def FindAllControlsForMapped(self, MappedSection: int) -> Generator[int | None, None, None]:
        """Given a section to be mapped, return the first control section found"""
        for m in self.Mappings:
            if MappedSection in m.Mapped:
                yield m.Control

        return

    def RemoveDuplicateControlEntries(self, control: int) -> bool:
        """If there are two entries with the same control number we merge the mapping list and delete the duplicate"""
        mappings_merged = False
        mappings = self.GetMappingsForControl(control)
        merge_mapping = next(mappings, None)
        if merge_mapping is None:
            return False

        for i, mappingNode in enumerate(mappings):
            for mapped_section in mappingNode.Mapped:
                merge_mapping.AddMapping(mapped_section)
                XElementWrapper.logger.warning(f'Moving duplicate mapping {control} <- {mapped_section}')
                mappings_merged = True

            self.remove(mappingNode)

        return mappings_merged

    @property
    def NeedsValidation(self) -> bool:
        return True  # Checking the mapping is easier than checking if volumedata.xml has changed

    def IsValid(self) -> tuple[bool, str]:
        """Check for mappings whose control section is in the non-stos section numbers list"""

        if not hasattr(self, 'Parent'):
            return super(StosMapNode, self).IsValid()

        NonStosSectionsNode = self.Parent.find('NonStosSectionNumbers')  # type: ignore[union-attr]

        AlreadyMappedSections: set[int] = set()

        if NonStosSectionsNode is None:
            return super(StosMapNode, self).IsValid()

        NonStosSections = frozenset(misc.ListFromAttribute(NonStosSectionsNode.text))

        MappingNodes = list(self.findall('Mapping'))

        # RemoveDuplicateControlEntries runs an XPath scan of every Mapping, so calling it per
        # Mapping was quadratic. It is a no-op unless two Mappings share a Control, so only
        # those controls are merged, once each, in the same last-to-first order as before.
        control_counts = Counter(mapping_node.Control for mapping_node in MappingNodes)
        for mapping_node in reversed(MappingNodes):
            if control_counts[mapping_node.Control] > 1:
                control_counts[mapping_node.Control] = 1
                self.RemoveDuplicateControlEntries(mapping_node.Control)

        MappingNodes = list(self.findall('Mapping'))

        for i in range(len(MappingNodes) - 1, -1, -1):
            mapping_node = MappingNodes[i]

            if mapping_node.Control in NonStosSections:
                mapping_node.Clean()
                XElementWrapper.logger.warning('Mappings for control section ' + str(
                    mapping_node.Control) + ' removed due to existence in NonStosSectionNumbers element')
            else:
                mapped_sections = list(mapping_node.Mapped)
                for isection in range(len(mapped_sections) - 1, -1, -1):
                    mapped_section = mapped_sections[isection]
                    if mapped_section in AlreadyMappedSections and not self.AllowDuplicates:
                        del mapped_sections[isection]
                        XElementWrapper.logger.warning(
                            f'Removing duplicate mapping {mapped_section} -> {mapping_node.Control}')
                    else:
                        AlreadyMappedSections.add(mapped_section)

                if len(mapped_sections) == 0:
                    mapping_node.Clean()
                    XElementWrapper.logger.warning(
                        'No mappings remain for control section ' + str(mapping_node.Control))
                elif len(mapped_sections) != len(mapping_node.Mapped):
                    mapping_node.Mapped = mapped_sections

        return super(StosMapNode, self).IsValid()

    @classmethod
    def Create(cls, Name, attrib=None, **extra) -> StosMapNode:
        obj = StosMapNode(tag='StosMap', Name=Name, attrib=attrib, **extra)  # type: ignore[arg-type]
        return obj
