"""Schema-drift test: ``Volumes.xsd`` element names versus the node classes of ``nornir_buildmanager.volumemanager``.

``WrapElement`` turns each element of a loaded ``VolumeData.xml`` into the class named ``<Tag>Node`` in
``nornir_buildmanager.volumemanager`` (a plain container wrapper when there is none). ``Volumes.xsd`` documents the
element names a volume holds. A rename on either side leaves the other silently stale, so this enumerates both closed
sets and fails for any name that is on one side only and not in a named, commented allow-list below.

``Importers.xsd`` has no counterpart to compare: no code or config file in the package reads or writes it.

The schemas are protected files (read only here). A name found on one side only is a proposal for the schema, so it is
recorded in an allow-list with its reason; each allow-list entry must stay true, otherwise the test fails and asks for
the entry to be removed.
"""

from __future__ import annotations

import unittest
import xml.etree.ElementTree as etree
from pathlib import Path
from typing import NamedTuple

from hypothesis import given
from hypothesis import strategies as st
from nornir_buildmanager import volumemanager
from nornir_buildmanager.volumemanager import XElementWrapper
from nornir_buildmanager.volumemanager.elementwrapping import WrapElement
from nornir_shared.reflection import get_module_class

XSD_NAMESPACE = '{http://www.w3.org/2001/XMLSchema}'
VOLUMES_XSD = Path(volumemanager.__file__).parent.parent / 'Schemas' / 'Volumes.xsd'
NODE_MODULE = 'nornir_buildmanager.volumemanager'

# Schema elements with no ``<Name>Node`` class. Add a name only with the reason.
XSD_ELEMENTS_WITHOUT_NODE = {
    'X': 'axis child of Scale, read by ScaleNode as a plain element',
    'Y': 'axis child of Scale, read by ScaleNode as a plain element',
    'Z': 'axis child of Scale, read by ScaleNode as a plain element',
    'BoundingBox': 'plain child element of Transform, no wrapper class',
    'Properties': 'dictionary child of every Container, plain element',
    'Tag': 'named dictionary child of every Container, plain element',
    'Entry': 'key/value child of Properties and Tag, plain element',
    'MemberOf': 'text child of Filter, plain element',
}

# Node classes whose element is not in Volumes.xsd (the schema predates them). Each is a schema proposal, not a fix
# here. Add a name only with the reason.
NODES_WITHOUT_XSD_ELEMENT = {
    'AutoLevelHint': 'written under Filter, not described in Volumes.xsd',
    'CodeHistogram': 'written under Filter, not described in Volumes.xsd',
    'Data': 'transform data file wrapper, not described in Volumes.xsd',
    'Histogram': 'written under Filter, not described in Volumes.xsd',
    'ImageSet': 'written under Filter, not described in Volumes.xsd',
    'Mapping': 'child of StosMap, not described in Volumes.xsd',
    'Notes': 'written under Section, not described in Volumes.xsd',
    'Prune': 'written under Filter, not described in Volumes.xsd',
    'SectionMappings': 'written under Block, not described in Volumes.xsd',
    'StosGroup': 'written under Block, not described in Volumes.xsd',
    'StosMap': 'written under Block, not described in Volumes.xsd',
    'TransformData': 'transform data file wrapper, not described in Volumes.xsd',
    'MosaicBase': 'abstract base class, never an element tag',
    'ImageSetBase': 'abstract base class, never an element tag',
}


class Drift(NamedTuple):
    """The four ways the schema and the node classes can disagree; all empty means no drift."""

    elements_without_node: frozenset[str]
    nodes_without_element: frozenset[str]
    stale_element_entries: frozenset[str]
    stale_node_entries: frozenset[str]

    def __bool__(self) -> bool:
        return any(self)


def xsd_element_names(root: etree.Element) -> frozenset[str]:
    """Return every element name the schema declares, nested declarations included."""
    return frozenset(name for e in root.iter(XSD_NAMESPACE + 'element') if (name := e.get('name')))


def node_names() -> frozenset[str]:
    """Return the tag name of every ``<Tag>Node`` class exported by the volumemanager package."""
    return frozenset(name[:-len('Node')] for name, value in vars(volumemanager).items()
                     if name.endswith('Node') and isinstance(value, type) and issubclass(value, XElementWrapper))


def find_drift(elements: frozenset[str], nodes: frozenset[str]) -> Drift:
    """Compare schema element names with node tag names against the two allow-lists."""
    return Drift(
        elements_without_node=frozenset(n for n in elements - nodes if n not in XSD_ELEMENTS_WITHOUT_NODE),
        nodes_without_element=frozenset(n for n in nodes - elements if n not in NODES_WITHOUT_XSD_ELEMENT),
        stale_element_entries=frozenset(n for n in XSD_ELEMENTS_WITHOUT_NODE if n in nodes or n not in elements),
        stale_node_entries=frozenset(n for n in NODES_WITHOUT_XSD_ELEMENT if n in elements or n not in nodes))


class TestVolumesXsdNodeDrift(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = etree.parse(VOLUMES_XSD).getroot()
        cls.elements = xsd_element_names(cls.root)
        cls.nodes = node_names()

    def test_shipped_schema_matches_node_classes(self) -> None:
        drift = find_drift(self.elements, self.nodes)
        self.assertFalse(drift, f"Volumes.xsd and the volumemanager node classes disagree: {drift}")

    def test_schema_declares_the_whole_volume_hierarchy(self) -> None:
        for name in ('Volume', 'Block', 'Section', 'Channel', 'Filter', 'TilePyramid', 'Tileset', 'Image', 'Level',
                     'Transform', 'Scale'):
            self.assertIn(name, self.elements)

    def test_every_schema_element_with_a_node_is_wrapped_to_it(self) -> None:
        for name in sorted(self.elements & self.nodes):
            node_class = get_module_class(NODE_MODULE, name + 'Node', LogErrIfNotFound=False)
            assert isinstance(node_class, type), name
            _, wrapped = WrapElement(etree.Element(name, {'Path': 'x'}))
            self.assertIsInstance(wrapped, node_class, name)

    def test_allow_listed_schema_elements_are_not_wrapped_to_a_node(self) -> None:
        for name in XSD_ELEMENTS_WITHOUT_NODE:
            self.assertIsNone(get_module_class(NODE_MODULE, name + 'Node', LogErrIfNotFound=False), name)

    @given(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=1, max_size=12).map(lambda s: 'Zz' + s))
    def test_element_added_to_schema_is_reported(self, name: str) -> None:
        drift = find_drift(self.elements | {name}, self.nodes)
        self.assertEqual(drift, Drift(frozenset({name}), frozenset(), frozenset(), frozenset()))

    @given(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=1, max_size=12).map(lambda s: 'Zz' + s))
    def test_node_added_without_schema_element_is_reported(self, name: str) -> None:
        drift = find_drift(self.elements, self.nodes | {name})
        self.assertEqual(drift, Drift(frozenset(), frozenset({name}), frozenset(), frozenset()))

    def test_node_removed_is_reported_for_every_schema_element(self) -> None:
        for name in sorted(self.elements & self.nodes):
            drift = find_drift(self.elements, self.nodes - {name})
            self.assertEqual(drift.elements_without_node, frozenset({name}), name)

    def test_schema_element_removed_is_reported_for_every_node(self) -> None:
        for name in sorted(self.elements & self.nodes):
            drift = find_drift(self.elements - {name}, self.nodes)
            self.assertEqual(drift.nodes_without_element, frozenset({name}), name)

    def test_stale_allow_list_entries_are_reported(self) -> None:
        element = next(iter(XSD_ELEMENTS_WITHOUT_NODE))
        node = next(iter(NODES_WITHOUT_XSD_ELEMENT))
        self.assertEqual(find_drift(self.elements, self.nodes | {element}).stale_element_entries, {element})
        self.assertEqual(find_drift(self.elements - {element}, self.nodes).stale_element_entries, {element})
        self.assertEqual(find_drift(self.elements | {node}, self.nodes).stale_node_entries, {node})
        self.assertEqual(find_drift(self.elements, self.nodes - {node}).stale_node_entries, {node})


if __name__ == '__main__':
    unittest.main()
