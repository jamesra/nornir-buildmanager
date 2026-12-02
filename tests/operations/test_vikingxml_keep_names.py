"""Section and volume names set by hand in a .VikingXML survive a re-export (James, 2026-12-02).

An investigator renamed sections in the VikingXML; adding a section and re-exporting overwrote them from the
volume metadata. Names already in the file are kept; everything else comes from the metadata.
"""

import os
import xml.etree.ElementTree as ETree

from nornir_buildmanager.operations import vikingxml


def _output(*numbers: int) -> ETree.Element:
    volume = ETree.Element('Volume', {'Name': 'RC3', 'num_sections': str(len(numbers))})
    sections = ETree.SubElement(volume, 'Sections')
    for n in numbers:
        ETree.SubElement(sections, 'Section', {'Number': str(n), 'Name': str(n), 'Path': f'TEM/{n:04d}'})
    return volume


def test_hand_set_names_survive_and_new_sections_get_metadata_names(tmp_path):
    existing = _output(1, 2)
    existing.attrib['Name'] = 'Rabbit retina RC3'
    existing.find("Sections/Section[@Number='2']").attrib['Name'] = 'GABA probe'
    path = os.path.join(tmp_path, 'Volume.VikingXML')
    ETree.ElementTree(existing).write(path)

    new = _output(1, 2, 3)
    vikingxml.KeepExistingNames(path, new)

    assert new.attrib['Name'] == 'Rabbit retina RC3'
    names = {s.attrib['Number']: s.attrib['Name'] for s in new.iter('Section')}
    assert names == {'1': '1', '2': 'GABA probe', '3': '3'}
    assert new.find("Sections/Section[@Number='2']").attrib['Path'] == 'TEM/0002'


def test_no_or_unreadable_existing_file_keeps_metadata_names(tmp_path):
    path = os.path.join(tmp_path, 'Volume.VikingXML')
    new = _output(1)
    vikingxml.KeepExistingNames(path, new)
    with open(path, 'w') as f:
        f.write('<Volume')
    vikingxml.KeepExistingNames(path, new)
    assert new.attrib['Name'] == 'RC3' and new.find('Sections/Section').attrib['Name'] == '1'
