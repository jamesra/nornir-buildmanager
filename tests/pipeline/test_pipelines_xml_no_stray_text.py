"""Pipelines.xml carries help in attributes: text inside a Pipeline or Arguments element is a misplaced attribute.

LinearizeVolume once had ``Help="..."`` after the ``>`` of its Pipeline tag, so the parser read it as element
text and ``nornir-build LinearizeVolume -h`` showed no description (Docs RC, 2026-12-06).
"""

from __future__ import annotations

import unittest
import xml.etree.ElementTree as etree
from pathlib import Path

import nornir_buildmanager.config

PIPELINES_XML = Path(nornir_buildmanager.config.__file__).parent / 'Pipelines.xml'

# Elements whose text is part of the format, not a misplaced attribute.
TEXT_ELEMENTS = {'Description', 'Epilog', 'Help'}


def stray_text() -> list[str]:
    """Return ``<tag Name>: text`` for each element holding non-whitespace text or tail outside TEXT_ELEMENTS."""
    problems: list[str] = []
    root = etree.parse(PIPELINES_XML).getroot()
    for pipeline in root.iter('Pipeline'):
        for element in pipeline.iter():
            where = f"Pipeline {pipeline.get('Name')}: <{element.tag}>"
            if element.tag not in TEXT_ELEMENTS and element.text and element.text.strip():
                problems.append(f'{where} text {element.text.strip()[:60]!r}')
            if element is not pipeline and element.tail and element.tail.strip():
                problems.append(f'{where} tail {element.tail.strip()[:60]!r}')
    return problems


class TestPipelinesXmlNoStrayText(unittest.TestCase):

    def test_no_text_outside_attributes(self) -> None:
        """Help, Description and the like are attributes; no Pipeline element holds stray text."""
        problems = stray_text()
        self.assertEqual([], problems, '\n'.join(problems))


if __name__ == '__main__':
    unittest.main()
