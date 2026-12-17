"""Canonical argument names and their kept aliases in Pipelines.xml (James, 2026-12-16, q002082-q002084).

Each pipeline must accept both spellings and store them in the same dest, so old scripts keep working while help
and docs show the canonical name first.
"""
import os
import unittest
from xml.etree import ElementTree

import nornir_buildmanager
import nornir_buildmanager.argparsexml as argparsexml

PIPELINES_XML = os.path.join(os.path.dirname(nornir_buildmanager.__file__), 'config', 'Pipelines.xml')

# pipeline, canonical flag, old flag, dest, value
ALIASES = [
    ('CreateBlobFilter', '-Downsample', '-Levels', 'BlobDownsampleLevels', '16,32'),
    ('Mosaic', '-Downsample', '-RegistrationDownsample', 'Downsample', '4'),
    ('MosaicNoTranslate', '-Downsample', '-RegistrationDownsample', 'Downsample', '4'),
    ('CopyStosGroup', '-InputGroup', '-Input', 'SourceGroupName', 'CMP'),
    ('CopyStosGroup', '-OutputGroup', '-Output', 'TargetGroupName', 'Grid'),
    ('CreateVikingXML', '-Output', '-OutputFile', 'OutputFile', 'Mosaic'),
]


def _pipeline_argument(pipeline: str, dest: str) -> ElementTree.Element:
    """The <Argument> of one pipeline that stores into dest."""
    root = ElementTree.parse(PIPELINES_XML).getroot()
    node = root.find(f"Pipeline[@Name='{pipeline}']")
    assert node is not None, pipeline
    matches = [a for a in node.iter('Argument') if a.get('dest') == dest]
    assert len(matches) == 1, (pipeline, dest, len(matches))
    return matches[0]


class PipelineFlagAliasTests(unittest.TestCase):

    def test_canonical_and_old_names_parse_to_the_same_dest(self):
        for pipeline, canonical, old, dest, value in ALIASES:
            with self.subTest(pipeline=pipeline, flag=canonical):
                arg = _pipeline_argument(pipeline, dest)
                self.assertTrue(arg.get('flag').startswith(canonical + ','), 'canonical name must come first')
                parser = argparsexml.CreateOrExtendParserForArguments([arg])
                self.assertEqual(getattr(parser.parse_args([canonical, value]), dest),
                                 getattr(parser.parse_args([old, value]), dest))

    def test_no_pipeline_defines_a_flag_twice(self):
        root = ElementTree.parse(PIPELINES_XML).getroot()
        for node in root.iter('Pipeline'):
            flags = [f.strip() for a in node.iter('Argument') for f in a.get('flag', '').split(',') if f.strip()]
            with self.subTest(pipeline=node.get('Name')):
                self.assertEqual(len(flags), len(set(flags)), sorted(f for f in set(flags) if flags.count(f) > 1))


if __name__ == '__main__':
    unittest.main()
