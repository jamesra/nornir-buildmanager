"""Each pipeline argument needs its own ``dest``: two flags on one dest overwrite each other.

Mosaic's ``-PhaseCorrelationExponent`` shared ``dest="offset_acceptance_threshold"`` with ``-OffsetChangeTolerance``,
so passing the exponent changed the translate tolerance instead (Docs RC round 40, 2026-12-07).
"""

from __future__ import annotations

import collections
import unittest
import xml.etree.ElementTree as etree
from pathlib import Path

import nornir_buildmanager.config

PIPELINES_XML = Path(nornir_buildmanager.config.__file__).parent / 'Pipelines.xml'


def duplicate_dests() -> list[str]:
    """Return ``Pipeline: dest <- flags`` for each dest used by more than one argument of a pipeline.

    The global arguments (``Pipelines/Arguments``) join every pipeline's parser, so they count in each pipeline.
    """
    problems: list[str] = []
    root = etree.parse(PIPELINES_XML).getroot()
    global_args = root.findall('Arguments/Argument')
    for pipeline in root.iter('Pipeline'):
        flags_by_dest: dict[str | None, list[str | None]] = collections.defaultdict(list)
        for argument in global_args + pipeline.findall('Arguments/Argument'):
            flags_by_dest[argument.get('dest')].append(argument.get('flag'))
        for dest, flags in flags_by_dest.items():
            if len(flags) > 1:
                problems.append(f"Pipeline {pipeline.get('Name')}: dest {dest} <- {', '.join(map(str, flags))}")
    return problems


class TestPipelinesXmlUniqueDest(unittest.TestCase):

    def test_no_duplicate_dest_within_a_pipeline(self) -> None:
        """No two arguments of one pipeline (globals included) write the same dest."""
        problems = duplicate_dests()
        self.assertEqual([], problems, '\n'.join(problems))


if __name__ == '__main__':
    unittest.main()
