"""A PythonCall naming a missing stage raises PipelineError, not a TypeError from logging the element (bytes + str)."""
from __future__ import annotations

from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
from nornir_buildmanager.pipeline_exceptions import PipelineError
from nornir_buildmanager.pipelinemanager import PipelineManager


def test_missing_stage_raises_pipeline_error() -> None:
    manager = PipelineManager.__new__(PipelineManager)
    node = ElementTree.Element('PythonCall', {'Function': 'setters.NoSuchStageForThisTest'})
    args = SimpleNamespace(Arguments={'verbose': False})

    with pytest.raises(PipelineError, match='Stage implementation not found') as raised:
        manager.ProcessPythonCall(args, None, node)
    assert 'setters.NoSuchStageForThisTest' in raised.value.message
