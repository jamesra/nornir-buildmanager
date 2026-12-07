"""<Select Required="True"> stops the pipeline when nothing matches instead of skipping silently.

RC1 (2026-11-21): AlignSections' top-level Select of the StosMap matched nothing, so StosBruteAll never ran and the
pipeline exited 0 after two minutes.
"""

from __future__ import annotations

from unittest import mock
from xml.etree import ElementTree

import pytest
from nornir_buildmanager.exceptions import NornirRethrownException
from nornir_buildmanager.pipeline_exceptions import PipelineError, PipelineSelectFailed
from nornir_buildmanager.pipelinemanager import PipelineManager


def _arg_set() -> mock.Mock:
    args = mock.Mock()
    args.SubstituteStringVariables.side_effect = lambda s: s
    args.Variables = {}
    args.Arguments = {'debug': False}
    return args


def _volume() -> ElementTree.Element:
    root = ElementTree.Element('Block')
    ElementTree.SubElement(root, 'StosMap', Name='N1BruteChain')
    return root


def _select(required: str | None) -> ElementTree.Element:
    node = ElementTree.Element('Select', VariableName='StosMapNodeObj', XPath="StosMap[@Name='Missing']")
    if required is not None:
        node.set('Required', required)
    return node


def _manager() -> PipelineManager:
    return PipelineManager.__new__(PipelineManager)


@pytest.mark.parametrize('required', [None, 'False'])
def test_unrequired_select_without_a_match_skips(required: str | None) -> None:
    with pytest.raises(PipelineSelectFailed):
        _manager().ProcessSelectNode(_arg_set(), _volume(), _select(required))


@pytest.mark.parametrize('required', ['True', 'true', '1', 'yes'])
def test_required_select_without_a_match_is_an_error(required: str) -> None:
    with pytest.raises(PipelineError) as err:
        _manager().ProcessSelectNode(_arg_set(), _volume(), _select(required))
    assert not isinstance(err.value, PipelineSelectFailed)
    assert "StosMap[@Name='Missing']" in err.value.message


def test_required_select_with_a_match_binds_the_variable() -> None:
    args = _arg_set()
    node = _select('True')
    node.set('XPath', "StosMap[@Name='N1BruteChain']")
    _manager().ProcessSelectNode(args, _volume(), node)
    args.AddVariable.assert_called_once()
    assert args.AddVariable.call_args.args[1].get('Name') == 'N1BruteChain'


def test_required_select_stops_the_pipeline_and_later_stages_do_not_run() -> None:
    pipeline = ElementTree.Element('Pipeline', Name='AlignSections')
    pipeline.append(_select('True'))
    ElementTree.SubElement(pipeline, 'PythonCall', Function='block.StosBruteAll')
    manager = _manager()
    with mock.patch.object(PipelineManager, 'ProcessPythonCall') as call, \
            pytest.raises(NornirRethrownException):
        manager.ExecuteChildPipelines(_arg_set(), _volume(), pipeline)
    call.assert_not_called()


def test_unrequired_select_skips_the_rest_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """James (2026-12-01): matching nothing is allowed, but the skip is logged as a warning."""
    pipeline = ElementTree.Element('Pipeline', Name='AlignSections')
    pipeline.append(_select(None))
    ElementTree.SubElement(pipeline, 'PythonCall', Function='block.StosBruteAll')
    manager = _manager()
    manager.PipelineName = 'AlignSections'
    with mock.patch.object(PipelineManager, 'ProcessPythonCall') as call, \
            caplog.at_level('WARNING', logger=PipelineManager.logger.name):
        assert manager.ExecuteChildPipelines(_arg_set(), _volume(), pipeline) == 0
    call.assert_not_called()
    warnings = [r.getMessage() for r in caplog.records if r.levelname == 'WARNING']
    assert len(warnings) == 1, warnings
    assert "Pipeline AlignSections" in warnings[0]
    assert "step Pipeline[@Name='AlignSections']" in warnings[0]
    assert "XPath StosMap[@Name='Missing']" in warnings[0]
    assert "StosMapNodeObj" in warnings[0]
    assert "searched Block" in warnings[0]


def _sections_pipeline() -> ElementTree.Element:
    """Prune's shape: iterate sections, Select the input filter with Required="Any", then a stage call."""
    pipeline = ElementTree.Element('Pipeline', Name='Prune')
    iterate = ElementTree.SubElement(pipeline, 'Iterate', VariableName='section_node', XPath='Section')
    ElementTree.SubElement(iterate, 'Select', VariableName='FilterNode', XPath="Filter[@Name='Raw8']",
                           Required='Any')
    ElementTree.SubElement(iterate, 'PythonCall', Function='pruneobj.PruneObj.CalculatePruneScores')
    return pipeline


def _block(*section_filters: str) -> ElementTree.Element:
    block = ElementTree.Element('Block')
    for number, filter_name in enumerate(section_filters, start=1):
        section = ElementTree.SubElement(block, 'Section', Number=str(number))
        ElementTree.SubElement(section, 'Filter', Name=filter_name)
    return block


def _run_sections(block: ElementTree.Element) -> mock.Mock:
    """Run _sections_pipeline over *block* as Execute does: children, then the Required="Any" check."""
    manager = _manager()
    manager.PipelineName = 'Prune'
    args = _arg_set()
    args.Variables = {}
    with mock.patch.object(PipelineManager, 'ProcessPythonCall') as call, \
            mock.patch.object(PipelineManager, 'AddPipelineNodeVariable'), \
            mock.patch.object(PipelineManager, 'RemovePipelineNodeVariable'), \
            mock.patch.object(PipelineManager, 'ProcessIterateNode',
                              lambda self, a, v, node: [self.ExecuteChildPipelines(a, s, node)
                                                        for s in v.findall(node.attrib['XPath'])]):
        manager.ExecuteChildPipelines(args, block, _sections_pipeline())
        manager._RaiseIfAnyRequiredSelectNeverMatched()
    return call


def test_any_required_select_missing_in_some_sections_skips_them() -> None:
    """TEMBuildLegacy on a mixed volume: crushed sections are skipped, legacy ones built, no error."""
    call = _run_sections(_block('Quantized', 'Raw8', 'Quantized'))
    assert call.call_count == 1


def test_any_required_select_missing_in_every_section_is_an_error() -> None:
    """Docs RC round 37: TEMBuildLegacy on Raw16 (ImportMRC -NoCrush) tiles skipped every section and exited 0."""
    with pytest.raises(NornirRethrownException) as err:
        _run_sections(_block('Raw16', 'Raw16'))
    message = err.value.__cause__.message
    assert "XPath Filter[@Name='Raw8']" in message
    assert "Existing Filter: Raw16" in message


def test_any_required_select_never_searched_is_not_an_error() -> None:
    """-Sections excluding every section: the Select was never searched, so nothing is reported."""
    call = _run_sections(ElementTree.Element('Block'))
    call.assert_not_called()
