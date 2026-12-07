"""Per-pipeline help (``nornir-build help <Pipeline>`` / ``<Pipeline> -h``) shows what the pipeline does."""

from __future__ import annotations

import argparse
from xml.etree import ElementTree

import pytest

from nornir_buildmanager import build, pipelinemanager


def _pipeline_help_attribute(pipeline_name: str) -> str:
    """Return the Help attribute of a pipeline in the packaged Pipelines.xml."""
    tree = pipelinemanager.PipelineManager.LoadPipelineXML(build._GetPipelineXMLPath())
    node = tree.getroot().find(f"Pipeline[@Name='{pipeline_name}']")
    assert node is not None
    return node.attrib['Help']


def _pipeline_help_text(capsys: pytest.CaptureFixture[str], pipeline_name: str) -> str:
    """Run ``nornir-build help <pipeline_name>`` through the real parser and return its output."""
    parser = build.BuildParserRoot()
    args = parser.parse_args(['help', pipeline_name])
    args.func(args)
    return capsys.readouterr().out


@pytest.mark.parametrize('pipeline_name', ['LinearizeVolume', 'ScoreStosGroupQuality'])
def test_help_command_prints_pipeline_help(capsys: pytest.CaptureFixture[str], pipeline_name: str) -> None:
    """A pipeline with only a Help attribute prints that text in its own help."""
    expected = _pipeline_help_attribute(pipeline_name)
    out = _pipeline_help_text(capsys, pipeline_name)
    # argparse rewraps the description, so compare whitespace-normalised text.
    assert ' '.join(expected.split()) in ' '.join(out.split())


def test_dash_h_prints_pipeline_help(capsys: pytest.CaptureFixture[str]) -> None:
    """``<Pipeline> -h`` prints the same description as the help command."""
    expected = _pipeline_help_attribute('LinearizeVolume')
    parser = build.BuildParserRoot()
    with pytest.raises(SystemExit):
        parser.parse_args(['LinearizeVolume', '-h'])
    out = capsys.readouterr().out
    assert ' '.join(expected.split()) in ' '.join(out.split())


def test_description_attribute_wins_over_help() -> None:
    """A pipeline with both attributes keeps the longer Description; the Epilog is kept."""
    node = ElementTree.fromstring('<Pipeline Name="X" Help="short" Description="long text" Epilog="example"/>')
    parser = argparse.ArgumentParser()
    pipelinemanager.PipelineManager._AddParserDescription(node, parser)
    assert parser.description == 'long text'
    assert parser.epilog == 'example'


def test_help_attribute_used_when_no_description() -> None:
    """A pipeline with only Help uses it as the argparse description."""
    node = ElementTree.fromstring('<Pipeline Name="X" Help="short"/>')
    parser = argparse.ArgumentParser()
    pipelinemanager.PipelineManager._AddParserDescription(node, parser)
    assert parser.description == 'short'
