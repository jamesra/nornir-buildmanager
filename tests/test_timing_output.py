"""Timing.txt gets one newline-terminated line per run.

``_AppendTimingOutput`` wrote ``str(TaskTimer)`` with no newline, and that string spans lines, so entries ran
together (``...00:00:00.7122026-12-07 ...``, Docs RC on 1.7.35).
"""

from __future__ import annotations

from pathlib import Path

from nornir_buildmanager import build
from nornir_shared.tasktimer import TaskTimer


def _finished_timer(task: str) -> TaskTimer:
    """Return a timer with one completed *task*."""
    timer = TaskTimer()
    timer.Start(task)
    timer.End(task, print_elapsed=False)
    return timer


def test_each_run_appends_one_terminated_line(tmp_path: Path) -> None:
    first = _finished_timer('Mosaic')
    second = _finished_timer('Assemble')

    build._AppendTimingOutput(str(tmp_path), first)
    build._AppendTimingOutput(str(tmp_path), second)

    text = (tmp_path / 'Timing.txt').read_text()
    assert text.endswith('\n')
    lines = text.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith(first.CreationDateTime.strftime('%Y-%m-%d %H:%M:%S'))
    assert first.ElapsedString('Mosaic') in lines[0]
    assert lines[1].startswith(second.CreationDateTime.strftime('%Y-%m-%d %H:%M:%S'))
    assert second.ElapsedString('Assemble') in lines[1]
