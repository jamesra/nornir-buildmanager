"""nornir-build does not crash writing characters its console encoding cannot represent.

Docs RC (2026-12-06): on Windows, redirecting nornir-build output without PYTHONIOENCODING=utf-8 raised
UnicodeEncodeError on the "→" in stage labels, because stdout was cp1252 with the strict error handler.
"""
from __future__ import annotations

import io
import sys

import pytest

from nornir_buildmanager import build


def test_unencodable_characters_are_escaped_not_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.BytesIO()
    stdout = io.TextIOWrapper(raw, encoding='cp1252', errors='strict')
    stderr = io.TextIOWrapper(io.BytesIO(), encoding='cp1252', errors='strict')
    monkeypatch.setattr(sys, 'stdout', stdout)
    monkeypatch.setattr(sys, 'stderr', stderr)

    build.Execute(['help'])

    assert stdout.encoding == 'cp1252'
    print('SliceToVolume → SliceToVolume16')
    stdout.flush()
    assert b'SliceToVolume \\u2192 SliceToVolume16' in raw.getvalue()
