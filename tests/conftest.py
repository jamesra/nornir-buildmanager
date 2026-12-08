"""Pytest setup shared by nornir-buildmanager's tests."""

from __future__ import annotations

import os
import tempfile

# Importers write their parse cache (*.idoc.pickle, *.log.pickle) and histogram overrides beside the input unless
# NORNIR_IMPORT_CACHE_PATH names another root, so a test importing from TESTINPUTPATH rewrote files in the shared
# corpus (Docs RC, 2026-12-08). Tests that need a specific value still set or clear it themselves.
if not os.environ.get('NORNIR_IMPORT_CACHE_PATH'):
    os.environ['NORNIR_IMPORT_CACHE_PATH'] = os.path.join(
        os.environ.get('TESTOUTPUTPATH') or tempfile.gettempdir(), 'nornir_import_cache')
