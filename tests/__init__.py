import os as _os
import tempfile as _tempfile

# Importers write their parse cache (*.idoc.pickle, *.log.pickle) and histogram overrides beside the input unless
# NORNIR_IMPORT_CACHE_PATH names another root, so a test importing from TESTINPUTPATH rewrote files in the shared
# corpus (Docs RC, 2026-12-08). Set here, before any test module imports, rather than in a conftest.py: under the
# umbrella's --import-mode=importlib a buildmanager conftest collided with nornir-pools' tests.conftest and with
# nornir-imageregistration's root conftest. Tests that need a specific value still set or clear it themselves.
if not _os.environ.get('NORNIR_IMPORT_CACHE_PATH'):
    _os.environ['NORNIR_IMPORT_CACHE_PATH'] = _os.path.join(
        _os.environ.get('TESTOUTPUTPATH') or _tempfile.gettempdir(), 'nornir_import_cache')

from . import testbase
from . import pipeline
from . import validation
from . import importers