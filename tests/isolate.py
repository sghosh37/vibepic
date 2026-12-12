# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""Import first in a test: app state and caches go to a throwaway folder, so
running the tests never changes your own settings, recent photos or catalogs."""
import atexit
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.api import app_state
from backend.engine import library

_tmp = tempfile.mkdtemp(prefix="vibepic-test-")
atexit.register(shutil.rmtree, _tmp, True)
app_state.CONFIG_POINTER_PATH = os.path.join(_tmp, "config.json")
app_state.DEFAULT_DATA_ROOT = os.path.join(_tmp, "data")
library.APP_CACHE_ROOT = os.path.join(_tmp, "cache")
