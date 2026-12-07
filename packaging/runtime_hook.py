"""Runs before the frozen viewer starts (PyInstaller runtime hook)."""

import os
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")
# numba's compiled-function cache: per user, not next to the installed sources
_cache = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "inspection" / "numba_cache"
os.environ.setdefault("NUMBA_CACHE_DIR", str(_cache))
