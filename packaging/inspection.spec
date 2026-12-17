# PyInstaller spec of the Windows build (one folder). Run through build.py.
#
# The inspection package is NOT frozen into the archive: its sources go to
# _internal/inspection/ as plain files, so that numba can cache its compiled functions and
# the installer can add or leave out each plugin (inspection/plugin/<name>/) as a
# component. The plugins and gmsh are left out here and staged by build.py; their
# dependencies (numba, scipy, ...) are found by analysing the whole package.

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
SRC = ROOT / "src" / "inspection"
sys.path.insert(0, str(ROOT / "src"))

PLUGIN_PACKAGES = ("composites", "insegt", "ud_fiber_track")


def base_sources():
    """(file, folder in the bundle) of the package without its plugins and sample data."""
    out = []
    for path in SRC.rglob("*"):
        rel = path.relative_to(SRC)
        parts = rel.parts
        if not path.is_file() or "__pycache__" in parts:
            continue
        if parts[0] == "plugin" and len(parts) > 2 and parts[1] in PLUGIN_PACKAGES:
            continue  # a plugin: an installer component
        if parts[0] == "assets" and (len(parts) < 2 or parts[1] != "materials"):
            continue  # local sample data
        if path.suffix in (".pyc", ".pyo"):
            continue
        out.append((str(path), str(Path("inspection") / rel.parent)))
    return out


a = Analysis(
    [str(Path(SPECPATH) / "launch.py")],
    pathex=[str(ROOT / "src")],
    datas=base_sources(),
    hiddenimports=collect_submodules("inspection"),  # for their dependencies
    runtime_hooks=[str(Path(SPECPATH) / "runtime_hook.py")],
    excludes=[
        "gmsh",  # the FE mesh component
        "tkinter",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "IPython",
        "pytest",
        "pytestqt",
        # installed alongside but never used by inspection: optional imports of other
        # packages would otherwise pull them in (CUDA libraries alone are gigabytes)
        "cupy",
        "cupyx",
        "cupy_backends",
        "cv2",
        "pandas",
        "sympy",
        "skimage",
        "cryptography",
        "trame",
        "trame_client",
        "trame_server",
        "trame_vtk",
        "trame_vuetify",
        "jupyter_server_proxy",
        "ipywidgets",
        "notebook",
        # pulled in through imageio (pyvista's movie writer): a 100 MB ffmpeg executable
        "imageio_ffmpeg",
        # development tools: pyvista loads its mypy plugin whenever mypy is installed,
        # and a frozen mypy (compiled with mypyc) misses its helper modules
        "mypy",
        "mypyc",
        "librt",
        # FEAX and JAX, for the FE examples: hundreds of megabytes the viewer never uses
        "feax",
        "jax",
        "jaxlib",
        "pyamg",
    ],
    noarchive=False,
)
# the package itself is read from the plain sources above, not from the archive
a.pure = [e for e in a.pure if e[0] != "inspection" and not e[0].startswith("inspection.")]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="inspection",
    icon=str(Path(SPECPATH) / "build" / "inspection.ico"),
    console=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="inspection")
