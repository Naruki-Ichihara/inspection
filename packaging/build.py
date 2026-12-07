"""Build the Windows installer of the inspection viewer.

    python packaging/build.py            # app, components, installer, install check
    python packaging/build.py --no-check # without installing it to check

Steps:

1. the icon (``build/inspection.ico``) from ``gui/resources/icon.svg``;
2. the app with PyInstaller (``dist/inspection/``, without the plugins and gmsh);
3. the plugins and gmsh staged as installer components (``dist/components/<key>/``,
   laid out as they go into the app folder);
4. the installer with Inno Setup (``output/inspection-setup-<version>.exe``);
5. a check: the installer run silently into a temporary folder with every component,
   ``inspection.exe --smoke`` there must find every plugin, then it is uninstalled.

Needs PyInstaller, Inno Setup 6 (ISCC.exe) and the GUI and mesh extras installed in the
Python that runs it.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src" / "inspection"
BUILD, DIST, OUTPUT = HERE / "build", HERE / "dist", HERE / "output"

COMPONENTS = {  # installer component -> plugin package
    "composites": "composites",
    "insegt": "insegt",
    "ud_fibres": "ud_fiber_track",
}
ISCC = (
    Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
    Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
    Path.home() / "AppData/Local/Programs/Inno Setup 6/ISCC.exe",
)


def version() -> str:
    sys.path.insert(0, str(ROOT / "src"))
    import inspection

    return inspection.__version__


def make_icon() -> Path:
    from PIL import Image
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841
    renderer = QSvgRenderer(str(SRC / "gui" / "resources" / "icon.svg"))
    image = QImage(256, 256, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    renderer.render(painter)
    painter.end()
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    BUILD.mkdir(parents=True, exist_ok=True)
    png = BUILD / "icon.png"
    png.write_bytes(bytes(buffer.data()))
    ico = BUILD / "inspection.ico"
    sizes = [(s, s) for s in (16, 24, 32, 48, 64, 128, 256)]
    Image.open(png).save(ico, sizes=sizes)
    return ico


def freeze() -> Path:
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", str(HERE / "inspection.spec"), "--noconfirm",
         "--clean", "--distpath", str(DIST), "--workpath", str(BUILD / "pyinstaller")],
        check=True,
    )  # fmt: skip
    return DIST / "inspection"


def stage_components() -> Path:
    staged = DIST / "components"
    if staged.exists():
        shutil.rmtree(staged)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for key, package in COMPONENTS.items():
        target = staged / key / "inspection" / "plugin" / package
        shutil.copytree(SRC / "plugin" / package, target, ignore=ignore)
    import gmsh

    module = Path(gmsh.__file__)
    libraries = sorted(module.parent.parent.glob("gmsh-*.dll")) + sorted(
        module.parent.glob("gmsh-*.dll")
    )
    if not libraries:
        raise SystemExit(f"gmsh's library not found next to {module}")
    mesh = staged / "mesh"
    mesh.mkdir(parents=True)
    shutil.copy2(module, mesh / "gmsh.py")
    shutil.copy2(libraries[0], mesh / libraries[0].name)  # gmsh.py looks next to itself
    shutil.copy2(HERE / "gmsh-NOTICE.txt", mesh / "gmsh-NOTICE.txt")
    return staged


def iscc() -> Path:
    for path in ISCC:
        if path.exists():
            return path
    found = shutil.which("ISCC")
    if found:
        return Path(found)
    raise SystemExit("Inno Setup 6 (ISCC.exe) not found")


def installer(ver: str) -> Path:
    OUTPUT.mkdir(exist_ok=True)
    subprocess.run(
        [str(iscc()), f"/DAppVersion={ver}", f"/DDist={DIST}", f"/DOutput={OUTPUT}",
         f"/DRoot={ROOT}", str(HERE / "installer.iss")],
        check=True,
    )  # fmt: skip
    return OUTPUT / f"inspection-setup-{ver}.exe"


def check(setup: Path) -> None:
    """Install silently with every component into a temporary folder, find every plugin
    there, uninstall."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        target = Path(td) / "app"
        subprocess.run(
            [str(setup), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER",
             f"/DIR={target}", "/COMPONENTS=composites,insegt,ud_fibres,ud_fibres\\mesh",
             "/TASKS=", "/NOICONS"],
            check=True,
        )  # fmt: skip
        report = Path(td) / "smoke.txt"
        try:
            subprocess.run([str(target / "inspection.exe"), "--smoke", str(report)], timeout=600)
            text = report.read_text(encoding="utf-8").strip() if report.exists() else ""
            print(f"installed app: {text or 'no report'}")
            if text != "plugins: composites,insegt,ud_fibres,mesh":
                raise SystemExit("the installed app does not find every plugin")
        finally:
            uninstaller = next(target.glob("unins*.exe"), None)
            if uninstaller is not None:
                subprocess.run([str(uninstaller), "/VERYSILENT", "/SUPPRESSMSGBOXES"])
                time.sleep(2)  # the uninstaller finishes in a copy of itself


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-check", action="store_true", help="do not install to check")
    args = parser.parse_args()
    ver = version()
    print(f"inspection {ver}")
    make_icon()
    app = freeze()
    report = BUILD / "smoke.txt"
    subprocess.run([str(app / "inspection.exe"), "--smoke", str(report)], timeout=600)
    print(f"app without plugins: {report.read_text(encoding='utf-8').strip()}")
    stage_components()
    setup = installer(ver)
    print(f"installer: {setup}")
    if not args.no_check:
        check(setup)


if __name__ == "__main__":
    main()
