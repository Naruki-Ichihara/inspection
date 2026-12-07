"""Entry point of the Windows build: the viewer, or ``--smoke`` to check the build.

``inspection.exe --smoke FILE`` imports the viewer, makes its window without showing it,
writes the plugins found to FILE and exits (the build has no console); the build script
runs it on the frozen app.
"""

import sys


def smoke(path: str) -> int:
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv[:1])  # noqa: F841
    from inspection.gui.main_window import MainWindow
    from inspection.gui.plugins import PLUGINS, available

    window = MainWindow(off_screen=True)  # never shown
    window.close()
    found = ",".join(k for k in PLUGINS if available(k)) or "-"
    with open(path, "w", encoding="utf-8") as f:
        print(f"plugins: {found}", file=f)
    return 0


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        sys.exit(smoke(sys.argv[sys.argv.index("--smoke") + 1]))
    from inspection.gui import main

    sys.exit(main())
