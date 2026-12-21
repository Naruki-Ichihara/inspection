"""Screenshots of the viewer for the GUI pages of the docs (static/img/gui/*.png).

Opens a scene in the viewer, light theme, and grabs the main window, its panels and the
tool windows, drawn off the screen: widget grabs, with the VTK views pasted from their own
renders. Nothing on the screen is captured.

    python shot_gui_docs.py SCENE [name ...]   # default: all

The scene is expected to hold, for a box region "Box 1", the runs of every tool:
orientation, Otsu, InSegt, tracked fibers and an FE mesh.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "static" / "img" / "gui"
REGION = "Box 1"
SHOTS = ("main", "roi", "results", "orientation", "axes", "otsu", "insegt", "ud",
         "reconstruct", "mesh", "data", "material", "strength", "bending")  # fmt: skip


def settle(app, seconds: float = 1.0) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


def grab(app, widget, name: str) -> None:
    """The widget drawn by Qt, every VTK view in it pasted from its own render."""
    import numpy as np
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QImage, QPainter
    from pyvistaqt import QtInteractor

    settle(app, 1.5)
    pix = widget.grab()
    painter = QPainter(pix)
    for view in widget.findChildren(QtInteractor):
        if not view.isVisible():
            continue
        view.render()
        img = np.ascontiguousarray(view.screenshot(return_img=True))
        h, w = img.shape[:2]
        qimg = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        qimg.setDevicePixelRatio(w / max(view.width(), 1))
        painter.drawImage(view.mapTo(widget, QPoint(0, 0)), qimg)
    painter.end()
    OUT.mkdir(parents=True, exist_ok=True)
    pix.save(str(OUT / f"{name}.png"))
    print("wrote", OUT / f"{name}.png", pix.width(), "x", pix.height())


def wait(app, win, limit: float = 900.0) -> None:
    """Until the window's computation (if any) is done."""
    end = time.time() + limit
    settle(app, 0.5)
    while getattr(win, "_thread", None) is not None and time.time() < end:
        settle(app, 0.5)
    settle(app, 1.0)


def hidden(win, size=(1250, 780)):
    win.setWindowOpacity(0.0)  # laid out and drawn, never seen on the screen
    win.resize(*size)
    win.show()
    return win


def focus(w, box, margin: float = 2.2, zoom3d: float = 16.0) -> None:
    """Slices through the middle of ``box``, each 2D view zoomed on it, the 3D view too."""
    import numpy as np

    s = w.state
    s.slices = [int(sum(box[a]) / 2) for a in range(3)]
    for axis in range(3):
        w._slice_changed(axis)
    sz, sy, sx = s.spacing
    mid = s.slices
    centre = np.array([mid[2] * sx, mid[1] * sy, sum(box[0]) / 2 * sz])
    half = [(b[1] - b[0]) * d / 2 for b, d in zip(box, (sz, sy, sx), strict=True)]
    for view in w.views2d:
        view.reset_camera()
        cam = view.plotter.camera
        shift = centre - np.array(cam.focal_point)
        cam.focal_point = tuple(centre)
        cam.position = tuple(np.array(cam.position) + shift)
        cam.parallel_scale = margin * half[1] if view.axis == 0 else 1.1 * half[0]
        view.plotter.reset_camera_clipping_range()
        view.plotter.render()
    cam = w.view3d.plotter.camera
    shift = centre - np.array(cam.focal_point)
    cam.focal_point = tuple(centre)
    cam.position = tuple(np.array(cam.position) + shift)
    w.view3d.plotter.reset_camera_clipping_range()
    cam.zoom(zoom3d)
    w.view3d.plotter.render()


def select(w, name: str) -> None:
    rows = [i for i, r in enumerate(w.state.results) if r.name == name]
    if rows:
        w.results_panel.sync(select=rows[0])


def result(w, prefix: str):
    return next(r for r in w.state.results if r.name.startswith(prefix))


def main() -> None:
    scene, which = sys.argv[1], sys.argv[2:] or list(SHOTS)
    from inspection.gui import _application
    from inspection.gui.theme import apply_theme
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QSplitter

    app, _ = _application()
    apply_theme("light")
    pal = app.palette()  # never active: draw the windows as if they were
    for role in range(QPalette.ColorRole.NColorRoles.value):
        r = QPalette.ColorRole(role)
        pal.setColor(QPalette.ColorGroup.Inactive, r, pal.color(QPalette.ColorGroup.Active, r))
    app.setPalette(pal)
    from inspection.gui.main_window import MainWindow

    w = hidden(MainWindow(off_screen=True), (1600, 1000))
    w.move(40, 40)
    settle(app, 1.0)
    w.import_scene(scene)
    settle(app, 3.0)
    roi = next(r for r in w.state.rois if r.name == REGION)
    box = roi.bounds(w.state.volume.shape)
    box = [(b.start, b.stop) for b in box]
    w.set_layout("four")
    focus(w, box)
    settle(app, 2.0)

    if "main" in which:
        select(w, f"FE mesh · {REGION}")
        grab(app, w, "main")
    if "roi" in which:
        before = [r.shown for r in w.state.results]
        for r in w.state.results:  # the outlines of the regions alone
            r.shown = False
        w._refresh_results()
        w.results_panel.sync()
        w.show_rois()
        rows = [i for i, r in enumerate(w.state.rois) if r.name == REGION]
        w.roi_panel.list.setCurrentItem(w.roi_panel.list.topLevelItem(rows[0]))
        grab(app, w, "roi")
        for r, s in zip(w.state.results, before, strict=True):
            r.shown = s
        w._refresh_results()
    if "results" in which:
        w.results_dock.raise_()
        orient = result(w, f"Orientation · {REGION}")
        before = [r.shown for r in w.state.results]
        for r in w.state.results:  # the orientation map alone
            r.shown = r is orient
        w._refresh_results()
        select(w, orient.name)
        out = w.results_panel.output
        i = next((k for k in range(out.count()) if out.itemText(k).startswith("Angle")), -1)
        if i >= 0:
            out.setCurrentIndex(i)
        grab(app, w, "results")
        for r, s in zip(w.state.results, before, strict=True):
            r.shown = s
        w._refresh_results()
    if "orientation" in which:
        from inspection.gui.orientation_dialog import OrientationDialog

        d = hidden(OrientationDialog(w.state, w), (520, 640))
        d.restore(result(w, f"Orientation · {REGION}"))
        d.adjustSize()
        grab(app, d, "orientation")
        d.hide()
    if "axes" in which:
        from inspection.gui.axes_dialog import AxesDialog

        d = AxesDialog(w.state.volume, w.state.spacing, w.state.window,
                       "Applied by reading the source images again, one by one.", parent=w,
                       off_screen=True, preview_voxels=w.settings.preview_voxels)  # fmt: skip
        hidden(d, (900, 620))
        grab(app, d, "axes")
        d.hide()
    for name, attr, run in (("otsu", "otsu", f"Otsu · {REGION}"),
                            ("insegt", "insegt", f"InSegt · {REGION}"),
                            ("ud", "ud_fibres", f"Fibres · {REGION}"),
                            ("reconstruct", "reconstruct", None),
                            ("mesh", "mesh", f"FE mesh · {REGION}")):  # fmt: skip
        if name not in which:
            continue
        win = hidden(getattr(w, attr)())
        settle(app, 1.0)
        if run is not None:  # the run brought back, as Results → Edit does
            win.edit(result(w, run))
            wait(app, win)
            if name == "ud":  # tracking is not stored: track again
                win.apply()
                wait(app, win)
            if hasattr(win, "slider"):
                win.slider.setValue(200)
            win.stop_editing()
        split = win.centralWidget()
        if isinstance(split, QSplitter):  # the settings in full
            split.setSizes([400, win.width() - 400])
        grab(app, win, name)
        win.hide()
    if "data" in which:
        win = hidden(w.data(), (1100, 700))
        settle(app, 1.0)
        for k in range(win.list.topLevelItemCount()):
            item = win.list.topLevelItem(k)
            if item.text(0).startswith(f"Orientation · {REGION}"):
                from PySide6.QtCore import Qt

                item.setCheckState(0, Qt.CheckState.Checked)
        grab(app, win, "data")
        win.hide()
    tabs = {"material": 0, "strength": 2, "bending": 3}
    if any(t in which for t in tabs):
        win = hidden(w.composites(), (1250, 820))
        settle(app, 1.0)
        for name, index in tabs.items():
            if name not in which:
                continue
            win.tabs.setCurrentIndex(index)
            if name == "strength":
                tab = win.strength_tab
                tab.run()
                wait(app, win)
                tab.source.from_result.setChecked(True)
                settle(app, 0.5)
                tab.run()
                wait(app, win)
            if name == "bending":
                win.bending_tab.run()
                wait(app, win)
            grab(app, win, name)
        win.hide()
    w.close()


if __name__ == "__main__":
    main()
