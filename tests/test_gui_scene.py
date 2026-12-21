"""Scenes: the whole session (volume, display, regions, results) in one file."""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.gui.results import LabelLayer, ObjectLayer, ResultLayer  # noqa: E402
from inspection.gui.scene_io import load_scene, save_scene  # noqa: E402
from inspection.gui.state import ViewerState  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))  # the layers of the result I/O tests
from test_gui_result_io import ROI, SHAPE, classes, objects, orientation  # noqa: E402


@pytest.fixture
def window(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    volume = np.random.default_rng(0).integers(0, 255, SHAPE, dtype=np.uint8)
    w.set_volume(volume, spacing=(2.0, 0.5, 0.5))
    s = w.state
    s.rois.append(ROI)
    s.roi_visible.append(False)
    s.roi_colors.append("#123456")
    w.roi_panel.sync()
    for layer in (orientation(), classes(), objects()):
        w.add_result(layer)
    s.window = (10.0, 200.0)
    s.slices = [1, 2, 3]
    s.visible = [True, False, True]
    yield w
    w.close()


@pytest.mark.parametrize("compress", [False, True])
def test_scene_round_trip(window, tmp_path, compress):
    w = window
    w.export_scene(str(tmp_path / "session"), compress=compress)
    path = tmp_path / "session.inscene"
    assert path.exists() and not (tmp_path / "session.inscene.part").exists()
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        kind = zf.getinfo("volume.npy").compress_type
    assert {"scene.json", "volume.npy", "results/000.npz", "results/002.npz"} <= set(names)
    assert kind == (zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED)
    volume = w.state.volume.copy()
    # another session, then the scene back
    w.set_volume(np.zeros((3, 3, 3), np.uint8))
    assert w.state.results == [] and w.state.rois == []
    w.import_scene(str(path))
    s = w.state
    np.testing.assert_array_equal(s.volume, volume)
    assert s.spacing == (2.0, 0.5, 0.5) and s.window == (10.0, 200.0)
    assert s.slices == [1, 2, 3] and s.visible == [True, False, True]
    assert s.rois == [ROI] and s.roi_visible == [False] and s.roi_colors == ["#123456"]
    kinds = [type(r) for r in s.results]
    assert kinds == [ResultLayer, LabelLayer, ObjectLayer]
    np.testing.assert_array_equal(s.results[1].labels, classes().labels)
    np.testing.assert_array_equal(s.results[2].lines[0], objects().lines[0])
    assert [r.name for r in s.results] == [r.name for r in (orientation(), classes(), objects())]
    assert w.results_panel.list.topLevelItemCount() == 3


def test_import_replaces_the_session(window, tmp_path):
    w = window
    path = save_scene(tmp_path / "a", w.state)
    w.add_result(classes())  # four results now
    w.import_scene(str(path))
    assert len(w.state.results) == 3 and len(w.state.rois) == 1


def test_not_a_scene(window, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: messages.append(a[2]))
    (tmp_path / "x.inscene").write_bytes(b"not a zip")
    window.import_scene(str(tmp_path / "x.inscene"))
    assert "not a scene" in messages[0]
    with zipfile.ZipFile(tmp_path / "y.inscene", "w") as zf:
        zf.writestr("other.txt", "hello")
    with pytest.raises(ValueError, match="not a scene"):
        load_scene(tmp_path / "y.inscene")
    with pytest.raises(ValueError):  # nothing to save
        save_scene(tmp_path / "z", ViewerState())


def test_failed_import_keeps_the_session(window, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: None)
    volume = window.state.volume
    (tmp_path / "x.inscene").write_bytes(b"not a zip")
    window.import_scene(str(tmp_path / "x.inscene"))
    assert window.state.volume is volume
    assert len(window.state.results) == 3 and len(window.state.rois) == 1


def test_import_forgets_the_source_images(window, tmp_path):
    path = save_scene(tmp_path / "a", window.state)
    window.source = object()  # as if read from images earlier
    window.import_scene(str(path))
    assert window.source is None  # Edit → Axes then works on the scene's volume
