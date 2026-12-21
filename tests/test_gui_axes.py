"""Edit → Axes: the dialog, re-reading the source in the new order, and the in-memory path."""

import numpy as np
import pytest
import tifffile

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from inspection.gui.axes_dialog import AxesDialog, reduced  # noqa: E402
from inspection.gui.import_dialog import ImportSettings, probe  # noqa: E402
from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.volume import AxisTransform  # noqa: E402

VOL = np.random.default_rng(2).integers(0, 255, (9, 11, 13), dtype=np.uint8)


@pytest.fixture
def window(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    yield w
    w.close()


@pytest.fixture
def source(tmp_path):
    for i, im in enumerate(VOL):
        tifffile.imwrite(tmp_path / f"s{i}.tif", im)
    return ImportSettings(
        probe("sequence", tmp_path), z=(1, 8), y=(2, 10), x=(0, 13), spacing=(0.02, 0.01, 0.005)
    )


def _accept_with(monkeypatch, transform):
    def fake_exec(self):
        self.transform = transform
        return AxesDialog.DialogCode.Accepted

    monkeypatch.setattr(AxesDialog, "exec", fake_exec)


def test_dialog_buttons_build_the_transform(qtbot):
    dialog = AxesDialog(VOL, (3.0, 2.0, 1.0), (0, 255), off_screen=True)
    qtbot.addWidget(dialog)
    assert not dialog.apply_button.isEnabled()
    buttons = {b.text(): b for b in dialog.findChildren(type(dialog.apply_button))}
    buttons["z ↔ y"].click()
    buttons["x"].click()
    assert dialog.transform == AxisTransform((1, 0, 2), (False, False, True))
    assert dialog.preview_state.shape == (11, 9, 13)  # preview follows
    assert "z←y" in dialog.summary.text() and "13 × 9 × 11" in dialog.summary.text()
    buttons["Reset"].click()
    assert dialog.transform.is_identity
    dialog.reject()


def test_reduced_preview():
    big = np.zeros((40, 400, 200), np.uint8)
    small, spacing = reduced(big, (1.0, 1.0, 1.0), target=100)
    assert small.shape == (10, 100, 50) and spacing == (4.0, 4.0, 4.0)


def test_axes_reread_the_source(qtbot, window, source, monkeypatch):
    window.source = source
    window.set_volume(source.read(), source.volume_spacing)
    window.state.window = (10.0, 200.0)
    raw = VOL[1:8, 2:10, :]

    t1 = AxisTransform.swap(0, 2)
    _accept_with(monkeypatch, t1)
    window.edit_axes()
    qtbot.waitUntil(lambda: window.state.volume is not None, timeout=10000)
    np.testing.assert_array_equal(window.state.volume, t1.apply(raw))
    assert window.state.spacing == (0.005, 0.01, 0.02)
    assert window.state.window == (10.0, 200.0)  # display window kept

    # a second edit composes with the first and still reads the images once
    t2 = AxisTransform.flipped(1)
    _accept_with(monkeypatch, t2)
    window.edit_axes()
    qtbot.waitUntil(lambda: window.state.volume is not None, timeout=10000)
    np.testing.assert_array_equal(window.state.volume, t2.apply(t1.apply(raw)))
    assert window.source.transform == t1.then(t2)
    assert window.state.volume.flags.c_contiguous


def test_axes_in_memory_without_source(window, monkeypatch):
    window.set_volume(VOL, (3.0, 2.0, 1.0))
    t = AxisTransform((2, 0, 1), (True, False, False))
    _accept_with(monkeypatch, t)
    window.edit_axes()
    np.testing.assert_array_equal(window.state.volume, t.apply(VOL))
    assert window.state.spacing == (1.0, 3.0, 2.0)
    assert window.source is None


def test_axes_in_memory_short_of_memory_keeps_the_regions(window, monkeypatch):
    import inspection.gui.main_window as mw
    from inspection.roi import Box

    window.set_volume(VOL, (3.0, 2.0, 1.0))
    window.state.rois.append(Box("b", z=(0, 9), y=(0, 11), x=(0, 13)))
    window.state.roi_visible.append(True)
    window.state.roi_colors.append("#E69F00")
    messages = []
    monkeypatch.setattr(mw, "available_memory", lambda: 0)
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *a: messages.append(a[2]))
    _accept_with(monkeypatch, AxisTransform.swap(0, 2))
    window.edit_axes()
    assert messages and "Not enough memory" in messages[0]
    assert window.state.volume is VOL and len(window.state.rois) == 1
