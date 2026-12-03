"""Smoke test of the main window, rendered off screen."""

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from inspection.gui.main_window import MainWindow  # noqa: E402


@pytest.fixture
def window(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    yield w
    w.close()


def test_empty_window(window):
    assert window.state.volume is None
    assert not window.panel.isEnabled()
    assert window.info.text() == "No volume"


def test_volume_and_controls(window):
    vol = np.random.default_rng(1).integers(0, 1000, (6, 7, 8), dtype=np.uint16)
    window.set_volume(vol, spacing=(1.0, 0.5, 0.5))
    assert window.panel.isEnabled()
    assert window.panel.sliders[2].maximum() == 7

    view = window.view3d
    # VTK shares the volume's memory, voxel (k, j, i) at VTK point (i, j, k)
    image = view._image
    assert np.shares_memory(view._flat, window.state.volume)
    assert image.GetDimensions() == (8, 7, 6)
    assert image.GetScalarComponentAsDouble(5, 2, 3, 0) == vol[3, 2, 5]
    # voxel centres: x of column i is (i + 0.5) * sx
    assert image.GetPoint(1)[0] == pytest.approx(0.75)

    # moving a slice moves its actor to the voxel centre along the normal
    window.panel.sliders[0].setValue(1)
    assert window.state.slices[0] == 1
    assert view.mappers[0].GetSliceNumber() == 1
    window.panel.spins[1].setValue(2)
    window.panel.spins[2].setValue(6)
    view.plotter.render()
    planes = [m.GetSlicePlane() for m in view.mappers]
    assert planes[0].GetOrigin()[2] == pytest.approx(1.5)  # (1 + 0.5) * sz
    assert planes[1].GetOrigin()[1] == pytest.approx(1.25)  # (2 + 0.5) * sy
    assert planes[2].GetOrigin()[0] == pytest.approx(3.25)  # (6 + 0.5) * sx
    assert [p.GetNormal() for p in planes] == [(0, 0, 1), (0, 1, 0), (1, 0, 0)]

    # the display window reaches the shared image property
    window.panel.low.setValue(10)
    window.panel.high.setValue(900)
    assert window.state.window == (10.0, 900.0)
    assert view.property.GetColorWindow() == pytest.approx(890.0)
    assert view.property.GetColorLevel() == pytest.approx(455.0)

    # hiding a slice
    window.panel.checks[1].setChecked(False)
    assert not view.slices[1].GetVisibility()
    assert view.slices[0].GetVisibility()


def test_histograms_open_on_screen(window):
    # beside a window at the right edge of its screen, the plot window must be pulled
    # back on screen instead of opening out of sight
    area = window.screen().availableGeometry()
    window.resize(800, 600)
    window.move(area.right() - 820, area.top() + 10)
    g = window.data().frameGeometry()  # placed when created; not shown
    assert area.left() <= g.left() and g.right() <= area.right()
    assert area.top() <= g.top() and g.bottom() <= area.bottom()
