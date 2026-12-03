"""Otsu window: threshold, watershed preview, apply to a region (off screen)."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.gui.results import MapImage, ObjectLayer  # noqa: E402
from inspection.roi import Box  # noqa: E402
from inspection.segmentation import otsu_threshold  # noqa: E402


def pairs(n=3, size=48):
    """Pairs of touching disks (bright) on a dark matrix: 4 pairs = 8 objects per slice."""
    yy, xx = np.mgrid[:size, :size] + 0.5
    img = np.zeros((size, size), bool)
    for cy, cx in ((12, 12), (12, 34), (34, 12), (34, 34)):
        img |= (yy - cy) ** 2 + (xx - cx + 4) ** 2 < 25
        img |= (yy - cy) ** 2 + (xx - cx - 4) ** 2 < 25
    noise = np.random.default_rng(0).normal(0, 8, (n, size, size))
    vol = np.clip(np.where(img, 200, 50)[None] + noise, 0, 255).astype(np.uint8)
    return vol, img


@pytest.fixture
def setup(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    vol, img = pairs()
    w.set_volume(vol)
    s = w.state
    s.rois.append(Box("box", z=(0, 3), y=(0, 48), x=(0, 48)))
    s.roi_visible.append(True)
    s.roi_colors.append("#E69F00")
    w.roi_panel.sync()
    ow = w.otsu()  # created, not shown
    yield w, ow, vol, img
    ow.close()
    w.close()


def test_otsu_and_preview(setup, qtbot):
    _, ow, vol, img = setup
    assert ow.otsu == otsu_threshold(vol) and ow.threshold.value() == ow.otsu
    assert ow.params()["method"] == "Otsu"
    # split: every touching pair becomes two objects
    assert ow.preview.max() == 8
    np.testing.assert_array_equal(ow.preview > 0, img)
    assert "8 objects" in ow.slice_info.text()
    # unsplit: connected components, one per pair
    ow.split_box.setChecked(False)
    ow._update_preview()  # what the timer does
    assert ow.preview.max() == 4
    # dark phase: the matrix is one object
    ow.phase.setCurrentIndex(1)
    ow._update_preview()
    assert ow.preview.max() == 1 and np.array_equal(ow.preview > 0, ~img)


def test_parameters_update_through_the_timer(setup, qtbot):
    _, ow, _, _ = setup
    ow.min_distance.setValue(30)  # merges the two disks of a pair
    qtbot.waitUntil(lambda: ow.preview.max() == 4, timeout=3000)
    ow.threshold.setValue(250)  # above everything: nothing
    qtbot.waitUntil(lambda: ow.preview.max() == 0, timeout=3000)
    assert ow.params()["method"] == "manual"
    ow._use_otsu()
    qtbot.waitUntil(lambda: ow.preview.max() == 4, timeout=3000)


def test_apply(setup, qtbot):
    w, ow, _, img = setup
    with qtbot.waitSignal(ow.resultReady, timeout=30000):
        ow.apply()
    qtbot.waitUntil(lambda: ow._thread is None)
    layer = w.state.results[-1]
    assert isinstance(layer, ObjectLayer) and layer.name == "Otsu · box"
    assert layer.labels.shape == (3, 48, 48) and layer.labels.dtype == np.int32
    assert layer.labels.max() == 24  # 8 objects per slice, labels unique over slices
    assert set(np.unique(layer.labels[1])) == {0, *range(9, 17)}
    assert layer.count == 24
    assert layer.params["min_distance"] == 3 and layer.params["axis"] == "z"
    assert MapImage(layer, w.state.spacing).image.GetDimensions() == (48, 48, 3)
    assert w.results_panel.table.rowCount() == 1
    assert "24 objects" in w.results_panel.details.text()
    assert w.data().list.topLevelItemCount() == 0  # no maps to plot


def test_rename_keeps_the_threshold(setup):
    w, ow, _, _ = setup
    ow.threshold.setValue(123)
    s = w.state
    s.rois[0] = replace(s.rois[0], name="renamed")
    w.roi_panel.roisChanged.emit()
    assert ow.roi.name == "renamed" and ow.threshold.value() == 123


def test_segmentation_menu(setup):
    w, _, _, _ = setup
    assert w.segmentation_menu.title() == "&Segmentation"
    assert [a.text() for a in w.segmentation_menu.actions()] == ["&Otsu...", "&InSegt..."]


def test_plane_across_the_region(setup, qtbot):
    w, ow, vol, _ = setup
    assert ow.plane.currentData() == 0 and ow.stack.shape == (3, 48, 48)
    ow.plane.setCurrentIndex(2)  # slices normal to x: (x, z, y)
    assert ow.axis == 2 and ow.stack.shape == (48, 3, 48)
    assert "Slice x" in ow.slice_info.text()
    with qtbot.waitSignal(ow.resultReady, timeout=30000):
        ow.apply()
    qtbot.waitUntil(lambda: ow._thread is None)
    layer = w.state.results[-1]
    assert layer.labels.shape == vol.shape and layer.params["axis"] == "x"
    # each x-slice is labelled on its own: the objects of slice x = 12 match a fresh run
    np.testing.assert_array_equal(layer.labels[:, :, 12] > 0, ow.slice_objects(12) > 0)
    # a new region resets the plane to the region's axis
    w.state.rois.append(Box("other", z=(0, 3), y=(0, 20), x=(0, 20)))
    w.state.roi_visible.append(True)
    w.state.roi_colors.append("#56B4E9")
    w.roi_panel.roisChanged.emit()
    ow.region.setCurrentIndex(1)
    assert ow.plane.currentData() == 0 and ow.stack.shape == (3, 20, 20)
