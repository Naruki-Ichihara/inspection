"""GUI analysis: ROIs, orientation results, the Data and Composites windows (smoke tests)."""

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from inspection.gui.composites_window import (  # noqa: E402
    directions_from_angles,
    gaussian_directions,
    misalignment_std,
    seed_thickness,
)
from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.gui.orientation_dialog import OrientationDialog  # noqa: E402
from inspection.roi import Box  # noqa: E402

RNG = np.random.default_rng(0)
VOL = RNG.integers(0, 255, (24, 30, 36), dtype=np.uint8)


@pytest.fixture
def window(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    w.set_volume(VOL)
    yield w
    w.close()


def _orientation(qtbot, w, region=0, keys=("theta", "phi", "tilts", "angle")):
    dialog = OrientationDialog(w.state, w)
    qtbot.addWidget(dialog)
    dialog.region.setCurrentIndex(region)
    for key, check in dialog.outputs.items():
        check.setChecked(key in keys)
    dialog.threads.setValue(2)
    with qtbot.waitSignal(dialog.accepted, timeout=60000):
        dialog.run_button.click()
    return dialog.layer


def test_rois_are_drawn_and_cleared_with_a_new_shape(window):
    window.set_layout("four")
    window.roi_panel.add("Box")
    window.roi_panel.add("Cylinder")
    assert len(window.state.rois) == 2 and window.state.roi_colors[0] != window.state.roi_colors[1]
    assert window.view3d._roi_actors and window.views2d[0]._roi_actors
    window.set_volume(np.zeros((5, 6, 7), np.uint8))
    assert window.state.rois == [] and window.state.results == []


def test_drawing_a_box_in_the_z_view(window):
    window.roi_panel.add("Box")
    window._on_draw(0, "press", 12.5, 2.0, 3.0)
    window._on_draw(0, "release", 12.5, 10.4, 20.6)
    roi = window.state.rois[0]
    assert (roi.y, roi.x) == ((2, 11), (3, 21))
    assert roi.z == (6, 18)  # the z range is kept


def test_orientation_run_joins_results_and_overlays(qtbot, window):
    window.state.rois.append(Box("B", z=(2, 20), y=(3, 25), x=(4, 30)))
    window.state.roi_visible.append(True)
    window.state.roi_colors.append("#E69F00")
    window.roi_panel.sync()
    layer = _orientation(qtbot, window, region=1)
    assert layer.region == "B" and set(layer.maps.maps) >= {"theta", "tilt_x", "angle"}
    window.state.results.append(layer)
    window._refresh_results()
    assert len(window._map_images) == 1
    layer.shown = False
    window._refresh_results()
    assert window._map_images == []


def test_data_window_plots_every_kind(qtbot, window):
    window.state.results.append(_orientation(qtbot, window))
    dw = window.data()  # not shown: nothing appears on screen
    for kind in ("hist1d", "tilt2d", "rose", "pole"):
        dw.kind.setCurrentIndex(dw.kind.findData(kind))
        dw.redraw()
        assert dw._data, kind
    assert dw._cache  # counts were cached


def test_composites_runs(qtbot, window, monkeypatch):
    import inspection.gui.composites_window as cwmod

    messages = []  # message boxes would block the test: record them instead
    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(
            cwmod.QMessageBox, kind, staticmethod(lambda *a, k=kind: messages.append((k, a[2])))
        )
    window.state.results.append(_orientation(qtbot, window))
    cw = window.composites()  # not shown

    def run(tab):
        tab.run()
        qtbot.waitUntil(lambda: cw._thread is None, timeout=120000)

    run(cw.elastic_tab)
    assert cw.elastic_tab.result is not None
    cw.strength_tab.std.setValue(1.5)
    run(cw.strength_tab)
    cw.strength_tab.source.from_result.setChecked(True)
    cw.strength_tab.max_angle.setValue(90.0)  # noise: angles spread over the whole range
    run(cw.strength_tab)
    assert len(cw.strength_tab.runs) == 2, messages
    assert not [m for m in messages if m[0] == "critical"], messages
    bt = cw.bending_tab
    bt.n_nodes.setValue(201)
    bt.n_w.setValue(6)
    run(bt)
    run_ = bt.runs[0]
    assert run_["model"] == "GKM" and run_["eps"] / run_["bf"].strain > 1.0


def test_composites_helpers():
    v = gaussian_directions(2.0, 1.0, n=50000)
    np.testing.assert_allclose(np.linalg.norm(v, axis=0), 1.0, atol=1e-6)
    tilt_x = np.degrees(np.arctan2(v[2], v[0]))
    assert tilt_x.std() == pytest.approx(2.0, rel=0.03)
    d = directions_from_angles(np.array([0.0, 90.0]), np.array([0.0, 90.0]))
    np.testing.assert_allclose(d.T, [[1, 0, 0], [0, 1, 0]], atol=1e-7)
    assert misalignment_std(np.array([1.0, 3.0, np.nan])) == pytest.approx(1.0)
    assert 0.2 <= seed_thickness(0.01, -0.0125) <= 20.0


def test_remove_ply_removes_the_selected_row(window):
    bt = window.composites().bending_tab
    layup = bt.layup
    assert layup.rowCount() == 3
    layup.setCurrentCell(0, 0)
    bt._remove_ply()
    assert layup.rowCount() == 2 and layup.item(0, 0).text() == "90"
    layup.setCurrentCell(-1, -1)
    bt._remove_ply()  # nothing selected: the last row
    assert layup.rowCount() == 1 and layup.item(0, 0).text() == "90"
