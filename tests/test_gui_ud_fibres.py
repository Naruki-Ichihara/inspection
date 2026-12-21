"""UD fibre tracking window: inputs, one run, the check, saving (off screen)."""

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.gui.results import ObjectLayer, ResultLayer, line_polydata  # noqa: E402
from inspection.orientation import OrientationMaps  # noqa: E402
from inspection.roi import Box  # noqa: E402

N, SIZE = 30, 48
CENTRES = ((12, 12), (12, 34), (34, 12), (34, 34))


def disks():
    """Four separate fibres along z (diameter 9), bright on a dark matrix; one is missing
    in slices 14-15."""
    yy, xx = np.mgrid[:SIZE, :SIZE] + 0.5
    vol = np.full((N, SIZE, SIZE), 50.0)
    for i, (cy, cx) in enumerate(CENTRES):
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 < 4.5**2
        for k in range(N):
            if not (i == 0 and k in (14, 15)):
                vol[k][disk] = 200
    vol += np.random.default_rng(0).normal(0, 8, vol.shape)
    return np.clip(vol, 0, 255).astype(np.uint8)


@pytest.fixture
def setup(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    vol = disks()
    w.set_volume(vol)
    s = w.state
    s.rois.append(Box("box", z=(0, N), y=(0, SIZE), x=(0, SIZE)))
    s.roi_visible.append(True)
    s.roi_colors.append("#E69F00")
    w.roi_panel.sync()
    ow = w.otsu()
    with qtbot.waitSignal(ow.resultReady, timeout=30000):
        ow.apply()
    qtbot.waitUntil(lambda: ow._thread is None)
    uw = w.ud_fibres()  # created, not shown
    uw.diameter.setValue(9.0)
    yield w, uw, vol
    uw.close()
    ow.close()
    w.close()


def run(uw, qtbot):
    uw.apply()
    qtbot.waitUntil(lambda: uw._thread is None and uw.result is not None, timeout=30000)
    return uw.result


def test_menu(setup):
    w, _, _ = setup
    names = [a.text() for a in w.analysis_menu.actions()]
    assert "&UD fibre tracking" in names and not hasattr(w, "fibre_menu")
    assert [a.text() for a in w.ud_menu.actions()] == [
        "&Track...", "&Reconstruct binarized image...", "Generate FE &mesh...",
    ]  # fmt: skip


def test_inputs(setup):
    w, uw, _ = setup
    assert uw.source.count() == 1 and uw.source.currentText() == "Otsu · box"
    assert not uw.fibre_class.isEnabled()  # objects: no class to choose
    assert uw.stack.shape == (N, SIZE, SIZE) and uw.objects.shape == (N, SIZE, SIZE)
    assert uw.orientation.count() == 1 and uw.orientation.currentData() is None
    assert uw.advanced.isChecked() is False
    s = uw.settings()  # the advanced values left at their minimum follow from d
    assert s.max_shift is None and s.bridge_distance is None and s.min_track is None
    assert s.resolved().max_shift == pytest.approx(2.7)
    uw.max_shift.setValue(2.0)
    assert uw.settings().max_shift == 2.0
    assert not uw.save_button.isEnabled() and uw.run_button.isEnabled()
    assert "press Run" in uw.check_info.text()


def test_estimate_diameter(setup):
    _, uw, _ = setup
    uw.estimate_diameter()
    assert uw.diameter.value() == pytest.approx(22.0, abs=0.5)  # the spacing of the disks


def test_run_check_and_save(setup, qtbot):
    w, uw, _ = setup
    r = run(uw, qtbot)
    assert r.count == 4 and r.through == 4 and r.broken == 0  # the gap is bridged
    text = uw.check_info.text()
    assert "4 fibres" in text and "4 through all 30 slices" in text
    assert "0.0 % of the cross-sections have no line" in text
    assert "Tracked" in uw.log_info.text() and uw.save_button.isEnabled()
    # the longitudinal section follows the click
    uw._clicked(12.0, 30.0)
    assert uw.point == (12.0, 30.0) and not uw.long_ok.path().isEmpty()
    # settings changed after the run
    uw.n_control.setValue(4)
    assert uw.stale and "Run again" in uw.check_info.text()
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    fibres = w.state.results[-1]
    assert isinstance(fibres, ObjectLayer) and fibres.name == "Fibres · box"
    assert fibres.params["tracked"] and fibres.params["axis"] == "z"
    assert fibres.params["diameter"] == 9.0 and fibres.draw == "lines"
    points, offsets = fibres.lines
    assert len(offsets) == 5 and points[0, 0] == pytest.approx(0.5)
    assert fibres.labels.shape == (N, SIZE, SIZE) and fibres.count == 4
    assert line_polydata(fibres, w.state.spacing).GetNumberOfLines() == 4
    # tracked fibres are not offered as cross-sections
    assert uw.source.count() == 1 and uw.layer is w.state.results[0]


def test_orientation_and_vf_check(setup, qtbot):
    w, uw, vol = setup
    zeros = np.zeros(vol.shape, np.float32)  # fibres along z: no drift
    maps = OrientationMaps(
        tuple(slice(0, n) for n in vol.shape), {"theta": zeros, "phi": zeros},
        np.ones(vol.shape, bool), np.array([1.0, 0, 0]), None, 1.0,
    )  # fmt: skip
    params = {"sigma": 1.0, "mode": "nearest", "reference": "mean"}
    w.add_result(ResultLayer("Orientation · box", "box", params, maps))
    assert uw.orientation.count() == 2
    uw.orientation.setCurrentIndex(1)
    uw.vf_source.setCurrentIndex(1)  # the same Otsu objects
    assert uw.vf_binary is not None and not uw.legend.isHidden()
    r = run(uw, qtbot)
    assert r.through == 4 and uw.angles is not None
    text = uw.check_info.text()
    assert "0.0 % of the centres mismatch the orientation" in text
    assert "Mean Vf difference" in text
    uw._hovered(12.0, 12.0)
    assert "Vf segmentation" in uw.readout.text()
    assert not uw.vf_item.pixmap().isNull()
    # saved with the run and restored by Edit
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    fibres = w.state.results[-1]
    assert fibres.params["vf_check"] == "Otsu · box"
    uw.vf_source.setCurrentIndex(0)
    assert uw.edit(fibres) == ""
    assert uw.vf_source.currentIndex() == 1 and uw.vf_binary is not None


def test_enforce_connection(setup, qtbot, tmp_path):
    from inspection.gui.result_io import load_result, save_result

    w, uw, vol = setup
    uw.objects = uw.objects.copy()
    uw.objects[14:, 6:19, 6:19] = 0  # the first fibre now ends in slice 13
    r = run(uw, qtbot)
    assert r.broken == 1 and r.count == 3 and not r.inferred.any()
    uw.enforce.setChecked(True)
    assert uw.settings().enforce and uw.stale
    r = run(uw, qtbot)
    assert r.broken == 0 and r.through == 4 and r.inferred.sum() == 16
    assert "16 points inferred" in uw.check_info.text()
    uw.slider.setValue(25)
    assert not uw.inferred_marks.path().isEmpty()
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    fibres = w.state.results[-1]
    assert fibres.inferred.sum() == 16
    path = save_result(tmp_path / "f", fibres, vol.shape)
    back, _ = load_result(path, vol.shape)
    np.testing.assert_array_equal(back.inferred, fibres.inferred)


def test_reconstruct_binarized_image(setup, qtbot):
    from inspection.gui.results import LabelLayer

    w, uw, _ = setup
    run(uw, qtbot)
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    rw = w.reconstruct()  # created, not shown
    assert rw.source.count() == 1 and rw.diameter.value() == 9.0  # from the fibres
    assert rw.preview is not None and rw.preview.shape == (SIZE, SIZE)
    assert "Fibre fraction of this slice" in rw.preview_info.text()
    assert not rw.outline_item.pixmap().isNull()
    # four disks of diameter 9: about pi 4.5^2 = 64 pixels each
    assert 4 * 55 < (rw.preview > 0).sum() < 4 * 72
    results = []
    rw.resultReady.connect(results.append)
    rw.apply()
    qtbot.waitUntil(lambda: rw._thread is None and len(results) == 2, timeout=30000)
    classes, fibres = results
    assert isinstance(classes, LabelLayer) and classes.classes == ["Fibre", "Matrix"]
    assert classes.labels.shape == (N, SIZE, SIZE) and set(np.unique(classes.labels)) == {1, 2}
    assert isinstance(fibres, ObjectLayer) and fibres.count == 4
    assert fibres.params["reconstructed"] and "volume fraction" in fibres.summary
    # the reconstruction is not offered again as fibres to reconstruct
    assert rw.source.count() == 1


def test_generate_fe_mesh(setup, qtbot, tmp_path):
    pytest.importorskip("gmsh")
    from inspection.plugin.ud_fiber_track.mesh import FeMesh

    w, uw, _ = setup
    run(uw, qtbot)
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    mw = w.mesh()  # created, not shown
    assert mw.source.count() == 1 and mw.diameter.value() == 9.0
    assert mw.generate_button.isEnabled() and not mw.save_button.isEnabled()
    assert mw.order.currentData() == 1 and mw.optimize.isChecked()
    assert mw.target.value() == 0 and mw.curvature.value() == 16  # off: sizes as given
    mw.size.setValue(3.0)
    mw.optimize.setChecked(False)
    mw.generate()
    qtbot.waitUntil(lambda: mw._thread is None and mw.mesh is not None, timeout=60000)
    m = mw.mesh
    assert m.info["fibres"] == 4 and m.info["fibres_dropped"] == 0
    assert m.points[:, 2].min() == pytest.approx(0.0, abs=1e-9)  # spacing 1
    assert m.points[:, 2].max() == pytest.approx(float(N))
    assert "tetrahedra" in mw.mesh_info.text() and mw.save_button.isEnabled()
    assert m.info["size"] == 3.0 and m.info["fibre_size"] == 6.0  # twice the matrix's
    assert m.info["surface_size"] < 3.0  # finer at the fibres' surfaces
    assert not mw.fibre_item.path().isEmpty() and not mw.matrix_item.path().isEmpty()
    mw.order.setCurrentIndex(1)
    assert "Generate again" in mw.mesh_info.text()
    back = FeMesh.load(mw.save_mesh(str(tmp_path / "m.npz")))
    assert back.n_elements == m.n_elements
    assert mw.save_mesh(str(tmp_path / "m.vtu")).endswith(".vtu")


def test_fe_mesh_joins_the_results_and_is_edited(setup, qtbot, monkeypatch):
    pytest.importorskip("gmsh")
    from inspection.gui.results import MeshLayer

    w, uw, _ = setup
    monkeypatch.setattr(type(w), "_bring_up", staticmethod(lambda window: None))  # off screen
    run(uw, qtbot)
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    fibres = w.state.results[1]
    mw = w.mesh()
    mw.size.setValue(3.0)
    mw.fibre_size.setValue(4.5)
    mw.target.setValue(0)
    mw.optimize.setChecked(False)
    with qtbot.waitSignal(mw.resultReady, timeout=60000):
        mw.generate()
    qtbot.waitUntil(lambda: mw._thread is None)
    mesh = w.state.results[2]
    assert isinstance(mesh, MeshLayer) and mesh.mesh is mw.mesh
    assert mesh.params["tool"] == "mesh" and mesh.params["source_run"] == fibres.params["run"]
    assert mesh.params["size"] == 3.0 and mesh.params["optimize"] is False
    assert mesh.params["fibre_size"] == 4.5 and mesh.params["target_elements"] is None
    assert mesh.bounds == fibres.bounds and mesh.region == "box"
    # drawn: cut in the three 2D views and on the slices in 3D
    assert all(len(v._mesh_actors) == 1 for v in w.views2d)
    assert len(w.view3d._mesh_actors) == 3
    assert w.views2d[0]._mesh_actors[0].GetMapper().GetInput().GetNumberOfCells() > 0
    mesh.draw = "surface"
    w._draw_meshes()
    assert len(w.view3d._mesh_actors) == 1
    mesh.draw = "cutaway"
    w._draw_meshes()
    assert len(w.view3d._mesh_actors) == 1
    assert w.view3d._mesh_actors[0].GetMapper().GetInput().GetNumberOfCells() > 0
    mesh.shown = False
    w._draw_meshes()
    assert w.view3d._mesh_actors == [] and all(v._mesh_actors == [] for v in w.views2d)

    # Edit: the settings and the mesh come back; generating again replaces it in place
    mw.size.setValue(0.0)
    mw.fibre_size.setValue(0.0)
    mw.target.setValue(2_000_000)
    mw.optimize.setChecked(True)
    w.edit_result(mesh)
    assert mw.editing is mesh and mw.size.value() == 3.0 and not mw.optimize.isChecked()
    assert mw.fibre_size.value() == 4.5 and mw.target.value() == 0
    assert mw.mesh is mesh.mesh and mw.save_button.isEnabled()
    with qtbot.waitSignal(mw.resultReady, timeout=60000):
        mw.generate()
    qtbot.waitUntil(lambda: mw._thread is None)
    results = w.state.results
    assert len(results) == 3 and results[2] is not mesh
    assert results[2].params["run"] == mesh.params["run"] and results[2].draw == "cutaway"

    # the fibres made again: the mesh is out of date
    w.edit_result(fibres)
    run(uw, qtbot)
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    assert w.results_panel.list.topLevelItem(2).text(0).startswith("! FE mesh")


def test_volume_change_forgets_the_input(setup, qtbot):
    w, uw, vol = setup
    run(uw, qtbot)
    w.set_volume(vol[:10])
    assert uw.result is None and uw.source.count() == 0
    assert not uw.run_button.isEnabled()


def test_edit_a_tracking_run_and_its_otsu_input(setup, qtbot, monkeypatch):
    w, uw, _ = setup
    monkeypatch.setattr(type(w), "_bring_up", staticmethod(lambda window: None))  # off screen
    uw.max_gap.setValue(5)
    run(uw, qtbot)
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    otsu, fibres = w.state.results
    assert fibres.params["tool"] == "ud_fibres"
    assert fibres.params["source_run"] == otsu.params["run"]

    # the Otsu input made again in place: tracking keeps it as its input
    ow = w.otsu_window
    assert ow.edit(otsu) == "" and ow.min_distance.value() == 3
    with qtbot.waitSignal(ow.resultReady, timeout=30000):
        ow.apply()
    qtbot.waitUntil(lambda: ow._thread is None)
    assert w.state.results[0] is not otsu and len(w.state.results) == 2
    assert uw.layer is w.state.results[0]
    # the fibres were made from the old Otsu: out of date, red with "!"
    panel = w.results_panel
    item = panel.list.topLevelItem(1)
    assert item.text(0) == f"! {fibres.name}" and item.foreground(0).color().name() == "#c62828"
    assert not panel.list.topLevelItem(0).text(0).startswith("!")
    panel.list.setCurrentItem(item)
    assert "made again" in panel.stale_info.text() and panel.stale_info.isVisibleTo(panel)

    # Edit the fibres: their settings and inputs come back; Save replaces them
    uw.max_gap.setValue(1)
    uw.diameter.setValue(5.0)
    w.edit_result(fibres)
    assert uw.editing is fibres and uw.max_gap.value() == 5 and uw.diameter.value() == 9.0
    assert uw.source.currentData() is w.state.results[0] and uw.result is None
    run(uw, qtbot)
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    results = w.state.results
    assert len(results) == 2 and results[1].params["run"] == fibres.params["run"]
    assert results[1] is not fibres
    assert not panel.list.topLevelItem(1).text(0).startswith("!")  # made again: up to date


def test_busy_line_says_the_step_and_the_time(setup, monkeypatch):
    _, uw, _ = setup
    import inspection.gui.region_window as rw

    uw._thread, uw._slots = object(), (None, "Meshing")  # as while running
    uw._started = 100.0
    monkeypatch.setattr(rw.time, "monotonic", lambda: 100.0 + 75)
    uw._on_message("Meshing in 3D (gmsh)")
    assert uw.busy.text() == "Meshing: Meshing in 3D (gmsh) (1:15)"
    uw._thread = None
