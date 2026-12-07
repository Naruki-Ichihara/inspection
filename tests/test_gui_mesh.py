"""FE mesh results: to a file and back, a mesh saved on its own imported, what is drawn
(off screen)."""

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")
pytest.importorskip("gmsh")

from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.gui.mesh_overlay import MeshOverlay  # noqa: E402
from inspection.gui.result_io import load_result, save_result  # noqa: E402
from inspection.gui.results import MeshLayer  # noqa: E402
from inspection.plugin.ud_fiber_track.mesh import fibre_mesh  # noqa: E402
from inspection.roi import Box  # noqa: E402

N, H, W = 30, 36, 36
SPACING = (2.0, 0.5, 0.5)
ORIGIN = (10, 0, 0)
SHAPE = (50, H, W)


@pytest.fixture(scope="module")
def mesh():
    k = np.arange(N) + 0.5  # a 3 x 3 grid of fibres along z, 12 px apart
    c = np.vstack([np.column_stack([k, np.full(N, 6.0 + 12 * i), np.full(N, 6.0 + 12 * j)])
                   for i in range(3) for j in range(3)])  # fmt: skip
    o = np.arange(0, len(c) + 1, N)
    return fibre_mesh(c, o, (N, H, W), 8.0, size=3.0, optimize=False,
                      spacing=SPACING, origin=ORIGIN)  # fmt: skip


@pytest.fixture
def window(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    vol = np.random.default_rng(0).normal(100, 10, SHAPE).astype(np.uint8)
    w.set_volume(vol, SPACING)
    yield w
    w.close()


def layer(mesh, **kw):
    bounds = (slice(10, 10 + N), slice(0, H), slice(0, W))
    return MeshLayer(name="FE mesh · box", region="box", params={"tool": "mesh", "run": "r"},
                     bounds=bounds, mesh=mesh, summary="s", **kw)  # fmt: skip


def test_mesh_result_to_a_file_and_back(mesh, tmp_path):
    a = layer(mesh, draw="whole", opacity=0.3)
    path = save_result(tmp_path / "mesh", a, SHAPE)
    b, roi = load_result(path, SHAPE)
    assert isinstance(b, MeshLayer) and roi is None
    assert (b.name, b.region, b.bounds, b.draw, b.opacity) == (
        a.name, a.region, a.bounds, "whole", 0.3)  # fmt: skip
    np.testing.assert_array_equal(b.mesh.cells, mesh.cells)
    np.testing.assert_array_equal(b.mesh.points, mesh.points)
    assert b.mesh.info["elements"] == mesh.info["elements"] and b.mesh.ele_type == "TET4"
    assert b.params == {"tool": "mesh", "run": "r"}


def test_a_mesh_saved_on_its_own_is_imported(mesh, window, tmp_path):
    w = window
    path = mesh.save(tmp_path / "alone")
    w.import_results([str(path)])
    (got,) = w.state.results
    assert isinstance(got, MeshLayer) and got.bounds == (slice(10, 40), slice(0, H), slice(0, W))
    assert got.params["diameter"] == 8.0 and got.params["optimize"] is False
    # placed in a region of its box, made for it
    assert [r.name for r in w.state.rois] == ["Mesh"] and got.region == "Mesh"
    assert w.state.rois[0].bounds(SHAPE) == got.bounds
    # a region of that box already there is used
    w.state.results.clear()
    w.state.clear_rois()
    w.state.rois.append(Box("box", z=(10, 40), y=(0, H), x=(0, W)))
    w.state.roi_visible.append(True)
    w.state.roi_colors.append("#E69F00")
    w.import_results([str(path)])
    assert [r.name for r in w.state.rois] == ["box"] and w.state.results[0].region == "box"


def test_a_mesh_of_another_voxel_size_is_refused(mesh, window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    w = window
    w.set_volume(np.zeros(SHAPE, np.uint8), (1.0, 1.0, 1.0))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    w.import_results([str(mesh.save(tmp_path / "alone"))])
    assert w.state.results == [] and "voxels of 0.5 × 0.5 × 2" in warnings[0]


def test_overlay_cuts_whole_elements_and_surface(mesh):
    o = MeshOverlay(mesh)
    z = (25 + 0.5) * SPACING[0]  # slice 25, inside the mesh
    polys, material = mesh.section(z)
    cut = o.cut(2, z)
    assert cut.GetNumberOfCells() == len(polys)
    pts = np.array([cut.GetPoint(i) for i in range(cut.GetNumberOfPoints())])
    assert np.allclose(pts[:, 2], z)  # in the slice's plane
    # cut across x as well (any axis), the same as cutting all elements
    near = o.reaching(0, 9.25)
    a, ma = mesh.section(9.25, axis=0, among=near)
    b, mb = mesh.section(9.25, axis=0)
    np.testing.assert_allclose(a, b)
    np.testing.assert_array_equal(ma, mb)
    # whole: the outer faces of the elements across the plane, not cut
    whole = o.whole(2, z)
    wp = np.array([whole.GetPoint(i) for i in range(whole.GetNumberOfPoints())])
    assert wp[:, 2].min() < z < wp[:, 2].max()
    assert np.isin(wp, mesh.points).all(axis=1).all()  # mesh nodes only
    # the outer surface: the six sides of the box
    surface = o.surface()
    sp = np.array([surface.GetPoint(i) for i in range(surface.GetNumberOfPoints())])
    lo, hi = mesh.points.min(axis=0), mesh.points.max(axis=0)
    assert (np.isclose(sp, lo) | np.isclose(sp, hi)).any(axis=1).all()
    # outside the mesh: nothing
    assert o.cut(2, 0.5).GetNumberOfCells() == 0
