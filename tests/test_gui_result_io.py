"""Results and regions to and from files."""

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.gui.result_io import load_result, save_result  # noqa: E402
from inspection.gui.results import LabelLayer, ObjectLayer, ResultLayer  # noqa: E402
from inspection.orientation import OrientationMaps  # noqa: E402
from inspection.roi import Box, Cylinder  # noqa: E402

SHAPE = (4, 6, 8)
BOUNDS = (slice(1, 3), slice(2, 5), slice(1, 4))
ROI = Box("box", z=(1, 3), y=(2, 5), x=(1, 4))


def orientation():
    theta = np.full((2, 3, 3), np.nan, np.float32)
    theta[:, 1, 1] = 12.5
    maps = OrientationMaps(
        BOUNDS, {"theta": theta, "phi": theta * 2}, np.isfinite(theta),
        np.array([1.0, 0, 0]), None, 1.5,
    )  # fmt: skip
    layer = ResultLayer("o", "box", {"sigma": 1.5, "mode": "nearest", "reference": "mean"}, maps)
    layer.output, layer.opacity = "phi", 0.4
    layer.ranges["phi"] = (-10.0, 30.0)
    layer.colormaps["phi"] = "magma"
    return layer


def classes():
    labels = np.random.default_rng(0).integers(0, 3, (2, 3, 3)).astype(np.uint8)
    params = {
        "axis": "z", "annotated": [1], "sigmas": [1.0, 2.0], "branching": 5, "layers": 4,
        "patch_size": 9, "training_samples": 30000, "classes": ["Fibre", "Matrix"],
    }  # fmt: skip
    return LabelLayer("c", "box", params, BOUNDS, labels, ["Fibre", "Matrix"],
                      ["#E69F00", "#56B4E9"], color="#123456")  # fmt: skip


def objects():
    labels = np.zeros((2, 3, 3), np.int32)
    labels[:, 1, 1] = 1
    labels[1, 0, 0] = 2
    points = np.array([[1.5, 3.5, 2.5], [2.5, 3.5, 2.5], [2.5, 2.5, 1.5]])
    return ObjectLayer(
        "f", "box", {"axis": "z", "tracked": True, "max_shift": 3.0}, BOUNDS, labels,
        summary="tracked", stats={"length (slices)": {"count": 2, "mean": 1.5}},
        lines=(points, np.array([0, 2, 3])), draw="lines",
    )  # fmt: skip


@pytest.mark.parametrize("make", [orientation, classes, objects])
def test_round_trip(tmp_path, make):
    layer = make()
    path = save_result(tmp_path / "r", layer, SHAPE, ROI)
    assert path.suffix == ".npz"
    back, roi = load_result(path, SHAPE)
    assert type(back) is type(layer) and roi == ROI
    assert (back.name, back.region, back.color, back.opacity) == (
        layer.name, layer.region, layer.color, layer.opacity,
    )  # fmt: skip
    assert back.params == layer.params
    if isinstance(layer, ResultLayer):
        assert back.maps.bounds == BOUNDS and back.maps.sigma == 1.5
        for name in ("theta", "phi"):
            np.testing.assert_array_equal(back.maps.maps[name], layer.maps.maps[name])
        assert back.output == "phi" and back.range == (-10.0, 30.0) and back.colormap == "magma"
        assert back.stats["theta"]["mean"] == pytest.approx(12.5)
    else:
        assert back.bounds == BOUNDS
        np.testing.assert_array_equal(back.labels, layer.labels)
        assert back.labels.dtype == layer.labels.dtype
    if isinstance(layer, LabelLayer):
        assert back.classes == layer.classes and back.colors == layer.colors
    if isinstance(layer, ObjectLayer):
        assert back.draw == "lines" and back.summary == "tracked"
        np.testing.assert_array_equal(back.lines[0], layer.lines[0])
        np.testing.assert_array_equal(back.lines[1], layer.lines[1])
        assert back.stats["length (slices)"]["mean"] == 1.5
        assert back.count == 2


def test_other_volume_is_refused(tmp_path):
    path = save_result(tmp_path / "r.npz", classes(), SHAPE)
    with pytest.raises(ValueError, match="volume"):
        load_result(path, (4, 6, 9))
    back, roi = load_result(path)  # no check without a shape; no region stored
    assert roi is None
    np.save(tmp_path / "x.npy", np.zeros(3))
    with pytest.raises(ValueError):
        np.savez(tmp_path / "plain.npz", a=np.zeros(2))
        load_result(tmp_path / "plain.npz")


@pytest.fixture
def window(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    w.set_volume(np.zeros(SHAPE, np.uint8))
    yield w
    w.close()


def test_window_round_trip_restores_the_region(window, tmp_path):
    w = window
    w.state.rois.append(ROI)
    w.state.roi_visible.append(True)
    w.state.roi_colors.append("#E69F00")
    w.add_result(classes())
    w.results_panel.sync(select=0)
    w.export_result(str(tmp_path / "seg.npz"))
    w.export_regions(str(tmp_path / "regions.json"))
    # a fresh session: same volume, no region, no result
    w.state.clear_results()
    w.state.clear_rois()
    w.roi_panel.sync()
    w.import_results([str(tmp_path / "seg.npz")])
    assert len(w.state.results) == 1 and w.state.rois == [ROI]
    assert w.state.results[0].region == "box"
    # importing again reuses the region; regions with a taken name are renamed
    w.import_results([str(tmp_path / "seg.npz")])
    assert len(w.state.rois) == 1 and len(w.state.results) == 2
    w.state.rois[0] = Cylinder("box", axis=0, range=(0, 4), center=(3, 4), radius=2)
    w.import_regions(str(tmp_path / "regions.json"))
    assert [r.name for r in w.state.rois] == ["box", "box (2)"]


def test_window_refuses_another_volume(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: messages.append(a[2]))
    save_result(tmp_path / "r.npz", classes(), (5, 6, 8), ROI)
    window.import_results([str(tmp_path / "r.npz")])
    assert window.state.results == [] and "volume" in messages[0]
