"""Export of slices as TIFF, with the results shown drawn over them."""

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")
tifffile = pytest.importorskip("tifffile")

from inspection.gui.export import ExportDialog, export_slices, render_slice  # noqa: E402
from inspection.gui.results import OBJECT_COLORS, LabelLayer, ObjectLayer, ResultLayer  # noqa: E402
from inspection.gui.state import ViewerState  # noqa: E402
from inspection.orientation import OrientationMaps  # noqa: E402
from inspection.roi import Box  # noqa: E402


def rgb(color):
    q = color.lstrip("#")
    return [int(q[i : i + 2], 16) for i in (0, 2, 4)]


@pytest.fixture
def state():
    s = ViewerState()
    vol = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
    s.set_volume(vol)
    s.set_window(0.0, float(vol.max()))
    return s


def grey(state, values):
    lo, hi = state.window
    return np.clip((values - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def test_grey_only(state):
    img = render_slice(state, 0, 2, overlays=False)
    assert img.shape == (6, 8, 3) and img.dtype == np.uint8
    g = grey(state, state.volume[2].astype(np.float32))
    assert np.abs(img[..., 0].astype(int) - g).max() <= 1
    assert (img[..., 0] == img[..., 1]).all()
    # planes: normal to y gives (z, x), normal to x gives (z, y)
    assert render_slice(state, 1, 3).shape == (4, 8, 3)
    assert render_slice(state, 2, 3).shape == (4, 6, 3)


def test_objects_classes_and_maps(state):
    b = (slice(1, 3), slice(2, 5), slice(1, 4))
    objects = np.zeros((2, 3, 3), np.int32)
    objects[:, 1, 1] = 7
    state.results.append(ObjectLayer("o", "r", {}, b, objects, opacity=1.0))
    img = render_slice(state, 0, 1)
    assert img[3, 2].tolist() == rgb(OBJECT_COLORS[6])  # object 7, at (y 3, x 2)
    plain = render_slice(state, 0, 1, overlays=False)
    np.testing.assert_array_equal(img[0], plain[0])  # outside the object: grey
    np.testing.assert_array_equal(
        render_slice(state, 0, 0), render_slice(state, 0, 0, overlays=False)
    )

    classes = np.ones((2, 3, 3), np.uint8)
    state.results.append(LabelLayer("l", "r", {}, b, classes, ["a"], ["#ff0000"], opacity=0.5))
    img = render_slice(state, 0, 1)
    # half red over the object colour where both are, half red over grey elsewhere
    expect = (np.array(rgb(OBJECT_COLORS[6])) * 0.5 + np.array([255, 0, 0]) * 0.5 + 0.5).astype(int)
    assert img[3, 2].tolist() == expect.tolist()

    theta = np.full((2, 3, 3), np.nan, np.float32)
    theta[:, 0, 0] = 45.0
    maps = OrientationMaps(b, {"theta": theta}, theta > 0, np.array([1.0, 0, 0]), None, 1.0)
    layer = ResultLayer("m", "r", {}, maps)
    layer.ranges["theta"] = (0.0, 90.0)
    state.results[:] = [layer]
    img = render_slice(state, 0, 1)
    import matplotlib

    mid = (np.array(matplotlib.colormaps["viridis"](0.5)[:3]) * 255 + 0.5).astype(int)
    assert img[2, 1].tolist() == mid.tolist()  # theta 45 of 0-90, at (y 2, x 1)
    np.testing.assert_array_equal(img[3:, :], render_slice(state, 0, 1, overlays=False)[3:, :])


def test_lines_and_hidden_layers_are_not_drawn(state):
    b = tuple(slice(0, n) for n in state.shape)
    objects = np.ones(state.shape, np.int32)
    layer = ObjectLayer("f", "r", {}, b, objects, opacity=1.0, draw="lines")
    state.results.append(layer)
    plain = render_slice(state, 0, 1, overlays=False)
    np.testing.assert_array_equal(render_slice(state, 0, 1), plain)
    layer.draw, layer.shown = "voxels", False
    np.testing.assert_array_equal(render_slice(state, 0, 1), plain)


def test_crop(state):
    crop = Box("b", z=(0, 4), y=(1, 4), x=(2, 7)).bounds(state.shape)
    img = render_slice(state, 0, 2, crop=crop, overlays=False)
    np.testing.assert_array_equal(img, render_slice(state, 0, 2, overlays=False)[1:4, 2:7])


def test_export_files_grey_without_overlays(state, tmp_path):
    (f,) = export_slices(state, 0, [2], tmp_path / "g")
    img = tifffile.imread(f)  # nothing drawn: one grey channel
    assert img.shape == (6, 8)
    np.testing.assert_array_equal(img, render_slice(state, 0, 2)[..., 0])
    (one,) = export_slices(state, 2, range(8), tmp_path / "g.tif", multipage=True)
    assert tifffile.imread(one).shape == (8, 4, 6)
    labels = np.ones((4, 6, 8), np.int32)
    b = (slice(0, 4), slice(0, 6), slice(0, 8))
    state.results.append(ObjectLayer("o", "r", {}, b, labels, draw="voxels"))
    state.results[0].shown = False  # hidden: still grey
    assert tifffile.imread(export_slices(state, 0, [2], tmp_path / "h")[0]).ndim == 2
    (f,) = export_slices(state, 0, [2], tmp_path / "k", overlays=False)
    assert tifffile.imread(f).ndim == 2


def test_export_files(state, tmp_path):
    b = (slice(0, 4), slice(0, 6), slice(0, 8))
    state.results.append(ObjectLayer("o", "r", {}, b, np.ones((4, 6, 8), np.int32)))
    calls = []
    files = export_slices(state, 0, [1, 2], tmp_path / "s", progress=lambda d, t: calls.append(d))
    assert [f.name for f in files] == ["s_0001.tif", "s_0002.tif"] and calls == [1, 2]
    np.testing.assert_array_equal(tifffile.imread(files[1]), render_slice(state, 0, 2))
    (one,) = export_slices(state, 2, range(8), tmp_path / "stack.tif", multipage=True)
    pages = tifffile.imread(one)
    assert pages.shape == (8, 4, 6, 3)
    np.testing.assert_array_equal(pages[5], render_slice(state, 2, 5))


def test_dialog_ranges(qtbot, state):
    state.rois.append(Box("b", z=(1, 3), y=(0, 6), x=(2, 7)))
    d = ExportDialog(state)
    qtbot.addWidget(d)
    assert d.indices() == [state.slices[0]]
    d.all.setChecked(True)
    assert d.indices() == [0, 1, 2, 3]
    d.region.setCurrentIndex(1)  # the region: z 1 ... 2
    assert d.indices() == [1, 2] and d.crop()[2] == slice(2, 7)
    d.plane.setCurrentIndex(2)  # normal to x: the region's x 2 ... 6
    assert d.indices() == [2, 3, 4, 5, 6]
    d.some.setChecked(True)
    d.first.setValue(3)
    d.last.setValue(4)
    assert d.indices() == [3, 4]
    assert "2 slices of 6 × 2 pixels" in d.info.text()
