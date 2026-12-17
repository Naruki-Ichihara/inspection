"""InSegt window: annotate, build, propagate, apply to a region (off screen)."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from PySide6.QtCore import Qt  # noqa: E402

from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.gui.results import LabelLayer, MapImage, ObjectLayer  # noqa: E402
from inspection.roi import Box  # noqa: E402


def disks(n=4, size=48, seed=0):
    """Bright disks (label 1) on a dark matrix (label 2), the same in every slice."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] + 0.5
    truth = np.full((size, size), 2, np.uint8)
    for cy, cx in rng.uniform(5, size - 5, (10, 2)):
        truth[(yy - cy) ** 2 + (xx - cx) ** 2 <= 16] = 1
    vol = np.where(truth == 1, 180, 60)[None] + rng.normal(0, 12, (n, size, size))
    return np.clip(vol, 0, 255).astype(np.uint8), truth


@pytest.fixture
def setup(qtbot):
    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    vol, truth = disks()
    w.set_volume(vol)
    s = w.state
    s.rois.append(Box("box", z=(0, 4), y=(4, 44), x=(2, 46)))
    s.roi_visible.append(True)
    s.roi_colors.append("#E69F00")
    w.roi_panel.sync()
    w.insegt()  # created, not shown: nothing appears on screen
    yield w, w.insegt_window, truth[4:44, 2:46]
    w.insegt_window.close()
    w.close()


def annotate(iw, truth, rows=slice(None, None, 5)):
    """Put the truth on every 5th row of the slice shown, as a stroke would."""
    _, annotation = iw._shown
    annotation[rows] = truth[rows]
    iw._stroke_finished()


def test_region_and_slices(setup):
    _, iw, truth = setup
    assert iw.region.count() == 1 and iw.roi.name == "box"
    assert iw.stack.shape == (4, 40, 44) and iw.mask.all()
    assert iw.slider.maximum() == 3
    assert "Slice z" in iw.slice_info.text()
    assert not iw.apply_button.isEnabled()  # no model, no annotation


def test_canvas_paints_inside_the_mask(setup):
    _, iw, _ = setup
    c = iw.canvas
    c.mask = np.zeros_like(iw.mask)
    c.mask[:, :20] = True
    c.annotation = np.zeros(iw.mask.shape, np.uint8)
    c.radius, c._painting, c._last = 2, 3, None
    c._stroke_to(10.0, 5.0)
    c._stroke_to(10.0, 30.0)  # a line across the mask edge
    painted = c.annotation == 3
    assert painted[10, 5:20].all() and not painted[:, 20:].any()


def test_typed_brush_radius_applies_without_enter(setup):
    from PySide6.QtTest import QTest

    _, iw, _ = setup
    iw.brush.selectAll()
    QTest.keyClicks(iw.brush, "8")  # no Enter, no focus change
    assert iw.canvas.radius == 8


def classes_only(iw):
    """No class ticked Fibre: Apply gives the classes alone (no cross-sections)."""
    iw.classes[0][2] = False
    iw._sync_classes()


def test_build_propagate_apply(setup, qtbot):
    w, iw, truth = setup
    classes_only(iw)
    annotate(iw, truth)
    assert list(iw.annotations) == [iw.slider.value()]
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    assert "Ready" in iw.model_info.text()
    seg = iw.canvas.segmentation
    assert seg is not None and np.mean(seg == truth) > 0.9

    # another slice, not annotated, is segmented from the dictionary
    iw.slider.setValue(0)
    assert np.mean(iw.canvas.segmentation == truth) > 0.9

    assert iw.apply_button.isEnabled()
    with qtbot.waitSignal(iw.resultReady, timeout=30000):
        iw.apply()
    qtbot.waitUntil(lambda: iw._thread is None)
    layer = w.state.results[-1]
    assert isinstance(layer, LabelLayer)
    assert layer.name == "InSegt · box" and layer.classes == ["Fibre", "Matrix"]
    assert layer.labels.shape == (4, 40, 44)
    assert np.mean(layer.labels == truth[None]) > 0.9
    assert layer.params["annotated"] == [2]
    assert set(layer.stats) == {"Fibre", "Matrix"}
    assert MapImage(layer, w.state.spacing).image.GetDimensions() == (44, 40, 4)
    # the Results panel shows it; the histograms ignore it
    assert w.results_panel.list.topLevelItemCount() == 1
    assert w.results_panel.table.rowCount() == 2
    assert w.data().list.topLevelItemCount() == 0


def test_classes_add_and_delete(setup, qtbot, monkeypatch):
    _, iw, truth = setup
    annotate(iw, truth)
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    iw.add_class()
    assert [n for n, *_ in iw.classes] == ["Fibre", "Matrix", "Class 3"]
    assert iw.segmenter.n_classes == 4 and iw.canvas.label == 3  # and the hidden centres
    # delete "Fibre" (unused class would not ask; this one is used: answer yes)
    from PySide6.QtWidgets import QMessageBox

    iw.class_list.setCurrentItem(iw.class_list.topLevelItem(0))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    iw.delete_class()
    assert [n for n, *_ in iw.classes] == ["Matrix", "Class 3"]
    a = iw.annotations[iw.slider.value()]
    assert set(np.unique(a)) <= {0, 1}  # Matrix (was 2) is now 1, Fibre strokes erased
    assert iw.segmenter.n_classes == 3


def test_rename_keeps_annotations_and_edit_drops_them(setup):
    w, iw, truth = setup
    annotate(iw, truth)
    s = w.state
    s.rois[0] = replace(s.rois[0], name="renamed")
    w.roi_panel.roisChanged.emit()
    assert iw.roi.name == "renamed" and iw.annotations
    s.rois[0] = replace(s.rois[0], x=(2, 40))
    w.roi_panel.roisChanged.emit()
    assert not iw.annotations and iw.stack.shape == (4, 40, 38)


def test_new_volume_resets(setup):
    w, iw, truth = setup
    annotate(iw, truth)
    vol, _ = disks(seed=1)
    w.set_volume(vol)
    assert not iw.annotations and iw.segmenter is None


def test_strokes_are_translucent(setup):
    _, iw, truth = setup
    annotate(iw, truth)
    iw.canvas._draw_annotation()  # a real stroke redraws as it paints
    alpha = iw.canvas.ann_item.pixmap().toImage().pixelColor(0, 0).alpha()
    assert alpha == round(255 * 0.5)  # default: the image shows through the strokes
    iw.stroke_opacity.setValue(100)
    assert iw.canvas.ann_item.pixmap().toImage().pixelColor(0, 0).alpha() == 255


def test_plane_resets_the_work_and_slices_across(setup, qtbot):
    w, iw, truth = setup
    annotate(iw, truth)
    iw.plane.setCurrentIndex(1)  # slices normal to y: (y, z, x)
    assert not iw.annotations and iw.segmenter is None
    assert iw.axis == 1 and iw.stack.shape == (40, 4, 44)
    _, annotation = iw._shown
    annotation[:, ::4] = 1
    annotation[:, 2::4] = 2
    iw._stroke_finished()
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    with qtbot.waitSignal(iw.resultReady, timeout=30000):
        iw.apply()
    qtbot.waitUntil(lambda: iw._thread is None)
    layer = w.state.results[-1]
    assert layer.labels.shape == (4, 40, 44) and layer.params["axis"] == "y"


def test_track_fibres_from_insegt_classes(setup, qtbot):
    w, iw, truth = setup
    annotate(iw, truth)
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    with qtbot.waitSignal(iw.resultReady, timeout=30000):
        iw.apply()
    qtbot.waitUntil(lambda: iw._thread is None)
    uw = w.ud_fibres()
    assert uw.fibre_class.isEnabled()
    assert uw.fibre_class.currentText() == "Fibre"  # picked by name
    assert uw.objects is not None and uw.objects.max() > 0  # split by watershed
    uw.diameter.setValue(6.0)
    uw.apply()
    qtbot.waitUntil(lambda: uw._thread is None and uw.result is not None, timeout=30000)
    with qtbot.waitSignal(uw.resultReady, timeout=30000):
        uw.save()
    fibres = w.state.results[-1]
    assert fibres.params["tracked"] and fibres.labels.shape == (4, 40, 44)
    assert (fibres.labels > 0).sum() > 0 and uw.result.count > 0


def test_fibre_diameter_sets_the_scales(setup):
    _, iw, _ = setup
    iw.diameter.setValue(10.0)
    assert iw.sigmas.text() == "1, 2, 3"
    assert iw.patch.value() == 9 and iw.split_distance.value() == 5
    assert iw.canvas.fibre_radius == 5.0  # a click paints a disk of the diameter
    assert iw.settings().sigmas == (1.0, 2.0, 3.0)


def click(qtbot, canvas, row, col, button=Qt.MouseButton.LeftButton):
    from PySide6.QtCore import QPoint

    pos = canvas.mapFromScene(col, row)
    qtbot.mouseClick(canvas.viewport(), button, pos=QPoint(pos))


def test_a_click_with_a_fibre_class_marks_a_fibre(setup, qtbot):
    _, iw, _ = setup
    iw.canvas.resize(400, 400)
    iw.canvas.fitInView(iw.canvas.grey_item)
    iw.diameter.setValue(8.0)
    assert iw.fibre_labels() == [1]  # Fibre is ticked, Matrix is not
    assert "Click marks a fibre" in iw.tool.text()
    click(qtbot, iw.canvas, 20.5, 10.5)
    click(qtbot, iw.canvas, 30.5, 30.5)
    k, annotation = iw._shown
    pts = iw.centre_points[k]
    assert len(pts) == 2 and abs(pts[0][0] - 20.5) < 1 and abs(pts[0][1] - 10.5) < 1
    assert annotation[20, 10] == 1 and annotation[20, 13] == 1  # a disk of radius 4
    assert annotation[20, 16] == 0 and (annotation == 1).sum() <= 2 * 64
    assert not iw.canvas.centre_item.path().isEmpty()  # drawn as crosses
    assert iw.annotated() == [k]
    # learnt as a hidden centre class, a small disk inside the fibre
    labels = iw.training_labels(k)
    hidden = iw.centre_label
    assert hidden == 3 and labels[20, 10] == hidden and labels[20, 13] == 1
    assert (labels == hidden).sum() <= 2 * 13
    # a right click on a fibre removes it, centre and disk
    click(qtbot, iw.canvas, 31.0, 32.0, Qt.MouseButton.RightButton)
    assert len(pts) == 1 and annotation[30, 30] == 0
    # erasing a centre forgets it
    annotation[20, 10] = 2
    iw._stroke_finished()
    assert pts == []
    # a click with Matrix is one dab of the brush, no fibre
    iw.class_list.setCurrentItem(iw.class_list.topLevelItem(1))
    assert "Click" not in iw.tool.text()
    click(qtbot, iw.canvas, 5.5, 5.5)
    assert annotation[5, 5] == 2 and pts == []
    # unticking Fibre: a click paints a dab, the marked fibres are forgotten
    click_class = iw.class_list.topLevelItem(0)
    iw.class_list.setCurrentItem(click_class)
    click(qtbot, iw.canvas, 30.5, 30.5)
    assert len(pts) == 1
    click_class.setCheckState(2, Qt.CheckState.Unchecked)
    assert iw.fibre_labels() == [] and pts == [] and not iw.split_box.isEnabled()


def test_a_drag_paints_with_the_brush(setup, qtbot):
    _, iw, _ = setup
    iw.canvas.resize(400, 400)
    iw.canvas.fitInView(iw.canvas.grey_item)
    c = iw.canvas
    a, b = c.mapFromScene(5.5, 10.5), c.mapFromScene(30.5, 10.5)
    qtbot.mousePress(c.viewport(), Qt.MouseButton.LeftButton, pos=a)
    for t in np.linspace(0, 1, 6)[1:]:
        qtbot.mouseMove(c.viewport(), pos=a + (b - a) * t)
    qtbot.mouseRelease(c.viewport(), Qt.MouseButton.LeftButton, pos=b)
    k, annotation = iw._shown
    assert annotation[10, 5:30].all() and iw.centre_points[k] == []  # a stroke, no fibre


def test_marked_fibres_split_into_cross_sections(setup, qtbot):
    from scipy import ndimage

    w, iw, truth = setup
    assert iw.split_box.isEnabled()
    # annotate: the disks and the matrix on every 5th row, a fibre marked per blob
    k, annotation = iw._shown
    disks, n = ndimage.label(truth == 1)
    annotation[truth == 1] = 1
    annotation[::5][truth[::5] == 2] = 2
    deepest = ndimage.maximum_position(  # a click inside each blob
        ndimage.distance_transform_edt(disks > 0), disks, range(1, n + 1)
    )
    iw.centre_points[k][:] = [(cy + 0.5, cx + 0.5) for cy, cx in deepest]
    iw._stroke_finished()
    assert len(iw.centre_points[k]) == n
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    assert iw.segmenter.n_classes == 3
    assert iw.canvas.segmentation.max() <= 2  # the hidden centres are shown as Fibre
    iw.preview_objects.setChecked(True)
    assert not iw.canvas.objects_item.pixmap().isNull()
    assert iw.canvas.seg_item.pixmap().isNull()  # the classes give way to the split
    results = []
    iw.resultReady.connect(results.append)
    iw.apply()
    qtbot.waitUntil(lambda: iw._thread is None and len(results) == 2, timeout=30000)
    classes, objects = results
    assert isinstance(classes, LabelLayer) and isinstance(objects, ObjectLayer)
    assert classes.classes == ["Fibre", "Matrix"] and classes.labels.max() <= 2
    assert objects.name == "InSegt cross-sections · box"
    assert objects.params["fibre_classes"] == ["Fibre"] and objects.params["fibres_marked"] == n
    per_slice = objects.count / objects.labels.shape[0]
    # 10 disks, some overlapping (n connected blobs): split into about one per disk
    assert n < per_slice <= 12
    uw = w.ud_fibres()  # UD fibre tracking takes the cross-sections like Otsu's objects
    names = [uw.source.itemText(i) for i in range(uw.source.count())]
    assert "InSegt cross-sections · box" in names


def two_regions(w):
    """A second box beside the first, of another size."""
    s = w.state
    s.rois.append(Box("other", z=(0, 4), y=(2, 30), x=(6, 40)))
    s.roi_visible.append(True)
    s.roi_colors.append("#56B4E9")
    w.roi_panel.sync()
    w.roi_panel.roisChanged.emit()


def test_annotations_of_one_region_teach_another(setup, qtbot):
    w, iw, truth = setup
    classes_only(iw)
    _, full = disks()
    two_regions(w)
    annotate(iw, truth)  # in "box" only
    k = iw.slider.value()
    iw.region.setCurrentIndex(1)  # "other": nothing drawn here
    assert iw.roi.name == "other" and not iw.annotations
    assert set(iw.library) == {("box", 0)} and iw.forget_button.isEnabled()
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    assert iw.segmenter.n_examples == 1 and "annotated in box" in iw.model_info.text()
    other = full[2:30, 6:40]
    assert np.mean(iw.canvas.segmentation == other) > 0.9  # learnt from "box" alone
    assert iw.apply_button.isEnabled()
    with qtbot.waitSignal(iw.resultReady, timeout=30000):
        iw.apply()
    qtbot.waitUntil(lambda: iw._thread is None)
    layer = w.state.results[-1]
    assert layer.region == "other" and np.mean(layer.labels == other[None]) > 0.9
    assert layer.params["learnt_from_regions"] == ["box"] and layer.params["borrowed_slices"] == 1
    assert "borrowed_grey" in layer.inputs and layer.inputs["borrowed_regions"][0] == "box"

    # back in "box": its strokes are there to edit, and "other" has none to lend
    iw.region.setCurrentIndex(0)
    assert list(iw.annotations) == [k] and iw.library == {}
    # unticked, or forgotten: only the region's own annotations count
    iw.region.setCurrentIndex(1)
    iw.borrow.setChecked(False)
    assert not iw.borrowed() and not iw.apply_button.isEnabled()
    iw.borrow.setChecked(True)
    iw.forget_other_regions()
    assert iw.library == {} and not iw.forget_button.isEnabled()


def test_a_run_learnt_from_other_regions_is_edited_with_them(setup, qtbot):
    w, iw, truth = setup
    two_regions(w)
    annotate(iw, truth)
    iw.region.setCurrentIndex(1)
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    with qtbot.waitSignal(iw.resultReady, timeout=30000):
        iw.apply()
    qtbot.waitUntil(lambda: iw._thread is None)
    layer = w.state.results[-1]
    iw.forget_other_regions()
    note = iw._restore_run(layer)
    assert note == "" and iw.roi.name == "other"
    assert set(iw.library) == {("box", 0)}
    (item,) = iw.library[("box", 0)].values()
    assert item.grey.shape == (40, 44) and (item.annotation > 0).any()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    assert iw.segmenter.n_examples == 1


def test_deleting_a_class_reaches_the_other_regions(setup, qtbot, monkeypatch):
    w, iw, truth = setup
    two_regions(w)
    annotate(iw, truth)
    iw.region.setCurrentIndex(1)
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    iw.class_list.setCurrentItem(iw.class_list.topLevelItem(0))  # Fibre
    iw.delete_class()
    (item,) = iw.library[("box", 0)].values()
    assert set(np.unique(item.annotation)) <= {0, 1}  # Matrix (was 2) is now 1


def test_apply_overwrites_the_result_of_the_region_and_plane(setup, qtbot):
    w, iw, truth = setup
    classes_only(iw)
    two_regions(w)
    annotate(iw, truth)
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)

    def apply():
        with qtbot.waitSignal(iw.resultReady, timeout=30000):
            iw.apply()
        qtbot.waitUntil(lambda: iw._thread is None)
        return w.state.results[-1] if len(w.state.results) else None

    first = apply()
    second = apply()  # again on "box": in its place, not beside it
    assert w.state.results == [second] and second.params["run"] == first.params["run"]
    # another region: a result of its own, then overwritten in turn
    iw.region.setCurrentIndex(1)
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    other = apply()
    assert [r.region for r in w.state.results] == ["box", "other"]
    assert apply().params["run"] == other.params["run"] and len(w.state.results) == 2
    # Edit brings "box" back with no editing mode; applying overwrites "box"'s result
    w.edit_result(w.state.results[0])
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    assert iw.roi.name == "box" and iw.editing is None and not iw.edit_bar.isVisibleTo(iw)
    with qtbot.waitSignal(iw.resultReady, timeout=30000):
        iw.apply()
    qtbot.waitUntil(lambda: iw._thread is None)
    assert [r.region for r in w.state.results] == ["box", "other"]
    assert w.state.results[0].params["run"] == first.params["run"]


def test_cross_sections_without_marked_fibres(setup, qtbot):
    """The cross-sections come from the fibre probability's peaks: no centres needed."""
    w, iw, truth = setup
    annotate(iw, truth)
    assert not any(iw.centre_points.values())
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    iw.preview_objects.setChecked(True)
    assert not iw.canvas.objects_item.pixmap().isNull()
    results = []
    iw.resultReady.connect(results.append)
    iw.apply()
    qtbot.waitUntil(lambda: iw._thread is None and len(results) == 2, timeout=30000)
    _, objects = results
    assert isinstance(objects, ObjectLayer) and objects.params["fibres_marked"] == 0
    assert objects.params["peak_threshold"] == 0.5 and objects.params["body_threshold"] == 0.4
    assert objects.count > 0
    # the cross-sections lie on the fibres (their rims may reach just beyond)
    on = objects.labels > 0
    assert np.mean(np.broadcast_to(truth, on.shape)[on] == 1) > 0.8
