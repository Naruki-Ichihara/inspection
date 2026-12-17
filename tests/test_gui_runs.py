"""Results → Edit: a run taken back into its tool and made again in place (off screen)."""

import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from scipy import ndimage  # noqa: E402

from inspection.gui.main_window import MainWindow  # noqa: E402
from inspection.gui.orientation_dialog import OrientationDialog  # noqa: E402
from inspection.gui.result_io import load_result, save_result  # noqa: E402
from inspection.gui.results import LabelLayer, ObjectLayer  # noqa: E402
from inspection.gui.runs import outdated, place, tool_of  # noqa: E402
from inspection.roi import Box  # noqa: E402


def objects(name, run=None, part=0, parts=1, value=1):
    labels = np.full((2, 4, 4), value, np.int32)
    params = {} if run is None else {"run": run, "part": part, "parts": parts}
    return ObjectLayer(name=name, region="box", params=params, bounds=(slice(0, 2),) * 3,
                       labels=labels)  # fmt: skip


def test_place_replaces_the_parts_of_a_run_in_place():
    a, b, c = objects("a"), objects("b", "r", 0, 2), objects("c", "r", 1, 2)
    d = objects("d")
    results = [a, b, c, d]
    b.opacity, b.shown = 0.2, False
    new_b = objects("b2", "r", 0, 2, value=2)
    assert place(results, new_b) == 1
    assert results[1] is new_b and new_b.opacity == 0.2 and not new_b.shown  # display kept
    # made again with one part only: the second part goes
    one = objects("b3", "r", 0, 1)
    assert place(results, one) == 1
    assert [r.name for r in results] == ["a", "b3", "d"]
    # a new part of a run goes after the run; a new run at the end
    assert place(results, objects("e", "r", 1, 2)) == 2
    assert place(results, objects("f", "s")) == 4


def test_outdated_after_an_input_is_made_again():
    a = objects("a", "ra")
    results = []
    place(results, a)
    b = objects("b", "rb")
    b.params.update(source_run="ra", source_part=0, source_made=a.params["made"])
    place(results, b)
    c = objects("c", "rc")
    c.params.update(source_run="rb", source_part=0, source_made=b.params["made"])
    place(results, c)
    assert outdated(results) == {}
    place(results, objects("a2", "ra"))  # a made again
    assert outdated(results) == {1: "a2 has been made again since.", 2: "b is out of date."}
    b2 = objects("b2", "rb")  # b made again from the new a: c stays out of date
    b2.params.update(source_run="ra", source_part=0, source_made=results[0].params["made"])
    place(results, b2)
    assert outdated(results) == {2: "b2 has been made again since."}
    del results[0]  # an input gone: nothing to make it again from
    assert set(outdated(results)) == {1}


def test_tool_of_older_results():
    assert tool_of(objects("x")) is None
    layer = objects("x")
    layer.params = {"threshold": 3.0, "dark": False}
    assert tool_of(layer) == "otsu"
    layer.params = {"tracked": True, "source": "Otsu · box"}
    assert tool_of(layer) == "ud_fibres"
    layer.params = {"tracked": True, "source": "Fibres · box", "reconstructed": True}
    assert tool_of(layer) == "reconstruct"


def disks(n=4, size=48, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] + 0.5
    truth = np.full((size, size), 2, np.uint8)
    for cy, cx in rng.uniform(5, size - 5, (10, 2)):
        truth[(yy - cy) ** 2 + (xx - cx) ** 2 <= 16] = 1
    vol = np.where(truth == 1, 180, 60)[None] + rng.normal(0, 12, (n, size, size))
    return np.clip(vol, 0, 255).astype(np.uint8), truth


@pytest.fixture
def setup(qtbot, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    w = MainWindow(off_screen=True)
    qtbot.addWidget(w)
    vol, truth = disks()
    w.set_volume(vol)
    s = w.state
    s.rois.append(Box("box", z=(0, 4), y=(4, 44), x=(2, 46)))
    s.roi_visible.append(True)
    s.roi_colors.append("#E69F00")
    w.roi_panel.sync()
    notes = []
    monkeypatch.setattr(type(w), "_bring_up", staticmethod(lambda window: None))  # off screen
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: notes.append(a[2]))
    yield w, truth[4:44, 2:46], notes
    for name in ("otsu_window", "insegt_window", "ud_fiber_window"):
        if getattr(w, name) is not None:
            getattr(w, name).close()
    w.close()


def apply(qtbot, window, results=1):
    got = []
    window.resultReady.connect(got.append)
    window.apply()
    qtbot.waitUntil(lambda: window._thread is None and len(got) == results, timeout=30000)
    window.resultReady.disconnect(got.append)
    return got


def test_otsu_run_edited_and_made_again(setup, qtbot):
    w, _, notes = setup
    ow = w.otsu()
    ow.min_distance.setValue(5)
    (first,) = apply(qtbot, ow)
    assert first.params["tool"] == "otsu" and first.params["run"]
    w.add_result(objects("other"))  # a later result: the edited one keeps its row
    first.opacity = 0.3
    ow.min_distance.setValue(2)  # the form moves on
    ow.split_box.setChecked(False)

    w.results_panel.list.setCurrentItem(w.results_panel.list.topLevelItem(0))
    assert w.results_panel.edit_button.isEnabled()
    w.results_panel.edit_button.click()
    assert notes == [] and ow.editing is first and ow.edit_bar.isVisibleTo(ow)
    assert ow.split_box.isChecked() and ow.min_distance.value() == 5  # the run's settings
    ow.min_distance.setValue(8)
    (again,) = apply(qtbot, ow)
    results = w.state.results
    assert len(results) == 2 and results[0] is again and results[1].name == "other"
    assert again.params["run"] == first.params["run"] and again.params["min_distance"] == 8
    assert again.opacity == 0.3  # the display is kept

    # "New run instead": the next result is added
    ow.stop_editing()
    (new,) = apply(qtbot, ow)
    assert len(w.state.results) == 3 and new.params["run"] != first.params["run"]


def test_insegt_run_keeps_its_annotations(setup, qtbot, tmp_path):
    w, truth, notes = setup
    iw = w.insegt()
    iw.diameter.setValue(8.0)
    k, annotation = iw._shown
    blobs, n = ndimage.label(truth == 1)
    annotation[truth == 1] = 1
    annotation[::5][truth[::5] == 2] = 2
    deepest = ndimage.maximum_position(
        ndimage.distance_transform_edt(blobs > 0), blobs, range(1, n + 1)
    )
    iw.centre_points[k][:] = [(cy + 0.5, cx + 0.5) for cy, cx in deepest]
    iw._stroke_finished()
    iw.build()
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)
    classes, sections = apply(qtbot, iw, results=2)
    assert classes.params["run"] == sections.params["run"]
    assert (classes.params["part"], sections.params["part"]) == (0, 1)
    assert classes.inputs["annotations"].shape == (1, 40, 44)
    assert len(classes.inputs["centres"]) == n

    # the annotations go with the result to a file and back
    path = save_result(tmp_path / "insegt.npz", classes, w.state.shape)
    loaded, _ = load_result(path, w.state.shape)
    assert np.array_equal(loaded.inputs["annotations"], classes.inputs["annotations"])

    # a fresh window state, then Edit: the annotations, fibres and settings come back
    iw.classes = [["A", "#000000", False]]
    iw._region_reset()
    iw.diameter.setValue(0.0)
    w.edit_result(sections)  # either result of the run
    assert notes == [] and iw.editing is None  # no editing mode: Apply overwrites
    assert [c[0] for c in iw.classes] == ["Fibre", "Matrix"] and iw.fibre_labels() == [1]
    assert iw.diameter.value() == 8.0 and iw.annotated() == [k]
    assert np.array_equal(iw.annotations[k], annotation)
    assert len(iw.centre_points[k]) == n
    qtbot.waitUntil(lambda: iw.segmenter is not None and iw._thread is None, timeout=30000)

    # made again with no class ticked Fibre: the classes replace, the cross-sections go
    iw.classes[0][2] = False
    iw._sync_classes()
    (again,) = apply(qtbot, iw)
    results = w.state.results
    assert len(results) == 1 and results[0] is again and isinstance(again, LabelLayer)
    assert again.params["run"] == classes.params["run"]


def test_orientation_settings_restored(setup, qtbot):
    w, _, _ = setup
    dialog = OrientationDialog(w.state, w)
    qtbot.addWidget(dialog)
    dialog.region.setCurrentIndex(1)
    dialog.sigma.setValue(1.5)
    for key, check in dialog.outputs.items():
        check.setChecked(key in ("theta", "tilts"))
    dialog.threads.setValue(2)
    with qtbot.waitSignal(dialog.accepted, timeout=60000):
        dialog.run_button.click()
    layer = dialog.layer

    again = OrientationDialog(w.state, w)
    qtbot.addWidget(again)
    again.sigma.setValue(4.0)
    again.region.setCurrentIndex(0)
    assert again.restore(layer) == ""
    assert again.region.currentText() == "box" and again.sigma.value() == 1.5
    assert again.output_names() == ["theta", "tilt_x", "tilt_y"]
    assert "editing" in again.windowTitle()


def test_orientation_menu_opens_a_new_run(setup, monkeypatch):
    w, _, _ = setup
    opened = []

    def exec_(dialog):
        opened.append(dialog.windowTitle())
        return OrientationDialog.DialogCode.Rejected

    monkeypatch.setattr(OrientationDialog, "exec", exec_)
    action = next(a for a in w.analysis_menu.actions() if a.text() == "&Orientation...")
    action.trigger()  # `triggered(checked)` must not be taken for a result to edit
    assert opened == ["Orientation"]
