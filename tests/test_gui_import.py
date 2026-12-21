"""Import dialog: describing a source, reading with range and crop, cancelling."""

import numpy as np
import pytest
import tifffile

pytest.importorskip("pyvistaqt")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QSettings  # noqa: E402

from inspection.gui import import_dialog as imp  # noqa: E402
from inspection.gui.import_dialog import ImportDialog, ImportSettings, probe  # noqa: E402
from inspection.gui.worker import ReadWorker  # noqa: E402

RNG = np.random.default_rng(0)


@pytest.fixture
def volume():
    return RNG.integers(0, 4000, (12, 20, 30), dtype=np.uint16)


@pytest.fixture
def sequence(tmp_path, volume):
    folder = tmp_path / "slices"
    folder.mkdir()
    for i, im in enumerate(volume):
        tifffile.imwrite(folder / f"s{i}.tif", im)  # s10 after s9: number order
    return folder


@pytest.fixture(autouse=True)
def private_settings(tmp_path, monkeypatch):
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(imp, "_qsettings", lambda: QSettings(ini, QSettings.Format.IniFormat))


def test_probe_sequence_and_volume(tmp_path, sequence, volume):
    s = probe("sequence", sequence, "*.tif")
    assert (s.kind, s.n_slices, s.height, s.width, s.dtype) == ("sequence", 12, 20, 30, np.uint16)
    assert [f.name for f in s.files[8:11]] == ["s8.tif", "s9.tif", "s10.tif"]
    tifffile.imwrite(tmp_path / "stack.tif", volume)
    v = probe("volume", tmp_path / "stack.tif")
    assert (v.kind, v.n_slices, v.height, v.width) == ("volume", 12, 20, 30)
    with pytest.raises(ValueError, match="no files"):
        probe("sequence", sequence, "*.png")


@pytest.mark.parametrize("kind", ["sequence", "volume"])
def test_settings_read_range_and_crop(tmp_path, sequence, volume, kind):
    if kind == "volume":
        tifffile.imwrite(tmp_path / "stack.tif", volume)
        source = probe("volume", tmp_path / "stack.tif")
    else:
        source = probe("sequence", sequence)
    st = ImportSettings(source, z=(2, 9), y=(3, 15), x=(5, 25), spacing=(1.0, 0.5, 0.5))
    assert st.shape == (7, 12, 20)
    assert st.nbytes == 7 * 12 * 20 * 2
    np.testing.assert_array_equal(st.read(), volume[2:9, 3:15, 5:25])


def test_dialog_imports(qtbot, sequence, volume):
    dialog = ImportDialog()
    qtbot.addWidget(dialog)
    dialog.path.setText(str(sequence))
    dialog._probe()
    assert dialog.z1.value() == 11 and dialog.x1.value() == 29  # inclusive last
    assert "12 files" in dialog.found.text()

    # a crop drawn on the preview lands in the fields
    dialog._crop_drawn(2, 10, 4, 14)
    assert (dialog.y0.value(), dialog.y1.value(), dialog.x0.value(), dialog.x1.value()) == (
        2,
        9,
        4,
        13,
    )
    dialog.z0.setValue(3)
    dialog.isotropic.setChecked(False)
    dialog.sz.setValue(0.02)
    dialog.sx.setValue(0.005)
    dialog.sy.setValue(0.005)
    assert dialog.settings().spacing == (0.02, 0.005, 0.005)

    with qtbot.waitSignal(dialog.accepted, timeout=10000):
        dialog.import_button.click()
    np.testing.assert_array_equal(dialog.volume, volume[3:12, 2:10, 4:14])
    assert dialog.spacing == (0.02, 0.005, 0.005)


def test_first_never_exceeds_last(qtbot, sequence):
    dialog = ImportDialog()
    qtbot.addWidget(dialog)
    dialog.path.setText(str(sequence))
    dialog._probe()
    dialog.z1.setValue(4)
    dialog.z0.setValue(8)  # first moved past last: last follows
    assert (dialog.z0.value(), dialog.z1.value()) == (8, 8)
    dialog.z1.setValue(2)  # last moved before first: first follows
    assert (dialog.z0.value(), dialog.z1.value()) == (2, 2)


def test_reader_stops_between_slices(qtbot, sequence):
    st = ImportSettings(
        probe("sequence", sequence), z=(0, 12), y=(0, 20), x=(0, 30), spacing=(1.0, 1.0, 1.0)
    )
    reader = ReadWorker(st.read, st.nbytes)
    seen = []
    reader.progressed.connect(lambda d, n: (seen.append(d), setattr(reader, "stop", d == 3)))
    with qtbot.waitSignal(reader.cancelled, timeout=5000):
        reader.run()
    assert seen == [1, 2, 3]


def _import_with(window, monkeypatch, free, volume, accept=True):
    """File → Import images with ``free`` bytes of memory: the dialog asks to make room,
    then accepts ``volume`` or is stopped. What the window held while reading."""
    import inspection.gui.main_window as mw

    monkeypatch.setattr(mw, "available_memory", lambda: free)
    held = []

    def fake_exec(self):
        released = self.before_read(volume.nbytes)
        held.append((released, window.state.volume is not None))
        if not accept:
            return ImportDialog.DialogCode.Rejected
        self.volume, self.spacing = volume, (1.0, 0.5, 0.5)
        return ImportDialog.DialogCode.Accepted

    monkeypatch.setattr(ImportDialog, "exec", fake_exec)
    window.import_images()
    return held


def _window_with_a_region(qtbot):
    from inspection.gui.main_window import MainWindow
    from inspection.roi import Box

    window = MainWindow(off_screen=True)
    qtbot.addWidget(window)
    window.set_volume(np.zeros((3, 4, 5), np.uint8))
    window.state.rois.append(Box("b", z=(0, 3), y=(0, 4), x=(0, 5)))
    window.state.roi_visible.append(True)
    window.state.roi_colors.append("#E69F00")
    return window


def test_main_window_import_releases_old_volume_when_memory_is_short(
    qtbot, volume, monkeypatch
):
    window = _window_with_a_region(qtbot)
    held = _import_with(window, monkeypatch, 0, volume)
    assert held == [(True, False)]  # nothing shown while reading
    assert window.state.volume is volume
    assert window.state.spacing == (1.0, 0.5, 0.5)
    assert window.state.rois == []
    window.close()


def test_main_window_import_keeps_old_volume_when_memory_allows(qtbot, volume, monkeypatch):
    window = _window_with_a_region(qtbot)
    held = _import_with(window, monkeypatch, 10**12, volume)
    assert held == [(False, True)]
    assert window.state.volume is volume
    assert window.state.rois == []  # new images: the regions do not carry over
    window.close()


def test_main_window_stopped_import_keeps_the_session(qtbot, volume, monkeypatch):
    window = _window_with_a_region(qtbot)
    old = window.state.volume
    held = _import_with(window, monkeypatch, 10**12, volume, accept=False)
    assert held == [(False, True)]
    assert window.state.volume is old and len(window.state.rois) == 1
    window.close()
