"""Viewer state, without Qt."""

import numpy as np
import pytest

from inspection.gui.state import ViewerState, auto_window


def test_set_volume_centres_slices_and_sets_window():
    vol = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
    s = ViewerState()
    s.set_volume(vol, spacing=(2.0, 1.0, 0.5))
    assert s.shape == (4, 6, 8)
    assert s.slices == [2, 3, 4]
    lo, hi = s.window
    assert vol.min() <= lo < hi <= vol.max()
    assert s.extent() == (8.0, 6.0, 4.0)


def test_planes_follow_array_order():
    vol = np.random.default_rng(0).integers(0, 255, (3, 4, 5), dtype=np.uint8)
    s = ViewerState()
    s.set_volume(vol)
    s.set_slice(0, 1)
    s.set_slice(1, 2)
    s.set_slice(2, 3)
    np.testing.assert_array_equal(s.plane(0), vol[1])  # (y, x)
    np.testing.assert_array_equal(s.plane(1), vol[:, 2, :])  # (z, x)
    np.testing.assert_array_equal(s.plane(2), vol[:, :, 3])  # (z, y)


def test_slice_index_is_clamped():
    s = ViewerState()
    s.set_volume(np.zeros((3, 4, 5)))
    assert s.set_slice(2, 99) == 4
    assert s.set_slice(0, -3) == 0


def test_bool_volume_is_shown_as_uint8():
    s = ViewerState()
    s.set_volume(np.ones((2, 2, 2), dtype=bool))
    assert s.volume.dtype == np.uint8


@pytest.mark.parametrize(
    "volume, spacing",
    [
        (np.zeros((3, 3)), (1, 1, 1)),
        (np.zeros((0, 3, 3)), (1, 1, 1)),
        (np.zeros((3, 3, 3)), (1, 0, 1)),
        (np.zeros((3, 3, 3)), (1, 1)),
    ],
)
def test_set_volume_rejects(volume, spacing):
    with pytest.raises(ValueError):
        ViewerState().set_volume(volume, spacing)


def test_window_must_be_increasing():
    s = ViewerState()
    with pytest.raises(ValueError):
        s.set_window(5, 5)


def test_auto_window_flat_volume():
    lo, hi = auto_window(np.full((4, 4, 4), 7, dtype=np.uint8))
    assert lo == 7 and hi > lo


def test_auto_window_ignores_outliers():
    vol = np.full((50, 50, 50), 100.0)
    vol[0, 0, 0] = 1e6
    vol[1, ::2, ::2] = 0.0
    lo, hi = auto_window(vol)
    assert hi < 1e6
