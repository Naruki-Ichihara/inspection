"""UD fibre tracking: linking cross-sections from slice to slice."""

import numpy as np
import pytest

from inspection.plugin.ud_fiber_track.tracking import (
    drift_from_angles,
    smooth_centres,
    track,
)
from inspection.segmentation import split_stack


def fibres_volume(n=30, size=64, seed=0, r=3.5):
    """Straight fibres tilted a little, some touching; returns (binary, fibre index map)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] + 0.5
    centres = []
    while len(centres) < 25:
        c = rng.uniform(6, size - 6, 2)
        if all(np.hypot(*(c - o)) > 2 * r - 0.5 for o in centres):  # may touch, not overlap
            centres.append(c)
    tilt = rng.uniform(-0.15, 0.15, (len(centres), 2))  # pixels per slice
    truth = np.zeros((n, size, size), np.int32)
    for k in range(n):
        for i, (c, t) in enumerate(zip(centres, tilt, strict=True)):
            cy, cx = c + k * t
            truth[k][(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = i + 1
    return truth > 0, truth


def test_tracks_tilted_touching_fibres():
    binary, truth = fibres_volume()
    f = track(truth)  # the true cross-sections: every fibre spans the stack
    np.testing.assert_array_equal(f.labels > 0, binary)
    assert f.count == truth.max() and (f.length == binary.shape[0]).all()
    assert (f.gaps == 0).all()
    for i in range(1, truth.max() + 1):
        assert len(np.unique(f.labels[truth == i])) == 1
    assert f.voxels.sum() == binary.sum()


def test_split_errors_keep_fibres_whole():
    # the 2D watershed merges some touching pairs in a few slices; those cross-sections
    # are divided among the fibres predicted inside them, so every fibre stays whole
    binary, truth = fibres_volume()
    f = track(split_stack(binary, min_distance=3))
    assert f.count == truth.max() and (f.length == binary.shape[0]).all()
    np.testing.assert_array_equal(f.labels > 0, binary)
    for i in range(1, truth.max() + 1):  # most voxels of a true fibre in its track
        _, counts = np.unique(f.labels[truth == i], return_counts=True)
        assert counts.max() / counts.sum() > 0.85  # the rest: pixels across a boundary
    for k in range(binary.shape[0]):  # at most one cross-section per fibre and slice
        ids = np.unique(f.labels[k])[1:]
        assert ((f.start[ids - 1] <= k) & (k < f.stop[ids - 1])).all()


def test_gaps_are_bridged():
    _, truth = fibres_volume()
    holes = truth.copy()
    for k in (10, 11, 20):  # fibre 1 missing in three slices
        holes[k][holes[k] == 1] = 0
    assert track(holes, max_gap=0).count == truth.max() + 2  # broken twice
    f = track(holes, max_gap=2)
    assert f.count == truth.max() and (f.length == truth.shape[0]).all()
    assert sorted(f.gaps.tolist())[-1] == 3 and f.gaps.sum() == 3


def test_discontinuous_fibres_end_and_start():
    obj = np.zeros((9, 8, 8), np.int32)
    obj[:3, 2:5, 2:5] = 1  # a fibre ending after slice 2
    obj[6:, 2:5, 2:5] = 1  # one starting at slice 6, at the same place (a gap of 3)
    f = track(obj, max_gap=2)
    assert f.count == 2
    assert f.start.tolist() == [0, 6] and f.stop.tolist() == [3, 9]
    assert track(obj, max_gap=3).count == 1  # a wider gap is bridged


def test_no_branching():
    obj = np.zeros((2, 6, 14), np.int32)
    obj[0, 1:5, 1:7] = 1  # one cross-section ...
    obj[1, 1:5, 1:7] = 1  # ... continued by the nearer of two
    obj[1, 1:5, 9:13] = 2
    f = track(obj, max_shift=10.0)
    assert f.count == 2 and f.start.tolist() == [0, 1]
    assert (f.labels[1, 1:5, 1:7] == 1).all() and (f.labels[1, 1:5, 9:13] == 2).all()


def test_motion_prediction_follows_a_steep_fibre():
    # shifts of 2 then 3 px per slice: beyond max_shift from where the fibre was, but
    # within it of the position predicted from its motion
    xs = [2, 4, 7, 10, 13, 16, 19, 22]
    obj = np.zeros((8, 6, 30), np.int32)
    for k, x in enumerate(xs):
        obj[k, 2:4, x : x + 2] = 1
    f = track(obj, max_shift=2.5, max_gap=0)
    assert f.count == 1 and f.length[0] == 8

    def still(k, rows, cols):  # no motion: predict the fibre where it was
        return np.zeros(rows.size), np.zeros(rows.size)

    assert track(obj, max_shift=2.5, max_gap=0, drift=still).count > 1


def test_drift_guides_the_prediction():
    obj = np.zeros((8, 6, 40), np.int32)
    for k in range(8):
        obj[k, 2:4, 2 + 4 * k : 4 + 4 * k] = 1  # 4 px per slice, from the first slice on
    assert track(obj, max_shift=2.0, max_gap=0).count > 1

    def drift(k, rows, cols):
        return np.zeros(rows.size), np.full(rows.size, 4.0)

    f = track(obj, max_shift=2.0, max_gap=0, drift=drift)
    assert f.count == 1
    # the same from orientation maps: tilted by atan(4) towards +x
    theta = np.full(obj.shape, np.degrees(np.arctan(4.0)), np.float32)
    phi = np.zeros(obj.shape, np.float32)
    f = track(obj, max_shift=2.0, max_gap=0, drift=drift_from_angles(theta, phi))
    assert f.count == 1


def test_drift_from_angles_mapping():
    theta = np.full((4, 5, 6), np.nan, np.float32)
    phi = np.zeros((4, 5, 6), np.float32)
    theta[2, 1, 3] = 45.0  # direction (z, y, x) = (1, 0, 1)/sqrt 2
    du, dw = drift_from_angles(theta, phi)(2, np.array([1.5, 0.5]), np.array([3.2, 0.5]))
    np.testing.assert_allclose([du[0], dw[0]], [0.0, 1.0], atol=1e-6)
    assert np.isnan(du[1])  # NaN in the map
    # sliced along x: the stack is (x, z, y); offset moves into the maps
    d = drift_from_angles(theta, phi, axis=2, offset=(1, 0, 3))
    du, dw = d(0, np.array([1.5]), np.array([1.5]))  # map voxel (z 2, y 1, x 3)
    np.testing.assert_allclose([du[0], dw[0]], [1.0, 0.0], atol=1e-6)
    du, _ = d(5, np.array([1.5]), np.array([1.5]))  # outside the maps
    assert np.isnan(du[0])


def test_numbering_does_not_matter():
    binary, _ = fibres_volume(n=8, seed=1)
    unique = split_stack(binary, 3)  # numbered over the stack
    restart = np.where(unique > 0, unique - unique.reshape(8, -1).max(1)[:, None, None] + 1000, 0)
    restart = np.where(unique > 0, restart, 0)
    np.testing.assert_array_equal(track(unique).labels, track(restart).labels)


def test_progress_and_errors():
    obj = np.zeros((3, 4, 4), np.int32)
    calls = []
    f = track(obj, progress=lambda d, t: calls.append((d, t)))
    assert f.count == 0 and calls == [(1, 3), (2, 3), (3, 3)]
    with pytest.raises(ValueError):
        track(obj[0])
    with pytest.raises(ValueError):
        track(obj.astype(float))
    with pytest.raises(ValueError):
        track(obj, max_shift=0.0)
    with pytest.raises(ValueError):
        track(obj, max_gap=-1)


def test_centre_lines_follow_tilted_fibres():
    binary, truth = fibres_volume()
    f = track(truth)
    assert f.offsets[-1] == f.centres.shape[0] == f.length.sum()
    for i in range(f.count):
        line = f.centerline(i)
        assert line.shape == (f.length[i], 3)
        np.testing.assert_array_equal(line[:, 0], np.arange(f.start[i], f.stop[i]) + 0.5)
        k = line[:, 0]
        for col in (1, 2):  # a straight tilted fibre: the centroids lie on a line
            fit = np.polyval(np.polyfit(k, line[:, col], 1), k)
            assert np.abs(fit - line[:, col]).max() < 0.6


def test_centre_lines_skip_gaps():
    obj = np.zeros((4, 4, 4), np.int32)
    obj[[0, 1, 3], 1, 2] = 1
    f = track(obj, max_gap=1)
    assert f.gaps.tolist() == [1]
    np.testing.assert_array_equal(f.centerline(0)[:, 0], [0.5, 1.5, 3.5])


def test_smoothing_keeps_straight_lines_and_removes_noise():
    rng = np.random.default_rng(0)
    k = np.arange(60) + 0.5
    straight = np.column_stack([k, 5 + 0.3 * k, 8 - 0.1 * k])
    noisy = straight.copy()
    noisy[:, 1:] += rng.normal(0, 0.5, (60, 2))
    # two fibres: an exact line and a noisy copy, one after the other
    centres = np.vstack([straight, noisy])
    offsets = np.array([0, 60, 120])
    out = smooth_centres(centres, offsets, sigma=4.0)
    np.testing.assert_allclose(out[:60], straight, atol=1e-9)  # ends included
    np.testing.assert_array_equal(out[:, 0], centres[:, 0])  # slices kept
    err_before = np.abs(noisy[:, 1:] - straight[:, 1:]).mean()
    err_after = np.abs(out[60:, 1:] - straight[:, 1:]).mean()
    assert err_after < 0.4 * err_before
    np.testing.assert_array_equal(smooth_centres(centres, offsets, 0.0), centres)
    with pytest.raises(ValueError):
        smooth_centres(centres, offsets, -1.0)


def test_smoothing_across_gaps_and_short_fibres():
    centres = np.array([[0.5, 1.0, 1.0], [1.5, 2.0, 1.0], [4.5, 5.0, 1.0], [0.5, 9.0, 9.0]])
    out = smooth_centres(centres, np.array([0, 3, 4]), sigma=2.0)
    np.testing.assert_allclose(out[:3, 1], [1.0, 2.0, 5.0])  # on a line across the gap
    np.testing.assert_array_equal(out[3], centres[3])  # a single point stays


def test_small_cross_sections_are_ignored():
    obj = np.zeros((5, 10, 10), np.int32)
    obj[:, 1:4, 1:4] = 1  # 9 pixels
    obj[2, 7, 7] = 2  # a speck of one pixel
    assert track(obj).count == 2
    f = track(obj, min_area=2)
    assert f.count == 1 and f.labels[2, 7, 7] == 0


def test_short_fibres_are_removed():
    obj = np.zeros((10, 10, 10), np.int32)
    obj[:, 1:3, 1:3] = 1  # 10 slices
    obj[3:6, 6:8, 6:8] = 2  # 3 slices, inside the stack
    obj[:2, 6:8, 1:3] = 3  # 2 slices, at the first slice
    f = track(obj).filtered(4)
    assert f.count == 1 and f.length.tolist() == [10]
    assert set(np.unique(f.labels)) == {0, 1}
    assert f.offsets.tolist() == [0, 10] and f.centres.shape == (10, 3)
    g = track(obj).filtered(4, keep_ends=True)  # the one at the first slice may go on
    assert g.count == 2 and sorted(g.length.tolist()) == [2, 10]
    assert set(np.unique(g.labels)) == {0, 1, 2}
