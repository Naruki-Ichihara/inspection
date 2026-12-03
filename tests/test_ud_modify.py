"""Checking and mending tracked fibres."""

import numpy as np
import pytest

from inspection.plugin.ud_fiber_track.modify import (
    bridge,
    extend,
    fill,
    fit_bezier,
    local_vf,
    mismatch_angles,
    realign,
    remove_short,
    render,
    tracks_vf,
)
from inspection.plugin.ud_fiber_track.tracking import track

TILT = np.array([0.1, -0.05])  # pixels per slice (row, column)


def drift(k, rows, cols):
    return np.full(rows.size, TILT[0]), np.full(rows.size, TILT[1])


def straight(start, n=30, k0=0):
    k = np.arange(k0, k0 + n) + 0.5
    return np.column_stack([k, start[0] + TILT[0] * (k - 0.5), start[1] + TILT[1] * (k - 0.5)])


def pack(lines):
    return np.vstack(lines), np.concatenate([[0], np.cumsum([len(x) for x in lines])])


def test_mismatch_angles():
    good = straight((10.0, 10.0))
    bent = straight((30.0, 10.0))
    bent[10:15, 2] += np.array([1.0, 2.0, 3.0, 2.0, 1.0])  # a kink in one segment
    c, o = pack([good, bent])
    ang = mismatch_angles(c, o, drift, sigma=1.0)
    assert np.nanmax(ang[:30]) < 0.5
    assert np.nanmax(ang[30 + 8 : 30 + 17]) > 20 and np.nanmax(ang[30 + 25 :]) < 2


def test_volume_fractions():
    binary = np.zeros((40, 40), bool)
    yy, xx = np.mgrid[:40, :40] + 0.5
    centres = [(10, 10), (10, 20), (20, 10), (20, 20)]
    for cy, cx in centres:
        binary |= (yy - cy) ** 2 + (xx - cx) ** 2 < 16
    vf = local_vf(binary, 21)
    tv = tracks_vf(np.array(centres), (40, 40), 8.0, 21)
    assert abs(vf[15, 15] - tv[15, 15]) < 0.05  # four fibres, four lines
    tv3 = tracks_vf(np.array(centres[:3]), (40, 40), 8.0, 21)
    assert vf[15, 15] - tv3[15, 15] > 0.1  # one missing: a deficit
    # no bias at the edges: a uniform fibre fraction stays uniform up to the border
    full = np.ones((20, 20), bool)
    np.testing.assert_allclose(local_vf(full, 7), 1.0)
    every = np.array([(r + 0.5, c + 0.5) for r in range(20) for c in range(20)])
    unit = 2 / np.sqrt(np.pi)  # a cross-section of one pixel
    np.testing.assert_allclose(tracks_vf(every, (20, 20), unit, 7), 1.0, rtol=1e-5)


def test_bridge_joins_a_gap():
    a, b = straight((10.0, 10.0), n=12), straight((10.0, 10.0), n=14, k0=16)
    other = straight((30.0, 30.0), n=30)
    c, o = pack([a, b, other])
    c2, o2, joins = bridge(c, o, max_gap=5, max_distance=2.0, drift=drift)
    assert joins == 1 and len(o2) - 1 == 2
    line = c2[o2[0] : o2[1]]
    np.testing.assert_array_equal(line[:, 0], np.arange(30) + 0.5)  # gap filled
    np.testing.assert_allclose(line, straight((10.0, 10.0)), atol=1e-9)
    # too wide a gap, or too far off: not joined
    assert bridge(c, o, max_gap=2, drift=drift)[2] == 0
    far = b.copy()
    far[:, 1] += 10
    assert bridge(*pack([a, far]), max_gap=5, max_distance=2.0, drift=drift)[2] == 0


def test_realign_restores_a_straight_fibre():
    truth = straight((20.0, 20.0))
    bent = truth.copy()
    bent[10:15, 1] += np.array([1.5, 3.0, 4.0, 3.0, 1.5])
    c, o = pack([bent])
    ang = mismatch_angles(c, o, drift, sigma=1.0)
    out, runs = realign(c, o, ang, threshold=5.0, drift=drift)
    assert runs >= 1
    np.testing.assert_allclose(out, truth, atol=1e-6)
    # a run at the start is drawn backwards from its good neighbour
    start = truth.copy()
    start[:3, 2] += 5.0
    ang = np.zeros(30)
    ang[:3] = 90.0
    out, _ = realign(*pack([start]), ang, 5.0, drift)
    np.testing.assert_allclose(out, truth, atol=1e-6)


def test_fill_adds_missing_fibres():
    n, size, r = 30, 60, 3.5
    yy, xx = np.mgrid[:size, :size] + 0.5
    starts = [(12.0, 12.0), (12.0, 30.0), (12.0, 48.0), (30.0, 12.0), (30.0, 30.0),
              (30.0, 48.0), (48.0, 12.0), (48.0, 30.0), (48.0, 48.0)]  # fmt: skip
    binary = np.zeros((n, size, size), bool)
    lines = [straight(s, n=n) for s in starts]
    for ln in lines:
        for k, cy, cx in ln:
            binary[int(k)] |= (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
    known = [ln for i, ln in enumerate(lines) if i not in (4, 8)]  # two fibres missed
    # sparse fibres: one in a window is a fraction of about 0.09
    kw = dict(diameter=7.0, drift=drift, window=21, deficit=0.05, seed_every=10)
    c, o, added = fill(binary, *pack(known), **kw)
    assert added == 2
    for i in (len(o) - 3, len(o) - 2):
        line = c[o[i] : o[i + 1]]
        assert len(line) == n  # grown through the whole stack
        mid = line[n // 2, 1:]
        assert min(np.hypot(*(mid - lines[j][n // 2, 1:])) for j in (4, 8)) < 1.5
    # nothing missing: nothing added
    assert fill(binary, *pack(lines), **kw)[2] == 0


def test_render_draws_disks():
    c, o = pack([straight((10.0, 10.0), n=5), straight((10.0, 30.0), n=5)])
    lab = render(c, o, (5, 40, 40), 6.0)
    assert set(np.unique(lab)) == {0, 1, 2}
    assert abs((lab[2] == 1).sum() - np.pi * 9) < 6
    assert lab[0, 9, 9] == 1 and lab[0, 9, 29] == 2


def test_with_tracked_fibres():
    binary = np.zeros((20, 40, 40), bool)
    yy, xx = np.mgrid[:40, :40] + 0.5
    for k in range(20):
        if k not in (8, 9, 10, 11, 12, 13):  # a gap wider than the tracking's
            binary[k] |= (yy - 20) ** 2 + (xx - 20) ** 2 < 12
    f = track(binary.astype(np.int32), max_gap=3)
    assert f.count == 2
    c, o, joins = bridge(f.centres, f.offsets, max_gap=6)
    assert joins == 1 and len(c) == 20
    with pytest.raises(ValueError):
        tracks_vf(np.zeros((1, 3)), (4, 4), 2.0, 3)


def cores_volume(n=40, size=60, r=2.0):
    """Small separate cores of straight tilted fibres; returns (binary, true lines)."""
    yy, xx = np.mgrid[:size, :size] + 0.5
    starts = [(12.0, 12.0), (12.0, 30.0), (12.0, 48.0), (30.0, 12.0), (30.0, 30.0),
              (30.0, 48.0), (48.0, 12.0), (48.0, 30.0), (48.0, 48.0)]  # fmt: skip
    lines = [straight(s, n=n) for s in starts]
    binary = np.zeros((n, size, size), bool)
    for ln in lines:
        for k, cy, cx in ln:
            binary[int(k)] |= (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
    return binary, lines


def test_extend_grows_lines_to_the_ends():
    binary, lines = cores_volume()
    cut = [ln[5:30] if i % 2 else ln for i, ln in enumerate(lines)]  # some lines cut short
    c, o = pack(cut)
    c2, o2, added = extend(binary, c, o, diameter=7.0, drift=drift)
    assert added == 4 * 15  # four lines, 5 + 10 slices each
    for i in range(len(lines)):
        line = c2[o2[i] : o2[i + 1]]
        assert len(line) == 40
        np.testing.assert_allclose(line[:, 1:], lines[i][:, 1:], atol=0.6)


def test_extend_then_bridge_joins_pieces():
    binary, lines = cores_volume()
    pieces = [lines[0][:12], lines[0][20:]] + lines[1:]  # one fibre in two pieces
    c, o = pack(pieces)
    c, o, _ = extend(binary, c, o, diameter=7.0, drift=drift)
    c, o, joins = bridge(c, o, max_gap=3, max_distance=2.0, drift=drift)
    assert joins == 1 and len(o) - 1 == 9
    assert all(o[i + 1] - o[i] == 40 for i in range(9))


def test_fill_from_uncovered_objects():
    binary, lines = cores_volume()
    known = [ln for i, ln in enumerate(lines) if i not in (2, 6)]  # two fibres missed
    c, o, added = fill(binary, *pack(known), diameter=7.0, drift=drift, deficit=None,
                       min_distance=4.0, seed_every=10)  # fmt: skip
    assert added == 2
    for i in (len(o) - 3, len(o) - 2):
        assert o[i + 1] - o[i] == 40  # grown through the whole stack
    assert fill(binary, *pack(lines), diameter=7.0, drift=drift, deficit=None)[2] == 0


def test_remove_short_keeps_fibres_cut_by_the_boundary():
    inner = straight((20.0, 20.0), n=8, k0=10)  # short, inside: a fragment
    at_top = straight((30.0, 30.0), n=8, k0=0)  # short, starts at the first slice
    at_side = straight((1.0, 30.0), n=8, k0=10)  # short, at the side
    long = straight((40.0, 40.0), n=30)
    c, o = pack([inner, at_top, at_side, long])
    c2, o2, removed = remove_short(c, o, 20, shape=(30, 50, 50), margin=2.0)
    assert removed == 1 and len(o2) - 1 == 3
    assert remove_short(c, o, 20)[2] == 3  # without the stack: every short one goes


def test_bezier_fit_straightens_and_fills_gaps():
    rng = np.random.default_rng(3)
    truth = straight((20.0, 20.0), n=60)
    noisy = truth.copy()
    noisy[:, 1:] += rng.normal(0, 0.5, (60, 2))
    noisy = np.delete(noisy, [20, 21, 22], axis=0)  # a gap
    c, o, ctrl = fit_bezier(*pack([noisy]), n_control=10)
    assert len(c) == 60 and np.array_equal(c[:, 0], truth[:, 0])  # every slice
    assert np.abs(c[:, 1:] - truth[:, 1:]).max() < 0.7  # noise of 0.5 px, ends included
    plain, _, _ = fit_bezier(*pack([noisy]), n_control=10, stiffness=0.0)
    assert np.abs(plain[:, 1:] - truth[:, 1:]).max() > np.abs(c[:, 1:] - truth[:, 1:]).max()
    assert ctrl[0].shape == (10, 3)
    # two control points: the least-squares straight line
    c2, _, _ = fit_bezier(*pack([noisy]), n_control=2)
    d = np.diff(c2[:, 1:], axis=0)
    np.testing.assert_allclose(d, np.broadcast_to(d[0], d.shape), atol=1e-9)
    # a gently bent fibre is followed
    k = np.arange(80) + 0.5
    bent = np.column_stack([k, 20 + 3 * np.sin(k / 80 * np.pi), 30 + 0.05 * k])
    cb, _, _ = fit_bezier(*pack([bent]), n_control=10)
    assert np.abs(cb[:, 1:] - bent[:, 1:]).max() < 0.05
    # few points: fewer control points; a single point stays
    short = straight((5.0, 5.0), n=4)
    cs, os_, ctrl = fit_bezier(*pack([short, np.array([[3.5, 1.0, 1.0]])]), n_control=10)
    assert len(ctrl[0]) == 2 and len(cs) == 5
    with pytest.raises(ValueError):
        fit_bezier(*pack([short]), n_control=1)


def test_bridge_joins_meeting_and_overlapping_pieces():
    truth = straight((10.0, 10.0), n=40)
    meet = [truth[:20], truth[20:] + np.array([0.0, 0.0, 1.0])]  # next slice, 1 px off
    same = [truth[:21], truth[20:]]  # both have slice 20
    over = [truth[:25], truth[20:]]  # five slices in both
    for pieces in (meet, same, over):
        c, o, joins = bridge(*pack(pieces), max_gap=5, max_distance=2.0, drift=drift)
        assert joins == 1 and len(o) == 2
        np.testing.assert_array_equal(c[:, 0], truth[:, 0])  # one point per slice
    too_long = [truth[:30], truth[20:]]  # ten slices of overlap
    assert bridge(*pack(too_long), max_gap=5, max_distance=2.0, drift=drift)[2] == 0
    inside = [truth, truth[10:20]]  # one inside the other: not a continuation
    assert bridge(*pack(inside), max_gap=5, max_distance=2.0, drift=drift)[2] == 0
