"""UD fibre tracking in one run, and removing duplicate lines."""

import numpy as np
import pytest

from inspection.plugin.ud_fiber_track.modify import dedupe
from inspection.plugin.ud_fiber_track.pipeline import Settings, ends_inside, on_side, run


def line(k0, k1, r, c, dr=0.0):
    k = np.arange(k0, k1) + 0.5
    return np.column_stack([k, r + dr * (k - k0), np.full(k.size, c, float)])


def pack(*lines):
    return np.vstack(lines), np.concatenate([[0], np.cumsum([len(x) for x in lines])])


def test_settings_follow_the_diameter():
    s = Settings(diameter=10.0).resolved()
    assert s.max_shift == 3.0 and s.bridge_distance == 5.0 and s.min_track == 50
    t = Settings(diameter=10.0, max_shift=2.0, min_track=7).resolved()
    assert t.max_shift == 2.0 and t.min_track == 7
    with pytest.raises(ValueError):
        Settings(diameter=0.0).resolved()


def test_dedupe_removes_the_shorter_of_two_lines_on_one_fibre():
    long = line(0, 40, 10.0, 10.0)
    beside = line(10, 20, 12.0, 10.0)  # 2 px beside it: the same fibre
    other = line(0, 40, 20.0, 10.0)  # 10 px away: another fibre
    c, o, removed = dedupe(*pack(long, beside, other), 5.0)
    assert removed == 10 and len(o) == 3
    np.testing.assert_array_equal(c[o[0] : o[1]], long)
    # a line losing its middle is split there
    wanders = np.vstack([line(0, 10, 30.0, 30.0), line(10, 20, 30.0, 11.0), line(20, 30, 30, 30)])
    c, o, removed = dedupe(*pack(line(0, 40, 30.0, 10.0), wanders), 5.0)
    assert removed == 10 and np.diff(o).tolist() == [40, 10, 10]


def test_ends_inside():
    s = Settings(diameter=4.0)
    shape = (40, 30, 30)
    c, o = pack(line(0, 40, 15, 15), line(0, 25, 15, 5), line(0, 25, 1, 5))
    # through; ends at slice 24.5 in the middle; ends at the side (row 1 < d/2)
    assert ends_inside(c, o, shape, s).tolist() == [False, True, False]


def test_on_side_finds_the_pieces_stuck_to_a_side():
    s = Settings(diameter=8.0)  # a quarter diameter: 2 px
    shape = (40, 30, 30)
    c, o = pack(
        line(0, 15, 12, 29.5),  # a piece on the right side: a fibre just outside
        line(20, 40, 0.8, 9),  # a piece on the top side
        line(0, 40, 29.6, 15),  # on the bottom side, but through every slice
        line(0, 25, 12, 26),  # near the right side, but 4 px in: a fibre ending there
        line(0, 40, 15, 15),  # inside
    )
    assert on_side(c, o, shape, s).tolist() == [True, True, False, False, False]


def test_run_deletes_the_pieces_of_a_fibre_just_outside_the_side():
    yy, xx = np.mgrid[:30, :30]
    objects = np.zeros((60, 30, 30), np.int32)
    for k in range(60):
        objects[k][(yy - 12) ** 2 + (xx - 12) ** 2 <= 9] = 1
        if not 15 <= k < 45:  # a fibre centred 2 px beyond the right side: a sliver
            objects[k][(yy - 20) ** 2 + (xx - 31) ** 2 <= 9] = 2
    r = run(objects, Settings(diameter=6.0, min_track=10, min_length=10))
    assert r.count == 1 and r.side_pieces == 2 and r.broken == 0
    assert any("stuck to a side" in m for m in r.log)


def test_run_bridges_extends_and_fits():
    yy, xx = np.mgrid[:40, :40]
    objects = np.zeros((60, 40, 40), np.int32)
    for k in range(60):
        r = 10 + 0.05 * k  # a slightly tilted fibre, missing in slices 20-24
        if not 20 <= k < 25:
            objects[k][(yy + 0.5 - r) ** 2 + (xx + 0.5 - 10) ** 2 <= 9] = 1
        objects[k][(yy - 28) ** 2 + (xx - 28) ** 2 <= 9] = 2
        if k < 40:  # one ending: its pixels stop, so it cannot be extended
            objects[k][(yy - 10) ** 2 + (xx - 28) ** 2 <= 9] = 3
    r = run(objects, Settings(diameter=6.0, min_track=10))
    assert r.count == 2 and r.through == 2 and r.broken == 1 and r.inside == 0
    assert len(r.log) >= 6 and r.log[0].startswith("Tracked")
    first = r.centres[r.offsets[0] : r.offsets[1]]
    assert len(first) == 60  # one point per slice, the gap filled
    np.testing.assert_allclose(first[:, 1], 10.0 + 0.05 * (first[:, 0] - 0.5), atol=0.3)


def test_close_ends_joins_far_pieces_and_carries_the_rest_to_the_boundary():
    from inspection.plugin.ud_fiber_track.modify import close_ends

    shape = (100, 40, 40)
    a = line(0, 30, 10.0, 10.0, dr=0.02)  # broken for 40 slices
    b = line(70, 100, 10.0 + 0.02 * 70, 10.0, dr=0.02)
    c = line(0, 60, 30.0, 30.0)  # ends inside with nothing after it
    cen, off, inferred, joins, carried = close_ends(*pack(a, b, c), shape, 6.0)
    assert joins == 1 and carried == 1 and len(off) == 3
    first = cen[off[0] : off[1]]
    assert len(first) == 100 and inferred[off[0] : off[1]].sum() == 40
    np.testing.assert_allclose(first[:, 1], 10.0 + 0.02 * first[:, 0], atol=1e-6)
    last = cen[off[1] : off[2]]
    assert last[-1, 0] == 99.5 and inferred[off[1] : off[2]].sum() == 40
    assert not inferred[off[1] : off[1] + 60].any()  # the measured part stays measured


def test_run_enforces_the_connection_only_when_asked():
    yy, xx = np.mgrid[:40, :40]
    objects = np.zeros((60, 40, 40), np.int32)
    for k in range(60):
        objects[k][(yy - 28) ** 2 + (xx - 28) ** 2 <= 9] = 2
        if k < 40:  # its pixels stop: it cannot be extended on the image
            objects[k][(yy - 10) ** 2 + (xx - 28) ** 2 <= 9] = 3
    r = run(objects, Settings(diameter=6.0, min_track=10))
    assert r.broken == 1 and r.count == 1 and not r.inferred.any()
    r = run(objects, Settings(diameter=6.0, min_track=10, enforce=True))
    assert r.broken == 0 and r.through == 2 and r.inferred.sum() == 20
    assert r.log[-3].startswith("Enforced the connection")
    assert len(r.inferred) == len(r.centres)


def test_reconstruct_cylinders_ellipses_and_gap():
    from inspection.plugin.ud_fiber_track.reconstruct import reconstruct, volume_fraction

    k = np.arange(40) + 0.5
    # a fibre tilted 30 degrees towards the rows: an ellipse, d / cos(30) along the rows
    c, o = pack(np.column_stack([k, 10 + np.tan(np.radians(30)) * k, np.full(40, 30.0)]))
    lab = reconstruct(c, o, (40, 70, 60), 10.0)
    s = lab[20] > 0
    assert np.flatnonzero(s.any(axis=1)).size == pytest.approx(10 / np.cos(np.radians(30)), abs=1)
    assert np.flatnonzero(s.any(axis=0)).size == pytest.approx(10, abs=1)
    # two straight fibres 9 px apart, diameter 10: they overlap; each pixel to the nearer
    c, o = pack(line(0, 5, 20.0, 15.0), line(0, 5, 20.0, 24.0))
    lab = reconstruct(c, o, (5, 40, 40), 10.0)
    assert set(np.unique(lab[2, 20])) == {0, 1, 2}
    assert (lab[2, 20, :20] != 2).all() and (lab[2, 20, 20:] != 1).all()
    gap = reconstruct(c, o, (5, 40, 40), 10.0, gap=2.0)
    assert (gap[2, 20, 18:21] == 0).all() and volume_fraction(gap) < volume_fraction(lab)
    # one slice only, as for a preview
    assert reconstruct(c, o, (5, 40, 40), 10.0, slices=(2, 3)).shape == (1, 40, 40)
    with pytest.raises(ValueError):
        reconstruct(c, o, (5, 40, 40), 0.0)
