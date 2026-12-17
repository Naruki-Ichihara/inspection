"""Finite-element mesh of UD fibres (gmsh): conformity, volume, materials, files."""

from collections import Counter

import numpy as np
import pytest

pytest.importorskip("gmsh")

from inspection.plugin.ud_fiber_track.mesh import FeMesh, fibre_mesh  # noqa: E402

N, H, W = 30, 36, 36


def lines(extra=None):
    """A 3 x 3 grid of fibres along z, 12 px apart and slightly tilted; ``extra`` adds
    lines ``(row0, col0, d_row, d_col)``."""
    k = np.arange(N) + 0.5
    out = [
        np.column_stack([k, 6 + 12 * i + 0.02 * k, 6 + 12 * j - 0.01 * k])
        for i in range(3)
        for j in range(3)
    ]
    for r0, c0, dr, dc in extra or []:
        out.append(np.column_stack([k, r0 + dr * k, c0 + dc * k]))
    c = np.vstack(out)
    return c, np.arange(0, len(c) + 1, N)


def faces(cells):
    f = np.vstack([cells[:, list(q)] for q in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))])
    return np.unique(np.sort(f, axis=1), axis=0, return_counts=True)


def volumes(points, cells):
    a = points[cells[:, 0]]
    b, c, d = points[cells[:, 1]] - a, points[cells[:, 2]] - a, points[cells[:, 3]] - a
    return np.einsum("ij,ij->i", np.cross(b, c), d) / 6


def check_conforming(m, box):
    """Every face is shared by two elements, or lies on the box; the volume is the box's."""
    assert np.array_equal(np.unique(m.cells), np.arange(m.n_nodes))  # no orphan nodes
    corners = m.cells[:, :4]
    face, count = faces(corners)
    assert set(Counter(count.tolist())) <= {1, 2}
    p = m.points[face[count == 1]]
    on = np.zeros(len(p), bool)
    for axis, (lo, hi) in enumerate(box):
        on |= np.isclose(p[..., axis], lo).all(1) | np.isclose(p[..., axis], hi).all(1)
    assert on.all()
    vol = volumes(m.points, corners)
    assert (vol > 0).all()
    (x0, x1), (y0, y1), (z0, z1) = box
    assert vol.sum() == pytest.approx((x1 - x0) * (y1 - y0) * (z1 - z0), rel=1e-6)


@pytest.fixture(scope="module")
def mesh():
    c, o = lines()
    return fibre_mesh(c, o, (N, H, W), 8.0, size=3.0, optimize=False,
                      spacing=(2.0, 0.5, 0.5), origin=(10, 0, 0))  # fmt: skip


def test_mesh_is_conforming_and_fills_the_box(mesh):
    m = mesh
    assert m.ele_type == "TET4" and m.cells.shape[1] == 4 and m.cells.dtype == np.int32
    check_conforming(m, ((0, W * 0.5), (0, H * 0.5), (20.0, 20.0 + 2.0 * N)))
    assert set(np.unique(m.fibre)) == {-1, *range(9)}
    assert (m.material == (m.fibre >= 0)).all()
    vf = 9 * np.pi * 16 / (H * W)  # nine disks of diameter 8 px in the cross-section
    # the surfaces are faceted (inscribed): a few percent less
    assert vf * 0.94 < m.info["volume_fraction"] < vf
    d = m.direction[m.material == 1]
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, rtol=1e-5)
    assert (d[:, 2] > 0.99).all() and not m.direction[m.material == 0].any()
    assert m.info["fibres_dropped"] == 0 and m.info["quality_min"] > 0


def test_close_fibres_are_shrunk_and_crossing_lines_dropped():
    # a tenth line runs through fibre 4 (the centre): it cannot be meshed
    c, o = lines(extra=[(18.5, 18.0, 0.0, 0.0)])
    m = fibre_mesh(c, o, (N, H, W), 12.0, size=4.0, gap=1.0, optimize=False,
                   resolve="shrink", min_diameter=6.0)  # fmt: skip
    assert m.info["fibres_dropped"] == 1 and m.info["fibres"] == 9
    assert m.info["fibres_shrunk"] == 9  # 12 px apart: they would touch
    # 11 px where only the gap counts; settling the fibres that graze the sides (6 px from
    # them, radius 6) brings some closer still
    assert 6.0 <= m.info["smallest_diameter"] <= 11.0 + 1e-6
    check_conforming(m, ((0, W), (0, H), (0, N)))


def test_quadratic_elements():
    c, o = lines()
    m = fibre_mesh(c, o, (N, H, W), 8.0, size=4.0, order=2, optimize=False)
    assert m.ele_type == "TET10" and m.cells.shape[1] == 10
    assert (volumes(m.points, m.cells[:, :4]) > 0).all()
    # VTK order: node 4 on edge 0-1, 5 on 1-2, 6 on 0-2, 7 on 0-3, 8 on 1-3, 9 on 2-3
    p = m.points
    edges = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
    for node, (i, j) in zip(range(4, 10), edges, strict=True):
        mid = 0.5 * (p[m.cells[:, i]] + p[m.cells[:, j]])
        edge = np.linalg.norm(p[m.cells[:, i]] - p[m.cells[:, j]], axis=1)
        # straight edges have their node at the midpoint; curved ones (on a fibre) near it
        assert (np.linalg.norm(p[m.cells[:, node]] - mid, axis=1) < 0.25 * edge).all()


def test_files_and_sections(mesh, tmp_path):
    m = mesh
    path = m.save(tmp_path / "mesh")
    assert path.suffix == ".npz"
    back = FeMesh.load(path)
    np.testing.assert_array_equal(back.cells, m.cells)
    assert back.ele_type == "TET4" and back.info == m.info
    with np.load(path) as f:  # what FEAX takes: Mesh(points, cells, ele_type)
        assert str(f["ele_type"]) == "TET4" and f["cells"].shape[1] == 4
    polys, mat = m.section(20.0 + N)  # the middle height
    assert polys.shape[1:] == (4, 2) and len(mat) == len(polys)
    assert set(np.unique(mat)) == {0, 1}
    corners = (~np.isnan(polys[..., 0])).sum(axis=1)
    assert set(np.unique(corners)) <= {3, 4}
    pv = pytest.importorskip("pyvista")
    grid = pv.read(m.save_vtu(tmp_path / "mesh"))
    assert grid.n_cells == m.n_elements and "material" in grid.cell_data


def test_bad_settings():
    c, o = lines()
    with pytest.raises(ValueError):
        fibre_mesh(c, o, (N, H, W), 0.0)
    with pytest.raises(ValueError):
        fibre_mesh(c, o, (N, H, W), 8.0, order=3)
    with pytest.raises(ValueError):
        fibre_mesh(c, o, (N, H, W), 8.0, spacing=(1.0, 1.0, 2.0))
    with pytest.raises(ValueError):
        fibre_mesh(c, o, (N, H, W), 8.0, fibre_size=0.0)
    with pytest.raises(ValueError):
        fibre_mesh(c, o, (N, H, W), 8.0, target_elements=10)


def test_sizes_are_graded_from_the_fibre_surfaces():
    c, o = lines()
    m = fibre_mesh(c, o, (N, H, W), 8.0, size=3.0, fibre_size=4.0, curvature=24,
                   optimize=False)  # fmt: skip
    i = m.info
    assert i["surface_size"] == pytest.approx(np.pi * 8 / 24)
    assert i["size"] == 3.0 and i["fibre_size"] == 4.0 and i["curvature"] == 24
    assert i["mesh_passes"] == 1 and i["target_elements"] is None
    check_conforming(m, ((0, W), (0, H), (0, N)))
    # distance of each element's centre from the nearest fibre surface
    t = m.points[m.cells[:, :4]]
    centre = t.mean(axis=1)
    k = centre[:, 2] - 0.5
    axes = np.stack([np.column_stack([6 + 12 * a + 0.02 * k, 6 + 12 * b - 0.01 * k])
                     for a in range(3) for b in range(3)])  # (fibre, element, row/col)
    to_axis = np.hypot(centre[None, :, 1] - axes[..., 0],
                       centre[None, :, 0] - axes[..., 1]).min(axis=0)  # fmt: skip
    away = np.abs(to_axis - 4.0)
    edge = np.linalg.norm(t[:, [1, 2, 3, 2, 3, 3]] - t[:, [0, 0, 0, 1, 1, 2]], axis=2).mean(1)
    fibre, matrix = m.material == 1, m.material == 0
    at_surface = np.median(edge[(away < 0.7) & fibre])
    assert np.median(edge[(to_axis < 1.5) & fibre]) > 1.4 * at_surface  # coarser cores
    assert np.median(edge[(away > 3) & matrix]) > 1.4 * at_surface  # and matrix away


def test_a_thin_gap_has_elements_across():
    # two fibres 1 px apart: the matrix between them is not a single element thick
    k = np.arange(N) + 0.5
    c = np.vstack([np.column_stack([k, np.full(N, 18.0), np.full(N, x)]) for x in (13.5, 22.5)])
    o = np.arange(0, len(c) + 1, N)
    m = fibre_mesh(c, o, (N, H, W), 8.0, size=3.0, gap=1.0, resolve="shrink",
                   optimize=False)  # fmt: skip
    assert m.info["fibres"] == 2
    p = m.points
    between = (np.abs(p[:, 0] - 18.0) < 0.3) & (np.abs(p[:, 1] - 18.0) < 1.0)
    assert between.sum() > 0  # nodes inside the 1 px gap, not only on its two faces


def test_sizes_are_scaled_to_aim_at_a_number_of_elements():
    c, o = lines()
    c[:, 1:] += np.array([-5.0, 3.0])  # crossing the sides: remeshing keeps them matched
    for target in (20_000, 60_000):
        m = fibre_mesh(c, o, (N, H, W), 8.0, size=2.0, fibre_size=4.0, optimize=False,
                       periodic=True, target_elements=target)  # fmt: skip
        assert abs(m.n_elements / target - 1) <= 0.1 or m.info["mesh_passes"] == 4
        assert abs(m.n_elements / target - 1) <= 0.25
        assert m.info["fibre_size"] == pytest.approx(2 * m.info["size"])
        assert m.info["size"] == pytest.approx(2.0 * m.info["size_scale"])
        assert m.info["mesh_passes"] <= 2  # the grid's estimate starts close
        assert m.info["periodic_pairs"] == len(m.periodic) > 0
        check_conforming(m, ((0, W), (0, H), (0, N)))


def test_elements_are_longer_along_the_fibres_with_an_aspect():
    c, o = lines()
    c[:, 1:] += np.array([-5.0, 3.0])
    kw = dict(size=2.0, fibre_size=4.0, optimize=False, periodic=True)
    one = fibre_mesh(c, o, (N, H, W), 8.0, **kw)
    four = fibre_mesh(c, o, (N, H, W), 8.0, aspect=4.0, order=2, **kw)
    assert four.info["aspect"] == 4.0 and four.ele_type == "TET10"
    assert 2.5 < one.n_elements / four.n_elements < 6.0  # about four times fewer

    def extent(m):  # mean extent of the elements along z over across
        p = m.points[m.cells[:, :4]]
        span = p.max(axis=1) - p.min(axis=1)
        return np.median(span[:, 2] / span[:, :2].mean(axis=1))

    assert extent(four) > 2.5 * extent(one)
    check_conforming(four, ((0, W), (0, H), (0, N)))
    q = four.periodic
    for axis, period in ((0, W), (1, H)):
        s = q[q[:, 2] == axis]
        shift = np.zeros(3)
        shift[axis] = period
        np.testing.assert_allclose(four.points[s[:, 0]] - shift, four.points[s[:, 1]],
                                   atol=1e-9)
    # the midside nodes stretched with the corners: most edges (inside) are straight
    p = four.points[four.cells]
    off = np.linalg.norm(p[:, 4] - 0.5 * (p[:, 0] + p[:, 1]), axis=1)
    assert np.median(off) < 1e-9
    with pytest.raises(ValueError, match="aspect"):
        fibre_mesh(c, o, (N, H, W), 8.0, aspect=0.5)


def test_periodic_mesh_matches_opposite_sides(tmp_path):
    c, o = lines()
    c[:, 1:] += np.array([-5.0, 3.0])  # the grid shifted: fibres cross the sides
    m = fibre_mesh(c, o, (N, H, W), 8.0, size=3.0, optimize=False, periodic=True)
    assert m.info["periodic"] and m.info["periodic_pairs"] == len(m.periodic) > 0
    assert m.info["fibres_doubled"] == 0  # the grid fits across the seams
    check_conforming(m, ((0, W), (0, H), (0, N)))
    p, q = m.points, m.periodic
    for axis, period in ((0, W), (1, H)):
        s = q[q[:, 2] == axis]
        shift = np.zeros(3)
        shift[axis] = period
        # each node on the near side is its partner on the far side, translated
        np.testing.assert_allclose(p[s[:, 0]] - shift, p[s[:, 1]], atol=1e-9)
        near = np.flatnonzero(np.isclose(p[:, axis], 0.0))
        assert set(near) == set(s[:, 1])
    # the fibres cut by a side are the same on the opposite one: equal fibre area
    for axis, period in ((0, W), (1, H)):
        polys = {}
        for value in (0.0, period):
            corners = m.cells[:, :4]
            on = np.isclose(p[corners][..., axis], value).sum(axis=1) == 3
            polys[value] = int((m.material[on] == 1).sum())
        assert polys[0.0] == polys[period] > 0
    back = FeMesh.load(m.save(tmp_path / "periodic"))
    np.testing.assert_array_equal(back.periodic, m.periodic)


def test_periodic_lines_are_continuous_across_the_seams():
    from inspection.plugin.ud_fiber_track.periodic import helmholtz_periodic, periodic_lines

    # Helmholtz on a periodic grid: a constant stays, the mean is kept, waves are damped
    f = np.random.default_rng(0).normal(size=(16, 20))
    u = helmholtz_periodic(f, 2.0, (1.0, 1.0))
    assert u.mean() == pytest.approx(f.mean()) and u.std() < f.std()
    np.testing.assert_allclose(helmholtz_periodic(np.full((8, 8), 3.0), 5.0, (1, 1)), 3.0)
    # two fibres facing each other across the seam x = 0 = W drift apart (opposite
    # directions); a third far inside drifts too
    z = np.arange(21, dtype=float)
    a = np.column_stack([np.full(21, 20.0), 2.0 + 0.1 * (z - 10)])
    b = np.column_stack([np.full(21, 20.0), 58.0 - 0.1 * (z - 10)])
    inner = np.column_stack([np.full(21, 20.0), 30.0 + 0.1 * (z - 10)])
    out, info = periodic_lines(np.stack([a, b, inner]), z, (21, 40, 60), 4.0)
    # near the seam both now move together (their relative motion shrinks a lot)
    before = np.ptp(a[:, 1] - b[:, 1])
    after = np.ptp(out[0, :, 1] - out[1, :, 1])
    assert after < 0.3 * before
    np.testing.assert_allclose(out[2], inner)  # far inside: unchanged
    np.testing.assert_allclose(out[:, 10], np.stack([a, b, inner])[:, 10])  # base kept
    assert info["periodic_fibres_blended"] == 2


def test_fibres_that_would_shrink_below_the_minimum_are_dropped():
    c, o = lines()  # 12 px apart: diameter 12 with a gap of 1 needs 11 (92 %)
    m = fibre_mesh(c, o, (N, H, W), 12.0, size=4.0, gap=1.0, min_diameter=0.95 * 12,
                   optimize=False, resolve="shrink")  # fmt: skip
    assert m.info["fibres_dropped"] > 0 and m.info["min_diameter"] == pytest.approx(11.4)
    assert m.info["smallest_diameter"] >= 11.4 - 1e-9
    check_conforming(m, ((0, W), (0, H), (0, N)))
    with pytest.raises(ValueError):
        fibre_mesh(c, o, (N, H, W), 12.0, min_diameter=13.0)


def test_close_fibres_are_shifted_apart_keeping_their_diameter():
    from inspection.plugin.ud_fiber_track.mesh import _shift_apart

    c, o = lines()  # 12 px apart: diameter 12 with a gap of 1 needs 13
    m = fibre_mesh(c, o, (N, H, W), 12.0, size=4.0, gap=1.0, optimize=False)
    i = m.info
    assert i["resolve"] == "shift" and i["fibres_dropped"] == 0 and i["fibres_shrunk"] == 0
    assert i["fibres_shifted"] > 0 and i["shift_max"] > 0.4
    assert i["smallest_diameter"] == pytest.approx(12.0)
    check_conforming(m, ((0, W), (0, H), (0, N)))
    # the relaxation itself: every pair apart in every section, smooth along z
    z = np.arange(0.0, N + 1, 3.0)
    k = z[None, :, None]
    grid = np.array([[6 + 12 * i, 6 + 12 * j] for i in range(3) for j in range(3)], float)
    cc = grid[:, None, :] + 0.0 * k
    moved, still = _shift_apart(cc, 12.0, 1.0)
    assert len(still) == 0
    for j in range(len(z)):
        dist = np.hypot(*(moved[:, None, j] - moved[None, :, j]).transpose(2, 0, 1))
        assert dist[np.triu_indices(9, 1)].min() >= 13.0 - 1e-6
    with pytest.raises(ValueError):
        fibre_mesh(c, o, (N, H, W), 12.0, resolve="squash")


def test_fibres_never_pass_through_a_corner():
    from inspection.plugin.ud_fiber_track.mesh import _settle_at_sides

    r, margin = 5.0, 1.0
    # crossing both sides at the corner (0, 0), its surface through the corner halfway
    t = np.linspace(-1.0, 1.0, 11)[:, None]
    corner = np.full((11, 2), 3.5) + 0.6 * t  # distance to the corner 4.1 .. 5.8
    for periodic, box in ((False, 40.0), (True, 40.0)):
        c = corner[None].copy()
        out, moved = _settle_at_sides(c, np.array([r]), box, box, margin, periodic)
        a = out[0] if not periodic else np.mod(out[0] + box / 2, box) - box / 2
        dist = np.hypot(a[:, 0], a[:, 1])
        assert moved == 1 and (dist <= r - margin + 1e-9).all()
        assert (np.abs(a) <= r - margin + 1e-9).all()  # still crossing both sides
    # crossing both sides with the corner clear outside it (beyond the band): left there
    c = np.full((1, 11, 2), 4.2)  # distance to the corner 5.94, radius + margin 5.5
    out, moved = _settle_at_sides(c, np.array([r]), 40.0, 40.0, 0.5)
    assert moved == 0 and np.allclose(out, c)


def test_fibres_are_shifted_apart_keeping_clear_of_the_sides():
    from inspection.plugin.ud_fiber_track.mesh import _settle_at_sides, _shift_apart, _Walls

    # one fibre just clear of the side x = 0 (by the margin), one too close beside it:
    # pushed apart freely, the first would move into the band around the side
    a = np.column_stack([np.full(11, 20.0), np.full(11, 6.0)])
    b = np.column_stack([np.full(11, 20.0), np.full(11, 16.3)])
    c = np.stack([a, b])
    radii, margin = np.array([5.0, 5.0]), 1.0
    walls = _Walls(c, radii, 40.0, 40.0, margin)
    moved, still = _shift_apart(c, 10.0, 1.0, walls=walls)
    assert len(still) == 0
    assert (moved[0, :, 1] >= 6.0 - 1e-6).all()  # still clear of the side by the margin
    assert (np.abs(moved[1, :, 1] - moved[0, :, 1]) >= 11.0 - 1e-3).all()
    settled, n = _settle_at_sides(moved, radii, 40.0, 40.0, margin, walls=walls)
    assert np.abs(settled - moved).max() < 1e-6  # nothing left to settle


def test_fibres_never_graze_a_side():
    from inspection.plugin.ud_fiber_track.mesh import _settle_at_sides

    z = np.arange(11)
    # one fibre drifting across the side x = 0 (it grazes it halfway), one far inside
    drift = np.column_stack([np.full(11, 20.0), 6.0 - 0.8 * z])
    inside = np.column_stack([np.full(11, 20.0), 20.0 + 0 * z])
    c = np.stack([drift, inside]).astype(float)
    radii = np.array([4.0, 4.0])
    out, moved = _settle_at_sides(c, radii, 40.0, 40.0, 0.8)
    assert moved == 1
    np.testing.assert_array_equal(out[1], c[1])
    gap = np.abs(out[0, :, 1] - 4.0)  # distance from x = 0 to the radius
    assert gap.min() >= 0.8 - 1e-9
    # periodic: a fibre and its copy one period away settle alike, clear of the seam
    out_p, _ = _settle_at_sides(c, radii, 40.0, 40.0, 0.8, periodic=True)
    far = c.copy()
    far[:, :, 1] += 40.0
    out_f, _ = _settle_at_sides(far, radii, 40.0, 40.0, 0.8, periodic=True)
    np.testing.assert_allclose(out_f - [0.0, 40.0], out_p, atol=1e-9)
    m = np.mod(out_p[0, :, 1], 40.0)
    seam = np.minimum(m, 40.0 - m)
    assert np.abs(seam - 4.0).min() >= 0.8 - 1e-9


def test_a_fibre_drifting_onto_a_side_is_drawn_to_it_gradually():
    from inspection.plugin.ud_fiber_track.mesh import _settle_at_sides, _Walls

    # a fibre drifting slowly across the side x = 0: settled, it approaches the side over
    # a few sections and crosses the band around it in one step of twice the margin,
    # never grazing it, nor moving where it is still far from the side
    zs = np.arange(41) * 10.0
    c = np.column_stack([np.full(41, 20.0), 12.0 - 0.025 * zs])[None]
    r, margin = np.array([5.0]), 1.0
    walls = _Walls(c, r, 40.0, 40.0, margin, zs=zs)
    out, moved = _settle_at_sides(c, r, 40.0, 40.0, margin, walls=walls)
    x = out[0, :, 1]
    assert moved == 1
    assert (np.abs(x - 5.0) >= margin - 1e-9).all()  # no section grazes the side
    assert np.abs(np.diff(x)).max() <= 2 * margin + 1e-9  # the smallest step across
    np.testing.assert_array_equal(x[:15], c[0, :15, 1])  # untouched far from the side
    # settling again changes nothing: the zone does not creep along the fibre
    again, _ = _settle_at_sides(out, r, 40.0, 40.0, margin, walls=walls)
    np.testing.assert_allclose(again, out, atol=1e-9)


def test_periodic_lines_keep_each_fibres_own_waviness():
    from inspection.plugin.ud_fiber_track.periodic import periodic_lines

    # fibres by the seam x = 0 = W all drifting alike, one of them also wavy
    z = np.arange(31, dtype=float)
    lines = []
    for r in (10.0, 20.0, 30.0):
        for col in (2.0, 58.0):
            lines.append(np.column_stack([np.full(31, r), col + 0.05 * (z - 15)]))
    wave = 0.8 * np.sin(z / 4.0)
    lines[2] = lines[2] + np.column_stack([np.zeros(31), wave])
    out, _ = periodic_lines(np.stack(lines), z, (31, 40, 60), 4.0)
    own = out[2, :, 1] - out[0, :, 1]  # against a neighbour with the same smooth motion
    assert np.corrcoef(own - own.mean(), wave - wave.mean())[0, 1] > 0.95
    assert np.ptp(own) > 0.8 * np.ptp(wave)


def test_settling_never_jumps_a_fibre_on_the_seam():
    from inspection.plugin.ud_fiber_track.mesh import _settle_at_sides

    # a fibre whose centre wanders around the seam x = 0 (-0.3 ... 0.3)
    k = np.arange(11)
    c = np.stack([np.column_stack([np.full(11, 20.0), 0.3 * np.sin(k)])])
    out, _ = _settle_at_sides(c, np.array([4.0]), 40.0, 40.0, 0.8, periodic=True)
    assert np.abs(out - c).max() < 1e-9  # it crosses the seam clearly: nothing to move


def test_progress_says_each_step_and_can_stop_it():
    c, o = lines(extra=[(10.0, 10.0, 0.0, 0.0)])  # one fibre too close: moved apart
    seen = []
    fibre_mesh(c, o, (N, H, W), 8.0, size=4.0, optimize=False, periodic=True,
               progress=lambda done, total, text: seen.append((done, total, text)))  # fmt: skip
    texts = [t for *_, t in seen]
    first = {t.split(":")[0].split(" at ")[0] for t in texts}
    for step in ("Placing the fibres", "Making the trajectories periodic across the sides",
                 "Moving fibres apart", "Keeping the fibres clear of the sides",
                 "Building the fibres' surfaces", "Matching the opposite sides",
                 "Meshing in 3D (gmsh)", "Done"):  # fmt: skip
        assert step in first, step
    built = [(d, t) for d, t, text in seen if text.startswith("Building")]
    assert built[0] == (0, 10) and built[-1] == (9, 10)  # fibre by fibre

    class Stop(Exception):
        pass

    def stop(done, total, text):
        if text.startswith("Building"):
            raise Stop

    with pytest.raises(Stop):  # not taken for a gmsh error
        fibre_mesh(c, o, (N, H, W), 8.0, size=4.0, optimize=False, progress=stop)


def random_lines(n_fibres, vf_wanted, seed, side=60.0):
    """Straight fibres at random places, of the diameter giving ``vf_wanted`` with the
    clearance (0.8 px at size 2): too dense to all be pushed apart (a jam)."""
    pts = np.random.default_rng(seed).uniform(0, side, (n_fibres, 2))
    d = np.sqrt(vf_wanted * side * side * 4 / np.pi / n_fibres) - 0.8
    k = np.arange(N) + 0.5
    c = np.vstack([np.column_stack([k, np.full(N, y), np.full(N, x)]) for y, x in pts])
    return c, np.arange(0, len(c) + 1, N), d


def test_a_jam_is_thinned_out():
    from inspection.plugin.ud_fiber_track import mesh as M

    c, o, d = random_lines(40, 0.75, 1)
    c0 = M._lines_at(c, o, np.linspace(0, N, 4))
    assert len(M._shift_apart(c0, d, 0.8, (60.0, 60.0))[1])  # jammed as it is
    m = fibre_mesh(c, o, (N, 60, 60), d, size=2.0, optimize=False, periodic=True)
    assert 1 <= m.info["fibres_thinned"] <= 2  # at most 5 % of 40
    assert m.info["fibres"] == 40 - m.info["fibres_dropped"]


def test_thinning_takes_the_strays_never_both_of_a_pair():
    from inspection.plugin.ud_fiber_track.mesh import _thinning

    pairs = np.array([[0, 1], [1, 2], [3, 4]])
    stray = np.array([0.1, 0.9, 0.5, 0.2, 0.3])
    assert _thinning(pairs, stray, 3).tolist() == [1, 4]  # 2 and 0 pair with 1, 3 with 4
    assert _thinning(pairs, stray, 1).tolist() == [1]


def test_a_hopeless_jam_stops_the_mesh():
    c, o, d = random_lines(40, 0.85, 2)  # none doubled across the sides
    with pytest.raises(ValueError, match="packed too densely"):
        fibre_mesh(c, o, (N, 60, 60), d, size=2.0, optimize=False, periodic=True)


def grid_with(extra, side=100.0, d=8.0):
    """(F, Z, 2) straight lines: a square grid of spacing 10 at 5, 15, ... 95, and
    ``extra`` (row, column) added; with the sections and the shape."""
    k = np.arange(5.0, side, 10.0)
    pts = np.array([(y, x) for y in k for x in k] + [extra])
    z = np.linspace(0.0, N, 5)
    return np.repeat(pts[:, None], len(z), axis=1), z, (N, int(side), int(side)), d


def test_a_fibre_doubled_across_a_side_is_dropped():
    from inspection.plugin.ud_fiber_track.mesh import _doubled

    # its copy (at column 2) falls within d / 2 of the grid's fibre at (45, 5)
    c, z, shape, d = grid_with((45.0, 102.0))
    drop = _doubled(c, z, shape, d, d + 0.8)
    assert len(drop) == 1 and drop[0] in (40, len(c) - 1)  # one of the two, not both


def test_fibres_only_close_across_a_side_are_kept():
    from inspection.plugin.ud_fiber_track.mesh import _doubled

    c, z, shape, d = grid_with((45.0, 100.5))  # its copy 4.5 px from (45, 5): > d / 2
    assert len(_doubled(c, z, shape, d, d + 0.8)) == 0
