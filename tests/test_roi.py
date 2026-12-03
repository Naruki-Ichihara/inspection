"""Regions of interest: bounds, masks and crops."""

import numpy as np
import pytest

from inspection.roi import Box, Cylinder, Prism, in_plane_axes

SHAPE = (10, 20, 30)


def test_in_plane_axes():
    assert in_plane_axes(0) == (1, 2)
    assert in_plane_axes(1) == (0, 2)
    assert in_plane_axes(2) == (0, 1)


def test_box_crop_is_a_view():
    vol = np.arange(np.prod(SHAPE)).reshape(SHAPE)
    sub, mask = Box("b", z=(2, 8), y=(3, 9), x=(5, 25)).crop(vol)
    np.testing.assert_array_equal(sub, vol[2:8, 3:9, 5:25])
    assert np.shares_memory(sub, vol)
    assert mask.shape == sub.shape and mask.all()


def test_box_is_clipped_to_the_volume():
    b = Box("b", z=(-5, 4), y=(10, 99), x=(0, 30)).bounds(SHAPE)
    assert b == (slice(0, 4), slice(10, 20), slice(0, 30))


def test_cylinder_mask_counts_voxel_centres():
    c = Cylinder("c", axis=0, range=(0, 10), center=(10.0, 15.0), radius=5.0)
    sec = c.section(SHAPE)
    u = np.arange(5, 15) + 0.5
    w = np.arange(10, 20) + 0.5
    expected = (u[:, None] - 10.0) ** 2 + (w[None, :] - 15.0) ** 2 <= 25.0
    np.testing.assert_array_equal(sec, expected)
    assert c.voxel_count(SHAPE) == expected.sum() * 10


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_mask_is_the_section_along_the_axis(axis):
    c = Cylinder("c", axis=axis, range=(1, 6), center=(4.0, 5.0), radius=3.0)
    mask = c.mask(SHAPE)
    assert mask.shape[axis] == 5
    for k in range(5):
        np.testing.assert_array_equal(np.take(mask, k, axis=axis), c.section(SHAPE))
    assert not mask.flags.writeable  # a broadcast view, one section of memory


def test_prism_triangle():
    p = Prism("p", axis=1, range=(0, 5), vertices=[(0, 0), (0, 10), (10, 0)])
    sec = p.section(SHAPE)  # (z, x)
    u = np.arange(sec.shape[0]) + 0.5
    w = np.arange(sec.shape[1]) + 0.5
    np.testing.assert_array_equal(sec, (u[:, None] + w[None, :]) < 10.0)
    assert p.bounds(SHAPE)[1] == slice(0, 5)


def test_prism_needs_three_vertices():
    p = Prism("p", axis=0, range=(0, 10), vertices=[(1, 1), (5, 5)])
    assert p.voxel_count(SHAPE) == 0


def test_rois_are_values():
    a = Box("a", z=(0, 1), y=(0, 1), x=(0, 1))
    assert a == Box("a", z=(0, 1), y=(0, 1), x=(0, 1))
    assert hash(a) == hash(Box("a", z=(0, 1), y=(0, 1), x=(0, 1)))


def test_slices_along_any_axis():
    vol = np.arange(10 * 30 * 30, dtype=float).reshape(10, 30, 30)
    roi = Cylinder("c", axis=0, range=(2, 8), center=(15, 15), radius=10)
    stack, mask = roi.slices(vol)  # along its axis: one cross-section
    assert stack.shape == (6, 20, 20) and mask.shape == (20, 20)
    np.testing.assert_array_equal(stack[0], vol[2, 5:25, 5:25])
    stack, mask = roi.slices(vol, axis=1)  # along y: (y, z, x), a mask per slice
    assert stack.shape == (20, 6, 20) and mask.shape == (20, 6, 20)
    np.testing.assert_array_equal(stack[3], vol[2:8, 8, 5:25])
    np.testing.assert_array_equal(mask[3], roi.mask(vol.shape)[:, 3, :])
    assert mask[0].sum() < mask[10].sum()  # the circle is narrower near its edge
    with pytest.raises(ValueError):
        roi.slices(vol, axis=3)


def test_round_trip_through_files(tmp_path):
    from inspection.roi import from_dict, load_rois, save_rois, to_dict

    rois = [
        Box("b", z=(0, 4), y=(1, 5), x=(2, 6)),
        Cylinder("c", axis=1, range=(2, 9), center=(3.5, 4.0), radius=2.5),
        Prism("p", axis=2, range=(0, 3), vertices=((0, 0), (5, 0.5), (2, 4))),
    ]
    for r in rois:
        assert from_dict(to_dict(r)) == r
    path = tmp_path / "regions.json"
    save_rois(path, rois, shape=(10, 20, 30))
    back, shape = load_rois(path)
    assert back == rois and shape == (10, 20, 30)
    with pytest.raises(ValueError):
        from_dict({"kind": "sphere", "name": "s"})
