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
