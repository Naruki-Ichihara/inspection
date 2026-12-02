"""Axis transforms: applying, composing, and placing slices while reading."""

import itertools

import numpy as np
import pytest
import tifffile

from inspection.io import read_sequence, read_volume
from inspection.volume import AxisTransform

ALL = [
    AxisTransform(order, flip)
    for order in itertools.permutations(range(3))
    for flip in itertools.product([False, True], repeat=3)
]
V = np.arange(5 * 6 * 7).reshape(5, 6, 7)


@pytest.mark.parametrize("t", ALL, ids=str)
def test_place_builds_apply(t):
    out = np.empty(t.shape(V.shape), V.dtype)
    for i, image in enumerate(V):
        t.place(out, i, image)
    np.testing.assert_array_equal(out, t.apply(V))


def test_apply_definition():
    t = AxisTransform((2, 0, 1), (True, False, True))
    np.testing.assert_array_equal(t.apply(V), np.transpose(V, (2, 0, 1))[::-1, :, ::-1])
    assert t.spacing((1.0, 2.0, 3.0)) == (3.0, 1.0, 2.0)


def test_then_composes():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = (ALL[i] for i in rng.integers(0, len(ALL), 2))
        np.testing.assert_array_equal(a.then(b).apply(V), b.apply(a.apply(V)))


def test_swap_twice_and_flip_twice_are_identity():
    assert AxisTransform.swap(0, 2).then(AxisTransform.swap(0, 2)).is_identity
    assert AxisTransform.flipped(1).then(AxisTransform.flipped(1)).is_identity


def test_describe():
    t = AxisTransform.swap(0, 1).then(AxisTransform.flipped(2))
    assert t.describe() == "z←y, y←z, x←−x"


def test_invalid():
    with pytest.raises(ValueError):
        AxisTransform((0, 0, 1))


@pytest.mark.parametrize("t", ALL[::5], ids=str)
def test_readers_transform_while_reading(tmp_path, t):
    for i, im in enumerate(V.astype(np.uint16)):
        tifffile.imwrite(tmp_path / f"s{i}.tif", im)
    tifffile.imwrite(tmp_path / "vol.tif", V.astype(np.uint16))
    crop = (slice(1, 5), slice(2, 7))
    expected = t.apply(V[:, 1:5, 2:7])
    np.testing.assert_array_equal(
        read_sequence(tmp_path / "s*.tif", crop=crop, transform=t), expected
    )
    np.testing.assert_array_equal(
        read_volume(tmp_path / "vol.tif", crop=crop, transform=t), expected
    )
