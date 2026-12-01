"""Otsu threshold against scikit-image (tests/data), and binarize."""

import pathlib

import numpy as np
import pytest

from inspection.segmentation import binarize, otsu_threshold

REF = np.load(pathlib.Path(__file__).parent / "data" / "reference_otsu.npz")
CASES = ["uint8", "uint16", "int16", "float32", "float64"]


@pytest.mark.parametrize("name", CASES)
def test_matches_skimage(name):
    assert otsu_threshold(REF[f"{name}_volume"]) == REF[f"{name}_threshold"]


@pytest.mark.parametrize("name", CASES)
def test_mask_matches_skimage(name):
    got = otsu_threshold(REF[f"{name}_volume"], mask=REF["mask"])
    assert got == REF[f"{name}_masked_threshold"]


def test_constant_volume():
    assert otsu_threshold(np.full((3, 3, 3), 7, dtype=np.uint8)) == 7.0


def test_errors():
    vol = REF["uint8_volume"]
    with pytest.raises(ValueError, match="mask shape"):
        otsu_threshold(vol, mask=np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="no voxels"):
        otsu_threshold(vol, mask=np.zeros(vol.shape, dtype=bool))
    with pytest.raises(ValueError, match="non-finite"):
        otsu_threshold(np.array([0.0, 1.0, np.nan]))


def test_binarize_sides():
    vol = REF["uint8_volume"]
    t = otsu_threshold(vol)
    bright, dark = binarize(vol, t), binarize(vol, t, dark=True)
    assert bright.dtype == bool and bright.shape == vol.shape
    np.testing.assert_array_equal(bright, vol > t)
    np.testing.assert_array_equal(dark, vol < t)
    assert not np.any(bright & dark)
