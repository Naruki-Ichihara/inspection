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


# --- splitting touching objects -------------------------------------------------------

from inspection.segmentation import (  # noqa: E402
    distance_markers,
    split,
    split_stack,
    watershed,
)


def disk(shape, cy, cx, r):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 < r * r


def test_watershed_two_basins():
    # a 1D-like valley pair along x: minima at x = 3 and x = 12, ridge at x = 8
    x = np.arange(16, dtype=float)
    surface = np.tile(np.minimum(np.abs(x - 3), np.abs(x - 12)), (5, 1))
    markers = np.zeros((5, 16), np.int32)
    markers[2, 3], markers[2, 12] = 1, 2
    lab = watershed(surface, markers)
    assert (lab[:, :8] == 1).all() and (lab[:, 8:] == 2).all()


def test_watershed_mask_and_unreachable():
    surface = np.zeros((5, 9))
    markers = np.zeros((5, 9), np.int32)
    markers[2, 1] = 1
    mask = np.ones((5, 9), bool)
    mask[:, 4] = False  # a wall: the right part cannot be reached
    lab = watershed(surface, markers, mask)
    assert (lab[:, :4] == 1).all() and (lab[:, 4:] == 0).all()


def test_watershed_errors():
    with pytest.raises(ValueError):
        watershed(np.zeros((3, 3)), np.zeros((3, 4), np.int32))
    with pytest.raises(ValueError):
        watershed(np.zeros((3, 3)), np.zeros((3, 3), np.int32), np.ones((2, 2), bool))


def test_split_touching_disks():
    two = disk((24, 40), 12, 11, 8) | disk((24, 40), 12, 25, 8)
    lab = split(two, min_distance=3)
    assert lab.dtype == np.int32 and lab.max() == 2
    assert (lab > 0).sum() == two.sum() and not lab[~two].any()
    left, right = lab[12, 6], lab[12, 30]
    assert left != right and left > 0 and right > 0
    # a large min_distance merges the two centres into one object
    assert split(two, min_distance=20).max() == 1


def test_split_keeps_every_object():
    # a speck right next to a big disk: its maximum is suppressed by the disk's, but it
    # still gets a label of its own (nothing is removed)
    img = disk((30, 30), 15, 12, 9)
    img[15, 24] = True  # 3 px from the disk edge, not connected (gap at x = 22, 23)
    lab = split(img, min_distance=6)
    assert lab.max() == 2 and lab[15, 24] != lab[15, 12]
    assert (lab > 0).sum() == img.sum()


def test_distance_markers_groups_plateaus():
    d = np.zeros((7, 12))
    d[3, 2:10] = 5.0  # a flat ridge: one marker, not eight
    assert distance_markers(d, min_distance=2).max() == 1
    assert not distance_markers(np.zeros((4, 4)), 2).any()
    with pytest.raises(ValueError):
        distance_markers(d, 0)


def test_split_stack_unique_labels():
    s = np.stack([disk((20, 20), 10, 10, 6), disk((20, 20), 5, 5, 3) | disk((20, 20), 14, 14, 3)])
    calls = []
    lab = split_stack(s, 2, progress=lambda d, t: calls.append((d, t)))
    assert calls == [(1, 2), (2, 2)]
    assert set(np.unique(lab[0])) == {0, 1} and set(np.unique(lab[1])) == {0, 2, 3}
    cc = split_stack(s, None)  # connected components only
    np.testing.assert_array_equal(cc > 0, s)
    assert cc.max() == 3


def test_watershed_matches_skimage():
    skseg = pytest.importorskip("skimage.segmentation")
    from scipy import ndimage

    rng = np.random.default_rng(0)
    img = np.zeros((120, 120), bool)
    for cy, cx in rng.uniform(8, 112, (40, 2)):
        img |= disk(img.shape, cy, cx, rng.uniform(4, 7))
    d = ndimage.distance_transform_edt(img)
    markers = distance_markers(d, 3)
    ours = watershed(-d, markers, img)
    ref = skseg.watershed(-d, markers, mask=img, connectivity=2)
    assert np.mean(ours[img] == ref[img]) > 0.99  # ties of equal height may differ


def test_markers_never_join_separate_objects():
    # equal disks far apart: a huge min_distance must not give them one shared marker
    img = disk((30, 60), 15, 12, 6) | disk((30, 60), 15, 45, 6)
    lab = split(img, min_distance=40)
    assert lab.max() == 2 and lab[15, 12] != lab[15, 45]


def test_split_by_probability_uses_the_centres():
    from inspection.segmentation import probability_markers, split_by_probability

    # two disks overlapping so much that the distance map has a single maximum
    img = disk((24, 40), 12, 16, 8) | disk((24, 40), 12, 22, 8)
    assert split(img, min_distance=4).max() == 1
    yy, xx = np.mgrid[:24, :40] + 0.5
    prob = np.exp(-((yy - 12) ** 2 + (xx - 16) ** 2) / 4)
    prob += np.exp(-((yy - 12) ** 2 + (xx - 22) ** 2) / 4)
    lab = split_by_probability(img, prob, min_distance=4)
    assert lab.max() == 2 and (lab > 0).sum() == img.sum()
    assert lab[12, 12] != lab[12, 27]
    # an object with no centre keeps a label; low probability gives no marker
    speck = img.copy()
    speck[2, 2] = True
    assert split_by_probability(speck, prob, 4).max() == 3
    assert not probability_markers(prob * 0.1, 4, threshold=0.3).any()
    with pytest.raises(ValueError):
        split_by_probability(img, prob[:5], 4)


def test_split_at_peaks_keeps_a_faint_peak_and_drops_a_flat_speck():
    from inspection.segmentation import split_at_peaks

    yy, xx = np.mgrid[:24, :48] + 0.5

    def bump(cy, cx, height, width=3.0):
        return height * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * width**2))

    # two touching fibres, a faint one (below 0.5 everywhere but its peak) and a flat
    # speck of the body's level with no peak above the threshold
    p = bump(12, 8, 0.9) + bump(12, 15, 0.9) + bump(12, 34, 0.55)
    p[2:4, 44:46] = 0.42
    lab = split_at_peaks(p, min_distance=3, peak=0.5, body=0.4)
    assert lab.max() == 3
    assert len({lab[12, 8], lab[12, 15], lab[12, 34]}) == 3 and lab[12, 34] > 0
    assert lab[2, 44] == 0  # the speck: body but no peak
    assert (lab[p < 0.4] == 0).all()  # nothing below the body threshold
    # a peak below the threshold is no cross-section
    assert split_at_peaks(bump(12, 24, 0.45), 3, peak=0.5, body=0.4).max() == 0
    with pytest.raises(ValueError):
        split_at_peaks(p, 3, peak=0.4, body=0.5)
    with pytest.raises(ValueError):
        split_at_peaks(p[None], 3)
