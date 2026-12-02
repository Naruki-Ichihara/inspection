"""Histogram counts and normalisation of the Data window (no Qt)."""

import numpy as np
import pytest

from inspection.gui import histograms as H

RNG = np.random.default_rng(0)


def test_hist1d_density_integrates_to_one_and_ignores_nan():
    v = RNG.normal(0, 2, 10000).astype(np.float32)
    v[:100] = np.nan
    edges, counts, total = H.hist1d_counts(v, 50, (-10, 10))
    assert total == counts.sum() <= 9900
    dens = H.normalise(counts, np.diff(edges), total, "density")
    assert np.sum(dens * np.diff(edges)) == pytest.approx(1.0)
    assert H.normalise(counts, np.diff(edges), total, "percent").sum() == pytest.approx(100.0)
    np.testing.assert_array_equal(H.normalise(counts, 1.0, total, "count"), counts)


def test_hist2d_density():
    tx, ty = RNG.normal(0, 1, (2, 5000))
    edges, counts, total = H.hist2d_counts(tx, ty, 40, 5.0)
    cell = (edges[1] - edges[0]) ** 2
    assert np.sum(H.normalise(counts, cell, total, "density") * cell) == pytest.approx(1.0)


def test_equal_area_rim_and_direction():
    u, w = H.equal_area(np.array([30.0, 30.0]), np.array([0.0, 90.0]), theta_max=30.0)
    np.testing.assert_allclose(u, [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(w, [0.0, 1.0], atol=1e-12)  # +y is phi = 90


def test_equal_area_preserves_area():
    # uniform directions on the hemisphere fill the disk uniformly
    z = RNG.uniform(0, 1, 200000)
    theta = np.degrees(np.arccos(z))
    phi = RNG.uniform(-180, 180, z.size)
    _, counts, total = H.pole_counts(theta, phi, 10, 90.0)
    inner = counts[3:7, 3:7]  # cells well inside the disk
    assert inner.std() / inner.mean() < 0.05


def test_pole_total_counts_directions_outside_the_disk():
    theta = np.array([1.0, 2.0, 50.0])
    _, counts, total = H.pole_counts(theta, np.zeros(3), 8, theta_max=10.0)
    assert total == 3 and counts.sum() == 2


def test_available():
    assert H.available("tilt2d", ["tilt_x", "tilt_y"])
    assert not H.available("tilt2d", ["tilt_x"])
    assert H.available("pole", ["theta", "phi", "angle"])
    assert H.available("hist1d", ["anisotropy"])
