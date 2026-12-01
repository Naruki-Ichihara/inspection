"""Misalignment-distribution strength against STG (Gaussian, tests/data) and consistency."""

import pathlib

import numpy as np
import pytest

from inspection.plugin.composites import material, strength

R = np.load(pathlib.Path(__file__).parent / "data" / "reference_strength.npz")
S = strength.Settings(
    max_shear_stress=float(R["settings"][0]), shear_stress_step=float(R["settings"][1])
)


@pytest.mark.parametrize("i", range(4))
def test_gaussian_curve_matches_stg(i):
    mean, std = R[f"case{i}"]
    r = strength.from_gaussian(material.load(str(R[f"case{i}_material"])), mean, std, S)
    np.testing.assert_allclose(-r.stress, R[f"case{i}_stress"], rtol=1e-10, atol=1e-9)
    np.testing.assert_array_equal(-r.strain, R[f"case{i}_strain"])
    assert -r.strength == pytest.approx(np.max(R[f"case{i}_stress"]), rel=1e-12)
    assert r.strength < 0 and r.ultimate_strain < 0


def test_weights_sum_to_one():
    m = material.load("IM7/8552")
    assert strength.from_gaussian(m, 1.5, 0.8, S).weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert strength.from_gaussian(m, 2.0, 0.0, S).weights.sum() == 1.0


def test_measured_matches_gaussian_of_the_same_distribution():
    """The two inputs share the binning, so a large sample reproduces the Gaussian."""
    m = material.load("IM7/8552")
    angles = np.random.default_rng(0).normal(1.5, 0.8, 2_000_000)  # signed: |theta| is used
    a = strength.from_angles(m, angles, settings=S)
    g = strength.from_gaussian(m, 1.5, 0.8, S)
    assert a.strength == pytest.approx(g.strength, rel=1e-3)


def test_mask():
    m = material.load("IM7/8552")
    angles = np.full((4, 5), 1.0)
    angles[:, 0] = 15.0
    mask = np.ones_like(angles, dtype=bool)
    mask[:, 0] = False
    np.testing.assert_array_equal(
        strength.from_angles(m, angles, mask=mask, settings=S).stress,
        strength.from_angles(m, np.full(16, 1.0), settings=S).stress,
    )


def test_errors():
    m = material.load("IM7/8552")
    with pytest.raises(ValueError, match="max_angle"):
        strength.from_angles(m, np.full(10, 30.0), settings=S)
    with pytest.raises(ValueError, match="max_shear_stress"):
        strength.from_gaussian(m, 1.5, 0.8, strength.Settings(max_shear_stress=100.0))
    with pytest.raises(ValueError, match="non-negative"):
        strength.from_gaussian(m, 1.5, -1.0, S)
