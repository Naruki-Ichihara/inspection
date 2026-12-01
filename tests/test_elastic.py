"""Orientation-averaged elastic properties: closed form against brute force, and limits."""

import numpy as np
import pytest

from inspection.plugin.composites import elastic, material
from inspection.plugin.composites.elastic import _ply_compliance, _to_tensor, _to_voigt

M = material.load("IM7/8552")
RNG = np.random.default_rng(0)


def _misaligned(n, std_deg, axis=(1.0, 0.0, 0.0)):
    """Unit vectors around `axis` with Gaussian polar angle and uniform azimuth."""
    th = np.deg2rad(np.abs(RNG.normal(0.0, std_deg, n)))
    ph = RNG.uniform(0.0, 2 * np.pi, n)
    local = np.stack([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)])
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    b = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [0.0, 1.0, 0.0])
    b /= np.linalg.norm(b)
    R = np.array([a, b, np.cross(a, b)]).T
    return R @ local


def _rotation_to(v):
    """A rotation taking e1 to v (the azimuth about v is irrelevant for a transversely
    isotropic tensor)."""
    v = v / np.linalg.norm(v)
    t = np.array([0.0, 1.0, 0.0]) if abs(v[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
    b = np.cross(v, t)
    b /= np.linalg.norm(b)
    return np.array([v, b, np.cross(v, b)]).T


def _brute(v, compliance):
    """Average of the rotated ply tensor, voxel by voxel."""
    S = _ply_compliance(M)
    T = _to_tensor(S if compliance else np.linalg.inv(S), compliance)
    acc = np.zeros_like(T)
    for k in range(v.shape[1]):
        Q = _rotation_to(v[:, k])
        acc += np.einsum("ai,bj,ck,dl,ijkl->abcd", Q, Q, Q, Q, T)
    return _to_voigt(acc / v.shape[1], compliance)


def test_aligned_recovers_ply_constants():
    v = np.tile([[1.0], [0.0], [0.0]], (1, 50))
    r = elastic.from_directions(M, v, frame="array")
    for b in (r.voigt, r.reuss):
        assert b.E1 == pytest.approx(M.ply.E1, rel=1e-12)
        assert b.E2 == pytest.approx(M.ply.E2, rel=1e-12)
        assert b.E3 == pytest.approx(M.ply.E2, rel=1e-12)
        assert b.G12 == pytest.approx(M.shear_law.G12, rel=1e-12)
        assert b.G13 == pytest.approx(M.shear_law.G12, rel=1e-12)
        assert b.G23 == pytest.approx(M.ply.G23, rel=1e-6)
        assert b.nu12 == pytest.approx(M.ply.nu12, rel=1e-12)
        assert b.nu23 == pytest.approx(M.ply.nu23, rel=1e-12)


@pytest.mark.parametrize("axis", [(1.0, 0.0, 0.0), (1.0, 0.3, -0.2)])
def test_closed_form_equals_brute_force(axis):
    v = _misaligned(300, 8.0, axis)
    r = elastic.from_directions(M, v, frame="array")
    np.testing.assert_allclose(r.voigt.stiffness, _brute(v, False), rtol=1e-10, atol=1e-6)
    np.testing.assert_allclose(r.reuss.compliance, _brute(v, True), rtol=1e-10, atol=1e-16)


def test_voigt_is_stiffer_than_reuss():
    r = elastic.from_directions(M, _misaligned(5000, 5.0))
    assert np.linalg.eigvalsh(r.voigt.stiffness - r.reuss.stiffness).min() > -1e-6
    for k in ("E1", "E2", "E3", "G12", "G13", "G23"):
        assert getattr(r.voigt, k) >= getattr(r.reuss, k)


def test_spread_lowers_E1_and_widens_bounds():
    narrow = elastic.from_directions(M, _misaligned(20000, 1.0))
    wide = elastic.from_directions(M, _misaligned(20000, 5.0))
    assert wide.reuss.E1 < narrow.reuss.E1 < M.ply.E1
    assert wide.voigt.E1 < narrow.voigt.E1
    gap = lambda r: r.voigt.G12 - r.reuss.G12  # noqa: E731
    assert gap(wide) > gap(narrow)


def test_mean_frame_removes_a_rigid_tilt():
    """A tilted specimen gives the same constants in the mean frame as an aligned one."""
    straight = elastic.from_directions(M, _misaligned(20000, 3.0))
    tilted = elastic.from_directions(M, _misaligned(20000, 3.0, axis=(1.0, 0.2, 0.1)))
    assert tilted.reuss.E1 == pytest.approx(straight.reuss.E1, rel=2e-3)
    np.testing.assert_allclose(
        tilted.frame[0], np.array([1.0, 0.2, 0.1]) / np.linalg.norm([1.0, 0.2, 0.1]), atol=2e-3
    )
    in_array = elastic.from_directions(
        M, _misaligned(20000, 3.0, axis=(1.0, 0.2, 0.1)), frame="array"
    )
    assert in_array.reuss.E1 < 0.95 * tilted.reuss.E1


def test_mask_and_sign():
    v = _misaligned(1000, 4.0).reshape(3, 10, 100)
    mask = np.zeros((10, 100), dtype=bool)
    mask[:5] = True
    a = elastic.from_directions(M, v, mask=mask, frame="array")
    b = elastic.from_directions(M, v[:, :5].reshape(3, -1), frame="array")
    np.testing.assert_allclose(a.voigt.stiffness, b.voigt.stiffness, rtol=1e-12)
    flipped = v.copy()
    flipped[:, ::2] *= -1.0
    c = elastic.from_directions(M, flipped, frame="array")
    d = elastic.from_directions(M, v, frame="array")
    np.testing.assert_allclose(c.reuss.compliance, d.reuss.compliance, rtol=1e-12)


def test_errors():
    with pytest.raises(ValueError, match="frame"):
        elastic.from_directions(M, _misaligned(10, 1.0), frame="lab")
    with pytest.raises(ValueError, match="no voxels"):
        elastic.from_directions(M, _misaligned(10, 1.0), mask=np.zeros(10, dtype=bool))
