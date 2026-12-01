"""Structure tensor and orientation against the STG reference (tests/data)."""

import pathlib

import numpy as np
import pytest

from inspection.orientation import (
    angle_to,
    anisotropy,
    fiber_direction,
    mean_direction,
    polar_azimuth,
    projected_tilts,
)
from inspection.structure_tensor import structure_tensor

REF = np.load(pathlib.Path(__file__).parent / "data" / "reference_orientation.npz")
DEG = 0.01  # angle tolerance against STG, degrees


@pytest.fixture(scope="module")
def tensor():
    return structure_tensor(REF["volume"], sigma=float(REF["sigma"]))


@pytest.fixture(scope="module")
def direction(tensor):
    return fiber_direction(tensor)


def _angle_between(u, v):
    """Angle between directions (sign ignored); atan2 stays accurate near 0, arccos does not."""
    u = u.astype(np.float64) / np.linalg.norm(u.astype(np.float64), axis=0)
    v = v.astype(np.float64) / np.linalg.norm(v.astype(np.float64), axis=0)
    cross = np.linalg.norm(np.cross(u, v, axis=0), axis=0)
    return np.degrees(np.arctan2(cross, np.abs(np.sum(u * v, axis=0))))


# --- structure tensor -------------------------------------------------------------------


def test_tensor_matches_stg(tensor):
    ref = REF["tensor"]
    assert tensor.dtype == np.float32 and tensor.shape == ref.shape
    np.testing.assert_allclose(tensor, ref, rtol=1e-5, atol=1e-5 * np.abs(ref).max())


@pytest.mark.parametrize("chunk_size, workers", [(5, 1), (7, 3), (1, 2), (100, 1)])
def test_chunking_is_exact(tensor, chunk_size, workers):
    got = structure_tensor(
        REF["volume"], sigma=float(REF["sigma"]), chunk_size=chunk_size, workers=workers
    )
    np.testing.assert_array_equal(got, tensor)


def test_tensor_rejects_bad_input():
    with pytest.raises(ValueError):
        structure_tensor(np.zeros((4, 4)), sigma=1.0)
    with pytest.raises(ValueError):
        structure_tensor(np.zeros((4, 4, 4)), sigma=0.0)
    with pytest.raises(ValueError):
        structure_tensor(np.zeros((4, 4, 4)), sigma=1.0, mode="wrap", chunk_size=2)


# --- eigen-analysis ---------------------------------------------------------------------


def test_vector_matches_stg(direction):
    v = direction.vector
    assert v.dtype == np.float32 and v.shape == REF["vector"].shape
    assert np.all(v[0] >= 0)
    np.testing.assert_allclose(np.linalg.norm(v.astype(np.float64), axis=0), 1.0, atol=1e-6)
    assert _angle_between(v, REF["vector"]).max() < DEG


def test_eigenvalues(tensor, direction):
    rng = np.random.default_rng(0)
    flat = tensor.reshape(6, -1).astype(np.float64)
    lam = direction.eigenvalues.reshape(3, -1)
    for i in rng.choice(flat.shape[1], 200, replace=False):
        a, b, c, d, e, f = flat[:, i]
        w = np.linalg.eigvalsh(np.array([[a, b, c], [b, d, e], [c, e, f]]))
        np.testing.assert_allclose(lam[:, i], w, rtol=1e-5, atol=1e-6 * w[-1])


def test_anisotropy_matches_stg(direction):
    np.testing.assert_allclose(anisotropy(direction.eigenvalues), REF["anisotropy"], atol=1e-5)


def test_isotropic_tensor():
    t = np.zeros((6, 2, 1, 1), dtype=np.float32)
    t[[0, 3, 5], 1] = 4.0  # 4 I
    d = fiber_direction(t)
    np.testing.assert_array_equal(d.vector[:, :, 0, 0], [[1, 1], [0, 0], [0, 0]])
    np.testing.assert_array_equal(anisotropy(d.eigenvalues).ravel(), [0, 0])


# --- angles -----------------------------------------------------------------------------


def test_polar_azimuth_match_stg(direction):
    theta, phi = polar_azimuth(direction.vector)
    assert np.abs(theta - REF["polar"]).max() < DEG
    dphi = (phi - REF["azimuth"] + 180.0) % 360.0 - 180.0  # STG: 0-360, here (-180, 180]
    assert np.abs(dphi).max() < 10 * DEG  # azimuth error ~ direction error / sin(theta)
    assert theta.min() >= 0 and theta.max() <= 90 and phi.min() >= -180 and phi.max() <= 180


def test_projected_tilts_match_stg(direction):
    t0, t1 = projected_tilts(direction.vector)
    assert np.abs(t0 - REF["tilt_d0"]).max() < DEG
    assert np.abs(t1 - REF["tilt_d1"]).max() < DEG


def test_angle_to_matches_stg(direction):
    got = angle_to(direction.vector, [1.0, 0.0, 0.0])
    assert np.abs(got - REF["ref_angle"]).max() < DEG
    np.testing.assert_array_equal(angle_to(direction.vector, [-2.0, 0.0, 0.0]), got)


def test_known_directions_recovered(direction):
    a = np.arange(direction.vector.shape[1])[:, None, None]
    i0 = np.arange(direction.vector.shape[3])[None, None, :]
    inner = (a >= 4) & (a < direction.vector.shape[1] - 4)
    for name, cols in (("dir_left", (i0 >= 4) & (i0 < 12)), ("dir_right", (i0 >= 20) & (i0 < 28))):
        mask = np.broadcast_to(inner & cols, direction.vector.shape[1:])
        u = REF[name] / np.linalg.norm(REF[name])
        assert _angle_between(mean_direction(direction.vector, mask), u) < 1.0


def test_mean_direction_ignores_sign(direction):
    v = direction.vector.copy()
    v[:, ::2] *= -1.0
    np.testing.assert_allclose(mean_direction(v), mean_direction(direction.vector), atol=1e-12)
    m = mean_direction(direction.vector)
    assert m[0] >= 0 and np.linalg.norm(m) == pytest.approx(1.0)
