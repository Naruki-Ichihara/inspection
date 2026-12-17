"""GKM and near-surface model against the paper's computations (tests/data).

The reference is in the paper scripts' convention (compression positive, strains in %);
inspection is tension positive with strains as fractions.
"""

import pathlib

import numpy as np
import pytest
from scipy.integrate import simpson

from inspection.plugin.composites import gkm, material, nsm

R = np.load(pathlib.Path(__file__).parent / "data" / "reference_gkm.npz")
M = material.load("IM7/8552")
SETTINGS = gkm.Settings(
    **{
        k[len("settings_") :]: (int(R[k]) if k.startswith("settings_n_") else float(R[k]))
        for k in R.files
        if k.startswith("settings_")
    }
)
RTOL = 1e-5


def _close(got, ref, rtol=RTOL):
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=0)


@pytest.fixture(scope="module")
def bends():
    out = {}
    for i in range(3):
        h, phi = R[f"bend{i}_case"]
        out[i] = gkm.bend(M, float(phi), thickness=float(h), settings=SETTINGS)
    return out


# --- uniform compression ----------------------------------------------------------------


@pytest.mark.parametrize("phi", [1.5, 1.0])
def test_compress(phi):
    c = gkm.compress(M, phi, SETTINGS)
    _close([-c.stress, -100 * c.strain, -100 * c.fiber_strain], R[f"compress_{phi}"])
    assert c.stress < 0 and c.strain < 0 and c.gamma > 0


# --- UD bending -------------------------------------------------------------------------


@pytest.mark.parametrize("i", range(3))
def test_bend_ud(bends, i):
    b = bends[i]
    got = [
        b.kappa,
        -b.stress_s,
        -100 * b.strain_s,
        -100 * b.fiber_strain_s,
        b.neutral_axis,
        b.mode_length,
    ]
    _close(got, R[f"bend{i}_scalars"])
    _close(b.depth, R[f"bend{i}_z"])
    _close(b.stress, R[f"bend{i}_sig"])
    np.testing.assert_allclose(b.gamma, R[f"bend{i}_gamma"], rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(b.mode, R[f"bend{i}_mode"], rtol=RTOL, atol=1e-12)
    assert b.layup is None and np.all(b.angle == 0)
    assert b.stress[0] < 0 < b.stress[-1]  # tension positive
    assert b.mode.max() == pytest.approx(1.0)


def test_bend_surface_strain_is_plane_section(bends):
    b = bends[1]
    assert b.strain_s == pytest.approx(-b.kappa * b.neutral_axis, rel=1e-12)


# --- laminates --------------------------------------------------------------------------


def _symmetric_layup(h, t, t_ply, layout):
    """The beams of lam_outer0.py: outer 0 block t, then 90/0 (crossply) or one 90, symmetric."""
    half = [(0.0, t)]
    depth = t
    k = 0
    while depth < 0.5 * h - 1e-12:
        a = (
            90.0
            if (layout == "crossply" and k % 2 == 0) or (layout == "single90" and k == 0)
            else 0.0
        )
        step = min(t_ply, 0.5 * h - depth)
        half.append((a, step))
        depth += step
        k += 1
    merged = []
    for a, s in half + half[::-1]:
        if merged and merged[-1][0] == a:
            merged[-1] = (a, merged[-1][1] + s)
        else:
            merged.append((a, s))
    return merged


@pytest.mark.parametrize("i", range(2))
def test_bend_laminate(i):
    t, h, t_ply, single = R[f"lam{i}_case"]
    layup = _symmetric_layup(float(h), float(t), float(t_ply), "single90" if single else "crossply")
    b = gkm.bend(M, 1.5, layup=layup, settings=SETTINGS)
    assert b.thickness == pytest.approx(float(h), rel=1e-12)
    np.testing.assert_array_equal(b.angle, R[f"lam{i}_theta"])
    kap, sig_surf, eps_c, zn, w = R[f"lam{i}_scalars"]
    _close(
        [b.kappa, -b.stress_s, -100 * b.strain_s, b.neutral_axis, b.mode_length],
        [kap, sig_surf, eps_c, zn, w],
    )
    _close(b.stress, R[f"lam{i}_sig"])
    np.testing.assert_allclose(b.gamma, R[f"lam{i}_g"], rtol=RTOL, atol=1e-12)
    # moment-curvature history: from 0 up to the kink, ending at the kink state's moment
    assert b.curvature[0] == 0.0 and b.moment[0] == 0.0
    assert b.curvature[-1] == b.kappa
    assert np.all(np.diff(b.curvature) > 0) and np.all(np.diff(b.moment) > 0)
    m_kink = simpson(b.stress * (b.depth - b.neutral_axis), x=b.depth)
    assert b.moment[-1] == pytest.approx(m_kink, rel=1e-12)


def test_bend_arguments():
    with pytest.raises(ValueError, match="exactly one"):
        gkm.bend(M, 1.5)
    with pytest.raises(ValueError, match="exactly one"):
        gkm.bend(M, 1.5, thickness=2.0, layup=[(0, 2.0)])
    with pytest.raises(ValueError, match="positive"):
        gkm.bend(M, 1.5, layup=[(0, 1.0), (90, 0.0)])


def test_interface_node_belongs_to_deeper_ply():
    z = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    np.testing.assert_array_equal(gkm._angles(z, [(0, 1.0), (90, 1.0)]), [0, 0, 90, 90, 90])


# --- near-surface model -----------------------------------------------------------------


@pytest.mark.parametrize("i", range(3))
def test_nsm(bends, i):
    sc = R[f"nsm{i}_scalars"]
    kap = float(sc[0])
    n = nsm.solve(M, kap, 1.5, seed=bends[1])  # one seed (h = 4 mm) for every kappa
    got = [
        -100 * n.strain_s,
        -n.stress_s,
        -100 * n.fiber_strain_s,
        n.gamma_s,
        n.gamma_b,
        n.D,
        n.ell,
        n.mode_length,
    ]
    ref = [sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7], sc[9]]
    _close(got, ref, rtol=5e-5)
    assert n.gamma_s == pytest.approx(n.gamma_b + n.D, rel=1e-12)

    p = nsm.profile(n, R[f"nsm{i}_profile_z"])
    _close(p.gamma, R[f"nsm{i}_profile_gamma"], rtol=5e-5)
    _close(-p.stress, R[f"nsm{i}_profile_sig"], rtol=5e-5)
    _close(p.potential, R[f"nsm{i}_profile_V"], rtol=5e-4)  # V is a near-cancelling sum
    np.testing.assert_allclose(p.mode, R[f"nsm{i}_profile_mode"], rtol=5e-5, atol=1e-12)


def test_nsm_rejects_laminate_seed():
    lam = gkm.BendingResult(
        1.5,
        1.0,
        ((0.0, 1.0),),
        1.0,
        -1.0,
        -0.01,
        -0.01,
        0.5,
        0.1,
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        np.ones(2),
        np.zeros(2),
        np.zeros(2),
    )
    with pytest.raises(ValueError, match="UD"):
        nsm.solve(M, 0.01, 1.5, seed=lam)
