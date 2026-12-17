"""Shear law, shear fit and Halpin-Tsai against the STG reference (tests/data)."""

import math
import pathlib

import numpy as np
import pytest

from inspection.plugin.composites import material
from inspection.plugin.composites.material import ShearLaw
from inspection.plugin.composites.micromechanics import HalpinTsaiParams, halpin_tsai, matrix_to_ply
from inspection.plugin.composites.shear import gamma_from_tau, tangent_modulus, tau_from_gamma
from inspection.plugin.composites.shear_fit import (
    estimate_shear_modulus,
    fit_ramberg_osgood,
    load_shear_curve,
    secant_modulus_profile,
)

DATA = pathlib.Path(__file__).parent / "data"
REF = np.load(DATA / "reference_shear.npz")
RTOL = 1e-5
LAWS = range(sum(k.endswith("_params") and k.startswith("law") for k in REF.files))  # not the user's


def _law(i):
    return ShearLaw(*REF[f"law{i}_params"])


# --- shear law --------------------------------------------------------------------------


@pytest.mark.parametrize("i", LAWS)
def test_gamma_from_tau(i):
    law = _law(i)
    tau = REF[f"law{i}_tau_pos"]
    np.testing.assert_allclose(gamma_from_tau(law, tau), REF[f"law{i}_gamma_of_tau_pos"], rtol=RTOL)
    np.testing.assert_array_equal(gamma_from_tau(law, -tau), -gamma_from_tau(law, tau))  # odd


@pytest.mark.parametrize("i", LAWS)
def test_tangent_modulus(i):
    np.testing.assert_allclose(
        tangent_modulus(_law(i), REF[f"law{i}_tau"]), REF[f"law{i}_gtan"], rtol=RTOL
    )


@pytest.mark.parametrize("i", LAWS)
def test_tau_from_gamma(i):
    law = _law(i)
    gam = REF[f"law{i}_gamma"]
    tau = tau_from_gamma(law, gam)
    np.testing.assert_allclose(tau, REF[f"law{i}_tau_of_gamma"], rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(gamma_from_tau(law, tau), gam, rtol=1e-12, atol=1e-18)


def test_tangent_is_derivative():
    law = material.load("IM7/8552").shear_law
    tau, h = np.linspace(1.0, 150.0, 30), 1e-4
    dg = (gamma_from_tau(law, tau + h) - gamma_from_tau(law, tau - h)) / (2 * h)
    np.testing.assert_allclose(tangent_modulus(law, tau), 1.0 / dg, rtol=1e-7)


def test_shapes():
    law = material.load("IM7/8552").shear_law
    assert tau_from_gamma(law, np.zeros((2, 3))).shape == (2, 3)
    assert np.ndim(tau_from_gamma(law, 0.01)) == 0


# --- shear fit --------------------------------------------------------------------------

FIT_KWARGS = {
    "resin": dict(elastic_window=(5.0, 14.0), min_stress=5.0),
    "ply": dict(elastic_window=(5.0, 30.0), min_stress=5.0, max_stress=105.0),
}


@pytest.mark.parametrize("case", FIT_KWARGS)
def test_fit_window(case):
    s, t = REF[f"fit_{case}_strain"], REF[f"fit_{case}_stress"]
    f = fit_ramberg_osgood(s, t, **FIT_KWARGS[case])
    got = [
        f.law.G12,
        f.law.tau_y,
        f.law.K,
        f.law.n,
        f.plastic_coefficient,
        f.secant_ratio,
        f.rmse,
        f.r_squared,
        *f.stress_range,
        f.n_points,
    ]
    np.testing.assert_allclose(got, REF[f"fit_{case}_result"], rtol=RTOL)
    m = f.modulus_fit
    got = [
        m.shear_modulus,
        m.intercept,
        m.r_squared,
        m.n_points,
        *m.stress_range,
        *m.strain_range,
        m.secant_span,
    ]
    np.testing.assert_allclose(got, REF[f"fit_{case}_modulus"], rtol=RTOL)
    assert f.convention == "0.7-secant" and f.modulus_source == "window"


@pytest.mark.parametrize("case", FIT_KWARGS)
def test_fit_supplied(case):
    s, t = REF[f"fit_{case}_strain"], REF[f"fit_{case}_stress"]
    g, ty = REF[f"fit_{case}_supplied"][:2]
    f = fit_ramberg_osgood(s, t, shear_modulus=g, tau_y=ty, min_stress=5.0)
    got = [f.law.G12, f.law.tau_y, f.law.K, f.law.n, f.secant_ratio, f.rmse]
    np.testing.assert_allclose(got, REF[f"fit_{case}_supplied"], rtol=RTOL)
    assert f.convention == "explicit" and f.modulus_fit is None


@pytest.mark.parametrize("case", FIT_KWARGS)
def test_secant_modulus_profile(case):
    s, t = REF[f"fit_{case}_strain"], REF[f"fit_{case}_stress"]
    assert secant_modulus_profile(s, t) == str(REF[f"fit_{case}_profile"])


def test_fit_needs_exactly_one_modulus_source():
    s, t = REF["fit_ply_strain"], REF["fit_ply_stress"]
    with pytest.raises(ValueError, match="exactly one"):
        fit_ramberg_osgood(s, t)
    with pytest.raises(ValueError, match="exactly one"):
        fit_ramberg_osgood(s, t, elastic_window=(5, 30), shear_modulus=4000.0)


def test_fit_rejects_window_in_the_knee():
    s, t = REF["fit_ply_strain"], REF["fit_ply_stress"]
    with pytest.raises(ValueError, match="knee"):
        fit_ramberg_osgood(s, t, elastic_window=(60.0, 100.0))


def test_estimate_shear_modulus_matches_fit():
    s, t = REF["fit_resin_strain"], REF["fit_resin_stress"]
    m = estimate_shear_modulus(s, t, min_stress=5.0, max_stress=14.0)
    assert m.shear_modulus == pytest.approx(REF["fit_resin_modulus"][0], rel=RTOL)


def test_load_shear_curve():
    s, t = load_shear_curve(DATA / "shear_curve.csv")
    np.testing.assert_allclose(s, REF["load_strain"], rtol=RTOL)
    np.testing.assert_allclose(t, REF["load_stress"], rtol=RTOL)


# --- Halpin-Tsai ------------------------------------------------------------------------


def test_halpin_tsai():
    for mm, mf, vf, xi, expected in REF["halpin_tsai"]:
        assert halpin_tsai(mm, mf, vf, xi) == pytest.approx(expected, rel=RTOL)


def test_halpin_tsai_rigid_is_upper_bound():
    assert halpin_tsai(1000.0, 1e9, 0.6, 1.0) < halpin_tsai(1000.0, math.inf, 0.6, 1.0)


def test_matrix_to_ply_reproduces_mr50():
    params = HalpinTsaiParams(
        Vf=0.6,
        fiber_shear_modulus=27900.0,
        fiber_transverse_modulus=8670.0,
        matrix_poisson_ratio=0.3,
        fiber_poisson_ratio=0.2,
        xi_shear=1.0,
        xi_transverse=2.0,
    )
    p = matrix_to_ply(ShearLaw(*REF["mr50_matrix_law"]), params)
    got = [
        p.shear_law.G12,
        p.shear_law.tau_y,
        p.shear_law.K,
        p.shear_law.n,
        p.E2,
        p.nu12,
        p.E_m,
        p.shear_scale,
    ]
    np.testing.assert_allclose(got, REF["mr50_ply"], rtol=RTOL)
    # ... which is where the bundled MR50R12M/epoxy values came from
    m = material.load("MR50R12M/epoxy")
    assert p.shear_law.G12 == pytest.approx(m.shear_law.G12, rel=1e-9)
    assert p.shear_law.K == pytest.approx(m.shear_law.K, rel=1e-9)
    assert p.shear_law.tau_y == pytest.approx(m.shear_law.tau_y, rel=1e-9)
    assert p.E2 == pytest.approx(m.ply.E2, rel=1e-9)


def test_halpin_tsai_params_have_no_defaults():
    with pytest.raises(TypeError):
        HalpinTsaiParams(Vf=0.6)
