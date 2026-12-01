"""Reference data for the shear-law, shear-fit and Halpin-Tsai tests.

Run once, from a checkout of Structure Tensor GUI (STG) with ``structure_tensor_gui``
importable; the tests compare inspection against the saved file and never import STG::

    python tests/data/make_reference_shear.py

Writes ``tests/data/reference_shear.npz`` and ``tests/data/shear_curve.csv``. The
curves are synthetic (known Ramberg-Osgood law, toe, noise, post-peak tail), so no
measured data enters the repository.
"""

import pathlib

import numpy as np
from structure_tensor_gui import micromechanics as stg_mm
from structure_tensor_gui import shear_fit as stg_fit
from structure_tensor_gui.kink import material as stg_mat
from structure_tensor_gui.kink import shear as stg_shear

from inspection.plugin.composites import material

HERE = pathlib.Path(__file__).parent
out = {}

# --- shear law: the three bundled materials ---------------------------------------
for i, name in enumerate(material.list_materials()):
    law = material.load(name).shear_law
    m = stg_mat.Material(
        E1=1.0,
        E2=1.0,
        nu12=0.3,
        G12=law.G12,
        Vf=0.5,
        Ef=1.0,
        d_f=1.0,
        n_ro=law.n,
        K_ro_in=law.K,
        tau_y_in=law.tau_y,
    )
    tau = np.linspace(-3.0 * law.tau_y, 3.0 * law.tau_y, 241)
    tau_pos = tau[tau > 0]
    gam = np.concatenate([-np.logspace(-1, -7, 40), [0.0], np.logspace(-7, -1, 40)])
    out[f"law{i}_params"] = np.array([law.G12, law.tau_y, law.K, law.n])
    out[f"law{i}_tau_pos"] = tau_pos
    out[f"law{i}_gamma_of_tau_pos"] = tau_pos / m.G12 + m.K_ro * (tau_pos / m.tau_y) ** m.n_ro
    out[f"law{i}_tau"] = tau
    out[f"law{i}_gtan"] = stg_shear.gtan_from_tau(m, tau)
    out[f"law{i}_gamma"] = gam
    out[f"law{i}_tau_of_gamma"] = stg_shear.tau_from_gamma(m, gam)

# --- shear fit: synthetic curves ------------------------------------------------------
rng = np.random.default_rng(20261201)
cases = {  # G, tau_y, K, n, tau_max, noise, toe, tail
    "resin": (1128.0, 45.6, 0.0173, 5.24, 47.0, 0.004, True, True),
    "ply": (4699.0, 80.15, 0.0073, 3.81, 110.0, 0.002, False, False),
}
fit_kwargs = {
    "resin": dict(elastic_window=(5.0, 14.0), min_stress=5.0),
    "ply": dict(elastic_window=(5.0, 30.0), min_stress=5.0, max_stress=105.0),
}
for c, (g, ty, k, n, tmax, noise, toe, tail) in cases.items():
    tau = np.linspace(0.2, tmax, 150)
    gam = tau / g + k * (tau / ty) ** n
    if toe:  # seating: extra compliance below ~3 MPa
        gam = gam + 2e-5 * (1.0 - np.exp(-tau / 1.0))
    gam = gam * (1.0 + noise * rng.standard_normal(tau.size))
    if tail:  # softening after the peak, in acquisition order
        tt = tmax - np.linspace(0.5, 4.0, 8)
        gg = gam[-1] + np.linspace(0.002, 0.016, 8)
        tau, gam = np.concatenate([tau, tt]), np.concatenate([gam, gg])
    out[f"fit_{c}_strain"], out[f"fit_{c}_stress"] = gam, tau
    f = stg_fit.fit_ramberg_osgood(gam, tau, **fit_kwargs[c])
    out[f"fit_{c}_result"] = np.array(
        [
            f.shear_modulus,
            f.tau_y,
            f.K,
            f.n,
            f.plastic_coefficient,
            f.secant_ratio,
            f.rmse,
            f.r_squared,
            *f.stress_range,
            f.n_points,
        ]
    )
    mf = f.modulus_fit
    out[f"fit_{c}_modulus"] = np.array(
        [
            mf.shear_modulus,
            mf.intercept,
            mf.r_squared,
            mf.n_points,
            *mf.stress_range,
            *mf.strain_range,
            mf.secant_span,
        ]
    )
    out[f"fit_{c}_profile"] = np.array(stg_fit.secant_modulus_profile(gam, tau))
    fs = stg_fit.fit_ramberg_osgood(gam, tau, shear_modulus=g, tau_y=ty, min_stress=5.0)
    out[f"fit_{c}_supplied"] = np.array(
        [fs.shear_modulus, fs.tau_y, fs.K, fs.n, fs.secant_ratio, fs.rmse]
    )

# CSV for load_shear_curve: header, percent strain, a non-numeric row
c = "resin"
lines = ["shear strain [%],shear stress [MPa]"]
lines += [
    f"{float(100 * g)!r},{float(t)!r}"
    for g, t in zip(out[f"fit_{c}_strain"], out[f"fit_{c}_stress"], strict=True)
]
lines.insert(4, "n/a,n/a")
(HERE / "shear_curve.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
s, t = stg_fit.load_shear_curve(HERE / "shear_curve.csv")
out["load_strain"], out["load_stress"] = s, t

# --- Halpin-Tsai ----------------------------------------------------------------------
ht = []
for mm, mf, vf, xi in (
    (1128.3, 27900.0, 0.6, 1.0),
    (2933.6, 8670.0, 0.6, 2.0),
    (3500.0, 15000.0, 0.55, 1.0),
    (3000.0, np.inf, 0.5, 2.0),
):
    ht.append([mm, mf, vf, xi, stg_mm.halpin_tsai(mm, None if np.isinf(mf) else mf, vf, xi)])
out["halpin_tsai"] = np.array(ht)
# MR50R12M/epoxy: matrix law -> ply (the scheme behind its YAML values)
mlaw = (1128.30208, 45.55938166, 0.01730516112, 5.244798121)
p = stg_mm.matrix_to_ply(
    *mlaw,
    stg_mm.HalpinTsaiParams(
        Vf=0.6,
        fiber_shear_modulus=27900.0,
        fiber_transverse_modulus=8670.0,
        matrix_poisson_ratio=0.3,
        fiber_poisson_ratio=0.2,
        xi_shear=1.0,
        xi_transverse=2.0,
    ),
)
out["mr50_matrix_law"] = np.array(mlaw)
out["mr50_ply"] = np.array(
    [
        p.shear_modulus,
        p.tau_y,
        p.K,
        p.n,
        p.transverse_modulus,
        p.poisson_ratio,
        p.matrix_modulus,
        p.shear_scale,
    ]
)

np.savez(HERE / "reference_shear.npz", **out)
print("wrote", HERE / "reference_shear.npz", len(out), "arrays")
