"""Reference data for the GKM and near-surface-model tests.

Made with the paper's own computations in Structure Tensor GUI's private sources
(``private/sources/thickness_effect``: ``exact.py``, ``lam_outer0.py``,
``neighborhood_model.py``), on IM7/8552. Run once from that folder's parent checkout::

    python tests/data/make_reference_gkm.py <path to private/sources/thickness_effect>

To keep the tests fast the GKM runs use a coarser grid than the paper (``SETTINGS``
below; the tests pass the same values to ``gkm.Settings``). The near-surface model has no
such grid. Writes ``tests/data/reference_gkm.npz``. Values are in the paper scripts'
convention (compression positive, strains in %); the tests convert.
"""

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, sys.argv[1])
import exact as X  # noqa: E402
import lam_outer0 as L  # noqa: E402
import neighborhood_model as NB  # noqa: E402

SETTINGS = dict(
    n_nodes=397, w_min=0.02, w_max=4.0, n_w=12, n_kappa=200, max_strain=0.05, n_strain=400
)
X.N_NODES = L.N_NODES = SETTINGS["n_nodes"]
X.W_GRID = L.W_GRID = np.exp(
    np.linspace(np.log(SETTINGS["w_min"]), np.log(SETTINGS["w_max"]), SETTINGS["n_w"])
)
X.N_KAP, X.MAX_EPS, X.N_EPS = SETTINGS["n_kappa"], SETTINGS["max_strain"], SETTINGS["n_strain"]

out = {f"settings_{k}": v for k, v in SETTINGS.items()}

for phi in (1.5, 1.0):
    sig, eps_c, eps_f = X.compress(phi)
    out[f"compress_{phi}"] = np.array([sig, eps_c, eps_f])
    print("compress", phi, out[f"compress_{phi}"])

for i, (h, phi) in enumerate(((0.5, 1.5), (4.0, 1.5), (2.0, 1.0))):
    r = X.bend(h, phi)
    out[f"bend{i}_case"] = np.array([h, phi])
    out[f"bend{i}_scalars"] = np.array(
        [r["kap"], r["sig_surf"], r["eps_c"], r["eps_f"], r["zn"], r["w"]]
    )
    for k in ("z", "sig", "gamma", "mode"):
        out[f"bend{i}_{k}"] = np.asarray(r[k])
    print("bend", h, phi, out[f"bend{i}_scalars"])

for i, (t, layout) in enumerate(((0.393, "crossply"), (0.262, "single90"))):
    r = L.run(t, layout)
    out[f"lam{i}_case"] = np.array([t, L.H, L.T_PLY, 0.0 if layout == "crossply" else 1.0])
    out[f"lam{i}_scalars"] = np.array([r["kap"], r["sig_surf"], r["eps_c"], r["zn"], r["w"]])
    for k in ("z", "theta", "sig", "g"):
        out[f"lam{i}_{k}"] = np.asarray(r[k])
    print("lam", t, layout, out[f"lam{i}_scalars"])

for i, kap in enumerate((2.0e-3, 6.659e-3, 3.0e-2)):
    s = NB.solve(kap)
    out[f"nsm{i}_scalars"] = np.array(
        [
            kap,
            s["eps_s"],
            s["sig_s"],
            s["eps_f"],
            s["gamma_s"],
            s["gamma_b"],
            s["D"],
            s["ell"],
            s["b"],
            s["w"],
        ]
    )
    zz = np.linspace(0.0, 4.0 * s["ell"], 50)
    p = NB.profile(s, zz)
    out[f"nsm{i}_profile_z"] = zz
    for k in ("gamma", "sig", "V", "mode"):
        out[f"nsm{i}_profile_{k}"] = np.asarray(p[k])
    print("nsm", kap, out[f"nsm{i}_scalars"][:3])

np.savez_compressed(HERE / "reference_gkm.npz", **out)
print("wrote", HERE / "reference_gkm.npz")
