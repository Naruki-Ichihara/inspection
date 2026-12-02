"""Reference data for the misalignment-distribution strength tests.

From Structure Tensor GUI's ``simulation.estimate_compression_strength`` (Gaussian
distribution), whose probability binning inspection keeps. Run once with STG importable::

    python tests/data/make_reference_strength.py

Writes ``tests/data/reference_strength.npz`` (compression positive, as STG returns it).
"""

import pathlib
import sys

import numpy as np
from structure_tensor_gui.simulation import MaterialParams, estimate_compression_strength

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from inspection.plugin.composites import material  # noqa: E402

CASES = [
    ("IM7/8552", 1.5, 0.8),
    ("IM7/8552", 1.0, 0.5),
    ("IM7/8552", 2.0, 0.0),
    ("T800SC/DT120", 1.0, 1.0),
]
# STG's own default stops at 100 MPa, which is too low for IM7/8552 (its curves at
# 0.1-1.0 deg do not recover); the tests pass the same values to compressive_strength.Settings.
STG_SETTINGS = dict(maximum_shear_stress=200.0, shear_stress_step_size=0.1)
out = {"settings": np.array([200.0, 0.1])}
for i, (name, mean, std) in enumerate(CASES):
    m = material.load(name)
    mp = MaterialParams(
        longitudinal_modulus=m.ply.E1,
        transverse_modulus=m.ply.E2,
        poisson_ratio=m.ply.nu12,
        shear_modulus=m.shear_law.G12,
        tau_y=m.shear_law.tau_y,
        K=m.shear_law.K,
        n=m.shear_law.n,
        compressive_softening=m.ply.alpha_c,
    )
    cs, ult, stress, strain = estimate_compression_strength(mean, std, mp, **STG_SETTINGS)
    out[f"case{i}"] = np.array([mean, std])
    out[f"case{i}_material"] = np.array(name)
    out[f"case{i}_result"] = np.array([cs, ult])
    out[f"case{i}_stress"] = stress
    out[f"case{i}_strain"] = strain
    print(name, mean, std, cs, ult)
np.savez_compressed(HERE / "reference_strength.npz", **out)
print("wrote", HERE / "reference_strength.npz")
