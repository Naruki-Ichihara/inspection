"""Reference thresholds from scikit-image for the Otsu tests.

STG's Otsu thresholding calls ``skimage.filters.threshold_otsu``, so that is the
reference. Run once with scikit-image installed::

    python tests/data/make_reference_otsu.py

Writes ``tests/data/reference_otsu.npz``.
"""

import pathlib

import numpy as np
from skimage.filters import threshold_otsu

HERE = pathlib.Path(__file__).parent
rng = np.random.default_rng(20261201)
shape = (12, 20, 20)


def bimodal(lo, hi, sd, p=0.6):
    pick = rng.random(shape) < p
    return np.where(pick, rng.normal(hi, sd, shape), rng.normal(lo, sd, shape))


cases = {
    "uint8": np.clip(bimodal(60, 170, 18), 0, 255).astype(np.uint8),
    "uint16": np.clip(bimodal(9000, 30000, 2500), 0, 65535).astype(np.uint16),
    "int16": bimodal(-400, 900, 150).astype(np.int16),
    "float32": (bimodal(0.2, 0.7, 0.08) + 0.3 * (rng.random(shape) < 0.05)).astype(np.float32),
    "float64": bimodal(1.0e3, 2.5e3, 2.0e2),
}
mask = np.zeros(shape, dtype=bool)
mask[2:10, 3:17, 3:17] = True

out = {}
for name, vol in cases.items():
    out[f"{name}_volume"] = vol
    out[f"{name}_threshold"] = float(threshold_otsu(vol))
    out[f"{name}_masked_threshold"] = float(threshold_otsu(vol[mask]))
out["mask"] = mask
np.savez_compressed(HERE / "reference_otsu.npz", **out)
print("wrote", HERE / "reference_otsu.npz", {k: v for k, v in out.items() if "threshold" in k})
