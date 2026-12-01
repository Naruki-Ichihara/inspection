"""Reference data for the structure-tensor and orientation tests.

Run once, from a checkout of Structure Tensor GUI (STG) with ``structure_tensor_gui``
importable; the tests compare inspection against the saved file and never import STG::

    python tests/data/make_reference_orientation.py

The volume is synthetic: two regions of straight fibres with known, different directions,
plus noise. Writes ``tests/data/reference_orientation.npz``.
"""

import pathlib

import numpy as np
from structure_tensor_gui.analysis import compute_orientation, compute_structure_tensor
from structure_tensor_gui.fiber_trajectory import _compute_eigenvectors, compute_orientation_volume

HERE = pathlib.Path(__file__).parent
SHAPE = (24, 32, 32)  # (axial, d1, d0)
SIGMA = 2.0
DIRS = {  # [axial, d1, d0], region split at d0 = 16
    "left": np.array([1.0, 0.15, 0.25]),
    "right": np.array([1.0, -0.20, 0.05]),
}


def synthetic_volume(rng):
    a, i1, i0 = np.meshgrid(*(np.arange(n, dtype=float) for n in SHAPE), indexing="ij")
    p = np.stack([a, i1, i0], axis=-1)
    vol = np.zeros(SHAPE)
    for region, u in DIRS.items():
        u = u / np.linalg.norm(u)
        lo, hi = (-8.0, 16.0) if region == "left" else (16.0, 40.0)
        for _ in range(40):
            c = np.array([SHAPE[0] / 2, rng.uniform(-8, 40), rng.uniform(lo, hi)])
            r = p - c
            dist2 = np.sum(r * r, axis=-1) - (r @ u) ** 2
            vol += np.exp(-dist2 / (2 * 1.5**2)) * ((i0 < 16) == (region == "left"))
    vol = 100.0 * vol + 5.0 * rng.standard_normal(SHAPE)
    return vol.astype(np.float32)


rng = np.random.default_rng(20261201)
vol = synthetic_volume(rng)
st = compute_structure_tensor(vol, noise_scale=SIGMA)
tilt_d0, tilt_d1 = compute_orientation(st)
ref_angle = compute_orientation(st, [1.0, 0.0, 0.0])
avg_angle, avg_dir = compute_orientation(st, "average")
ev = _compute_eigenvectors(st)  # [v_d0, v_d1, v_axial, anisotropy]
polar, azimuth = compute_orientation_volume(st, status_callback=lambda m: None)

np.savez_compressed(
    HERE / "reference_orientation.npz",
    volume=vol,
    sigma=SIGMA,
    tensor=st,
    dir_left=DIRS["left"],
    dir_right=DIRS["right"],
    tilt_d0=tilt_d0,
    tilt_d1=tilt_d1,
    ref_angle=ref_angle,
    vector=np.stack([ev[2], ev[1], ev[0]]),
    anisotropy=ev[3],
    polar=polar,
    azimuth=azimuth,
    stg_plain_mean_direction=avg_dir,
)
print("wrote", HERE / "reference_orientation.npz")
