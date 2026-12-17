"""Compressive and bending strength from the misalignment measured in a CT stack.

The code of Listing 1 of the SoftwareX article, runnable::

    python strength_from_ct.py                    # a synthetic UD volume
    python strength_from_ct.py specimen.tif       # your multi-page TIFF stack, (z, y, x)

The orientation maps of a region are computed with the structure tensor; the angle to
the mean fibre direction gives the compressive strength
(:mod:`inspection.plugin.composites.compressive_strength`), and the standard deviation
of the out-of-plane tilt is the initial misalignment of the gradual kinking model of a
[0/90]4s laminate in bending (:func:`inspection.plugin.composites.gkm.bend`). The fibres
must run along z. Without a file, a synthetic volume (:mod:`inspection.plugin.
ud_fiber_track.synthetic`) is written to a temporary TIFF and read back, so the same code
runs; its misalignment is not that of a real specimen.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

from inspection import io, orientation
from inspection.plugin.composites import compressive_strength, gkm, material
from inspection.roi import Box


def synthetic_stack(folder: Path) -> Path:
    """A synthetic UD volume of 200 x 80 x 80 voxels as a multi-page TIFF."""
    from inspection.plugin.ud_fiber_track.synthetic import synthetic_ud

    path = folder / "synthetic.tif"
    tifffile.imwrite(path, synthetic_ud(shape=(200, 80, 80), seed=0).volume)
    return path


def main(path: Path) -> None:
    # --- Listing 1 -------------------------------------------------------------------
    volume = io.read_volume(path)  # (z, y, x)
    n, h, w = volume.shape
    roi = Box("ROI", z=(0, n), y=(0, h), x=(0, w))  # here the whole volume
    o = orientation.analyze(volume, sigma=10, roi=roi, outputs=("angle", "tilt_x"))

    m = material.load("T800SC/DT120")
    s = compressive_strength.from_angles(m, o.maps["angle"], mask=o.mask)

    phi0 = float(np.nanstd(o.maps["tilt_x"]))  # deg
    plies = [(0, 0.131), (90, 0.131)] * 4  # (angle, thickness)
    b = gkm.bend(m, phi0, layup=plies + plies[::-1])  # [0/90]4s
    # ---------------------------------------------------------------------------------

    print(
        f"volume {volume.shape}, mean angle to the mean direction "
        f"{np.nanmean(o.maps['angle']):.2f} deg"
    )
    print(f"compressive strength {-s.strength:.0f} MPa at {-100 * s.ultimate_strain:.2f} %")
    print(
        f"bending, phi0 {phi0:.2f} deg: kinking at {-b.stress_s:.0f} MPa on the "
        f"compressed face, curvature {1000 * b.kappa:.1f} 1/m, "
        f"moment {b.moment[-1]:.0f} N mm/mm"
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as td:
            main(synthetic_stack(Path(td)))
