"""Tracking and a periodic FE mesh from fibre cross-sections stored in a scene.

The code of Listing 2 of the SoftwareX article, runnable::

    python mesh_from_scene.py                                  # synthetic cross-sections
    python mesh_from_scene.py specimen.inscene [result name]   # a scene saved in the viewer

A scene (``.inscene``, File -> Save scene in the viewer) is a zip archive; a result in it
is read with :mod:`zipfile` and :mod:`numpy` alone. The result named (by default the
first whose name starts with "InSegt cross-sections") must hold fibre cross-sections
(``labels``) of a region whose fibres run along z, and the scene an orientation result
(the first whose name starts with "Orientation") covering that region. The orientation
predicts the fibres' positions in tracking
(:func:`inspection.plugin.ud_fiber_track.tracking.drift_from_angles`). The fibres are
tracked (:func:`inspection.plugin.ud_fiber_track.pipeline.run`) and meshed with periodic
sides (:func:`inspection.plugin.ud_fiber_track.mesh.fibre_mesh`, needs gmsh); the mesh is
written to ``roi.vtu`` (needs PyVista) beside this script. Without a scene, the true
cross-sections of a synthetic volume stand in for the InSegt result, and its orientation
is computed.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from inspection import orientation
from inspection.plugin.ud_fiber_track import pipeline
from inspection.plugin.ud_fiber_track.mesh import fibre_mesh
from inspection.plugin.ud_fiber_track.tracking import drift_from_angles

OUT = Path(__file__).with_name("roi.vtu")


# --- Listing 2 (reading) -------------------------------------------------------------
def read(z, scene, name):
    entry = next(r for r in scene["results"] if r["name"].startswith(name))
    result = np.load(io.BytesIO(z.read(entry["file"])))
    return result, json.loads(str(result["meta"]))  # arrays; parameters, region


# -------------------------------------------------------------------------------------


def from_scene(path: Path, name: str = "InSegt cross-sections"):
    """The cross-sections of a scene's result, the drift from its orientation result, the
    voxel spacing and the cross-sections' meta."""
    # --- Listing 2 (reading) ---------------------------------------------------------
    with zipfile.ZipFile(path) as z:
        scene = json.loads(z.read("scene.json"))
        sections, meta = read(z, scene, name)
        o, o_meta = read(z, scene, "Orientation")
    offset = [c[0] - m[0] for c, m in zip(meta["bounds"], o_meta["bounds"], strict=True)]
    drift = drift_from_angles(o["map_theta"], o["map_phi"], 0, offset)
    # ---------------------------------------------------------------------------------
    return sections["labels"], drift, scene["spacing"], meta


def synthetic():
    """The true cross-sections of a synthetic volume, unit spacing."""
    from inspection.plugin.ud_fiber_track.synthetic import synthetic_ud

    s = synthetic_ud(shape=(200, 80, 80), seed=0)
    o = orientation.analyze(s.volume, sigma=10)
    drift = drift_from_angles(o.maps["theta"], o.maps["phi"])
    return s.labels, drift, [1.0, 1.0, 1.0], {"name": "synthetic", "params": {}}


def main(objects, drift, spacing, meta) -> None:
    print(f"{meta['name']}: cross-sections {objects.shape}")
    # --- Listing 2 (tracking and meshing) --------------------------------------------
    fibres = pipeline.run(objects, pipeline.Settings(diameter=10), drift)
    mesh = fibre_mesh(
        fibres.centres,
        fibres.offsets,
        fibres.shape,
        diameter=10,
        min_diameter=8,
        spacing=spacing,
        periodic=True,
    )
    mesh.save_vtu(OUT)
    # ---------------------------------------------------------------------------------
    print(f"{len(fibres.offsets) - 1} fibres tracked; {len(mesh.cells)} elements -> {OUT}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(*from_scene(Path(sys.argv[1]), *sys.argv[2:3]))
    else:
        main(*synthetic())
