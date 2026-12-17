"""Tracking and a periodic FE mesh from fibre cross-sections stored in a scene.

The code of Listing 2 of the SoftwareX article, runnable::

    python mesh_from_scene.py                                  # synthetic cross-sections
    python mesh_from_scene.py specimen.inscene [result name]   # a scene saved in the viewer

A scene (``.inscene``, File -> Save scene in the viewer) is a zip archive; a result in it
is read with :mod:`zipfile` and :mod:`numpy` alone. The result named (by default the
first whose name starts with "InSegt cross-sections") must hold fibre cross-sections
(``labels``) of a region whose fibres run along z. The fibres are tracked
(:func:`inspection.plugin.ud_fiber_track.pipeline.run`) and meshed with periodic sides
(:func:`inspection.plugin.ud_fiber_track.mesh.fibre_mesh`, needs gmsh); the mesh is
written to ``roi.vtu`` (needs PyVista) beside this script. Without a scene, the true
cross-sections of a synthetic volume stand in for the InSegt result.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from inspection.plugin.ud_fiber_track import pipeline
from inspection.plugin.ud_fiber_track.mesh import fibre_mesh

OUT = Path(__file__).with_name("roi.vtu")


def from_scene(path: Path, name: str = "InSegt cross-sections"):
    """The cross-sections of a scene's result, the voxel spacing and the result's meta."""
    # --- Listing 2 (reading) ---------------------------------------------------------
    with zipfile.ZipFile(path) as z:
        scene = json.loads(z.read("scene.json"))
        entry = next(r for r in scene["results"] if r["name"].startswith(name))
        result = np.load(io.BytesIO(z.read(entry["file"])))
        objects = result["labels"]  # (z, y, x) over the region
        meta = json.loads(str(result["meta"]))  # parameters, region
    # ---------------------------------------------------------------------------------
    return objects, scene["spacing"], meta


def synthetic():
    """The true cross-sections of a synthetic volume, unit spacing."""
    from inspection.plugin.ud_fiber_track.synthetic import synthetic_ud

    s = synthetic_ud(shape=(200, 80, 80), seed=0)
    return s.labels, [1.0, 1.0, 1.0], {"name": "synthetic", "params": {}}


def main(objects, spacing, meta) -> None:
    print(f"{meta['name']}: cross-sections {objects.shape}")
    # --- Listing 2 (tracking and meshing) --------------------------------------------
    fibres = pipeline.run(objects, pipeline.Settings(diameter=10))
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
