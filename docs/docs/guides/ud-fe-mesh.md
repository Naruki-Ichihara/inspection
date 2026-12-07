---
title: Finite-element mesh
sidebar_position: 3
---

# Finite-element mesh

`mesh.fibre_mesh(centres, offsets, shape, diameter)` builds a tetrahedral mesh of the
fibres and the matrix with [gmsh](https://gmsh.info) (`pip install gmsh`, or
`pip install inspection[mesh]`; gmsh is GPL). Fibres and matrix share the nodes on their
interfaces.

1. **Geometry**: each fibre becomes a solid lofted through circles of its diameter,
   centred on its centre line every `sections` slices (d). The fibre solids and the box of
   the region are fragmented together (OpenCASCADE), so every interface is shared. Pieces
   outside the box are removed.
2. **Before that**:
   - Fibres closer than `d + gap` anywhere (`gap` 0.05 d) must be separated, because gmsh
     cannot mesh surfaces that touch. `resolve` chooses how:
     - `"shift"` (default) moves them apart and keeps their diameter, leaving at least
       `max(gap, 0.4 size)` of matrix between them (elements in a much thinner gap are
       poor).
       - In every section, each pair that is too close moves apart by half its overlap,
         at most 1 px a round, until all are apart. Each fibre thus moves into the free
         space around it.
       - A pair always moves along one direction, its mean over the whole length, so no
         two fibres swap sides between sections.
       - The shifts are smoothed along z, so a trajectory bends smoothly around a
         conflict and stays as measured elsewhere. Then the sections are separated
         again.
       - Where two smooth trajectories would still come too close between sections, a
         section is added there and the whole step is redone.
       - There is no limit on the shift.
       - Fibres packed so densely that they cannot all keep that matrix between them
         (each push only crowds the next neighbour: a jam) are thinned out: a few at a
         time, the ones straying furthest from the common direction, never both of a
         pair, then the step is redone. At most 5 % of the fibres are dropped so; if the
         jam is still there, the mesh stops and asks for a smaller diameter or gap.
         `m.info["fibres_thinned"]` counts them.
       - A fibre still too close at the end is dropped.
     - `"shrink"` shrinks them, but only down to `min_diameter` (80 % of d). Of two lines
       that would need more, the one straying furthest from the common direction is
       dropped.
   - A fibre that would graze a side of the region is settled, because OpenCASCADE
     cannot cut a surface that grazes a plane. A fibre drifting across a side grazes it
     somewhere. So for each fibre near a side it is decided once whether it crosses that
     side; it is then moved where needed to cross it, or to stay clear of it, by a tenth
     of a diameter all along. Its radius is kept.
3. **Mesh**: tetrahedra of size `size` (d/4), smaller where the surfaces curve. They are
   then improved by gmsh's Netgen optimiser (`optimize`), and made quadratic with
   `order=2` (TET10, node order of VTK and meshio).

```python
from inspection.plugin.ud_fiber_track.mesh import FeMesh, fibre_mesh

m = fibre_mesh(r.centres, r.offsets, r.shape, diameter=10.2, order=1,
               spacing=(sz, sy, sx), origin=(z0, y0, x0))   # physical units
m.points, m.cells           # (N, 3) x, y, z; (M, 4) or (M, 10) node indices
m.material, m.fibre         # per element: 0 matrix / 1 fibre; the fibre's line, -1
m.direction                 # per element: unit fibre direction (0 in the matrix)
m.info                      # counts, lines dropped, fibres shrunk, Vf, quality, timing
m.save("mesh.npz"); m.save_vtu("mesh.vtu")

# in FEAX
import numpy as np, feax
f = np.load("mesh.npz")
mesh = feax.Mesh(f["points"], f["cells"], str(f["ele_type"]))  # "TET4" or "TET10"
# material and direction are per-cell arrays in the order of cells
```

## Periodic morphology and mesh

`fibre_mesh(..., periodic=True)` (**Enforce periodic** in the viewer) makes the fibres
repeat across the sides. The sides are glued, `x = 0` to `x = W` and `y = 0` to `y = H`;
z, the fibre direction, is not periodic.

1. **Displacement field**: each fibre's lateral displacement from its middle-slice
   position is spread over a grid twice: on the torus (periodic distances) and on the
   open region.
2. **Helmholtz**: $(1 - r^2\nabla^2)\,\tilde u = u$ is solved in every slice (`r`,
   `periodic_length`, default d):
   - on the torus, with periodic boundary conditions, by FFT
     (`periodic.helmholtz_periodic`). This field is smooth and continuous across the
     seams.
   - on the open region, with zero normal derivative on the sides.

   Far from the sides the two fields agree. Near a side they differ by what the smooth
   motion must change to be continuous across the seam.
3. **Correction**: fibres within `periodic_band` (2 d) of a side are moved by that
   difference; beyond twice the band, not at all; in between, by a cosine-ramped part.
   Each fibre keeps its own deviation from the smooth motion, its tilt and waviness.
   Only the smooth motion is made continuous, so the fibres by the sides are not
   straightened.

   This step always runs with **Enforce periodic**; it is not an option. Where the
   sides hardly move it changes almost nothing. Where the fibres along opposite sides
   flow opposite ways, it is what makes them continuous across the seams; shifting
   apart alone (step 4) leaves much of that opposite motion.

   Making the region periodic changes the orientation near its sides: fibres flowing
   opposite ways on opposite sides cannot both be kept. The change is confined to a
   band of a few diameters along the sides, so the larger the region, the smaller the
   share of it affected. Take a region large enough that what happens along its sides
   does not matter.
4. **Copies and conflicts**: a fibre crossing a side also enters through the opposite
   side, as its translated copy. Distances are periodic, so fibres facing each other
   across a seam are shifted apart (or shrunk), or dropped, like any others.
5. **Periodic mesh**: the surfaces of opposite sides are declared periodic in gmsh, so
   their nodes match by translation. OpenCASCADE cuts the two sides independently, so a
   face and its translate may differ slightly in area. Each face is
   paired with the face on the opposite side of the same extent and nearly the same
   area, the nearest centre first; the mesh of the far side is then copied exactly. `m.periodic` lists them as rows
   `(master, slave, axis)`: node `slave` on `x = x0` (axis 0) or `y = y0` (axis 1) is node
   `master` on the opposite side minus the period. Periodic boundary conditions are set
   from these pairs in the solver.

Netgen's optimiser does not keep a mesh periodic, so a periodic mesh is optimised by
gmsh's own optimiser only.

## In the viewer

Analysis → **UD fibre tracking** → **Generate FE mesh** (Ctrl+Shift+E) opens its own
window. It needs gmsh.

- **Inputs**: a tracked fibres result and the diameter (from the result). Element size,
  section spacing and least gap are each "auto" (derived from d) at their minimum. **Too
  close** chooses how fibres closer than the diameter plus the gap are separated: shift
  apart (the default; the diameter is kept) or shrink. **Min diameter** (in % of d,
  default 80 %) applies when shrinking: fibres that would have to shrink further are
  left out. Also
  choose linear (TET4) or quadratic (TET10) elements, and whether to optimise them.
  **Enforce periodic (sides)** makes the morphology and the mesh periodic. Its Helmholtz
  length r (d) and band (2 d) are "auto" at their minimum.
- **Generate** builds the mesh in the background. While it runs, the line under the
  progress bar says the step and the time elapsed: placing the fibres, moving them apart
  (pass, sweep, round and section), keeping them clear of the sides, building each
  fibre's surface, then gmsh's cutting, meshing and optimising, whose length is not
  known (the bar only spins). **Stop** ends the run between two steps; it cannot
  interrupt a gmsh step. When done it reports:
  - the nodes and elements, and the time taken
  - the lines dropped
  - the fibres shrunk
  - the fibre volume fraction
  - the element quality
- **Preview**: the mesh is cut by the slice shown and drawn over it, fibre elements in
  orange and matrix edges in blue.
- **Save mesh** writes the FEAX `.npz` or a `.vtu` for ParaView, with the material,
  fibre and direction as cell data. A periodic mesh's `.npz` also holds the node pairs
  `periodic`.
- **Results**: each mesh generated joins the Results panel as **FE mesh · region** and is
  drawn over the slices of the main window, fibre elements in orange and matrix elements
  in blue, with their edges. Its **Map** chooses how:
  - **Cut by the slices**: the elements cut by the slice planes, in the 2D views and on
    the slices shown in 3D
  - **Whole elements at the slices (3D)**: the elements the slice planes reach, drawn
    whole, not cut, so the element shapes show
  - **Outer surface (3D)**: the outside of the whole mesh

  The 2D views always show the mesh cut by their slice. **Edit** brings the mesh's
  settings and its fibres back into this window; generating again replaces it. Tracking
  the fibres again marks the mesh out of date. Scenes and Export → Selected result keep
  the mesh; the TIFF slice export leaves it out.
- A mesh written with **Save mesh** (`.npz`) can be read back with File → Import
  results, onto a volume with the same voxel size. Its box in the volume comes from the
  mesh's own record of its origin and voxel size; a region of that box is used, or made.
