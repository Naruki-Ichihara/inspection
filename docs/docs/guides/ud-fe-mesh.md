---
title: Finite-element mesh
sidebar_position: 3
---

# Finite-element mesh

`mesh.fibre_mesh(centres, offsets, shape, diameter)` builds a tetrahedral mesh of the
fibers and the matrix with [gmsh](https://gmsh.info) (`pip install gmsh`, or
`pip install inspection[mesh]`; gmsh is GPL). Fibers and matrix share the nodes on their
interfaces.

1. **Geometry**: each fiber becomes a solid lofted through circles of its diameter,
   centred on its centre line every `sections` slices (d). The fiber solids and the box of
   the region are fragmented together (OpenCASCADE), so every interface is shared. Pieces
   outside the box are removed.
2. **Before that**:
   - Fibers closer than `d + gap` anywhere (`gap` 0.05 d) must be separated, because gmsh
     cannot mesh surfaces that touch. `resolve` chooses how:
     - `"shift"` (default) moves them apart and keeps their diameter, leaving at least
       `max(gap, 0.4 size)` of matrix between them (elements in a much thinner gap are
       poor).
       - In every section, each pair that is too close moves apart by half its overlap,
         at most 1 px a round, until all are apart. Each fiber thus moves into the free
         space around it.
       - A pair always moves along one direction, its mean over the whole length, so no
         two fibers swap sides between sections.
       - The shifts are smoothed along z (`smooth`, a Gaussian of d slices by default; 0:
         not smoothed), so a trajectory bends smoothly around a conflict and stays as
         measured elsewhere. Then the sections are separated again.
       - Where two smooth trajectories would still come too close between sections, a
         section is added there and the whole step is redone.
       - There is no limit on the shift.
       - Fibers packed so densely that they cannot all keep that matrix between them
         (each push only crowds the next neighbour: a jam) are thinned out: a few at a
         time, the ones straying furthest from the common direction, never both of a
         pair, then the step is redone. At most 5 % of the fibers are dropped so; if the
         jam is still there, the mesh stops and asks for a smaller diameter or gap.
         `m.info["fibres_thinned"]` counts them.
       - A fiber still too close at the end is dropped.
     - `"shrink"` shrinks them, but only down to `min_diameter` (80 % of d). Of two lines
       that would need more, the one straying furthest from the common direction is
       dropped.
   - A fiber that would graze a side of the region is settled, because OpenCASCADE
     cannot cut a surface that grazes a plane. A fiber drifting across a side grazes it
     somewhere, from within the region or from without (its centre outside, a sliver
     of it inside). So for each fiber near a side it is decided once whether it crosses
     that side; it is then moved where needed to cross it, or to stay clear of it, by
     `side_margin` (0.1 d) all along. Its radius is kept. Fibers moved apart again after
     this are settled once more; any still too close at the end are dropped.
     A crossing fiber passes the band of twice `side_margin` around the side within one
     section step, so it tilts there by about twice `side_margin` over the section
     spacing. A smaller `side_margin` tilts it less, but the surface cuts the side more
     nearly tangentially, and meshing may fail; with none, it fails.
3. **Mesh**: tetrahedra, sized by material:
   - `size` (d/4) in the matrix and on the fibers' surfaces;
   - `fibre_size` (2 `size`) inside the fibers, growing from `size` at a fiber's surface
     to this at its core, so the fibers take fewer elements;
   - at least `curvature` (16) elements around a fiber's circumference, finer than
     `size` where that needs it;
   - with `aspect` (1 by default), elements that many times longer along the fibers (z)
     than across, so about that many times fewer. The sizes above are across. The region
     is meshed squeezed along z by `aspect` and stretched back, so the element qualities
     reported are those of the squeezed elements.

   With `target_elements`, the three are scaled together, their ratios kept, to give
   about that many elements. A first guess comes from the volumes of matrix and fibers
   (before the fibers are moved apart, as the least matrix kept between them follows
   `size`). The box is then meshed, its elements counted and the sizes corrected, up to
   four times, until within 10 %. Only the meshing is repeated, not the geometry.
   `m.info` gives the sizes used (`size`, `fibre_size`, `curvature`), the factor
   (`size_scale`), the meshings (`mesh_passes`) and `aspect`.

   The elements are then improved by gmsh's Netgen optimiser (`optimize`), and made
   quadratic with `order=2` (TET10, node order of VTK and meshio).

```python
from inspection.plugin.ud_fiber_track.mesh import FeMesh, fibre_mesh

m = fibre_mesh(r.centres, r.offsets, r.shape, diameter=10.2, order=1,
               spacing=(sz, sy, sx), origin=(z0, y0, x0),   # physical units
               target_elements=1_000_000)                   # sizes scaled to aim at it
m.points, m.cells           # (N, 3) x, y, z; (M, 4) or (M, 10) node indices
m.material, m.fibre         # per element: 0 matrix / 1 fiber; the fiber's line, -1
m.direction                 # per element: unit fiber direction (0 in the matrix)
m.info                      # counts, lines dropped, fibers shrunk, Vf, quality, timing
m.save("mesh.npz"); m.save_vtu("mesh.vtu")

# in FEAX
import numpy as np, feax
f = np.load("mesh.npz")
mesh = feax.Mesh(f["points"], f["cells"], str(f["ele_type"]))  # "TET4" or "TET10"
# material and direction are per-cell arrays in the order of cells
```

## Periodic morphology and mesh

`fibre_mesh(..., periodic=True)` (**Enforce periodic** in the viewer) makes the fibers
repeat across the sides. The sides are glued, `x = 0` to `x = W` and `y = 0` to `y = H`;
z, the fiber direction, is not periodic.

1. **Displacement field**: each fiber's lateral displacement from its middle-slice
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
3. **Correction**: fibers within `periodic_band` (2 d) of a side are moved by that
   difference; beyond twice the band, not at all; in between, by a cosine-ramped part.
   Each fiber keeps its own deviation from the smooth motion, its tilt and waviness.
   Only the smooth motion is made continuous, so the fibers by the sides are not
   straightened.

   This step always runs with **Enforce periodic**; it is not an option. Where the
   sides hardly move it changes almost nothing. Where the fibers along opposite sides
   flow opposite ways, it is what makes them continuous across the seams; shifting
   apart alone (step 4) leaves much of that opposite motion.

   Making the region periodic changes the orientation near its sides: fibers flowing
   opposite ways on opposite sides cannot both be kept. The change is confined to a
   band of a few diameters along the sides, so the larger the region, the smaller the
   share of it affected. Take a region large enough that what happens along its sides
   does not matter.
4. **Copies and conflicts**: a fiber crossing a side also enters through the opposite
   side, as its translated copy. Distances are periodic, so fibers facing each other
   across a seam are shifted apart (or shrunk), or dropped, like any others.

   Before that, fibers doubled across the sides are dropped. The fibers along one side
   and those along the opposite side were not cut to fit each other: a copy may land
   on a fiber of the other side, the same fiber seen twice or two that cannot both fit
   across the seam. Pushing such a pair apart moves it by most of a diameter, and the
   push spreads through the packing and straightens the fibers far from the sides. The
   number of fibers the cell should hold is taken from the interior: the number of
   fiber centres at least d from the sides per area, averaged over the slices, times
   the area of the cross-section. While there are more fibers than that, the fiber
   whose copy comes within d / 2 of another fiber (its centre inside it), and overlaps
   most across the sides, is dropped. Fibers only close across a seam are kept and
   shifted apart. `m.info["fibres_doubled"]` counts the fibers dropped so.
5. **Periodic mesh**: the surfaces of opposite sides are declared periodic in gmsh, so
   their nodes match by translation. OpenCASCADE cuts the two sides independently, so a
   face and its translate may differ slightly in outline. Each face is paired with the
   face on the opposite side of the same extent whose outline, sampled along its
   boundary curves, lies closest to it (OpenCASCADE's areas and centres of thin faces
   are too inaccurate to pair by); the mesh of the far side is then copied exactly. `m.periodic` lists them as rows
   `(master, slave, axis)`: node `slave` on `x = x0` (axis 0) or `y = y0` (axis 1) is node
   `master` on the opposite side minus the period. Periodic boundary conditions are set
   from these pairs in the solver.

Netgen's optimiser does not keep a mesh periodic, so a periodic mesh is optimised by
gmsh's own optimiser only.

## In the viewer

Step by step, with screenshots: [GUI → FE mesh](../gui/mesh).

Analysis → **UD fiber tracking** → **Generate FE mesh** (Ctrl+Shift+E) opens its own
window. It needs gmsh.

- **Fibers**: a tracked fibers result and the diameter (from the result). The matrix
  element size, fiber element size, section spacing, least gap and side margin are each
  "auto" (derived from d) at their minimum. **Around a fiber** is the least number of
  elements around a fiber's circumference (16). **Aim at** scales the sizes together to
  about that many elements; at its minimum, "off" (the default), the sizes are used as
  given. **Aspect along fibers** (4 by default here; 1 makes the elements equal in all
  directions) makes the elements that many times longer along the fibers. **Too close**
  chooses how fibers closer than the diameter plus the gap are separated: shift
  apart (the default; the diameter is kept) or shrink. **Min diameter** (in % of d,
  default 80 %) applies when shrinking: fibers that would have to shrink further are
  left out. Also
  choose linear (TET4) or quadratic (TET10) elements, and whether to optimise them.
  **Enforce periodic (sides)** makes the morphology and the mesh periodic. Its Helmholtz
  length r (d) and band (2 d) are "auto" at their minimum.
- **Generate** builds the mesh in the background. While it runs, the line under the
  progress bar says the step and the time elapsed: placing the fibers, moving them apart
  (pass, sweep, round and section), keeping them clear of the sides, building each
  fiber's surface, then gmsh's cutting, meshing and optimising, whose length is not
  known (the bar only spins). **Stop** ends the run between two steps; it cannot
  interrupt a gmsh step. When done it reports:
  - the nodes and elements, and the time taken
  - the lines dropped
  - the fibers shrunk
  - the fiber volume fraction
  - the element quality
  - the element sizes used, and the meshings it took to aim at the number of elements
- **Preview**: the mesh is cut by the slice shown and drawn over it, fiber elements in
  orange and matrix edges in blue.
- **Save mesh** writes the FEAX `.npz` or a `.vtu` for ParaView, with the material,
  fiber and direction as cell data. A periodic mesh's `.npz` also holds the node pairs
  `periodic`.
- **Results**: each mesh generated joins the Results panel as **FE mesh · region** and is
  drawn over the slices of the main window, fiber elements in orange and matrix elements
  in blue, with their edges. Its **Map** chooses how:
  - **Cut by the slices**: the elements cut by the slice planes, in the 2D views and on
    the slices shown in 3D
  - **Whole elements at the slices (3D)**: the elements the slice planes reach, drawn
    whole, not cut, so the element shapes show
  - **Outer surface (3D)**: the outside of the whole mesh
  - **Cut away towards the viewer (3D)**: the mesh as a solid block with the corner
    towards the camera cut out at the slices shown, so the slices show in that corner
    and the mesh around it. The elements at the planes are drawn whole, in their own
    shapes. Turning the view past a slice moves the corner when the turn ends; a hidden
    slice does not cut

  The 2D views always show the mesh cut by their slice. **Edit** brings the mesh's
  settings and its fibers back into this window; generating again replaces it. Tracking
  the fibers again marks the mesh out of date. Scenes and Export → Selected result keep
  the mesh; the TIFF slice export leaves it out.
- A mesh written with **Save mesh** (`.npz`) can be read back with File → Import
  results, onto a volume with the same voxel size. Its box in the volume comes from the
  mesh's own record of its origin and voxel size; a region of that box is used, or made.
