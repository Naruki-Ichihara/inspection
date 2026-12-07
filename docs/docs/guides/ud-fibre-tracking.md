---
title: UD fibre tracking
sidebar_position: 1
---

# UD fibre tracking

Continuous fibres of a **unidirectional** composite, running along **z** through the
region, one by one: their cross-sections in the z slices are linked into fibres, mended,
and fitted with smooth centre lines. Fibres in other directions and discontinuous
(short) fibres are out of scope.

```python
from inspection.plugin.ud_fiber_track.pipeline import Settings, run
from inspection.plugin.ud_fiber_track.tracking import drift_from_angles
from inspection.segmentation import binarize, otsu_threshold, split_stack

stack = volume[box]                                    # z slices of the region
objects = split_stack(binarize(stack, otsu_threshold(stack)), min_distance=3)
drift = drift_from_angles(theta, phi, offset=start)    # optional: an orientation result
r = run(objects, Settings(diameter=10.2), drift)

r.count, r.through, r.broken   # lines; through every slice; deleted as broken
r.side_pieces                  # deleted as pieces stuck to a side
r.centres, r.offsets           # centre lines: points (slice, row, column), split per line
r.log                          # what each step did
```

## One run, set by the diameter

`run` takes the fibres from cross-sections to fitted centre lines in nine steps, one of
them optional. Every
distance follows from the fibre diameter `d`; `Settings` overrides any of them.

1. **Track** the cross-sections from slice to slice (`tracking.track`, below). Pieces
   shorter than `min_track` slices (5 d) are dropped: in a stack of continuous fibres
   they are mostly fragments that would block the others, and the next steps recover
   what they held.
2. **Bridge** the pieces of one fibre (`modify.dedupe`, `modify.bridge`). Where two lines
   follow one fibre in a slice (closer than 0.6 d: two fibres' centres are about d
   apart), the shorter gives way. A line ending up to `bridge_gap` slices (20) before
   another starts near where it was heading (within `bridge_distance`, 0.5 d, times
   $\sqrt{\text{slices}}$) is joined to it, the gap interpolated; so is a line
   **overlapping** another for up to `max_overlap` slices (15): one fibre followed twice,
   2–3 px apart, after a tracking restart. The overlap is taken from the later line.
3. **Extend** every line ending inside the stack (`modify.extend`): grown on along the
   orientation, each step drawn to the fibre pixels within half a diameter, until it
   meets another line or leaves the stack; the lines that meet are joined.
4. **Fill** (`modify.fill`): every `seed_every` slices (20), a new fibre is seeded at each
   cross-section no line passes and grown both ways in the same way.
5. **Realign** (with an orientation only; `modify.realign`): runs whose direction differs
   from the orientation by more than `mismatch` (10°) are redrawn along it.
6. **Fit** each line with a Bézier curve of `n_control` control points (10) along the
   slices (`modify.fit_bezier`): least squares with the slice position as parameter, so
   the curve is a function of z, and a small penalty on the bend of the control polygon
   that keeps the ends of a high-degree fit from following the noise. Fewer control
   points give straighter fibres (2: straight lines).
7. **Remove** the lines shorter than `min_length` slices (20) that do not touch the
   boundary of the stack (`modify.remove_short`).
8. **Enforce connection** (opt-in, `enforce=True`; `modify.close_ends`): every end still
   inside the region is closed.
   - A line ending inside is joined to a line starting inside after it, however many
     slices apart. The start must lie within `bridge_distance` × $\sqrt{\text{slices}}$ of
     where the end was heading (along the orientation, else its own slope). Pairs are
     taken one to one, the nearest first, and the gap is filled by a cubic that meets
     both lines with their slopes.
   - An end with no such partner is carried on along the orientation to the first or last
     slice or a side. It stops short of another line (0.6 d), so a few ends can remain.

   These points have no cross-section behind them. They are marked **inferred**
   (`r.inferred`, one flag per point) and saved with the fibres.
9. **Delete broken fibres**: every line still ending inside the region is deleted
   (`r.broken` counts them). The fibres run through the region, so such a line is not a
   whole fibre. Lines ending at a side of the region are kept: the fibre leaves there.

   **Pieces stuck to a side** are deleted too (`pipeline.on_side`; `r.side_pieces`
   counts them): lines that do not run through every slice and stay within a quarter
   diameter of one side all along. They follow a fibre whose centre is on or beyond the
   side: only the edge of its cross-section shows, its centroid is pulled inside, and
   it is lost wherever that sliver is too thin, so the fibre comes out as a few pieces
   at one place.

| Setting | Default | Step |
|---|---|---|
| `diameter` | (required) | all |
| `n_control` | 10 | fit |
| `max_shift` | 0.3 d | track |
| `max_gap` | 3 slices | track |
| `min_area` | 0 px | track |
| `min_track` | 5 d slices | track |
| `bridge_gap` | 20 slices | bridge |
| `bridge_distance` | 0.5 d | bridge |
| `max_overlap` | 15 slices | bridge |
| `seed_every` | 20 slices | fill |
| `mismatch` | 10° | realign |
| `min_length` | 20 slices | remove |
| `enforce` | off | close |

## Tracking

Slice by slice, every fibre still open **predicts** where its centre will be, and the
centroids of the slice's cross-sections are linked to the predictions
(`tracking.track(objects, max_shift, max_gap, drift, progress, min_area)`):

- **Prediction**: from the fibre's own motion (its centroid shift per slice, smoothed
  over the slices it has crossed), or from a *drift*: the shift per slice
  $(v_x / v_z,\ v_y / v_z)$ of the fibre direction $v$ of an orientation analysis,
  sampled at the fibre's centre (`drift_from_angles`), where it is known.
- **Merges**: where the predicted centres of two or more fibres seen in the previous
  slice fall inside one cross-section at least 1.4 times the median cross-section of the
  slice (touching fibres the 2D split left as one object), its pixels are divided among
  them, each pixel to the nearest predicted centre.
- **Links**: pairs closer than `max_shift` (times $\sqrt{s}$ for a fibre last seen $s$
  slices ago) are taken one to one in order of increasing cost, the distance plus
  `max_shift` for every slice skipped, so continuing a fibre beats reviving one.
- **Gaps**: a fibre without a cross-section stays open for `max_gap` slices; after that
  it ends, and a cross-section left unlinked starts a new fibre.

A fibre never branches and has at most one cross-section per slice. Coordinates are
continuous voxels of the stack: voxel $j$ spans $[j, j + 1)$, so slice $k$ is at
$k + 0.5$.

## Checking

- **Direction** (`modify.mismatch_angles`): the angle between each centre line's tangent
  and the orientation around it. Where it is large, a line has jumped to a neighbour or
  followed noise.
- **Coverage**: the share of cross-sections no line passes within a third of a diameter.
- **Volume fraction** (`modify.local_vf`, `modify.tracks_vf`): in a square window of
  three diameters, the fraction of fibre pixels of a segmentation against the lines'
  count times $\pi d^2/4$. A positive difference marks fibre the lines miss.

`modify.render(centres, offsets, shape, diameter)` draws the lines as disks of the
diameter, one label per fibre.

## Reconstructing a binarized image

`reconstruct.reconstruct(centres, offsets, shape, diameter, gap=0)` redraws the fibres as
a clean 3D image, one label per fibre.

- Each fibre is a **cylinder** of the diameter around its centre line. A voxel of a z
  slice belongs to it when its distance to the fibre's axis is at most d/2. The axis is
  the line through the slice's centre point along the local tangent, so a fibre tilted
  by $\theta$ cuts the slice as an ellipse, $d/\cos\theta$ long in the direction of the
  tilt.
- Where cylinders overlap, a voxel goes to the nearest axis.
- With a `gap`, voxels closer than `gap / 2` to the boundary between two fibres stay
  matrix, so touching fibres are kept apart.
- `volume_fraction(labels)` gives the fibre volume fraction of the result.

```python
from inspection.plugin.ud_fiber_track.reconstruct import reconstruct, volume_fraction

labels = reconstruct(r.centres, r.offsets, r.shape, diameter=10.2, gap=1.0)
binary = labels > 0
volume_fraction(labels)
```

Voxels are taken as cubes.

## A finite-element mesh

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

### Periodic morphology and mesh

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

## Synthetic volumes

`synthetic_ud()` builds a CT-like volume of UD fibres together with its true centre lines,
for checking the tracking and the periodic step against a known answer:

```python
from inspection.plugin.ud_fiber_track.synthetic import synthetic_ud

s = synthetic_ud(shape=(150, 150, 150), diameter=10.0, vf=0.55, seed=0)
s.save("synthetic_ud")  # slice_0000.tif ... and truth.npz (centres, offsets, labels)
```

The fibres are packed without overlap (random, from a shaken lattice), and move along z
by a smooth field: a tilted cluster in the middle (`cluster_tilt`), and opposite flows
along the sides (`edge_flow`: the left and right sides opposite ways along y, the top and
bottom along x), which a periodic morphology cannot keep. The same seed gives the same
volume.

## In the viewer

Analysis → **UD fibre tracking** → **Track** (Ctrl+Shift+F) opens its own window.

- **Inputs**
  - **Cross-sections**: a z-sliced segmentation from the Results panel: Otsu's objects,
    InSegt's cross-sections, or an InSegt result. For an InSegt result, choose the
    **Fibre class**; it is split by the watershed at 0.3 d.
  - **Orientation** (optional): guides tracking, extending and filling, and adds the
    direction check.
  - **Vf check** (optional): a segmentation of the fibre pixels over the same region,
    such as Otsu's, for the volume-fraction check.
  - **Diameter d**: **Estimate** takes the median distance between neighbouring
    cross-sections, which equals the diameter where fibres touch.
  - **Control points** of the Bézier fit.
  - **Enforce connection** (off by default): closes every end left inside the region,
    for fibres known to run through it. The points it adds are drawn orange, counted in
    the banner, and saved as inferred.
- **Advanced**: holds the other settings. A value at its minimum shows "auto" and
  follows from d.
- **Run** does all the steps in the background.
- **The check**: a banner above the views reports:
  - the fibres
  - how many run through all slices
  - how many broken fibres and pieces stuck to a side were deleted
  - the share of cross-sections without a line
  - the share of centres off the orientation (with an orientation result)
  - the mean Vf difference (with a Vf check)

  The banner asks for a new run once a setting has changed.
- **The views**
  - The cross-section shows the cross-sections no line passes (red) and the fibre
    centres (green; magenta where they are off the orientation, orange where inferred). With a Vf check it also
    shows the Vf difference, with its colour bar, and the pointer reads both fractions.
  - The longitudinal section, through the point clicked, shows the centre lines nearby,
    with their inferred stretches in orange.
- **Save as result** adds the fibres to the Results panel: centre lines, drawn in the 3D
  view, and voxels drawn as disks of the diameter. The settings and the log go with
  them; Export → Selected result writes them to a `.npz`.

Analysis → **UD fibre tracking** → **Reconstruct binarized image** (Ctrl+Shift+R) opens
another window.

- **Input**: a tracked fibres result with centre lines (saved from Track, or imported).
  The diameter is taken from the result and can be changed; **Gap** keeps touching fibres
  apart.
- **Preview**: the slice shown is redrawn as the settings change, next to the original
  with the outlines of the reconstructed fibres over it. Its fibre fraction is shown too.
- **Reconstruct all slices** adds two results:
  - "Reconstructed", the binarized image with classes Fibre and Matrix;
  - "Fibres (reconstructed)", one label per fibre.

  Export → Slices as TIFF writes either one out.

Analysis → **UD fibre tracking** → **Generate FE mesh** (Ctrl+Shift+E) opens a third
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
