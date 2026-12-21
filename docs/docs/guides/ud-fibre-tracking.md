---
title: Tracking
sidebar_position: 1
---

# UD fiber tracking

Continuous fibers of a **unidirectional** composite, running along **z** through the
region, one by one: their cross-sections in the z slices are linked into fibers, mended,
and fitted with smooth centre lines. Fibers in other directions and discontinuous
(short) fibers are out of scope.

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

The fibers tracked here are the input of the other pages of this plugin:
[reconstructing a binarized image](ud-reconstruction), [a finite-element
mesh](ud-fe-mesh), and [synthetic volumes](ud-synthetic) to check against.

## One run, set by the diameter

`run` takes the fibers from cross-sections to fitted centre lines in nine steps, one of
them optional. Every
distance follows from the fiber diameter `d`; `Settings` overrides any of them.

1. **Track** the cross-sections from slice to slice (`tracking.track`, below). Pieces
   shorter than `min_track` slices (5 d) are dropped: in a stack of continuous fibers
   they are mostly fragments that would block the others, and the next steps recover
   what they held.
2. **Bridge** the pieces of one fiber (`modify.dedupe`, `modify.bridge`). Where two lines
   follow one fiber in a slice (closer than 0.6 d: two fibers' centres are about d
   apart), the shorter gives way. A line ending up to `bridge_gap` slices (20) before
   another starts near where it was heading (within `bridge_distance`, 0.5 d, times
   $\sqrt{\text{slices}}$) is joined to it, the gap interpolated; so is a line
   **overlapping** another for up to `max_overlap` slices (15): one fiber followed twice,
   2–3 px apart, after a tracking restart. The overlap is taken from the later line.
3. **Extend** every line ending inside the stack (`modify.extend`): grown on along the
   orientation, each step drawn to the fiber pixels within half a diameter, until it
   meets another line or leaves the stack; the lines that meet are joined.
4. **Fill** (`modify.fill`): every `seed_every` slices (20), a new fiber is seeded at each
   cross-section no line passes and grown both ways in the same way.
5. **Realign** (with an orientation only; `modify.realign`): runs whose direction differs
   from the orientation by more than `mismatch` (10°) are redrawn along it.
6. **Fit** each line with a Bézier curve of `n_control` control points (10) along the
   slices (`modify.fit_bezier`): least squares with the slice position as parameter, so
   the curve is a function of z, and a small penalty on the bend of the control polygon
   that keeps the ends of a high-degree fit from following the noise. Fewer control
   points give straighter fibers (2: straight lines).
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
   (`r.inferred`, one flag per point) and saved with the fibers.
9. **Delete broken fibers**: every line still ending inside the region is deleted
   (`r.broken` counts them). The fibers run through the region, so such a line is not a
   whole fiber. Lines ending at a side of the region are kept: the fiber leaves there.

   **Pieces stuck to a side** are deleted too (`pipeline.on_side`; `r.side_pieces`
   counts them): lines that do not run through every slice and stay within a quarter
   diameter of one side all along. They follow a fiber whose centre is on or beyond the
   side: only the edge of its cross-section shows, its centroid is pulled inside, and
   it is lost wherever that sliver is too thin, so the fiber comes out as a few pieces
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
| `sigma` | 2 slices | realign |
| `min_length` | 20 slices | remove |
| `enforce` | off | close |

## Tracking

Slice by slice, every fiber still open **predicts** where its centre will be, and the
centroids of the slice's cross-sections are linked to the predictions
(`tracking.track(objects, max_shift, max_gap, drift, progress, min_area)`):

- **Prediction**: from the fiber's own motion (its centroid shift per slice, smoothed
  over the slices it has crossed), or from a *drift*: the shift per slice
  $(v_y / v_z,\ v_x / v_z)$, per row and column, of the fiber direction $v$ of an orientation analysis,
  sampled at the fiber's centre (`drift_from_angles`), where it is known.
- **Merges**: where the predicted centres of two or more fibers seen in the previous
  slice fall inside one cross-section at least 1.4 times the median cross-section of the
  slice (touching fibers the 2D split left as one object), its pixels are divided among
  them, each pixel to the nearest predicted centre.
- **Links**: pairs closer than `max_shift` (times $\sqrt{s}$ for a fiber last seen $s$
  slices ago) are taken one to one in order of increasing cost, the distance plus
  `max_shift` for every slice skipped, so continuing a fiber beats reviving one.
- **Gaps**: a fiber without a cross-section stays open for `max_gap` slices; after that
  it ends, and a cross-section left unlinked starts a new fiber.

A fiber never branches and has at most one cross-section per slice. Coordinates are
continuous voxels of the stack: voxel $j$ spans $[j, j + 1)$, so slice $k$ is at
$k + 0.5$.

## Checking

- **Direction** (`modify.mismatch_angles`): the angle between each centre line's tangent
  and the orientation around it. Where it is large, a line has jumped to a neighbour or
  followed noise.
- **Coverage**: the share of cross-sections no line passes within a third of a diameter.
- **Volume fraction** (`modify.local_vf`, `modify.tracks_vf`): in a square window of
  three diameters, the fraction of fiber pixels of a segmentation against the lines'
  count times $\pi d^2/4$. A positive difference marks fiber the lines miss.

`modify.render(centres, offsets, shape, diameter)` draws the lines as disks of the
diameter, one label per fiber.

## In the viewer

Step by step, with screenshots: [GUI → Fiber tracking](../gui/tracking).

Analysis → **UD fiber tracking** → **Track** (Ctrl+Shift+F) opens its own window.

- **Inputs**
  - **Cross-sections**: a z-sliced segmentation from the Results panel: Otsu's objects,
    InSegt's cross-sections, or an InSegt result. For an InSegt result, choose the
    **Fiber class**; it is split by the watershed at 0.3 d.
  - **Orientation** (optional): guides tracking, extending and filling, and adds the
    direction check.
  - **Vf check** (optional): a segmentation of the fiber pixels over the same region,
    such as Otsu's, for the volume-fraction check.
  - **Diameter d**: **Estimate** takes the median distance between neighbouring
    cross-sections, which equals the diameter where fibers touch.
  - **Control points** of the Bézier fit.
  - **Enforce connection** (off by default): closes every end left inside the region,
    for fibers known to run through it. The points it adds are drawn orange, counted in
    the banner, and saved as inferred.
- **Advanced**: holds the other settings. A value at its minimum shows "auto" and
  follows from d.
- **Run** does all the steps in the background.
- **The check**: a banner above the views reports:
  - the fibers
  - how many run through all slices
  - how many broken fibers and pieces stuck to a side were deleted
  - the share of cross-sections without a line
  - the share of centres off the orientation (with an orientation result)
  - the mean Vf difference (with a Vf check)

  The banner asks for a new run once a setting has changed.
- **The views**
  - The cross-section shows the cross-sections no line passes (red) and the fiber
    centres (green; magenta where they are off the orientation, orange where inferred). With a Vf check it also
    shows the Vf difference, with its colour bar, and the pointer reads both fractions.
  - The longitudinal section, through the point clicked, shows the centre lines nearby,
    with their inferred stretches in orange.
- **Save as result** adds the fibers to the Results panel: centre lines, drawn in the 3D
  view, and voxels drawn as disks of the diameter. The settings and the log go with
  them; Export → Selected result writes them to a `.npz`.
