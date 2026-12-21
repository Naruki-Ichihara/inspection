---
title: Orientation
sidebar_position: 2
---

# Fiber orientation

Orientation is computed in two steps: the **structure tensor** of the volume, then one
**eigen-analysis** per voxel. Every angle is derived from that single result.

```python
from inspection.structure_tensor import structure_tensor
from inspection.orientation import (
    fiber_direction, polar_azimuth, projected_tilts, angle_to, mean_direction, anisotropy,
)

st = structure_tensor(volume, sigma=2.0, chunk_size=32, workers=8)
d = fiber_direction(st)                      # d.vector, d.eigenvalues

theta, phi = polar_azimuth(d.vector)         # from z; in the x-y plane
tilt_x, tilt_y = projected_tilts(d.vector)   # seen in the x-z and y-z planes
dev = angle_to(d.vector, mean_direction(d.vector))
confidence = anisotropy(d.eigenvalues)
```

## Structure tensor

At each voxel

$$
S = G_\sigma * \left(\nabla I \, \nabla I^{\mathsf T}\right),
$$

the outer product of the intensity gradient (Sobel operator) averaged by a Gaussian window
of standard deviation $\sigma$, the **integration scale**. A $\sigma$ comparable to the
fiber diameter (in voxels) follows single fibers; a larger one averages over bundles.

It is stored as the six upper-triangular components `[S_zz, S_zy, S_zx, S_yy, S_yx, S_xx]`,
shape `(6, z, y, x)`, `float32`. Large volumes can be processed in slabs along `z`
(`chunk_size`), each padded by the slices the filters reach, so the result
is identical whatever the slab size; `workers` processes slabs in parallel. `mode` sets
the boundary handling at the volume faces (`"nearest"` by default); `"wrap"` needs the
whole volume, `chunk_size=None`.

## Fiber direction

The fiber runs along the direction of least intensity variation: the eigenvector of $S$
with the **smallest** eigenvalue. The symmetric $3\times3$ eigenproblem is solved in closed
form at every voxel. A direction has no sign, so it is stored with $v_z \ge 0$,
and every angle treats $v$ and $-v$ as the same fiber.

| Quantity | Definition | Range |
|---|---|---|
| polar angle $\theta$ | angle from the $z$ axis | 0 to 90 deg |
| azimuth $\phi$ | $\operatorname{atan2}(v_y, v_x)$, from $+x$ towards $+y$ (clockwise on screen) | -180 to 180 deg |
| projected tilts | $\operatorname{atan2}(v_x, v_z)$, $\operatorname{atan2}(v_y, v_z)$ | -90 to 90 deg |
| angle to a reference | angle between $v$ and a given direction | 0 to 90 deg |

## Mean direction

`mean_direction` is the principal eigenvector of the orientation tensor
$\langle v v^{\mathsf T} \rangle$ over the selected voxels (`mask`). Unlike a plain average
of vectors it does not depend on the sign of each $v$.

## Anisotropy

$$
a = \frac{\lambda_\text{max} - \lambda_\text{min}}{\lambda_\text{max} + \lambda_\text{min}}
$$

is 0 where the tensor is isotropic (no preferred direction, e.g. a uniform region) and
approaches 1 where one direction dominates. Use it to mask voxels whose direction is not
meaningful, such as matrix-rich regions and voids.

## Over a region

`analyze` computes the maps of a region of interest block by block, keeping only those
asked for (4 bytes per voxel each). Each block is padded by the reach of the filters, so
the maps equal those of the whole volume cropped to the region.

```python
from inspection.orientation import analyze

r = analyze(volume, sigma=2.0, roi=roi, outputs=("theta", "phi", "angle"),
            reference="mean", memory_budget=1e9, workers=8)
r.maps["theta"]          # float32 over the region's bounding box, NaN outside the region
r.mean_direction         # [z, y, x]
r.statistics()           # per map: count, mean, std, p5, p50, p95
```

The maps available are `OUTPUTS`: `theta`, `phi`, `tilt_x`, `tilt_y`, `angle` (to the
reference: the region's mean direction or a given one) and `anisotropy`. Blocks are cubes
sized to `memory_budget`, or slabs of `chunk_size` slices along z.

## In the viewer

Step by step, with screenshots: [GUI → Orientation](../gui/orientation).

Analysis → **Orientation** (Ctrl+Shift+O) runs `analyze` on a region: choose the
**Region**, the **Scale σ**, the **Outputs** and the **Reference of the angle map**; under
**Advanced**, the **Boundary**, **Blocks** and **Threads**. **Run** computes in the
background with a progress bar, and the maps join the Results panel, where they are
drawn over the slices and shown as histograms and pole figures.
