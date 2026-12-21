---
title: Reconstructing a binarized image
sidebar_position: 2
---

# Reconstructing a binarized image

`reconstruct.reconstruct(centres, offsets, shape, diameter, gap=0)` redraws the fibers as
a clean 3D image, one label per fiber.

- Each fiber is a **cylinder** of the diameter around its centre line. A voxel of a z
  slice belongs to it when its distance to the fiber's axis is at most d/2. The axis is
  the line through the slice's centre point along the local tangent, so a fiber tilted
  by $\theta$ cuts the slice as an ellipse, $d/\cos\theta$ long in the direction of the
  tilt.
- Where cylinders overlap, a voxel goes to the nearest axis.
- With a `gap`, voxels closer than `gap / 2` to the boundary between two fibers stay
  matrix, so touching fibers are kept apart.
- `volume_fraction(labels)` gives the fiber volume fraction of the result.

```python
from inspection.plugin.ud_fiber_track.reconstruct import reconstruct, volume_fraction

labels = reconstruct(r.centres, r.offsets, r.shape, diameter=10.2, gap=1.0)
binary = labels > 0
volume_fraction(labels)
```

Voxels are taken as cubes.

## In the viewer

Step by step, with screenshots: [GUI → Fiber tracking](../gui/tracking#reconstruct-binarized-image).

Analysis → **UD fiber tracking** → **Reconstruct binarized image** (Ctrl+Shift+R) opens
another window.

- **Input**: a tracked fibers result with centre lines (saved from Track, or imported).
  The diameter is taken from the result and can be changed; **Gap** keeps touching fibers
  apart.
- **Preview**: the slice shown is redrawn as the settings change, next to the original
  with the outlines of the reconstructed fibers over it. Its fiber fraction is shown too.
- **Reconstruct all slices** adds two results:
  - "Reconstructed", the binarized image with classes Fiber and Matrix;
  - "Fibers (reconstructed)", one label per fiber.

  Export → Slices as TIFF writes either one out.
