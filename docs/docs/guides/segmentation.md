---
title: Binarisation and splitting
sidebar_position: 3
---

# Binarisation and splitting

```python
from inspection.segmentation import otsu_threshold, binarize

t = otsu_threshold(volume)                 # mask=... to leave out the air around a specimen
fibres = binarize(volume, t)               # bright phase: volume > t
voids = binarize(volume, t, dark=True)     # dark phase:   volume < t
```

Otsu's method picks the threshold that maximises the between-class variance of the
intensity histogram. The histogram follows scikit-image's `threshold_otsu`: one bin per
value for integer volumes, 256 bins between the minimum and the maximum for floating-point
volumes; the threshold is a bin centre.

The class weights and means are accumulated in double precision. scikit-image accumulates
them in single precision, which on volumes of tens of millions of voxels can select a
neighbouring bin; the threshold here is then the exact optimum.

No morphological post-processing is applied.

## Splitting touching objects

Touching fibre cross-sections form one connected blob after thresholding. A
marker-controlled watershed splits them, slice by slice (2D):

```python
from inspection.segmentation import split, split_stack

objects = split(fibres[k], min_distance=3)            # one slice: int32 labels 1 ... n
labels = split_stack(fibres, min_distance=3)          # (n, H, W): labels unique over slices
labels = split_stack(fibres, min_distance=None)       # no split: connected components
```

1. The Euclidean distance $d$ of every object pixel to the background is computed.
2. **Markers**: the maxima of $d$ over a square window of half-width `min_distance`;
   maxima of one object at most about `min_distance` apart form one marker. An object
   without a maximum gets one at its deepest pixel, so **every object keeps a label**:
   nothing is removed.
3. **Watershed**: the markers grow over the objects in order of increasing $-d$
   (8-connected; pixels of equal height in the order they are reached). There are no
   watershed lines.

`min_distance` is about the radius of one object in pixels: larger merges more, smaller
splits more. The watershed is implemented here (numba); on fibre images it agrees with
scikit-image's `watershed` to 99.99 % of the pixels (the rest are ties of equal height),
at the same speed: about 0.1 s for a 1000 × 1000 slice.

## In the viewer

Analysis → Segmentation → Otsu opens a window on one region, sliced normal to its axis or
to any of z, y and x: the phase (bright fibres or
dark voids), the threshold (Otsu's threshold of the region, from evenly spaced slices, or
any value) and the watershed's minimum distance, with the objects of the slice shown
updated as they change. **Apply to region** labels every slice and adds the objects to the
Results panel, with their number and size statistics.

