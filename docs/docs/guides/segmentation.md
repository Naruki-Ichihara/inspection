---
title: Binarisation
sidebar_position: 3
---

# Binarisation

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
