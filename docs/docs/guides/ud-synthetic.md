---
title: Synthetic volumes
sidebar_position: 4
---

# Synthetic volumes

`synthetic_ud()` builds a CT-like volume of UD fibres together with its true centre lines,
for checking the tracking and the periodic step against a known answer:

```python
from inspection.plugin.ud_fiber_track.synthetic import synthetic_ud

s = synthetic_ud(shape=(150, 150, 150), diameter=10.0, vf=0.55, seed=0)
s.save("synthetic_ud")  # slice_0000.tif ... and truth.npz (centres, offsets, labels, diameter, params)
```

The fibres are packed without overlap (random, from a shaken lattice), and move along z
by a smooth field: a tilted cluster in the middle (`cluster_tilt`), and opposite flows
along the sides (`edge_flow`: the left and right sides opposite ways along y, the top and
bottom along x), which a periodic morphology cannot keep. The same seed gives the same
volume.
