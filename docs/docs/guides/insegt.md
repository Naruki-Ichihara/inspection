---
title: Interactive segmentation
sidebar_position: 1
---

# Interactive segmentation (InSegt)

Segment a region into any number of classes from a few strokes on a few slices. The
strokes are spread to every pixel through a dictionary of image features, slice by slice
(2D).

```python
import numpy as np
from inspection.plugin.insegt.segmenter import Settings, from_roi
from inspection.roi import Cylinder

roi = Cylinder("core", axis=0, range=(0, 400), center=(512, 512), radius=300)
seg = from_roi(volume, roi, n_classes=2, settings=Settings(workers=8))

labels = np.zeros(seg.mask.shape, np.uint8)     # 0 = unlabelled
labels[100:104, 50:300] = 1                     # a stroke of class 1
labels[200:204, 80:260] = 2                     # a stroke of class 2
seg.annotate(10, labels)                        # slice 10 of the region
seg.annotate(250, more_labels)                  # as many slices as needed

seg.segment(120)                                # (H, W) uint8 labels of one slice
seg.probabilities(120)                          # (H, W, n_classes) float32
out = seg.segment_all(progress=print)           # (n, H, W) uint8, every slice
```

`from_roi` takes the region's slices normal to its axis, cropped to its bounding box, and
uses its cross-section as the mask; pixels outside it take no part and get label 0.
`axis=` slices it normal to another array axis instead, with the region's mask slice by
slice (`Roi.slices`). Put a result back in volume order with `np.moveaxis(out, 0, axis)`
at `roi.bounds(volume.shape)`. A plain stack works too: `Segmenter(stack, n_classes, mask)`
with one mask `(H, W)` for all slices or one per slice `(n, H, W)`.

Labels are `uint8`: 0 is unlabelled (in a stroke) or unassigned (in a result: outside
the mask, or no evidence for any class), `1 ... n_classes` the classes.

## Method

The method of Dahl and Dahl[^1][^2], implemented independently:

1. **Features.** Every pixel gets the Gaussian derivatives of the slice of all orders
   $o_y + o_x \le 4$ (15 per scale) at each scale $\sigma$, normalised over the training
   pixels to zero mean and unit variance.
2. **Dictionary.** Training pixels, sampled in the mask of a few evenly spaced slices, are
   clustered by a tree of k-means: `branching` clusters per node, `layers` levels. Every
   pixel is assigned to the leaf $a(x)$ reached by descending to the nearest centre.
3. **Propagation.** With a $p \times p$ patch, pixel $x$ links the dictionary entry
   $(a(x), d)$ to pixel $x + d$ for every offset $d$. An entry holds the fraction of its
   linked pixels that carry each class,

   $$
   D_c(k, d) = \frac{\#\{x : a(x) = k,\ \ell(x + d) = c\}}{\#\{x : a(x) = k,\ x + d \in M\}},
   $$

   with $\ell$ the strokes (0 where unlabelled) and $M$ the mask, summed over every
   annotated slice; a pixel $y$ of any slice averages the entries
   linked to it, $P_c(y) = \operatorname{mean}_d D_c(a(y - d), d)$, normalised over the
   classes. The label is the most probable class.

The tree is learnt once (seconds); a stroke only updates $D$, so the slice shown is
segmented again in a fraction of a second.

## Settings

| Setting | Default | |
|---|---|---|
| `sigmas` | (1, 2, 4) | feature scales [pixels]; larger for larger structures |
| `branching`, `layers` | 5, 4 | k-means tree: up to $5^4 = 625$ leaves |
| `patch_size` | 9 | propagation patch [pixels], odd; about the size of a feature |
| `training_samples` | 30000 | pixels sampled to build the tree |
| `training_slices` | 5 | evenly spaced slices the samples come from |
| `seed` | 0 | sampling and k-means initialisation |
| `workers` | 1 | feature filters computed concurrently (threads) |

Memory: the features of one slice take $60 \cdot \mathrm{len}(\sigma)$ bytes per pixel
(720 MB for a 2000 × 2000 slice at three scales).

## Touching fibres: marked centres

Where fibres touch without a visible boundary, a class of the pixels (fibre or matrix)
cannot tell them apart. Marking the **centre** of each fibre, including in the dense
clusters, turns the separation into a classification: the centres are learnt as a class
of their own, a small disk inside each fibre. The dictionary then learns how a fibre
centre looks from its neighbourhood, touching or not, and the maxima of the centre
probability become the markers of a watershed that splits the fibre classes into
cross-sections (`inspection.segmentation.split_by_probability`):

```python
from inspection.segmentation import split_by_probability

# classes 1 Fibre, 2 Matrix; the centres learnt as class 3
labels, centre = seg.segment_all(probability_of=3)       # uint8 0 ... 255
p = centre[k - 2 : k + 3].mean(axis=0) / 255.0           # averaged over ±2 slices (UD)
objects = split_by_probability(np.isin(labels[k], (1, 3)), p, min_distance=5, threshold=0.3)
```

A centre needs a small disk rather than one pixel: neighbouring pixels have nearly the
same patch, so only a target of some width makes the probability peak at the centre.
Averaging the centre probability over a few slices along the fibres uses their
continuity in a unidirectional material.

The appearance of a fibre depends on its diameter in pixels, so the scales follow it: the
feature scales about 0.1, 0.2 and 0.3 of the diameter, the patch about 0.9 of it, the
centre disks 0.2 and the smallest distance between centres 0.5.

## In the viewer

Analysis → Segmentation → InSegt opens the plugin in its own window. Choose a region and
the plane of its slices (normal to the region's axis by default, or to z, y or x), name
the classes (click a colour to change it, double-click a name to rename it), paint by
dragging with the left button (the right button erases), and press **Build model**: from
then on every stroke updates the segmentation of the slice shown. **Apply to region**
segments every slice of the region and adds the result to the Results panel, with the
voxel count and fraction of each class.

A class ticked **Fibre** (the default *Fibre* class is) marks fibres with a click: a
click at a fibre's centre paints a disk of the **fibre diameter** as that class and keeps
the centre (a red cross); a right click on a marked fibre removes it, centre and disk.
A drag still paints with the brush, to correct the disks. The centres are learnt as a
hidden class (a disk of 0.2 diameter inside each fibre), which the segmentation shows as
the fibre class around it; a centre whose pixel is erased or painted another class is
forgotten. The fibre diameter also sets the feature scales, patch and split distance;
left "by hand", a click paints a disk of twice the split distance. Under
*Cross-sections*, the averaging over slices, the centre threshold and the smallest
distance between centres are set, and *Preview cross-sections* shows the slice split at
its centres. With marked fibres, Apply also adds the cross-sections, one label per fibre
and slice, ready for Analysis → UD fibre tracking.

The annotations (strokes and marked fibres) are kept with the results, so Results →
Edit brings them back to change them and run again (see Reading and writing).

[^1]: A. B. Dahl and V. A. Dahl, "Dictionary based image segmentation", *Scandinavian
    Conference on Image Analysis* (SCIA), 2015.
[^2]: V. A. Dahl, M. J. Emerson, C. H. Trinderup and A. B. Dahl, "Content-based
    propagation of user markings for interactive segmentation of patterned images",
    arXiv:1809.02226.
