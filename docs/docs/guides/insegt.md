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

Annotated slices of another stack, such as another region of the same volume, can teach
the segmenter as well: `seg.set_examples([(grey, mask, labels), ...])`, each `(h, w)` of
any size. They go through the segmenter's own features and tree, so their labels carry
by what the pixels look like, not by where they are, and add to the dictionary with the
segmenter's own annotations.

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

The tree is learnt once; a stroke only updates $D$, so only the slice shown is
segmented again.

## Settings

| Setting | Default | |
|---|---|---|
| `sigmas` | (1, 2, 4) | feature scales [pixels]; larger for larger structures |
| `branching`, `layers` | 5, 4 | k-means tree: up to $5^4 = 625$ leaves |
| `patch_size` | 9 | propagation patch [pixels], odd; about the size of a feature |
| `training_samples` | 30000 | pixels sampled to build the tree |
| `training_slices` | 5 | evenly spaced slices the samples come from |
| `iterations` | 10 | Lloyd iterations per split of the tree |
| `seed` | 0 | sampling and k-means initialisation |
| `workers` | 1 | feature filters computed concurrently (threads) |

Memory: the features of one slice take $60 \cdot \mathrm{len}(\sigma)$ bytes per pixel
(720 MB for a 2000 × 2000 slice at three scales).

## Cross-sections: peaks of the fiber probability

The fiber cross-sections are taken from the probability of the fiber classes, not from
the labels: each maximum of the probability (averaged over a few slices along the
fibers) seeds one cross-section, which takes the pixels of the probability's body that
flow down to it (`inspection.segmentation.split_at_peaks`). A fiber too faint for its
pixels to be labelled fiber still has a peak, and is kept; a speck with no peak is
dropped. Touching fibers are split where the probability dips between their peaks.

```python
from inspection.segmentation import split_at_peaks

# classes 1 Fiber, 2 Matrix; marked centres learnt as class 3, counted as fiber
labels, fiber = seg.segment_all(probability_of=(1, 3))   # uint8 0 ... 255
p = fiber[k - 2 : k + 3].mean(axis=0) / 255.0            # averaged over ±2 slices (UD)
objects = split_at_peaks(p, min_distance=5, peak=0.5, body=0.4)
```

Averaging over a few slices uses the fibers' continuity in a unidirectional material.

### Touching fibers: marked centres

Where fibers touch without a visible dip, marking the **centre** of each fiber helps:
the centres are learnt as a class of their own, a small disk inside each fiber, so the
dictionary learns how a fiber centre looks from its neighbourhood and the probability
peaks there. A centre needs a small disk rather than one pixel: neighbouring pixels have
nearly the same patch, so only a target of some width makes the probability peak at the
centre. The centre class is counted as fiber.

The appearance of a fiber depends on its diameter in pixels, so the scales follow it: the
feature scales about 0.1, 0.2 and 0.3 of the diameter, the patch about 0.9 of it, the
radius of the centre disks 0.2 and the smallest distance between peaks 0.5.

## In the viewer

Step by step, with screenshots: [GUI → InSegt](../gui/insegt).

Analysis → Segmentation → InSegt opens the plugin in its own window. Choose a region and
the plane of its slices (normal to the region's axis by default, or to z, y or x), name
the classes (click a colour to change it, double-click a name to rename it), paint by
dragging with the left button (the right button erases), and press **Build model**: from
then on every stroke updates the segmentation of the slice shown. **Apply to region**
segments every slice of the region and puts the result in the Results panel, with the
voxel count and fraction of each class. Each region and plane has one InSegt result:
applying again overwrites it, in its place.

A class ticked **Fiber** (the default *Fiber* class is) marks fibers with a click: a
click at a fiber's centre paints a disk of the **fiber diameter** as that class and keeps
the centre (a red cross); a right click on a marked fiber removes it, centre and disk.
A drag still paints with the brush, to correct the disks. The centres are learnt as a
hidden class (a disk of radius 0.2 d inside each fiber), which the segmentation shows as
the fiber class around it; a centre whose pixel is erased or painted another class is
forgotten. The fiber diameter also sets the feature scales, patch and split distance;
left "by hand", a click paints a disk of twice the split distance. Under
*Cross-sections*, the averaging over slices, the peak and body thresholds of the fiber
probability and the smallest distance between peaks are set, and *Preview
cross-sections* shows the slice's cross-sections. With a class ticked Fiber, Apply also
adds the cross-sections, one label per fiber and slice, ready for Analysis → UD fiber
tracking.

The annotations are kept per region and plane. Choosing another region keeps those
drawn so far, and returning to a region brings its own back to edit. With **Learn from
the other regions** (on by default), the slices annotated in the other regions and
planes of the volume also train the model of the region shown. A labelling drawn once in
one region thus segments the others, and strokes added there refine it. The model's line
says how many slices of which regions it learns from; **Forget them** drops them. A new
volume starts afresh.

The annotations (strokes and marked fibers, and those of the other regions learnt from)
are kept with the results, so Results → Edit brings them back, with the settings, to
change them and apply again, which overwrites that result (see Reading and writing).

[^1]: A. B. Dahl and V. A. Dahl, "Dictionary based image segmentation", *Scandinavian
    Conference on Image Analysis* (SCIA), 2015.
[^2]: V. A. Dahl, M. J. Emerson, C. H. Trinderup and A. B. Dahl, "Content-based
    propagation of user markings for interactive segmentation of patterned images",
    arXiv:1809.02226.
