---
title: InSegt
sidebar_position: 7
---

# InSegt

**Analysis → Segmentation → InSegt...** (Ctrl+Shift+S) segments a region into classes from
strokes on a few slices, and finds the fiber cross-sections at the peaks of the fiber
probability. The method is described in [Interactive segmentation](../guides/insegt).
The window has the layout of the other [tool windows](otsu#the-tool-windows).

![The InSegt window: the model and the classes on the left; a slice with strokes, marked fiber centres and the segmentation on the right.](/img/gui/insegt.png)

## Workflow

1. Choose the **Region** and the **Plane**.
2. Set the **Fibre diameter** in pixels, if it is known: it sets the feature scales, the
   patch and the split distance.
3. On a slice, mark the fibers and paint the other classes (below).
4. **Build model**. From then on, every stroke updates the segmentation of the slice
   shown.
5. Move to other slices, correct where the segmentation is wrong, and repeat.
6. **Apply to region**.

## Model

- **Fibre diameter [px]**: the disk a click paints as a fiber. It also sets **Feature σ**
  (0.1, 0.2 and 0.3 of it), the **Patch size** (about 0.9 of it) and the cross-sections'
  **Min distance** (half of it). **by hand** (0) leaves them as typed.
- **Feature σ**: the scales of the Gaussian derivative features, in pixels.
- **Learn from the other regions**: also learn from the slices annotated in other regions
  and planes of the volume. Their annotations are kept when the region changes. **Forget
  them** drops them.
- **Tree branching**, **Tree layers**: the k-means tree of the dictionary.
- **Patch size**: the side of the propagation patch, odd.
- **Training pixels**: the pixels sampled to build the tree.

The line under **Build model** says whether the model is built, whether the settings have
changed since, and which other regions it learns from.

## Classes and annotation

The list holds the classes, **Fibre** and **Matrix** at first. Click a colour to change
it, double-click a name to rename it. **Add** and **Delete** change the classes; deleting
a class asks before erasing its strokes. The selected class is the brush.

Tick **Fibre** for the class of the fibers. With that class selected:

- **Click** at a fiber's centre: marks it (a red cross) and paints a disk of the fiber
  diameter. A click near a marked centre moves it.
- **Right click** on a marked centre: removes it and its disk.

With any class:

- **Drag**: paints with the brush of **Brush radius**.
- **Right drag**: erases.

**Clear slice** erases the strokes and centres of the slice shown. Strokes stay inside the
region. The line under the slice lists the annotated slices and the fibers marked.

## Cross-sections

When a class is ticked **Fibre**, the fiber cross-sections are found at the peaks of its
probability:

- **Average over ± [slices]**: the probability is averaged over this many slices on each
  side.
- **Peak threshold**: the smallest probability of a peak; one cross-section each.
- **Body threshold**: the smallest probability of a pixel of a cross-section, at most the
  peak threshold.
- **Min distance [px]**: the smallest distance between two peaks, about a fiber radius.
- **Preview cross-sections**: shows the cross-sections of the slice, without the
  averaging over slices.

## Display

**Show segmentation**, and the opacity of the **Segmentation** and of the **Strokes**.

## Applying

**Apply to region** segments every slice of the region and adds:

- **InSegt · region**: the classes, in their colours.
- **InSegt cross-sections · region**: the fiber cross-sections, if a class is ticked
  **Fibre**. Along z, they are the input of the [fiber tracker](tracking).

The annotations and the marked centres are stored with the result, and saved in the
scene. A region and plane hold one InSegt result: applying again replaces it.

[Edit](results#edit-run-again) restores the classes, the settings and the annotations,
including those learnt from other regions, shows the first annotated slice and builds the
model again.
