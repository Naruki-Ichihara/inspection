---
title: Otsu
sidebar_position: 6
---

# Otsu segmentation

**Analysis → Segmentation → Otsu...** (Ctrl+Shift+B) splits a region into objects by a
grey-level threshold, slice by slice, and splits touching objects by the watershed. The
method is described in [Binarisation and splitting](../guides/segmentation).

![The Otsu window: the threshold and the watershed on the left, the objects of one slice on the right.](/img/gui/otsu.png)

## The tool windows

Otsu, InSegt, the fiber tracker, the reconstruction and the FE mesh open in windows of the
same layout: the settings on the left, a slice with a slider on the right, and the slice
and its number under it.

- **Zoom**: the wheel, about the pointer.
- **Pan**: drag with the middle button.
- **Fit**: double-click.

Outside the region, the slice is dimmed. Long runs show a progress bar, the time taken
and, where they can be stopped, **Stop**. Closing the window stops a run.

Otsu and InSegt work on one region and one plane, chosen at the top:

- **Region**: a region of interest.
- **Plane**: the slices to work on, normal to z, y or x. A new region sets it normal to
  the region's axis.

## Settings

- **Phase**: **Bright (fibres)** or **Dark (voids)**: the side of the threshold that
  forms the objects.
- **Threshold**: set to Otsu's threshold of the region when it is chosen, computed from
  slices spread over the region. Type another value to change it; **Otsu** sets it back.
- **Split touching objects (watershed)**: splits objects that touch.
  - **Min distance [px]**: the smallest distance between two object centres, about the
    radius of one object. Larger merges more, smaller splits more.

  Without the split, the objects are the connected pixels.
- **Display**: show the objects over the slice, and their opacity.

The objects of the slice shown are found again as the settings change; their number is
given under the slice.

## Applying

**Apply to region** labels every slice of the region and adds **Otsu · region** to the
Results panel: one object per cross-section, numbered on through the slices. It can be
stopped. The objects of a region along z are the input of the
[fiber tracker](tracking).

[Edit](results#edit-run-again) restores the region, the plane, the phase and the split. A
threshold typed by hand is restored as typed; Otsu's threshold is computed again from the
region.
