---
title: Fiber tracking
sidebar_position: 8
---

# Fiber tracking

**Analysis → UD fiber tracking → Track...** (Ctrl+Shift+F) follows each fiber of a UD
region through its z slices, mends the gaps and fits a curve to it. The steps are
described in [Tracking](../guides/ud-fibre-tracking). The window has the layout of the
other [tool windows](otsu#the-tool-windows); its slices are always normal to z.

![The UD fiber tracking window: the inputs on the left; the banner, the tracked centres on a cross-section and the paths on a longitudinal section on the right.](/img/gui/ud.png)

## Inputs

- **Cross-sections**: fiber cross-sections in z slices: Otsu's objects, InSegt's
  cross-sections, or an InSegt result. An InSegt result is split by the watershed; choose
  its **Fibre class**.
- **Orientation** (optional): an orientation result. It predicts where each fiber goes,
  sets the direction of extending and filling, and checks the directions of the paths.
  **(none)** follows the fibers' own motion.
- **Vf check** (optional): fiber pixels over the same region, such as Otsu's, whose volume
  fraction is compared with that of the paths.
- **Diameter d [px]**: the fiber diameter. **Estimate** takes the median distance to the
  nearest cross-section, which is a diameter where fibers touch.
- **Control points**: of each fiber's Bézier curve along z (2: straight).
- **Enforce connection**: for fibers known to run through the region. Every end left
  inside is joined to a later start, or carried on along the orientation to the boundary.
  The points added are drawn orange and saved as inferred.

## Advanced

Tick **Advanced** to show the other settings. A value at its minimum reads **auto** and
follows from d.

| Setting | Step |
|---|---|
| **Max shift [px]**, **Max gap [slices]**, **Min cross-section [px]** | tracking |
| **Min piece [slices]** | pieces dropped before mending |
| **Bridge gap [slices]**, **Bridge distance [px]**, **Max overlap [slices]** | bridging |
| **Seed every [slices]** | filling in |
| **Mismatch above [°]** | realigning and the check against the orientation |
| **Min length [slices]** | removing short lines |

The values set stay in use while **Advanced** is unticked.

## Running

**Run** tracks, bridges, extends to the ends, fills in, realigns, fits the curves and
removes short lines. It can be stopped. The log of each step is shown under the buttons,
and the banner above the views sums up the run:

- the fibers, those through every slice, broken fibers (an end inside the region) and
  pieces stuck to a side
- the share of cross-sections with no line
- the points inferred to connect fibers
- the share of centres that mismatch the orientation
- the mean difference in fiber volume fraction, with **Vf check**

When a setting changes after a run, the banner asks to run again.

### Checking the result

- **Cross-section**: the slice with the cross-sections (red where no line passes) and the
  centres of the paths (green; magenta where they mismatch the orientation, orange where
  inferred). With **Vf check**, the difference in volume fraction is drawn over it, red
  where fibers lack lines and blue where lines outnumber the fibers, and the pointer
  reads it out.
- **Longitudinal**: click the cross-section to cut along that row. The paths near the row
  are drawn over all the slices, with the slice shown dashed.
- **Display**: show or hide the cross-sections, the centres and the Vf difference, and
  their opacity.

## Saving

**Save as result** adds **Fibres · region** to the Results panel: the paths, drawn as
centre lines in 3D, and the fibers as disks of the diameter in the slices. The tracking is
shown in the window first and saved only with this button.

[Edit](results#edit-run-again) restores the inputs and settings; run again to see the
paths. The Vf check is not restored.

## Reconstruct binarized image

**Analysis → UD fiber tracking → Reconstruct binarized image...** (Ctrl+Shift+R) draws the
tracked fibers back into the volume as a binary image. See
[Reconstructing a binarized image](../guides/ud-reconstruction).

![The Reconstruct window: the tracked fibers, the diameter and the gap on the left; the original slice with the fiber outlines and the reconstructed slice on the right.](/img/gui/reconstruct.png)

- **Result**: tracked fibers.
- **Diameter [px]**: taken from the tracking. Each fiber is a cylinder of this diameter
  around its path, so a tilted fiber cuts the slice as an ellipse. Where cylinders
  overlap, a pixel goes to the nearest path.
- **Gap [px]**: the least matrix width kept between touching fibers; 0: they touch.
- **Preview**: the outlines on the original slice, their opacity, and the fiber fraction
  of the slice shown.

**Reconstruct all slices** adds two results: **Reconstructed · region** (the classes
fiber and matrix) and **Fibres (reconstructed) · region** (one label per fiber). It cannot
be stopped.
