---
title: Regions of interest
sidebar_position: 3
---

# Regions of interest

Every analysis runs on a region of interest. The regions are listed in the **ROI** tab,
which **Analysis → Regions of interest** (Ctrl+R) brings to the front.

![The ROI tab: the list of regions, the buttons to add them, and the selected box region as numbers.](/img/gui/roi.png)

## Adding a region

**Box**, **Cylinder** and **Polygon** add a region of that kind, selected and shown:

| Kind | Starts as |
|---|---|
| **Box** | the middle half of the volume along each axis |
| **Cylinder** | along z through every slice, centred, a quarter of the smaller cross-section across |
| **Polygon** (a prism) | along z through every slice, with no vertices yet |

The region is then sized by drawing or by numbers.

## Drawing in the 2D views

**Draw in 2D views** switches to the four panes, and the left button then draws on the
selected region instead of panning. The hint under the button says what to do:

- **Box**: drag a rectangle in any 2D view. It sets the two ranges of that view; the range
  along the view's normal is kept.
- **Cylinder**: in the view normal to its axis, press at the centre and drag outwards to
  the radius. In the other views, drag along the axis to set the range of slices.
- **Polygon**: in the view normal to its axis, click each vertex and double-click to
  close. A click after the polygon is closed starts a new outline. In the other views,
  drag to set the range of slices.

Turn **Draw in 2D views** off to pan with the left button again.

## Selected region

The selected region as numbers, in voxels, first to last inclusive:

- **Box**: the ranges in z, y and x.
- **Cylinder**: the **Axis**, the **First slice** and **Last slice**, the centre in the
  two other axes and the **Radius**.
- **Polygon**: the **Axis**, the slice range and the number of **Vertices**; **Clear
  vertices** removes them. A polygon needs three vertices to hold a voxel.

Changing the axis of a cylinder or a polygon starts it again across every slice; the
vertices of a polygon are cleared. The line at the bottom gives the number of voxels in
the region and the size of its bounding box.

## The list

- Click the colour of a region to change it. Its results take the same colour.
- Tick a region to show its outline. The selected region is drawn thicker; in 2D a
  region is drawn where it cuts the slice, in 3D as its outline.
- Double-click the name to rename it.
- **Delete** removes the selected region, without asking.

:::note
Results remember their region by its name. Rename a region before it is used, not after.
:::

## Regions to and from files

**Export → Regions...** writes every region to a `.json` file, with the size of the
volume they were drawn on. **File → Import regions...** adds the regions of such a file
to those of the session. It needs a volume of the same size; a region equal to one
already there is not added twice, and a name that is taken gets a number.

Regions are cleared when the volume is replaced (**File → Import images**,
**File → Import scene**) or its axes are changed (**Edit → Axes**).
