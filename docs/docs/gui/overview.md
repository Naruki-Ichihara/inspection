---
title: Overview
sidebar_position: 1
slug: /gui
---

# The viewer

The viewer runs every step of `inspection` without programming: it reads the CT images,
draws regions of interest, runs the analyses in their own windows, lists their results
over the volume, and saves the whole session as one scene file. It calls the same
functions as the Python API, so a result made in the viewer equals that of a script with
the same settings.

![The main window in the four panes: the z slice, the 3D view, the y and x slices, and the Results tab with an FE mesh selected.](/img/gui/main.png)

*The main window in the four panes. An FE mesh of a box region is drawn over the slices
and cut away towards the viewer in 3D; the Results tab lists the runs of the scene and
gives the statistics of the selected one.*

## Starting

```bash
inspection-gui
```

or from the Start menu after the Windows installer (see [Installation](../installation.md)).
The viewer opens maximised. From Python, `inspection.gui.view(volume, spacing)` opens it
on an array already in memory.

## A typical session

| Step | Menu | Page |
|---|---|---|
| Read the slices, cropped to what is needed | **File → Import images** (Ctrl+I) | [Reading images](./import.md) |
| Turn the volume so that the fibers run along z | **Edit → Axes** (Ctrl+T) | [Reading images](./import.md#axes) |
| Draw the regions to analyse | **Analysis → Regions of interest** (Ctrl+R) | [Regions of interest](./regions.md) |
| Fiber orientation of a region | **Analysis → Orientation** (Ctrl+Shift+O) | [Orientation](./orientation.md) |
| Fibers of a region | **Analysis → Segmentation → Otsu** or **InSegt** | [Otsu](./otsu.md), [InSegt](./insegt.md) |
| Fiber paths, a binary image, an FE mesh | **Analysis → UD fiber tracking** | [Fiber tracking](./tracking.md), [FE mesh](./mesh.md) |
| Elastic properties and strength | **Analysis → Composites** (Ctrl+Shift+C) | [Composites](./composites.md) |
| Save everything to one file | **Export → Scene** (Ctrl+S) | [Results and scenes](./results.md#scenes) |

Each analysis adds its results to the **Results** panel, where they are shown over the
slices, can be reopened, changed and run again, and are exported.

## The main window

The volume is shown in one of two layouts, chosen in the **View** menu and remembered:

| Layout | Shortcut | Views |
|---|---|---|
| **3D** | Ctrl+1 | the 3D view alone |
| **Four panes** | Ctrl+4 | the z slice (top left), the 3D view (top right), the y slice (bottom left) and the x slice (bottom right) |

On the right, three tabs hold the panels:

- **Display**: the grey levels and the slices (below).
- **ROI**: the regions of interest ([Regions of interest](./regions.md)).
- **Results**: the results of the analyses ([Results and scenes](./results.md)).

The status bar gives the size of the volume, its data type and its voxel size, and
reports what was opened, saved or exported.

### 2D views

Each 2D view shows one slice, in the orientation of the image files for the z slice:

| View | Right | Down |
|---|---|---|
| z slice | x | y |
| y slice | x | z |
| x slice | y | z |

See [Coordinate system](../coordinates.md).

- **Pan**: drag with the left or the middle button.
- **Zoom**: turn the wheel or drag with the right button.
- **Slice**: the slider at the right edge of the view; the first slice is at the top.
- Light grey lines mark where the other two slices cut this one. The label at the top
  left names the slice and the directions of the view.

The views never rotate. While **Draw in 2D views** is on in the ROI tab, the left button
draws a region instead of panning.

### 3D view

The three slices, an outline of the volume and the x, y, z axes; y points down the
screen, as in the slices. Drag to rotate, drag with the middle button to pan, turn the
wheel to zoom. **View → Reset cameras** (R) brings every view back to its start: the
whole slice in 2D, an oblique view of the whole volume in 3D.

### Display

The **Display** tab sets how the volume is drawn in every view.

- **Display window**: the grey value drawn **Black** and the one drawn **White**.
  **Auto** takes the 0.5 and 99.5 percentiles of the intensities; a volume just read
  gets this window.
- **Slices**: the slice along each axis, by a slider or a number. Unticking an axis hides
  its slice in the 3D view.

**View → Theme** switches between the system, light and dark themes.

## Plugins

The tools of a plugin that is not installed are left out of the menus. Its results cannot
be edited, and scenes or result files that hold them open without them, with a warning.
The Windows installer offers each plugin as an optional component; the FE mesh tool also
needs gmsh.

| Plugin | Menus |
|---|---|
| InSegt | **Segmentation → InSegt** |
| UD fiber tracking | **UD fiber tracking → Track**, **Reconstruct binarized image** |
| FE mesh | **UD fiber tracking → Generate FE mesh** |
| Composites | **Composites** |
