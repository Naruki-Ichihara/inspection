---
title: Results and scenes
sidebar_position: 4
---

# Results and scenes

## The Results panel

Every analysis adds its results to the **Results** tab. A result is drawn over the slices
and in 3D while it is ticked; the results are drawn in the order of the list, and voxels
outside its region are left clear.

![The Results tab with an orientation result: the angle map over the slices, its colour map and range, and its statistics.](/img/gui/results.png)

### Display

What is drawn and how depends on the kind of result.

| Kind | Map | Colours and range |
|---|---|---|
| Orientation | Polar angle θ, Azimuth φ, Tilt in x, Tilt in y, Angle to reference, Anisotropy (those computed) | a colour map and a range per map; **Auto** sets the range from the values |
| Classes (InSegt, reconstructed) | Classes | the colours of the classes |
| Objects (Otsu, cross-sections, fibers) | Objects, or Centre lines (3D) for tracked fibers | one colour per object |
| FE mesh | Cut by the slices, Whole elements at the slices (3D), Outer surface (3D), Cut away towards the viewer (3D) | fiber orange, matrix blue |

**Opacity** sets how much of the CT shows through. The 2D views always show a mesh cut by
their slice; the other mesh maps change the 3D view.

### Statistics

- **Orientation**: the mean, standard deviation and the 5th, 50th and 95th percentiles
  of each map, the mean fiber direction and the settings of the run.
- **Classes**: the voxels of each class and its fraction.
- **Objects**: the statistics of their size, and their number.
- **FE mesh**: the fiber and matrix elements, the nodes, and the summary of the run.

### Edit, run again

**Edit...** (or a double click) opens the tool that made the selected result, with the
settings and inputs of its run, such as the annotations of an InSegt run. A bar at the top
of the tool says that running it again replaces the result; **New run instead** keeps the
result and adds a new one.

Running it again replaces the results of the run in place and keeps how they are drawn:
shown or not, opacity, colours, map and range. A note is shown first if the region of the
run has gone or changed.

### Out of date

A result made from another result is marked out of date when its source has been made
again since, or is itself out of date. Its name turns red with a `!`, and the line under
the list says why. Nothing is computed again by itself: **Edit** the result and run it
again.

**Delete** removes the selected result, without asking.

## Exporting

| Menu | Writes |
|---|---|
| **Export → Selected result...** (or **Export...** in the panel) | the selected result as `.npz`, with its settings, its region and the inputs needed to run it again |
| **Export → Slices as TIFF...** (Ctrl+E) | slices as TIFF images, with the results drawn over them |
| **Export → Regions...** | the regions as `.json` ([Regions of interest](regions#regions-to-and-from-files)) |
| **Export → Scene...** (Ctrl+S) | the whole session ([below](#scenes)) |

**File → Import results...** reads results exported this way, several at a time, into a
session with a volume of the same size. Their regions come with them. It also reads an FE
mesh saved with **Save mesh** in the [FE mesh window](mesh), placed by its origin and
voxel size.

### Slices as TIFF

- **Plane**: the slices normal to z, y or x.
- **Extent**: the whole volume, or the bounding box of a region.
- **Range**: the slice shown, all slices, or a range.
- **Draw the results shown over the slices**: the results ticked in the Results panel,
  with their opacity. Meshes and centre lines are not drawn.
- **Files**: one TIFF per slice, numbered by the slice, or one multi-page TIFF.
- **Save to**: the file name.

The slices are written one pixel per voxel, 8 bits through the display window: in colour
when results are drawn over them, grey otherwise.

## Scenes

**Export → Scene...** (Ctrl+S) writes the session to one `.inscene` file:

- the volume and its voxel size
- the display window, the slices and which are shown
- the regions with their colours
- every result with its settings, its region and the inputs needed to run it again

The camera, the layout, the theme and the settings of open tool windows are not saved.
The volume can be compressed: the file is smaller but slower to save and open. The scene
is written to a temporary file first, so an interrupted save leaves the old one intact.

**File → Import scene...** (Ctrl+O) opens a scene, replacing the session. A file that
cannot be read leaves the session as it was, unless the memory could not hold both. Results that
need a plugin that is not installed are left out and listed.

A scene is a zip archive of NumPy arrays and JSON and can be read without `inspection`;
see [Reading and writing](../guides/io#saving-a-whole-session).
