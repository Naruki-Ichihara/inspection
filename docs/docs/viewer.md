---
title: Using the viewer
sidebar_position: 4
---

# Using the viewer

The viewer runs every step of `inspection` without programming: it reads the CT images,
draws regions of interest, runs the analyses in their own windows, lists their results
over the volume, and saves the whole session as one scene file. It calls the same
functions as the Python API, so a result made in the viewer equals that of a script with
the same settings.

Start it with

```bash
inspection-gui
```

or from the Start menu after the Windows installer (see [Installation](installation)).
From Python, `inspection.gui.view(volume, spacing)` opens it on an array already in
memory.

## A typical session

1. **File → Import images** (Ctrl+I): read the slices, cropped to what is needed.
2. **Edit → Axes** (Ctrl+T), if the fibers do not run along z: swap or flip the axes.
3. **Analysis → Regions of interest** (Ctrl+R): draw the regions to analyse.
4. **Analysis → Orientation** (Ctrl+Shift+O): the fiber direction of a region.
5. **Analysis → Segmentation → Otsu** or **InSegt**: the fibers of a region.
6. **Analysis → UD fiber tracking**: track the fibers, rebuild a binary image or
   generate an FE mesh from them.
7. **Analysis → Composites** (Ctrl+Shift+C): elastic properties and strength from the
   measured misalignment.
8. **Export → Scene** (Ctrl+S): save everything to one `.inscene` file.

Each step adds a result to the **Results** panel, where it is shown over the slices and
can be reopened, changed and run again.

## The main window

![The main window in the four panes: the z slice, the 3D view, the y and x slices, and the Results tab with an FE mesh selected.](/img/viewer-main.png)

*The main window in the four panes. An FE mesh of a box region is drawn over the slices
and cut away towards the viewer in 3D; the Results tab lists the runs of the scene and
gives the statistics of the selected one.*

The volume is shown in one of two layouts, chosen in the **View** menu:

| Layout | Shortcut | Views |
|---|---|---|
| **3D** | Ctrl+1 | the 3D view alone |
| **Four panes** | Ctrl+4 | the z slice (top left), the 3D view (top right), the y slice (bottom left) and the x slice (bottom right) |

On the right, three tabs hold the panels: **Display**, **ROI** and **Results**. The status
bar gives the size of the volume, its data type and its voxel size.

### Moving around

**2D views.** Drag with the left or middle button to pan; turn the wheel or drag with the
right button to zoom. The slider at the right edge of each view moves its slice. Grey
lines mark where the other two slices cut it, and the label at the top left names the
slice and the directions of the view. The z slice shows the image as in the file: x to
the right, y down. See [Coordinate system](coordinates).

**3D view.** Drag to rotate, drag with the middle button to pan, turn the wheel to zoom.
The three slices, an outline of the volume and the axes are shown; y points down the
screen, as in the slices. **View → Reset cameras** (R) brings every view back to its
start.

### Display

The **Display** tab sets the grey levels of the volume (**Black**, **White**; **Auto**
takes the 0.5 and 99.5 percentiles) and shows or hides each slice and moves it.
**View → Theme** switches between the system, light and dark themes.

## Reading the images

**File → Import images** (Ctrl+I) opens the import dialog.

- **Source**: a **Folder of slices** matching a **Pattern** (`*.tif` by default, ordered
  by the number in the name; `*.dcm` for DICOM slices), or one **Multi-page TIFF**.
- **Range**: the first and last slice, row and column to read. Drag on the preview to set
  the crop; **Full** reads everything.
- **Voxel size** in mm, **Isotropic** or per axis.

The dialog shows the size of the volume and warns when it exceeds the memory available.
**Import** reads the images in the background; **Stop** ends the reading between slices.

**Edit → Axes** (Ctrl+T) swaps or flips the axes, with a 3D preview, so that the fibers
run along z as the fiber tools expect. Applying it reads the images again in the new
order and clears the regions and results, which belong to the old axes.

## Regions of interest

The **ROI** tab (Ctrl+R) lists the regions. **Box**, **Cylinder** and **Polygon** add a
region of that kind, which is then sized in two ways:

- **Draw in 2D views** switches to the four panes and lets the left button draw: a
  rectangle for a box; for a cylinder, a drag from the centre outwards in the view normal
  to its axis; for a polygon, a click at each vertex and a double click to close. In the
  other views, a drag sets the range of slices.
- **Selected region** gives the same values as numbers: the ranges of a box; the axis,
  slice range, centre and radius of a cylinder; the axis and slice range of a polygon.

Click a region's colour to change it, tick it to show it, double-click its name to
rename it. **Delete** removes it. **Export → Regions** writes all regions to a `.json`
file and **File → Import regions** adds them to another session of the same volume size.

## Results

Every analysis adds a run to the **Results** tab. Tick a run to show it over the slices
and in 3D.

- **Display**: what is drawn and how. An orientation result offers its maps (polar
  angle, azimuth, tilts in x and y, angle to the reference, anisotropy) with a colour map,
  a range and an opacity. Segmentations are drawn as classes or objects; tracked fibers
  also as centre lines in 3D; FE meshes cut by the slices, as whole elements, as their
  outer surface, or cut away towards the viewer.
- **Statistics**: the mean, standard deviation and percentiles of an orientation map,
  the voxels of each class, or the element counts of a mesh, with the region and the
  settings of the run.
- **Edit...** (or a double click) reopens the tool of the run with its settings and
  inputs, such as the annotations of an InSegt run. Running it again replaces the run in
  place; **New run instead** keeps it and adds a new one.
- **Out of date**: a run made from another run that has since been made again is marked
  `!` in red. Edit it and run it again to bring it up to date.
- **Export...** writes the selected run as `.npz`; **File → Import results** reads it
  back. **Delete** removes it.

## The analysis windows

The tools of the plugins open in their own windows from the **Analysis** menu. Each has
its settings on the left and a slice view with a slider on the right (wheel: zoom;
middle button: pan; double click: fit). Long computations run in the background with a
progress bar, and most of them can be stopped. The settings of each tool are described in
its guide:

| Menu | Shortcut | Produces | Guide |
|---|---|---|---|
| **Orientation...** | Ctrl+Shift+O | angle maps of a region | [Orientation](guides/orientation) |
| **Segmentation → Otsu...** | Ctrl+Shift+B | the bright or dark phase, touching objects split | [Binarisation and splitting](guides/segmentation) |
| **Segmentation → InSegt...** | Ctrl+Shift+S | classes from annotated slices, and the fiber cross-sections | [Interactive segmentation](guides/insegt) |
| **UD fiber tracking → Track...** | Ctrl+Shift+F | the fiber paths | [Tracking](guides/ud-fibre-tracking) |
| **UD fiber tracking → Reconstruct binarized image...** | Ctrl+Shift+R | a binary image of the tracked fibers | [Reconstructing a binarized image](guides/ud-reconstruction) |
| **UD fiber tracking → Generate FE mesh...** | Ctrl+Shift+E | a tetrahedral FE mesh, periodic if set | [Finite-element mesh](guides/ud-fe-mesh) |
| **Composites...** | Ctrl+Shift+C | elastic properties, compressive and bending strength | [Materials](guides/materials) |

Otsu and InSegt work on one region and one plane, chosen at the top of their windows.
The fiber tracker shows its result in its window first; **Save as result** adds it to the
Results panel. The FE mesh window also saves the mesh to a file (**Save mesh...**). The
Composites window keeps its runs in its own tabs, with their figures and CSV files.

![The InSegt window: the model settings and the classes on the left, an annotated slice with the marked fiber centres on the right.](/img/viewer-insegt.png)

*InSegt: the model and the classes on the left; on the slice, the strokes and the marked
fiber centres (red crosses) over the segmentation.*

![The UD fiber tracking window: the inputs on the left, the tracked centres on a cross-section and the paths on a longitudinal section on the right.](/img/viewer-ud.png)

*UD fiber tracking, reopened with **Edit...** from the Results panel: the inputs on the
left; the banner summarises the run, and the tracked centres (green) are shown on a
cross-section and the paths on the longitudinal section through the line clicked.*

![The FE mesh window: the mesh settings on the left, the mesh cut by a slice on the right.](/img/viewer-mesh.png)

*FE mesh: the settings, with the periodic sides enforced, and the mesh cut by the slice
(fiber elements orange, matrix edges blue).*

![The Composites window on its Compressive strength tab.](/img/viewer-composites.png)

*Composites: the material at the top and one tab per model; the misalignment is
specified or taken from an orientation result.*

**Data → Histograms...** (Ctrl+H) plots the orientation results: histograms of a map,
tilt in x against tilt in y, a rose of the azimuth, or a pole figure. Its figures, like
those of the Composites window, are saved as PNG, EPS, PDF or SVG at the column widths of
a journal.

## Saving and exporting

| Menu | Shortcut | Writes |
|---|---|---|
| **Export → Scene...** | Ctrl+S | the whole session as `.inscene`: the volume, the voxel size, the display, the regions and every run with its settings and inputs |
| **Export → Slices as TIFF...** | Ctrl+E | slices of the volume or of a region, one file per slice or one multi-page file, with the results shown drawn over them if wanted |
| **Export → Selected result...** | | one run as `.npz` |
| **Export → Regions...** | | the regions as `.json` |

**File → Import scene** (Ctrl+O) opens a scene, replacing the session. On export, the
volume can be compressed: the file is smaller but slower to save and open. A scene is a
zip archive of NumPy arrays and JSON and can be read without `inspection`; see
[Reading and writing](guides/io).

## Plugins

The tools of a plugin that is not installed are left out of the menus. Results made by
it cannot be edited, and scenes that contain them open without them, with a warning. The
Windows installer offers each plugin as an optional component; the FE mesh tool also
needs gmsh.

## Settings

The viewer remembers its layout, its theme, the last import settings and the last
orientation settings between sessions. **Edit → Settings** (Ctrl+,) sets the resolution
of the preview in the Axes dialog.

## Shortcuts

| Shortcut | Action |
|---|---|
| Ctrl+I | Import images |
| Ctrl+O | Import scene |
| Ctrl+S | Export scene |
| Ctrl+E | Export slices as TIFF |
| Ctrl+T | Axes |
| Ctrl+, | Settings |
| Ctrl+R | Regions of interest |
| Ctrl+Shift+O | Orientation |
| Ctrl+Shift+B | Otsu |
| Ctrl+Shift+S | InSegt |
| Ctrl+Shift+F | Track fibers |
| Ctrl+Shift+R | Reconstruct binarized image |
| Ctrl+Shift+E | Generate FE mesh |
| Ctrl+Shift+C | Composites |
| Ctrl+H | Histograms |
| Ctrl+1, Ctrl+4 | 3D layout, four panes |
| R | Reset cameras |
