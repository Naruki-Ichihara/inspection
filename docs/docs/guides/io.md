---
title: Reading and writing
sidebar_position: 1
---

# Reading and writing

## Reading a CT volume

```python
from inspection.io import read_image, read_sequence, read_volume

vol = read_sequence("scan_*.tif")                 # one file per slice
vol = read_sequence([path_a, path_b, path_c])     # explicit order
vol = read_volume("stack.tif", slices=(0, 500))   # multi-page TIFF
img = read_image("slice_0001.dcm")                # one slice
```

- **Order.** A glob pattern is ordered by the numbers in the file names
  (`scan_9` before `scan_10`); a list is read in the order given. `sequence_files(pattern)`
  returns the files in that order without reading them, e.g. to read a range of slices as
  `read_sequence(sequence_files("scan_*.tif")[100:600])`.
- **Progress.** `progress=callback` is called as `callback(done, total)` after each slice.
  An exception raised in the callback stops the reading and propagates; that is how a
  caller cancels.
- **Cropping while reading.** `crop=(y_range, x_range)` with two slices, e.g.
  `crop=(slice(100, 900), slice(50, 950))`, is applied to each slice as it is read, so a
  large scan never has to fit in memory uncropped. `read_image` takes `crop` too.
- **Reorienting while reading.** `transform=AxisTransform(...)`
  (`inspection.volume`) swaps and flips the axes: each slice is written straight into its
  place in the reoriented volume, with no second copy. `AxisTransform.swap(0, 1)` exchanges
  z and y, `AxisTransform.flipped(2)` reverses x, and `a.then(b)` chains two. In the
  viewer, **Edit → Axes** (Ctrl+T) does the same with a 3D preview, then reads the images
  again in the new layout.
- **Data type.** The native dtype is returned and nothing is rescaled, neither per slice
  nor per volume, so intensities stay comparable across slices.
- **DICOM.** The stored pixel values (`pixel_array`), without rescale slope or intercept.
- **Colour images** are converted to grayscale by luminance
  $0.299R + 0.587G + 0.114B$ (alpha dropped) with a warning: a colour image is usually a
  rendering, not the measured intensity.

The result is an array `volume[z, y, x]` ([Coordinate system](../coordinates)).

## Writing for ParaView

```python
from inspection.io import write_vti

write_vti("orientation.vti", {"theta": theta, "phi": phi}, spacing=(1.0, 1.0, 1.0))
```

One value per voxel (VTK cell data), any number of named arrays of the same shape. Axes
map one to one, VTK X = `x`, Y = `y`, Z = `z`. VTK draws Y upwards, so slices appear flipped
vertically against an image viewer; rotate 180 degrees about X in ParaView to match.
`spacing` and `origin` are given in array-axis order `(z, y, x)`.

## In the viewer

Step by step, with screenshots: [GUI → Reading images](../gui/import).

- **File → Import images** (Ctrl+I): a folder of slices or one multi-page TIFF, with
  the slice range, the crop and the voxel size. DICOM slices are read as a folder of
  slices with the pattern `*.dcm`. See [Reading images](../gui/import).
- **Export → Slices as TIFF** (Ctrl+E): slices of the volume as TIFF images, with the
  results shown.
- **Export → Selected result** and **File → Import results**: one result of the Results
  panel as `.npz`.
- **Export → Regions** and **File → Import regions**: every region of interest, as
  `.json`.

## Saving a whole session

In the viewer, **Export → Scene** (Ctrl+S) writes the whole session to one file, and
**File → Import scene** (Ctrl+O) opens it again, replacing what is open. The session
includes:

- the volume itself (its voxels)
- the voxel spacing
- the display window, the slices shown and which of them are drawn
- the regions of interest, with their colours and visibility
- every result in the Results panel, in order

Saving asks whether to compress the volume: a compressed scene is smaller but slower to
save and open. The results are always compressed.

A scene (`.inscene`) is a zip archive:

| Entry | Content |
|---|---|
| `scene.json` | format and version; the volume's shape and dtype; spacing; display; regions; the list of results |
| `volume.npy` | the volume (`numpy.save`) |
| `results/000.npz`, … | one file per result, as Export → Selected result writes it |

It can be read without the viewer:

```python
import json, zipfile, numpy as np

with zipfile.ZipFile("session.inscene") as zf:
    meta = json.loads(zf.read("scene.json"))
    with zf.open("volume.npy") as f:
        volume = np.load(f)
```

`inspection.gui.scene_io.save_scene(path, state)` and `load_scene(path)` do the same in
code. A result taken out of the archive opens with File → Import results. So does an
FE mesh saved as `.npz` with Analysis → UD fiber tracking → Generate FE mesh → Save
mesh (not as `.vtu`).

## Editing a run

Every result remembers the tool that made it and the settings of its run. In the Results
panel, **Edit...** (or a double click on a result) opens that tool with those settings:
the region and plane, the thresholds and scales, the inputs taken from other results.
A bar at the top of the tool says which result is being edited. Running the tool again
**replaces** the run's results in place, keeping their position in the list and their
display (colours, range, opacity); **New run instead** stops editing, so that the next
run is added as a new result.

The results of one run are replaced together: InSegt's classes and cross-sections, or the
reconstructed classes and fibers. If a run no longer makes one of them (InSegt without
marked fibers gives no cross-sections), it is removed.

InSegt needs more than settings to run again: its annotations. They are kept with both of
its results, saved with them in a scene or a result file (the `input_` arrays), and
brought back by Edit with the classes and the marked fibers; the model is then built
again. If the region has changed shape since the run, only the settings come back.

A result made on a region or from another result that is gone opens with what is left,
and a message says what is missing.

A result made from another (UD fiber tracking from cross-sections and an orientation,
a reconstruction or an FE mesh from tracked fibers) is not made again when that one is. It is marked
out of date instead: its name turns red with "!", and selecting it says which input has
been made again. Whatever was made from an out-of-date result is marked too. Edit it and
run it again to bring it up to date.
