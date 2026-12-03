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
  large scan never has to fit in memory uncropped.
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
code. A result taken out of the archive opens with File → Import results.
