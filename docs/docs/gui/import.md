---
title: Reading images
sidebar_position: 2
---

# Reading images

## Import images

**File → Import images** (Ctrl+I) reads a CT volume from image files.

1. **Source**
   - **Folder of slices**: one image per slice, chosen by **Pattern** (`*.tif` by
     default). The files are ordered by the numbers in their names, so `scan_9` comes
     before `scan_10`. The format follows the extension; DICOM slices are read with the
     pattern `*.dcm`.
   - **Multi-page TIFF**: one file holding every slice.

   **Browse...** chooses the folder or the file. The line under it gives the number of
   files, the size of a slice and the data type.
2. **Range (first to last, inclusive)**: the slices (z), rows (y) and columns (x) to
   read. Drag a rectangle on the preview to set the rows and columns; **Full** reads
   everything. The preview is the middle slice of the range, with the crop outlined.
3. **Voxel size** in mm: **Isotropic**, or x, y and z apart.
4. **Import**.

The line above the buttons gives the size of the volume and the memory available; a
volume larger than the memory left asks for a confirmation before it is read. The images
are read in the background with a progress bar; **Stop** ends the reading after the
current slice. The data type is kept as stored; nothing is rescaled
([Reading and writing](../guides/io)).

:::caution
The regions and results of the session are cleared when the new volume is shown: save
them first with **Export → Scene** if they are needed.
:::

The volume shown stays until the new one is read, so a reading that is stopped or fails
leaves the session as it was. If the memory cannot hold both, the volume shown is released
when the reading starts instead; a reading that is then stopped or fails says so and
leaves the viewer empty. **File → Import scene** does the same.

The source, the pattern and the voxel size are remembered for the next import; the range
is not.

## Axes

**Edit → Axes** (Ctrl+T) swaps and flips the axes of the volume. The fiber tools expect the
fibers to run along z.

![The Axes dialog: a preview of the volume in 3D, the swap and flip buttons, and the summary of the change.](/img/gui/axes.png)

- **Swap**: **y ↔ x**, **z ↔ y**, **z ↔ x**.
- **Flip**: reverse **z**, **y** or **x**.

The clicks add up, each applied after the ones before; the summary gives the change, the
new size and the new voxel size, and the 3D preview shows the result. **Reset** undoes
every click.

**Apply** reads the source images again, one by one, straight into the new layout, with a
progress bar and **Stop**. A volume that was not read from images (a scene, or an array
passed from Python) is turned in memory, which needs room for a second copy. The display
window is kept.

:::caution
Regions and results are drawn in the voxels of the old layout: **Apply** clears them all.
:::

The preview is a reduced copy of the volume; its resolution is set in **Edit → Settings**
([Settings and shortcuts](shortcuts)).
