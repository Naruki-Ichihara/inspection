---
title: Composites
sidebar_position: 10
---

# Composites

**Analysis → Composites...** (Ctrl+Shift+C) opens the window of the composites plugin:
the materials, the elastic properties of a ply and its compressive and bending strength,
from a misalignment that is either specified or measured in an orientation result. The
models behind it are described in [Materials](../guides/materials),
[Elastic properties](../guides/elastic),
[Compressive strength](../guides/compressive-strength) and
[Kink initiation](../guides/kinking).

The runs of this window stay in its tabs; they are not added to the Results panel.

## Top bar

- **Material**: the bundled and the user materials together. User materials are marked
  `(user)`. Every tab reads the material selected here when **Run** is pressed; a
  material being edited is used only after it has been saved.
- While a computation runs, a progress bar and **Stop** appear and the tabs are disabled.
  **Stop** takes effect at the next progress report, which only the bending model gives;
  the other runs finish first.
- An error in a run is shown in a message box with its type and text.

The bundled materials are IM7/8552, MR50R12M/epoxy and T800SC/DT120.

## Material

![The Material tab: the property table on the left and the shear law on the right.](/img/gui/material.png)

The table lists the properties of the material in groups (`ply`, `shear_law`, `fiber`,
`matrix`), each with its **Value**, **Unit**, **Provenance** and **Source**. The plot on
the right is the Ramberg–Osgood shear law from the table, with the line `G12 γ` dashed;
it is redrawn as the values are edited.

Bundled materials are read-only. To change one, make a user material from it:

1. **New from this...**: give a name. The table is copied and opened for editing.
2. Change the **Value**, **Provenance** and **Source** cells. The group, the property and
   the unit are fixed.
3. **Save**: the material is checked (every property present, units allowed) and written
   as a YAML file to the user folder; it is selected in the **Material** list.

**Edit** opens a saved user material again, **Revert** discards the edits, and **Delete**
removes a user material after a confirmation. The status line under the table names the
user folder: `~/.inspection/materials`, or `$INSPECTION_HOME/materials` if that variable
is set. A user material saved under the name of a bundled one takes its place; deleting
it brings the bundled one back. See [Materials](../guides/materials) for the file format.

## Elastic

The effective elastic properties of a ply whose fibers are misaligned, as Voigt and Reuss
bounds.

- **Fibre directions**
  - **Specified**: the standard deviations of the tilts in x and y. Gaussian tilts about
    z are drawn for the average.
  - **From an orientation result**: the directions of every voxel of a result that holds
    the polar angle and the azimuth. **Min. anisotropy** leaves out voxels of a lower
    anisotropy, if the result holds that map.
- **Frame**: the axes of the result, **Mean fibre direction** (1 along the mean
  direction) or **Array axes** (1 = z, 2 = y, 3 = x).

**Run** fills the table with E1, E2, E3, G12, G13, G23, ν12, ν13 and ν23 of the UD ply and
of the Voigt and Reuss bounds. **Save CSV...** writes the table.

## Compressive strength

![The Compressive strength tab: the misalignment and the discretisation on the left, the stress–strain curves and the runs on the right.](/img/gui/strength.png)

- **Misalignment**
  - **Specified**: a Gaussian distribution of the angle, by its **Mean** and **Std**.
  - **From an orientation result**: the **Map** of a result: the angle to the reference,
    the tilt in x or y, or the polar angle. Its distribution over the region is used;
    voxels without a value are left out.
- **Discretisation**: **Max shear stress** and **Shear stress step** of the shear law,
  **Max strain** of the strain grid, and **Max angle** and **Angle step** of the angle
  grid.

**Run** adds a run to the list below the plot, with its compressive strength and the
strain at the peak, and draws its stress–strain curve with the peak marked. Tick runs to
compare them. A peak at the end of the strain grid is marked `(end of grid)`: the stress
still rises, so raise **Max strain** and run again. An error that names `max_angle` or
`max_shear_stress` asks to raise **Max angle** or **Max shear stress**.

**Save figure...** and **Save CSV...** write the runs shown: the strength of each, then
its curve.

## Bending strength

![The Bending strength tab: the misalignment, the load case and the model settings on the left, the fields through the thickness and the runs on the right.](/img/gui/bending.png)

Kink initiation of a beam in bending, by the gradual kinking model (GKM) or, at a given
strain gradient, by the near-surface model (NSM).

- **Misalignment φ0**
  - **Specified**: φ0.
  - **From an orientation result**: the standard deviation of a **Map** (the tilt in x or
    y, or the angle to the reference) about its mean. The value is shown under the map.
    Take the tilt in the plane of bending, that of the fiber and the thickness.
- **Load case**
  - **Beam thickness (GKM)**: a **UD** beam of a thickness, or a **Layup** listed from
    the compressed face, ply by ply (angle and thickness; **Add ply**, **Remove ply**).
  - **Strain gradient κ (NSM, UD)**: the strain gradient at the surface.
- **GKM settings**: the nodes through the thickness, the number and the range of the
  trial mode lengths, the curvature steps and the strain limit of the march.

**Run** first computes uniform compression (BF) as the reference, then the bending case.
The list gives, for each run, the surface strain and stress at kink initiation, the
curvature, and their ratios to uniform compression. The plot shows one field through the
thickness, chosen in **Through the thickness**: the axial stress, the fiber rotation or
the kink mode, against the depth from the compressed face; NSM runs are dashed. The line
under the list details the selected run: the critical mode length, and the neutral axis
(GKM) or the depth scale (NSM).

**Save CSV...** writes the runs shown and their fields through the thickness; the fiber
rotation is written in radians.

## Figures

**Save figure...** in every tab asks for the format (PNG, EPS, PDF or SVG) and the size:
as drawn on the screen, or at the single-column (90 mm) or double-column (190 mm) width of
a journal. The figure is drawn again at that size. Each plot also has the Matplotlib
toolbar to zoom and pan.
