---
title: Orientation
sidebar_position: 5
---

# Orientation

**Analysis → Orientation...** (Ctrl+Shift+O) computes the fiber direction of a region from
the structure tensor and adds its angle maps to the Results panel. The method is described
in [Orientation](../guides/orientation).

![The Orientation dialog: the region, the scale, the outputs, the reference of the angle map and the advanced settings.](/img/gui/orientation.png)

## Settings

- **Region**: **Whole volume** or a region of interest; the region selected in the ROI tab
  is chosen first.
- **Scale σ**: the standard deviation of the Gaussian window that averages the gradients,
  in voxels; its length in mm is shown beside it. About the fiber diameter follows single
  fibers; larger values average over bundles.
- **Outputs**: the maps to compute.

  | Output | Map |
  |---|---|
  | **Polar angle θ (from z)** | the angle of the fiber to z |
  | **Azimuth φ (in the x-y plane)** | the direction the fiber leans to |
  | **Tilts in x and y (projected on x-z, y-z)** | two maps: the angle in the x–z and in the y–z plane |
  | **Angle to a reference direction** | the angle to the reference below |
  | **Anisotropy (confidence)** | how clearly the region has one direction, 0 to 1 |

- **Reference of the angle map**: **Mean direction of the region**, or a **Direction**
  given as (z, y, x).
- **Advanced**
  - **Boundary**: how the filters continue the volume beyond its faces (nearest,
    reflect, mirror, constant).
  - **Blocks**: **Auto** cuts the region into cubic blocks of about 1 GB of working
    memory; a number cuts it into slabs of that many slices.
  - **Threads**: blocks computed at the same time, each with its own working memory.

  The result does not depend on the blocks or the threads.

The line above the buttons estimates the memory of the run against the memory available,
and warns when it is short. Fewer threads, smaller slabs or a smaller region need less.

## Running

**Run** computes the maps block by block, with a progress bar; **Stop** ends it. The
dialog closes when it is done and the result **Orientation · region · σ** joins the
Results panel, in the colour of its region. The scale, the outputs, the boundary and the
threads are remembered for the next run.

[Edit](results#edit-run-again) reopens the dialog with the settings of a run; the button
reads **Run again**, and the new maps replace the old ones. Results made from the
orientation, such as tracked fibers that used it, are then marked
[out of date](results#out-of-date).

## Showing the maps

In the Results panel, **Map** chooses which map is drawn over the slices, with its colour
map and range ([Results and scenes](results#display)). **Statistics** gives the mean,
standard deviation and percentiles of each map, and the mean fiber direction.

## Histograms

**Data → Histograms...** (Ctrl+H) plots the orientation results side by side, each in the
colour of its region.

![The Data window: the orientation results on the left, a histogram of the polar angle of two regions on the right.](/img/gui/data.png)

- **Results**: tick the results to plot.
- **Plot**

  | Plot | Shows |
  |---|---|
  | **Histogram** | the distribution of one map, chosen beside it |
  | **Tilt x vs tilt y (2D)** | contours of the joint distribution of the two tilts, at 10 to 90 % of each result's peak |
  | **Azimuth φ (rose)** | the distribution of the azimuth around the circle |
  | **Pole figure (equal area)** | the fiber directions on an equal-area projection, with the mean direction of each result marked |

- **Bins** and **Normalise**: probability density, count or percent. A density is per
  degree in 1D, per square degree in 2D, and per unit area on the pole figure.
- **Range**, **Tilt reach** or **θ max**: the extent of the plot. **Auto** sets it from
  the percentiles of the results; it is set again when the plot, the map or the results
  change.

**Save figure...** writes the plot as PNG, EPS, PDF or SVG, as drawn or at the
single-column (90 mm) or double-column (190 mm) width of a journal. **Save CSV...** writes
the values plotted. Results that lack the maps a plot needs are left out, with a note
under the plot.
