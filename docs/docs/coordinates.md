---
title: Coordinate system
sidebar_position: 3
---

# Coordinate system

Volumes are handled exactly like a stack of ordinary images.

![The axes of a volume: x to the right, y downwards, z the slice index, from the top-left corner of the first slice.](/img/coordinates.svg)

*The axes of a volume. The origin is the top-left pixel of the first slice; $x$ runs along
the columns, $y$ down the rows and $z$ through the slices.*

## Axes

| Axis | Index | Direction | In one image |
|---|---|---|---|
| `x` | last, `volume[..., x]` | to the right | column |
| `y` | middle, `volume[:, y, :]` | downwards | row |
| `z` | first, `volume[z, ...]` | slice index; the nominal fiber direction | |

A volume is the array `volume[z, y, x]`, the way numpy and scikit-image index an image as
`image[y, x]`. The origin is the top-left corner of the first slice. A scan whose fibers
do not run along the slices can be reoriented while it is read (`AxisTransform`, Edit →
Axes in the viewer; see [Reading and writing](guides/io)).

## Everything follows the array order `(z, y, x)`

| Quantity | Layout |
|---|---|
| volume, masks, angle maps | `(z, y, x)` |
| crop while reading | `crop=(y_range, x_range)`, two slices |
| axis transform | `AxisTransform(order, flip)`, axes numbered 0 = z, 1 = y, 2 = x |
| structure tensor | `(6, z, y, x)`, components `[zz, zy, zx, yy, yx, xx]` |
| fiber direction `d.vector` | `(3, z, y, x)`, components `[v_z, v_y, v_x]`, also `d.z`, `d.y`, `d.x` |
| reference / mean direction | `[z, y, x]` |
| `spacing`, `origin` of `write_vti` | `(z, y, x)` |

Vector components follow the array axes, so `v[i]` is always the component along array
axis `i`. Use `d.x`, `d.y`, `d.z` when you want them by name.

## Angles

All angles are in degrees. A fiber direction has no sign: `v` and `-v` are the same fiber,
stored with $v_z \ge 0$.

| Angle | Definition | Range |
|---|---|---|
| polar $\theta$ | angle of $v$ from the $z$ axis | 0 to 90 |
| azimuth $\phi$ | $\operatorname{atan2}(v_y, v_x)$: from $+x$ towards $+y$ | -180 to 180 |
| tilt in x | $\operatorname{atan2}(v_x, v_z)$, seen in the $x$-$z$ plane | -90 to 90 |
| tilt in y | $\operatorname{atan2}(v_y, v_z)$, seen in the $y$-$z$ plane | -90 to 90 |

Because $y$ points down, a positive azimuth turns **clockwise on screen**: $\phi = 90°$
is a fiber leaning towards the bottom of the image.

## ParaView

`write_vti` maps the axes one to one, VTK X = `x`, Y = `y`, Z = `z`. ParaView draws Y
upwards, so slices appear flipped vertically against an image viewer; rotate the view 180
degrees about X to match.

## Frames of the composites plugin

- **Elastic properties** are expressed either in the mean fiber frame (1 = mean
  direction, 2 = `y` projected normal to it, 3 = 1 x 2) or in the array frame
  (1 = `z`, 2 = `y`, 3 = `x`); the two coincide when the fibers run along `z`.
- **Kink models** (GKM, near-surface model) describe a beam, not a volume: their `depth`
  runs through the beam thickness from the compressed face and is unrelated to the `z`
  axis above.
