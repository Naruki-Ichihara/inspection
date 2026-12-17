---
title: Introduction
slug: /
sidebar_position: 1
---

# inspection

`inspection` analyses X-ray CT volumes of fibre-reinforced composites: it reads the
slices, computes the fibre orientation from the structure tensor, binarises the volume and
splits touching fibres, segments it interactively from a few annotated slices (InSegt
plugin), tracks continuous UD fibres and turns them into finite-element meshes (UD fibre
tracking plugin), and, in the composites plugin, predicts kink-band initiation in
compression and bending from material data.

## Installation

On Windows, the viewer comes as an installer, with each plugin as an optional component;
from Python, `pip install -e ".[gui]"`. See [Installation](installation).

## Layout

| Module | What it does |
|---|---|
| `inspection.io` | Read slices (TIFF, PNG, ..., DICOM) and multi-page TIFF stacks; write `.vti` for ParaView |
| `inspection.volume` | Axis swaps and flips (`AxisTransform`), applied while reading |
| `inspection.roi` | Regions of interest (box, cylinder, prism): bounds, masks, crops, files |
| `inspection.structure_tensor` | Structure tensor of a volume |
| `inspection.orientation` | Fibre direction, angles, mean direction, anisotropy |
| `inspection.segmentation` | Otsu threshold, binarisation, and watershed splitting of touching objects |
| `inspection.plugin.insegt` | Interactive segmentation into named classes from a few annotated slices |
| `inspection.plugin.ud_fiber_track` | Continuous UD fibres along z, one by one: tracked from their cross-sections, mended and fitted; reconstructed volumes and FE meshes (gmsh) |
| `inspection.plugin.composites` | Composites: materials, shear law, homogenisation, compressive strength, elastic properties, kinking models |

The core never imports `inspection.plugin`.

## Conventions

- **Volumes** are indexed `volume[z, y, x]` like an image stack: `x` rightwards, `y`
  downwards, `z` the slice (the nominal fibre direction). See
  [Coordinate system](coordinates).
- **Angles** are in degrees.
- **Data types** are kept: readers return the native dtype (`uint8`, `uint16`,
  `float32`, ...); nothing is rescaled.
- **Composites plugin**: MPa, mm, strains as fractions, curvature in 1/mm, tension positive.

## Building this site

```bash
cd docs
npm install
npm run build      # regenerates the API reference from the docstrings first
npm start          # live preview
```
