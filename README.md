<p align="center">
  <img src="docs/static/img/inspection-logo-c-tight.svg" alt="inspection logo" width="120"/>
</p>

<h1 align="center">inspection</h1>

<p align="center">
  From X-ray CT volumes of fibre-reinforced composites to fibre orientations, individual
  fibres and finite-element meshes.
</p>

<p align="center">
  <a href="https://naruki-ichihara.github.io/inspection/">Documentation</a> ·
  <a href="https://github.com/Naruki-Ichihara/inspection/releases">Windows installer</a>
</p>

## Significance

X-ray CT shows the real microstructure of a composite: how the fibres are misaligned,
where they cluster and where they touch. This is what controls stiffness, kinking and
compressive strength, yet it is usually replaced by idealised arrangements in models,
because getting from the image to something a model can use takes a chain of separate,
often ad hoc tools.

`inspection` puts that chain in one open package, with a viewer for interactive work and
a Python API for scripts:

- the measured fibre misalignment can be used in place of an assumed one in the
  kinking and compressive-strength models;
- individual fibres are segmented from a few annotated slices and tracked through the
  volume, so their measured paths are kept rather than straightened;
- the tracked fibres become tetrahedral meshes, periodic if needed, so finite-element
  analyses can start from the fibre arrangement of a real specimen.

The settings and annotations of a run are stored with its results, so the run can be
reopened, changed and applied again.

## Features

| Area | What it does |
|---|---|
| Reading | Slices (TIFF, PNG, ..., DICOM) and multi-page TIFF stacks, in their native data type; `.vti` export for ParaView |
| Viewer | 2D slices and 3D view, regions of interest, a results panel, scenes saved and reopened |
| Fibre orientation | Structure tensor, fibre direction and angles, mean direction, anisotropy, histograms and pole figures |
| Segmentation | Otsu binarisation; touching fibres split by watershed |
| InSegt plugin | Interactive segmentation into named classes from a few annotated slices, learning across regions; fibre cross-sections from the fibre probability |
| UD fibre tracking plugin | Continuous fibres along z, tracked from their cross-sections, mended and fitted |
| FE mesh (in UD fibre tracking) | Tetrahedral fibre/matrix meshes of the tracked fibres with gmsh: graded element sizes, periodic sides, a target number of elements |
| Composites plugin | Materials, shear law, homogenisation and elastic properties, compressive strength, kink-band initiation in compression and bending |

The core never imports the plugins; each plugin is optional.

## Install

```bash
pip install -e ".[dev]"
```

Python 3.11 or later.

On Windows, the viewer also comes as an installer (`inspection-setup-<version>.exe`):
installed per user, no administrator rights needed. Each plugin (Composites, InSegt, UD
fibre tracking, FE mesh) is a component of the installer, all selected by default; the
viewer shows the menus of the plugins installed. FE mesh includes gmsh (GPL).

## Develop

```bash
pytest                                    # tests
ruff check src tests && black src tests   # lint, format
cd docs && npm install && npm start       # documentation preview (Node.js 20+)
```

Windows installer (PyInstaller and Inno Setup 6, with the `gui` and `mesh` extras):

```bash
python packaging/build.py   # packaging/output/inspection-setup-<version>.exe
```

It builds the app, stages each plugin as a component, makes the installer, then installs
it into a temporary folder to check that every plugin is found, and uninstalls it.

## License

MIT
