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
pip install -e .                   # the package
pip install -e ".[gui]"            # plus the viewer
pip install -e ".[gui,mesh,dev]"   # plus gmsh for FE meshes, and test and lint tools
```

Python 3.11 or later. Start the viewer with `inspection-gui`.

On Windows, the viewer also comes as an installer (`inspection-setup-<version>.exe`):
installed per user, no administrator rights needed. Each plugin (Composites, InSegt, UD
fibre tracking, FE mesh) is a component of the installer, all selected by default; the
viewer shows the menus of the plugins installed. FE mesh includes gmsh (GPL).

## Tests

```bash
pip install -e ".[dev,gui,mesh]"
pytest                          # everything
pytest tests/test_insegt.py     # one module
pytest -k "not gui"             # without the viewer
```

The tests are in `tests/`, one module per area:

| Tests | What they check |
|---|---|
| `test_io`, `test_volume`, `test_roi` | Reading slices and stacks, axis transforms, regions of interest |
| `test_orientation*`, `test_segmentation` | Structure tensor and fibre orientation, Otsu threshold, watershed splitting |
| `test_insegt` | InSegt features, k-means tree, dictionary and segmenter |
| `test_ud_*` | UD fibre tracking, mending, reconstruction, synthetic volumes, FE meshes |
| `test_material*`, `test_shear`, `test_elastic`, `test_compressive_strength`, `test_gkm*` | Composites plugin: materials, shear law, elastic properties, strength and kinking models |
| `test_gui_*` | The viewer and its windows, driven with pytest-qt |
| `test_plugin`, `test_package`, `test_docs_api` | Plugins import and the core never imports them, the version, the generated API reference |

Reference values are in `tests/data/reference_*.npz`, each made once by the
`make_reference_*.py` script beside it from another implementation: scikit-image for the
Otsu threshold, Structure Tensor GUI (the predecessor of `inspection`) for orientation,
shear law and strength, and the original computations of the kinking models. The tests
compare against the saved files and need none of these installed. The viewer tests are
skipped without the `gui` extra and the FE mesh tests without gmsh. The tests use a
temporary folder for user materials and viewer settings, so they leave the user's own
untouched.

## Develop

```bash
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
