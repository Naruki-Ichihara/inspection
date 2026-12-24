<p align="center">
  <img src="docs/static/img/inspection-logo-c-tight.svg" alt="inspection logo" width="120"/>
</p>

<h1 align="center">inspection</h1>

<p align="center">
  From X-ray CT volumes of fiber-reinforced composites to fiber orientations, individual
  fibers and finite-element meshes.
</p>

<p align="center">
  <a href="https://naruki-ichihara.github.io/inspection/">Documentation</a> |
  <a href="https://github.com/Naruki-Ichihara/inspection/releases">Windows installer</a>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25472914"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25472914.svg" alt="DOI"/></a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/static/img/example-dark.png"/>
  <img src="docs/static/img/example.png" alt="From a CT cross-section to a periodic FE mesh" width="100%"/>
</picture>

One region of a UD ply, step by step: (a) the CT cross-section, (b) the angle to the
mean fiber direction, (c) the fiber probability from InSegt, (d) the tracked fiber
centres, (e) a section of the periodic FE mesh; (f) the tracked fiber paths and (g) the
mesh in 3D.

## Significance

X-ray CT shows the real microstructure of a composite: how the fibers are misaligned,
where they cluster and where they touch. This is what controls stiffness, kinking and
compressive strength, yet it is usually replaced by idealised arrangements in models,
because getting from the image to something a model can use takes a chain of separate,
often ad hoc tools.

`inspection` puts that chain in one open package, with a viewer for interactive work and
a Python API for scripts:

- the measured fiber misalignment can be used in place of an assumed one in the
  kinking and compressive-strength models;
- individual fibers are segmented from a few annotated slices and tracked through the
  volume, so their measured paths are kept rather than straightened;
- the tracked fibers become tetrahedral meshes, periodic if needed, so finite-element
  analyses can start from the fiber arrangement of a real specimen.

The settings and annotations of a run are stored with its results, so the run can be
reopened, changed and applied again.

## Features

| Area | What it does |
|---|---|
| Reading | Slices (TIFF, PNG, ..., DICOM) and multi-page TIFF stacks, in their native data type; `.vti` export for ParaView |
| Viewer | 2D slices and 3D view, regions of interest, a results panel, scenes saved and reopened |
| Fiber orientation | Structure tensor, fiber direction and angles, mean direction, anisotropy, histograms and pole figures |
| Segmentation | Otsu binarisation; touching fibers split by watershed |
| InSegt plugin | Interactive segmentation into named classes from a few annotated slices, learning across regions; fiber cross-sections from the fiber probability |
| UD fiber tracking plugin | Continuous fibers along z, tracked from their cross-sections, mended and fitted |
| FE mesh (in UD fiber tracking) | Tetrahedral fiber/matrix meshes of the tracked fibers with gmsh: graded element sizes, periodic sides, a target number of elements |
| Composites plugin | Materials, shear law, homogenisation and elastic properties, compressive strength, kink-band initiation in compression and bending |

The core never imports the plugins; each plugin is optional.

## Install

```bash
pip install -e .                   # the package
pip install -e ".[gui]"            # plus the viewer
pip install -e ".[gui,mesh,dev]"   # plus gmsh for FE meshes, and test and lint tools
```

Python 3.11 or later. Start the viewer with `inspection-gui`.

On Linux, gmsh needs the OpenGL utility library (libGLU), which a minimal system may
lack:

```bash
sudo apt install libglu1-mesa
```

On Windows, the viewer also comes as an installer (`inspection-setup-<version>.exe`):
installed per user, no administrator rights needed. Each plugin (Composites, InSegt, UD
fiber tracking, FE mesh) is a component of the installer, all selected by default; the
viewer shows the menus of the plugins installed. FE mesh includes gmsh (GPL).

## Examples

Runnable scripts in `examples/`; without input data they run on a synthetic volume:

| Script | What it does |
|---|---|
| `strength_from_ct.py [stack.tif]` | Fiber orientation of a CT stack, compressive strength from the measured angles, and bending of a [0/90]4s laminate (gradual kinking model) |
| `mesh_from_scene.py [scene.inscene]` | Fiber cross-sections read from a scene saved in the viewer, tracked and meshed with periodic sides |

## Tests

```bash
pip install -e ".[dev,gui,mesh]"
pytest                          # everything
pytest tests/test_insegt.py     # one module
pytest -k "not gui"             # all but the viewer tests
```

The tests are in `tests/`, one module per area:

| Tests | What they check |
|---|---|
| `test_io`, `test_volume`, `test_roi` | Reading slices and stacks, axis transforms, regions of interest |
| `test_orientation*`, `test_segmentation` | Structure tensor and fiber orientation, Otsu threshold, watershed splitting |
| `test_insegt` | InSegt features, k-means tree, dictionary and segmenter |
| `test_ud_*` | UD fiber tracking, mending, reconstruction, synthetic volumes, FE meshes |
| `test_material*`, `test_shear`, `test_elastic`, `test_compressive_strength`, `test_gkm*` | Composites plugin: materials, shear law, elastic properties, strength and kinking models |
| `test_gui_*` | The viewer and its windows, driven with pytest-qt |
| `test_plugin`, `test_package`, `test_docs_api` | Plugins import and the core never imports them, the version, the generated API reference |

Reference values are in `tests/data/reference_*.npz`, each made once by the
`make_reference_*.py` script beside it from another implementation: scikit-image for the
Otsu threshold, Structure Tensor GUI (the predecessor of `inspection`) for orientation,
shear law and strength, and the original computations of the kinking models. The tests
compare against the saved files and need none of these installed. The `gui` extra is
required: pytest-qt is set to PySide6 and pytest does not start without it, even when
the viewer tests are deselected. The FE mesh tests are skipped without gmsh. The tests use a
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

## Releases

Each release on [GitHub](https://github.com/Naruki-Ichihara/inspection/releases) carries
the Windows installer and is archived on Zenodo with a DOI of its own.
[10.5281/zenodo.25369293](https://doi.org/10.5281/zenodo.25369293) always resolves to the
latest version.

| Version | Date | DOI | Changes |
|---|---|---|---|
| [v0.1.1](https://github.com/Naruki-Ichihara/inspection/releases/tag/v0.1.1) | 2026-12-21 | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25472914.svg)](https://doi.org/10.5281/zenodo.25472914) | Imports keep the session when memory allows; fixes in Edit → Axes, Track and the layup table |
| [v0.1.0](https://github.com/Naruki-Ichihara/inspection/releases/tag/v0.1.0) | 2026-12-18 | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25369294.svg)](https://doi.org/10.5281/zenodo.25369294) | Large regions mended much faster; orientation memory estimate close to the use; tracking window readable in the dark theme |

## Citation

If you use `inspection`, please cite the software (GitHub: *Cite this repository*, from
[`CITATION.cff`](CITATION.cff)):

```bibtex
@software{ichiharaInspection,
  title   = {inspection: X-ray CT analysis of fiber-reinforced composites},
  author  = {Ichihara, Naruki},
  version = {0.1.1},
  year    = {2026},
  doi     = {10.5281/zenodo.25369293},
  url     = {https://github.com/Naruki-Ichihara/inspection},
  license = {MIT}
}
```

and the papers of the methods you use:

| Method | Used in | Reference |
|---|---|---|
| Compressive strength from the distribution of fiber deviation angles | `plugin.composites.compressive_strength` | Ichihara et al., Compos. Part A 210 (2026) 110136, [doi:10.1016/j.compositesa.2026.110136](https://doi.org/10.1016/j.compositesa.2026.110136); Ichihara et al., Compos. Part B 291 (2025) 112052, [doi:10.1016/j.compositesb.2024.112052](https://doi.org/10.1016/j.compositesb.2024.112052) |
| Gradual kinking model: kink initiation in compression and bending of UD beams and laminates | `plugin.composites.gkm` | Ichihara et al., SSRN preprint 7747279 (2026), under review, [doi:10.2139/ssrn.7747279](https://doi.org/10.2139/ssrn.7747279) |
| Near-surface model: kink initiation of a UD ply under a strain gradient | `plugin.composites.nsm` | Ichihara et al., SSRN preprint 7798698 (2026), under review, [doi:10.2139/ssrn.7798698](https://doi.org/10.2139/ssrn.7798698) |
| Fiber tracking and mending, periodic fiber paths and FE meshes | `plugin.ud_fiber_track` | Ichihara et al., SSRN preprint 7860298 (2026), under review, [SSRN 7860298](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7860298) |
| Dictionary-based interactive segmentation (InSegt) | `plugin.insegt` | Dahl and Dahl, SCIA 2015, [doi:10.1007/978-3-319-19665-7_3](https://doi.org/10.1007/978-3-319-19665-7_3); Dahl et al., CVPR Workshops 2020, [doi:10.1109/CVPRW50498.2020.00505](https://doi.org/10.1109/CVPRW50498.2020.00505) |
| Fiber orientation by structure tensor analysis | `orientation`, `structure_tensor` | Jeppesen et al., Compos. Part A 149 (2021) 106541, [doi:10.1016/j.compositesa.2021.106541](https://doi.org/10.1016/j.compositesa.2021.106541) |
| Mesh generation (gmsh) | `plugin.ud_fiber_track.mesh` | Geuzaine and Remacle, Int. J. Numer. Methods Eng. 79 (2009) 1309–1331, [doi:10.1002/nme.2579](https://doi.org/10.1002/nme.2579) |

<details>
<summary>BibTeX</summary>

```bibtex
@article{ichihara2026deviation,
  title   = {Estimation of axial compressive strength of unidirectional carbon fiber-reinforced plastics using deviation angles},
  author  = {Ichihara, Naruki and Ueda, Masahito and Ogihara, Shinji and Pinho, Silvestre T. and Pimenta, Soraia},
  journal = {Composites Part A: Applied Science and Manufacturing},
  volume  = {210},
  pages   = {110136},
  year    = {2026},
  doi     = {10.1016/j.compositesa.2026.110136}
}

@article{ichihara2025printing,
  title   = {High axial compressive strength in 3D-printed continuous carbon fiber reinforced thermoplastics by controlling printing forces},
  author  = {Ichihara, Naruki and Ohno, Shinnosuke and Ueda, Masahito and Deshpande, Vikram S.},
  journal = {Composites Part B: Engineering},
  volume  = {291},
  pages   = {112052},
  year    = {2025},
  doi     = {10.1016/j.compositesb.2024.112052}
}

@misc{ichihara2026gkm,
  title        = {A gradual kinking model for bending strengths of unidirectional and multidirectional carbon-fiber-reinforced plastics},
  author       = {Ichihara, Naruki and Nishi, Ryuji and Ueda, Masahito and Keryvin, Vincent and Mechin, Pierre Yves and Higuchi, Ryo and Yokozeki, Tomohiro},
  year         = {2026},
  howpublished = {SSRN preprint 7747279, under review},
  doi          = {10.2139/ssrn.7747279}
}

@misc{ichihara2026nearsurface,
  title        = {Near-surface kinking and the strain gradient effect on the compressive strength of unidirectional carbon fiber reinforced plastics},
  author       = {Ichihara, Naruki and Ueda, Masahito and Keryvin, Vincent and Mechin, Pierre Yves and Higuchi, Ryo and Yokozeki, Tomohiro},
  year         = {2026},
  howpublished = {SSRN preprint 7798698, under review},
  doi          = {10.2139/ssrn.7798698}
}

@misc{ichihara2026periodic,
  title        = {X-ray tomography-based periodic three-dimensional meshes of unidirectional carbon fiber-reinforced plastics},
  author       = {Ichihara, Naruki and Oshima, Sota and Kumagai, Ryo and Takahashi, Kosuke and Higuchi, Ryo and Yokozeki, Tomohiro},
  year         = {2026},
  howpublished = {SSRN preprint 7860298, under review},
  url          = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7860298}
}

@inproceedings{dahl2015dictionary,
  title     = {Dictionary based image segmentation},
  author    = {Dahl, Anders Bjorholm and Dahl, Vedrana Andersen},
  booktitle = {Image Analysis. SCIA 2015},
  series    = {Lecture Notes in Computer Science},
  volume    = {9127},
  pages     = {26--37},
  publisher = {Springer},
  year      = {2015},
  doi       = {10.1007/978-3-319-19665-7_3}
}

@inproceedings{dahl2020propagation,
  title     = {Content-based propagation of user markings for interactive segmentation of patterned images},
  author    = {Dahl, Vedrana A. and Emerson, Monica J. and Trinderup, Camilla H. and Dahl, Anders B.},
  booktitle = {2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  pages     = {4280--4288},
  year      = {2020},
  doi       = {10.1109/CVPRW50498.2020.00505}
}

@article{jeppesen2021structure,
  title   = {Quantifying effects of manufacturing methods on fiber orientation in unidirectional composites using structure tensor analysis},
  author  = {Jeppesen, N. and Mikkelsen, L. P. and Dahl, A. B. and Christensen, A. N. and Dahl, V. A.},
  journal = {Composites Part A: Applied Science and Manufacturing},
  volume  = {149},
  pages   = {106541},
  year    = {2021},
  doi     = {10.1016/j.compositesa.2021.106541}
}

@article{geuzaine2009gmsh,
  title   = {Gmsh: A 3-D finite element mesh generator with built-in pre- and post-processing facilities},
  author  = {Geuzaine, Christophe and Remacle, Jean-Fran{\c{c}}ois},
  journal = {International Journal for Numerical Methods in Engineering},
  volume  = {79},
  number  = {11},
  pages   = {1309--1331},
  year    = {2009},
  doi     = {10.1002/nme.2579}
}
```

</details>

## License

MIT
