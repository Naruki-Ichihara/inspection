# inspection

Analysis of X-ray CT volumes of fibre-reinforced composites: reading, fibre orientation
from the structure tensor, Otsu binarisation with watershed splitting of touching fibres,
an InSegt plugin for interactive segmentation from a few annotated slices, and a
composites plugin for elastic properties, compressive strength and kink initiation.

Documentation: https://naruki-ichihara.github.io/inspection/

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
