---
title: Installation
sidebar_position: 2
---

# Installation

## Windows installer (the viewer)

1. Download `inspection-setup-<version>.exe` from the
   [Releases](https://github.com/Naruki-Ichihara/inspection/releases) page of the
   repository.
2. Run it. It installs for the current user only, into
   `%LOCALAPPDATA%\Programs\inspection`, and needs no administrator rights. Windows
   SmartScreen may warn that the publisher is unknown (the installer is not signed):
   choose **More info** → **Run anyway**.
3. Choose the components. The viewer is always installed; each plugin is a component of
   its own, all selected by default:

   | Component | What it adds |
   |---|---|
   | Viewer | Volumes, regions, orientation, Otsu segmentation, reading and writing, scenes |
   | Composites | Materials, elastic properties, compressive and bending strength |
   | InSegt | Interactive segmentation from a few annotated slices |
   | UD fiber tracking | Continuous fibers along z, mending, reconstruction |
   | FE mesh | Tetrahedral meshes of the tracked fibers; needs UD fiber tracking |

   The setup types **Viewer and every plugin**, **Viewer only** and **Choose the plugins**
   select them at once.
4. Start **inspection** from the Start menu (or the desktop icon, if chosen).

The viewer shows the menus of the plugins installed only. A result made by a plugin that
is not installed cannot be edited; a scene holding one opens without it, and a message
says what was left out.

To add or remove plugins, run the installer again and change the components: a plugin
left out is removed. Uninstall from **Settings** → **Apps**, or with **Uninstall
inspection** in the Start menu.

FE mesh includes [gmsh](https://gmsh.info/), which is distributed under the GNU General
Public License (version 2 or later); the rest of inspection is under the MIT License.

## Python package

```bash
pip install -e .              # the package
pip install -e ".[gui]"       # plus the viewer (PySide6, pyvista, pyvistaqt, matplotlib)
pip install -e ".[gui,mesh]"  # plus gmsh for FE meshes
pip install -e ".[dev,gui]"   # plus test and lint tools (the tests need the viewer)
```

Python 3.11 or later. Runtime dependencies: numba, numpy, pillow, pydicom, pyyaml, scipy,
tifffile. Start the viewer with `inspection-gui`. From Python, every plugin is available; FE
meshes need the `mesh` extra (gmsh).

On Linux, gmsh needs the OpenGL utility library (libGLU), which a minimal system may
lack:

```bash
sudo apt install libglu1-mesa
```

## Building the installer

On Windows, with PyInstaller, Inno Setup 6 and the `gui` and `mesh` extras installed:

```bash
python packaging/build.py
```

It builds the app with PyInstaller, stages each plugin (and gmsh) as an installer
component, makes `packaging/output/inspection-setup-<version>.exe` with Inno Setup, then
installs it silently into a temporary folder, checks that the installed viewer finds every
plugin, and uninstalls it (`--no-check` skips this). The version is
`inspection.__version__`.
