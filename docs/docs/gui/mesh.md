---
title: FE mesh
sidebar_position: 9
---

# FE mesh

**Analysis → UD fiber tracking → Generate FE mesh...** (Ctrl+Shift+E) meshes the tracked
fibers and the matrix around them with tetrahedra, with periodic sides if set. The method
is described in [Finite-element mesh](../guides/ud-fe-mesh). It needs gmsh
(`pip install gmsh`); the Windows installer includes it with the FE mesh component. The
window has the layout of the other [tool windows](otsu#the-tool-windows).

![The FE mesh window: the settings on the left, with the periodic sides enforced; the mesh cut by the slice on the right.](/img/gui/mesh.png)

## Settings

- **Result**: tracked fibers ([Fiber tracking](tracking)).
- **Diameter [px]**: taken from the tracking.
- **Element sizes**
  - **Matrix element size [px]**: away from the fibers; auto d / 4.
  - **Fibre element size [px]**: in the fibers' cores; auto twice the matrix size.
  - **Around a fibre [elements]**: the elements around a fiber's circumference, which set
    the size at the fibers' surfaces. The sizes grow from there to the matrix and fiber
    sizes; a thin gap of matrix keeps two elements across.
  - **Aim at [elements]**: scales the sizes together, keeping their ratios, and meshes
    again until the mesh has about this many elements. **off** uses the sizes as given.
  - **Aspect along fibres**: elements this many times longer along z than across; 1:
    equal in all directions.
- **Geometry**
  - **Sections every [slices]**: the circles each fiber is lofted through; auto d.
  - **Least gap [px]**: the least matrix width kept between fibers; auto 0.05 d.
  - **Side margin [px]**: how far from grazing a side the fibers are kept; auto 0.1 d.
    Smaller tilts the fibers less near the sides, but meshing may fail.
  - **Too close**: fibers closer than the diameter plus the gap are **Shift apart (keep
    the diameter)**, pair by pair and smoothly along z, or **Shrink**, down to **Min
    diameter**. Any that cannot be resolved are left out.
- **Elements**: **Linear (TET4)** or **Quadratic (TET10)**. **Optimise the elements
  (Netgen; slower)** improves their shape.
- **Enforce periodic (sides)**: makes the fibers periodic across the sides. Fibers near
  the sides follow a displacement field solved with periodic boundary conditions, a fiber
  leaving through a side enters through the opposite one, and the nodes of opposite sides
  match.
  - **Helmholtz r [px]**: the smoothing length of the field; auto d.
  - **Band [px]**: fibers within this of a side follow the periodic field, beyond twice
    it their own path; auto 2 d.

## Generating

**Generate** meshes the fibers; it can be stopped between steps, not inside gmsh. The line
under the buttons describes the mesh: the nodes and elements, the fibers left out,
shifted or shrunk, the fiber volume fraction, the element quality and sizes, and the
periodic sides. The view shows the mesh cut by the slice, fiber elements orange and
matrix edges blue (**Mesh cut by the slice**). When a setting changes, the line asks to
generate again.

The mesh joins the Results panel as **FE mesh · region**, drawn over the slices and in 3D
([Results and scenes](results#display)).

## Saving

**Save mesh...** writes the mesh to a file:

- **FEAX mesh (.npz)**
- **VTK unstructured grid (.vtu)**, for ParaView and other tools

The mesh is saved in the scene with the other results, but written to these files only
with this button. **File → Import results** reads an `.npz` mesh back into a session of
the same volume.

[Edit](results#edit-run-again) restores the settings and shows the stored mesh again.
