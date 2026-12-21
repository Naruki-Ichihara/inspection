---
title: Materials
sidebar_position: 2
---

# Materials

```python
from inspection.plugin.composites import material

material.list_materials()        # the bundled ['IM7/8552', 'MR50R12M/epoxy', 'T800SC/DT120'], and the user's
m = material.load("IM7/8552")
m.ply.E1, m.shear_law.tau_y, m.fiber.diameter, m.matrix.E_m
```

The loaded `Material` is frozen and carries values only, in MPa and mm.

## Material files

Each material is one YAML file. The bundled ones are in `inspection/assets/materials`,
shipped with the package; the user's own are described [below](#user-materials). Every
file holds **exactly** the properties below (a material with any of them
missing is not added), and each entry records its unit, provenance and source:

```yaml
name: "IM7/8552"
description: "Hexcel 8552 IM7 unitape"

ply:
  E1: {value: 159304.38, unit: "MPa", provenance: published, source: "..."}
  ...
```

| Group | Property | Unit | Meaning |
|---|---|---|---|
| `ply` | `E1` | MPa | longitudinal modulus, initial |
| | `E2` | MPa | transverse modulus |
| | `nu12`, `nu23` | - | Poisson ratios |
| | `G23` | MPa | transverse shear modulus (stiffness of the kink mode) |
| | `Vf` | - | fiber volume fraction |
| | `alpha_c` | MPa | compressive softening: $\sigma = (E_1 - \alpha_c\varepsilon)\varepsilon$ |
| | `beta_t` | MPa | tensile stiffening: $\sigma = (E_1 + \beta_t\varepsilon)\varepsilon$ |
| `shear_law` | `G12`, `tau_y`, `K`, `n` | MPa, MPa, -, - | Ramberg-Osgood law, see [Shear law](shear-law) |
| `fiber` | `E_f` | MPa | fiber modulus (data sheet) |
| | `diameter` | µm or mm in the file, mm when loaded | fiber diameter |
| `matrix` | `E_m`, `nu_m` | MPa, - | neat resin |

Values are stored **resolved**: a derived value (e.g. `E2` from Halpin-Tsai) is stored
as a number with `provenance: derived` and a `source` saying how it was obtained.

`E1`, `Vf` and `E_f` are independent: `E_f` is the data-sheet fiber modulus and `E1` the
measured ply modulus, so $V_f E_f$ need not equal $E_1$.

## User materials

User materials are YAML files of the same form in `material.user_dir()`:
`~/.inspection/materials`, or `$INSPECTION_HOME/materials` when that is set. A user
material with the name of a bundled one takes its place; the bundled files are never
written. A user file that cannot be read is skipped with a warning.

```python
data = material.entries("IM7/8552")   # the whole file: value, unit, provenance, source
data["name"] = "IM7/8552 (mine)"
data["ply"]["Vf"]["value"] = 0.6
material.save_user(data)              # the path written
material.is_user("IM7/8552 (mine)")   # True
material.delete_user("IM7/8552 (mine)")
```

`save_user` checks the data against `material.SCHEMA`: a missing or unknown property, a
missing or non-finite value, or a unit not allowed raises a `ValueError`, and nothing is
written.

In the viewer, the **Material** tab of Analysis → Composites shows every property with
its unit, provenance and source, and the shear law. Bundled materials are read-only:
**New from this...** copies the material shown under a new name to edit. **Edit**
changes a user material, **Save** writes it (a material that fails the check is not
saved, and the reason is shown), **Revert** drops the changes and **Delete** removes it. See [GUI → Composites](../gui/composites#material).
