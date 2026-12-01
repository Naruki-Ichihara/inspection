---
title: Materials
sidebar_position: 2
---

# Materials

```python
from inspection.plugin.composites import material

material.list_materials()        # ['IM7/8552', 'MR50R12M/epoxy', 'T800SC/DT120']
m = material.load("IM7/8552")
m.ply.E1, m.shear_law.tau_y, m.fiber.diameter, m.matrix.E_m
```

The loaded `Material` is frozen and carries values only, in MPa and mm.

## Material files

Each material is one YAML file in `inspection/assets/materials`, shipped with the
package. Every file holds **exactly** the properties below (a material with any of them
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
| | `Vf` | - | fibre volume fraction |
| | `alpha_c` | MPa | compressive softening: $\sigma = (E_1 - \alpha_c\varepsilon)\varepsilon$ |
| | `beta_t` | MPa | tensile stiffening: $\sigma = (E_1 + \beta_t\varepsilon)\varepsilon$ |
| `shear_law` | `G12`, `tau_y`, `K`, `n` | MPa, MPa, -, - | Ramberg-Osgood law, see [Shear law](shear-law) |
| `fiber` | `E_f` | MPa | fibre modulus (data sheet) |
| | `diameter` | µm in the file, mm when loaded | fibre diameter |
| `matrix` | `E_m`, `nu_m` | MPa, - | neat resin |

Values are stored **resolved**: a derived value (e.g. `E2` from Halpin-Tsai) is stored
as a number with `provenance: derived` and a `source` saying how it was obtained.

`E1`, `Vf` and `E_f` are independent: `E_f` is the data-sheet fibre modulus and `E1` the
measured ply modulus, so $V_f E_f$ need not equal $E_1$.
