---
title: Elastic properties
sidebar_position: 1
---

# Effective elastic properties from the fibre directions

```python
from inspection.orientation import anisotropy, fiber_direction
from inspection.plugin.composites import elastic, material

m = material.load("IM7/8552")
d = fiber_direction(st)
r = elastic.from_directions(m, d.vector, mask=anisotropy(d.eigenvalues) > 0.5)

r.reuss.E1, r.voigt.E1          # lower and upper bound of the fibre-direction modulus
r.reuss.G12, r.voigt.G12
r.voigt.stiffness               # 6x6, Voigt order 11, 22, 33, 23, 13, 12
```

## Model

Each voxel is treated as a transversely isotropic UD ply whose fibre axis is the measured
direction $v$. Its stiffness $C(v)$ and compliance $S(v)$ are averaged over the voxels:

| Bound | Assumption | Average |
|---|---|---|
| Voigt (upper) | uniform strain | $\langle C(v) \rangle$ |
| Reuss (lower) | uniform stress | $\langle S(v) \rangle^{-1}$ |

The true effective properties lie between the two, and the width of the interval is itself
a measure of how much the misalignment matters.

For a transversely isotropic tensor the average depends on the distribution only through
the orientation tensors $a_{ij} = \langle v_i v_j \rangle$ and
$a_{ijkl} = \langle v_i v_j v_k v_l \rangle$:

$$
\langle C_{ijkl} \rangle = B_1 a_{ijkl}
+ B_2 (a_{ij}\delta_{kl} + \delta_{ij}a_{kl})
+ B_3 (a_{ik}\delta_{jl} + a_{il}\delta_{jk} + a_{jk}\delta_{il} + a_{jl}\delta_{ik})
+ B_4 \delta_{ij}\delta_{kl} + B_5 (\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk}),
$$

$B_1, \dots, B_5$ being the invariants of the ply tensor (Advani and Tucker, 1987). The
two moments are accumulated once over the voxels, so large volumes are cheap.

The whole measured distribution enters (its mean, spread, azimuthal bias and tails)
with no assumed shape. What does **not** enter is the spatial arrangement: whether the
misaligned fibres are clustered or scattered.

The ply constants are the initial (linear) ones: $E_1$, $E_2$, $\nu_{12}$, $\nu_{23}$ and
$G_{12}$ from the [material data](materials). The ply must be transversely isotropic: if
the material's $G_{23}$ differs from $E_2 / (2(1+\nu_{23}))$, a `ValueError` is raised.

## Frame

| `frame` | Axis 1 | Axis 2 | Axis 3 |
|---|---|---|---|
| `"mean"` (default) | mean fibre direction | `y` projected normal to axis 1 | 1 x 2 |
| `"array"` | `z` | `y` | `x` |

The mean frame absorbs a rigid tilt of the specimen in the scanner, so what remains is the
effect of the spread alone, directly comparable with the ply constants. The two frames
coincide when the fibres run along `z`. If the mean direction lies along `y`, axis 2 is
`x` projected normal to axis 1 instead. `r.frame` gives the axes in array coordinates
`[z, y, x]` ([Coordinate system](../coordinates)).

## Scope

UD material with misalignment. Multidirectional laminates and woven fabrics are out of
scope: for orthogonal plies the Voigt and Reuss bounds are too far apart to be useful, and
a weave needs a two-phase (tow and matrix) model with tow properties.
