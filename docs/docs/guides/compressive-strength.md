---
title: Compressive strength
sidebar_position: 4
---

# Compressive strength from the misalignment distribution

```python
from inspection.orientation import angle_to, fiber_direction, mean_direction
from inspection.plugin.composites import compressive_strength, material

m = material.load("IM7/8552")

# measured: the angle of each voxel to the mean fibre direction
d = fiber_direction(st)
angles = angle_to(d.vector, mean_direction(d.vector))
r = compressive_strength.from_angles(m, angles, mask=None)

# assumed: a Gaussian misalignment
r = compressive_strength.from_gaussian(m, mean=1.5, std=0.8)

r.strength, r.ultimate_strain        # negative: tension positive
r.stress, r.strain                   # the summed stress-strain curve
r.angles, r.weights                  # the angle grid and the probability of each angle
```

## Model

For each misalignment angle $\theta$ on a grid, the kinking response of a ply with that
initial misalignment is traced along the shear law $\gamma(\tau)$:

$$
\sigma(\tau) = \frac{\tau}{\theta + \gamma(\tau)}, \qquad
\varepsilon = \sigma\left[\frac{1}{E_s} + \frac{(\theta+\gamma)^4}{E_2}
+ \left(\frac{1}{G_\text{sec}} - \frac{2\nu_{12}}{E_1}\right)(\theta+\gamma)^2\right],
$$

with the secant shear modulus $G_\text{sec} = \tau/\gamma$ and the secant compliance
$1/E_s$ of the softening fibre, $\sigma = (E_1 - \alpha_c\varepsilon_f)\varepsilon_f$. Each
curve is resampled on a common strain grid; where its strain turns back (snap-back) the
pre-turn branch is followed up to the turn and the recovered branch beyond it. A curve
whose strain turns back and does not recover below `Settings.max_shear_stress` raises a
`ValueError` that asks for a larger value. At $\theta = 0$ the curve is linear up to its
peak and extrapolated beyond it.

The curves are weighted by the probability $p_i$ of each grid angle and summed,
$\bar\sigma(\varepsilon) = \sum_i p_i\,\sigma_i(\varepsilon)$; the **global maximum** of
$\bar\sigma$ is the compressive strength. The summed curve can ripple slightly near its top
(each angle's curve drops after its own peak); the first local maximum would depend on the
grid, the global one does not.

## The distribution

The probability of the grid angle $\theta_i$ is that of $|\theta|$ in the centred bin
$[\theta_i - \Delta/2,\ \theta_i + \Delta/2)$ ($[0, \Delta/2)$ at $\theta = 0$), $\Delta$ the
angle step:

- `from_angles`: the fraction of the measured angles in each bin. Signed angles are
  allowed, since the response depends on $|\theta|$ only.
- `from_gaussian`: the probability of both $+\theta$ and $-\theta$ bins under a normal
  distribution of the given mean and standard deviation. With a standard deviation of 0
  all the weight goes to the grid angle nearest $|\text{mean}|$; a negative one raises a
  `ValueError`.

At least 99.9 % of the distribution must lie within `Settings.max_angle`, otherwise a
`ValueError` asks for a larger range.

## Settings

| Setting | Default | |
|---|---|---|
| `max_shear_stress` | 200 MPa | must reach past the point where every curve's strain turns back up |
| `shear_stress_step` | 0.01 MPa | the strain grid has as many points |
| `max_strain` | 0.02 | upper end of the strain grid |
| `max_angle` | 20 deg | upper end of the angle grid |
| `angle_step` | 0.1 deg | angle step and bin width |
