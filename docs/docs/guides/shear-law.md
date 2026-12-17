---
title: Shear law
sidebar_position: 3
---

# Shear law, fit and homogenisation

## Ramberg-Osgood law

$$
\gamma(\tau) = \frac{\tau}{G_{12}} + K \left(\frac{|\tau|}{\tau_y}\right)^{n} \operatorname{sign}\tau
$$

odd in $\tau$, so its tangent modulus $G_t = \mathrm{d}\tau/\mathrm{d}\gamma$ is even.

```python
from inspection.plugin.composites.shear import gamma_from_tau, tau_from_gamma, tangent_modulus

law = m.shear_law
gamma = gamma_from_tau(law, tau)
tau = tau_from_gamma(law, gamma)       # exact inverse (Newton, per point, parallel)
gt = tangent_modulus(law, tau)
```

$\tau_y$ and $K$ enter only through $K/\tau_y^{\,n}$: they are meaningful as a **pair**.
By convention $\tau_y$ is the 0.7-secant stress, where $\tau/\gamma = 0.7\,G_{12}$, which
gives $K = 3\gamma_y/7$ with $\gamma_y = \tau_y/G_{12}$.

## Fitting a measured curve

```python
from inspection.plugin.composites.shear_fit import load_shear_curve, secant_modulus_profile, fit_ramberg_osgood

strain, stress = load_shear_curve("resin.csv")
print(secant_modulus_profile(strain, stress))      # where is the secant modulus flat?
fit = fit_ramberg_osgood(strain, stress, elastic_window=(5.0, 14.0))
fit.law                                            # ShearLaw
```

**G is measured, never fitted.** A joint fit of $G$, $K$ and $n$ lets the knee (many
points at large strain) override the elastic region (few points at small strain), and can
put $G$ below the measured secant modulus, which the law forbids. So $G$ is taken from an
elastic window (chosen where the secant modulus is flat), and only $A = K/\tau_y^{\,n}$
and $n$ are fitted (relative residuals by default, since a shear curve spans decades in
strain). $\tau_y$ then follows from the 0.7-secant convention.

- Give exactly one of `elastic_window=(min, max)` (MPa) and `shear_modulus=G` (a known
  G); `estimate_shear_modulus` measures G over a window on its own.
- `tau_y=` expresses K against a given stress instead; `secant_ratio=` changes the 0.7
  of the convention.
- `min_stress` and `max_stress` limit the points used for K and n. Points after the
  stress peak (a softening branch) are dropped.
- The fit raises `ValueError` if G sits more than 5 % below the 98th-percentile secant
  modulus: the window is then in the knee, or the strain units are wrong.

## Matrix to ply (Halpin-Tsai)

```python
from inspection.plugin.composites.micromechanics import HalpinTsaiParams, matrix_to_ply

params = HalpinTsaiParams(Vf=0.6, fiber_shear_modulus=27900.0, fiber_transverse_modulus=8670.0,
                          matrix_poisson_ratio=0.3, fiber_poisson_ratio=0.2,
                          xi_shear=1.0, xi_transverse=2.0)
ply = matrix_to_ply(fit.law, params)      # ply.shear_law, ply.E2, ply.nu12, ply.E_m, ply.shear_scale
```

A neat-resin law cannot be used for a ply as it is: the ply's $G_{12}$ is several times the
resin's $G_m$. The whole law is carried up by **iso-stress** scaling, consistent with
Halpin-Tsai's own series assumption and preserving the 0.7-secant convention:

$$
G_{12} = s\,G_m, \qquad \tau_y \text{ unchanged}, \qquad K \to K/s, \qquad n \text{ unchanged},
\qquad s = G_{12}/G_m .
$$

$G_{12}$ and $E_2$ come from Halpin-Tsai ($\xi = 1$ and $2$ for circular fibers). Every
constituent property must be given: `HalpinTsaiParams` has no defaults.
