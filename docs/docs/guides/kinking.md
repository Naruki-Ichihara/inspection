---
title: Kink initiation
sidebar_position: 5
---

# Kink initiation: GKM and the near-surface model

```python
from inspection.plugin.composites import gkm, material, nsm

m = material.load("IM7/8552")
c = gkm.compress(m, phi0=1.5)                                  # uniform compression
b = gkm.bend(m, phi0=1.5, thickness=4.0)                       # UD beam
b = gkm.bend(m, phi0=1.5, layup=[(0, 0.393), (90, 0.131), (0, 3.476)])
n = nsm.solve(m, kappa=6.659e-3, phi0=1.5, seed=gkm.bend(m, phi0=1.5, thickness=4.0))
```

**Conventions.** Tension is positive, so stresses and strains at kinking are negative.
Strains are fractions, stresses MPa, lengths mm, curvature 1/mm, the initial misalignment
$\phi_0$ degrees. The depth $\zeta$ (`depth` in the results) runs through the beam thickness from the compressed face; it is not the CT $z$ axis.

## Gradual kinking model (GKM)

A beam of thickness $h$ in pure bending (or in uniform compression), with a uniform
initial misalignment $\phi_0$. The model rests on these assumptions:

1. **Plane sections.** The total axial strain is linear, $\varepsilon(\zeta) = (\zeta - \zeta_n)\,\kappa$.
2. **Fiber rotation.** On the compressed side the fibers rotate by $\gamma(\zeta)$ on top of
   $\phi_0$ ($\psi = \phi_0 + \gamma$), which shortens the ply geometrically by
   $\phi_0\gamma + \gamma^2/2$; the fiber-direction strain is what is left of the total.
3. **Fiber-direction law.** $\sigma = (E_1 - \alpha_c\varepsilon_f)\,\varepsilon_f$ in
   compression and $(E_1 + \beta_t\varepsilon)\,\varepsilon$ in tension, with the
   off-axis compliance of the rotated ply
   $1/E_s + \psi^4/E_2 - 2\nu_{12}\psi^2/E_1$.
4. **Shear law.** Ramberg-Osgood, $\tau(\gamma)$ ([Shear law](shear-law)).
5. **Kink mode.** One sine harmonic of length $w$ along the beam. Its through-thickness
   gradient is resisted by the out-of-plane stiffness $b = G_{23} w^2/\pi^2$, the fiber
   bending by $X = \pi^2 V_f E_f (d_f/4)^2 / w^2$.

The rotation field satisfies, at every load,

$$
-b\,\gamma'' + \tau(\gamma) + X\gamma = \sigma_c\,(\phi_0 + \gamma),
\qquad \gamma'(0) = \gamma'(h) = 0,
$$

($\sigma_c$ the compressive stress magnitude), and axial equilibrium
$\int_0^h \sigma\,\mathrm{d}\zeta = 0$ fixes the neutral axis $\zeta_n$. Kinking initiates when the
lowest eigenvalue of

$$
-b A'' + \left(G_t(\gamma) + X + \sigma\right) A = \lambda A,
\qquad A'(0) = A'(h) = 0
$$

reaches zero ($G_t$ the tangent shear modulus, $\sigma$ tension positive). Every trial
$w$ is marched together in curvature; the first to go unstable fixes $w^\ast$, and the
returned state is refined to $\lambda = 0$. In uniform compression the mode is flat
($w \to \infty$).

**Laminates.** In an off-axis ply at angle $\theta$ the shear barrier becomes
$Q_{66}(\theta) + (G_t - G_{12})\cos^4\theta$, the fiber-bending term is weighted by
$\cos^4\theta$, and the axial stress is $E_x(\theta)\,\varepsilon$. The layup is given
from the compressed face; a node on an interface belongs to the deeper ply. `gkm.bend`
takes exactly one of `thickness` (a UD beam) and `layup`, and reports its progress
through `progress(done, total)`. The fiber strain at the compressed face
(`fiber_strain_s`) is NaN when the surface ply is not at 0°.

**Numerical settings** (`gkm.Settings`): nodes through the thickness, the range and number
of trial mode lengths, the curvature (or strain) steps and the strain at which the march
gives up. The defaults are those of the thickness-effect study. If nothing kinks before
`max_strain`, `KinkNotReached` is raised.

## Near-surface model (NSM)

Kinking is decided in a surface layer a few $\ell$ deep, so the near-surface model works on
the half-space $Z \ge 0$ below the compressed face, with:

- the total strain $\varepsilon(Z) = \varepsilon_s - \kappa Z$;
- the same Gaussian for the rotation and the kink mode,

$$
\gamma(Z) = \gamma_b + D\,A(Z), \qquad A(Z) = e^{-Z^2/(4\ell^2)} .
$$

The four unknowns $(\varepsilon_s, \gamma_b, D, \ell)$ satisfy two Galerkin projections of
the field equilibrium (weights $A$ and $A^2$), the Rayleigh quotient $\lambda = 0$ and its
stationarity in $\ell$; $\varepsilon_s$ is then minimised over the mode length. The beam
thickness enters only through $\kappa$. The layer $3\ell$ deep holds 99.7 % of the mode's
$A^2$ weight.

The equations need a starting state near the solution: `seed` is a UD GKM bending result (`thickness`, not `layup`) of
the same material and $\phi_0$. From the seed's curvature the solution is continued to the
requested $\kappa$ in steps of at most 1.5x; the result does not depend on the seed. If the
continuation fails, `NotConverged` is raised. `nsm.profile(result, z)` evaluates the
rotation, stress, potential and mode at given depths.
