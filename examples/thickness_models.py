"""The gradient Rosen model of compressive failure under a strain gradient.

A self-contained port of the thickness-effect paper's gradient Rosen model onto
``inspection``'s material presets::

    from thickness_models import Models
    from inspection.plugin.composites import material

    R = Models(material.load("IM7/8552"))
    R.rosen_model(kap)              # Eqs. (21)-(23): linear matrix and fibre, Airy mode
    R.rosen_beam(h)                 # Eq. (24): the same in a linear beam of thickness h
    R.rosen_profile(z, ell)         # Eq. (25): its mode A/A_s

``kap`` is the strain gradient kappa [1/mm], ``sigma`` the critical compressive stress at
the compressed face [MPa], ``eps_f = sigma/E11`` its (linear-fibre) strain [-] and
``g = E11 kappa`` the stress gradient [MPa/mm]. Nothing is fitted. The constants come from
the material:

    E11 = ply.E1, G12 = shear_law.G12
    a = Vf E_f r_g^2 with r_g = d_f/4,  G_YZ = ply.G23 (the stiffness of the kink mode)

Run it as a script to print the beam strengths for IM7/8552.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ai_zeros, airy

from inspection.plugin.composites.material import Material

#: The gradient-Rosen (Airy) constants, exact rather than rounded: a1' the first zero of
#: Ai' (-1.01879...), C_ROSEN = 4 (|a1'|/3)^(3/4) (1.7794...) in sigma_cr, and
#: B_ROSEN = (3/|a1'|)^(3/4) (2.2486...) in b* = B_ROSEN (a G_YZ)^(3/4) / sqrt(g).
A1P = float(ai_zeros(1)[1][0])
C_ROSEN = 4.0 * (abs(A1P) / 3.0) ** 0.75
B_ROSEN = (3.0 / abs(A1P)) ** 0.75


def rosen_profile(z, ell):
    """The Airy kink mode A(z)/A_s = Ai(z/ell + a1')/Ai(a1'), 1 at the surface."""
    return airy(np.asarray(z, float) / ell + A1P)[0] / airy(A1P)[0]


class Models:
    """The gradient Rosen model on one material."""

    def __init__(self, m: Material):
        self.material = m
        self.E11 = m.ply.E1
        self.G12 = m.shear_law.G12
        self.G_YZ = m.ply.G23
        self.A_FIB = m.ply.Vf * m.fiber.E_f * (m.fiber.diameter / 4.0) ** 2  # [MPa mm^2]
        self.AG = self.A_FIB * self.G_YZ  # a G_YZ

    def w_of_b(self, b):
        """Mode length from b = G_YZ w^2 / pi^2."""
        return np.pi * np.sqrt(b / self.G_YZ)

    def rosen_model(self, kap):
        """Gradient Rosen: resin and fibre linear; Airy, exact on the half-space.
        sigma_cr = G12 + C_ROSEN (a G_YZ)^(1/4) sqrt(g) at b* = B_ROSEN (a G_YZ)^(3/4)/sqrt(g);
        ``ell`` is the Airy length L = (b*/g)^(1/3) (rosen_profile)."""
        g = self.E11 * kap
        b = B_ROSEN * self.AG**0.75 / np.sqrt(g)
        sig = self.G12 + C_ROSEN * self.AG**0.25 * np.sqrt(g)
        return dict(
            sigma=sig, eps_f=sig / self.E11, w=float(self.w_of_b(b)), g=g,
            ell=(b / g) ** (1.0 / 3.0),
        )  # fmt: skip

    def rosen_beam(self, h):
        """The gradient-Rosen model in a LINEAR beam of thickness h [mm], Eq. (24):
        eps_s/eps_0 = [C/2 sqrt(hc/h) + sqrt(1 + C^2/4 hc/h)]^2, hc = 2 eps_0/kappa_c,
        eps_0 = G12/E11, kappa_c = G12^2/(E11 sqrt(a G_YZ)). Returns rosen_model at that
        kappa, plus h, hc [mm] and the stress sigma_x(z) = E11 kappa (h/2 - z) as ``sig_of``."""
        e0 = self.G12 / self.E11
        kc = self.G12**2 / (self.E11 * np.sqrt(self.AG))
        hc = 2.0 * e0 / kc
        x = 0.5 * C_ROSEN * np.sqrt(hc / h) + np.sqrt(1.0 + 0.25 * C_ROSEN**2 * hc / h)
        kap = 2.0 * e0 * x**2 / h
        out = self.rosen_model(kap)
        E11 = self.E11
        out.update(
            h=h, kap=kap, hc=hc, sig_of=lambda z: E11 * kap * (0.5 * h - np.asarray(z, float))
        )
        return out

    rosen_profile = staticmethod(rosen_profile)


if __name__ == "__main__":
    from inspection.plugin.composites import material

    R = Models(material.load("IM7/8552"))
    print(R.material.name)
    print("  h [mm]   kappa [1/mm]   sigma [MPa]   eps_s/eps_0")
    for h in (1.0, 2.0, 4.0, 8.0):
        ro = R.rosen_beam(h)
        print(f"  {h:6.1f}   {ro['kap']:12.5f}   {ro['sigma']:11.1f}   {ro['sigma'] / R.G12:11.4f}")
