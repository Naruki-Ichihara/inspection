"""The ply constants the kink internals read, derived once from a :class:`Material`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..material import Material, ShearLaw


@dataclass(frozen=True)
class KinkPly:
    """Ply constants in the form the field solver uses (MPa, mm)."""

    E1: float
    E2: float
    nu12: float
    G12: float
    alpha_c: float
    beta_t: float
    X_FIB: float
    """Fibre-bending stiffness ``Vf E_f r_g**2`` with ``r_g = d_f / 4`` (MPa mm^2)."""
    S_mode: float
    """Out-of-plane stiffness of the kink mode, ``G23`` (MPa)."""
    law: ShearLaw

    @property
    def A_FIB(self) -> float:
        return np.pi**2 * self.X_FIB

    @classmethod
    def from_material(cls, m: Material) -> KinkPly:
        r_g = m.fiber.diameter / 4.0
        return cls(
            E1=m.ply.E1,
            E2=m.ply.E2,
            nu12=m.ply.nu12,
            G12=m.shear_law.G12,
            alpha_c=m.ply.alpha_c,
            beta_t=m.ply.beta_t,
            X_FIB=m.ply.Vf * m.fiber.E_f * r_g**2,
            S_mode=m.ply.G23,
            law=m.shear_law,
        )
