"""Material presets.

Each material is one YAML file in ``inspection/assets/materials``. A file holds exactly the
properties the mechanical models need, each with its unit and provenance; the loaded
:class:`Material` carries the values only.

Units of the loaded values: stress and stiffness in MPa, length in mm, the rest
dimensionless. The YAML may state lengths in µm; they are converted on loading.

``E1``, ``Vf`` and ``E_f`` are independent properties: ``E_f`` is the data-sheet fibre
modulus and ``E1`` the measured ply modulus, so ``Vf * E_f`` need not equal ``E1``.

Examples
--------
>>> from inspection.plugin.composites import material
>>> material.list_materials()
['IM7/8552', 'MR50R12M/epoxy', 'T800SC/DT120']
>>> m = material.load("IM7/8552")
>>> m.fiber.diameter
0.0052
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import yaml

__all__ = ["Fiber", "Material", "Matrix", "Ply", "ShearLaw", "list_materials", "load"]

#: Divisor taking a value in the given unit to the unit of the loaded object.
_TO_OBJECT_UNIT = {"MPa": 1.0, "-": 1.0, "mm": 1.0, "µm": 1000.0}


@dataclass(frozen=True, slots=True)
class Ply:
    """Homogenised unidirectional ply."""

    E1: float
    """Longitudinal modulus, initial (MPa)."""
    E2: float
    """Transverse modulus (MPa)."""
    nu12: float
    """Major Poisson ratio."""
    nu23: float
    """Transverse Poisson ratio."""
    G23: float
    """Transverse (2-3) shear modulus (MPa); the stiffness of the kink mode."""
    Vf: float
    """Fibre volume fraction."""
    alpha_c: float
    """Compressive softening, ``sigma = (E1 - alpha_c eps) eps`` (MPa)."""
    beta_t: float
    """Tensile stiffening, ``sigma = (E1 + beta_t eps) eps`` (MPa)."""


@dataclass(frozen=True, slots=True)
class ShearLaw:
    """In-plane shear law of the ply, Ramberg-Osgood ``gamma = tau/G12 + K (tau/tau_y)**n``.

    ``tau_y`` and ``K`` are meaningful only as a pair (0.7-secant convention).
    """

    G12: float
    """Initial in-plane shear modulus (MPa)."""
    tau_y: float
    """Normalising stress (MPa)."""
    K: float
    """Plastic coefficient, paired with ``tau_y``."""
    n: float
    """Hardening exponent."""


@dataclass(frozen=True, slots=True)
class Fiber:
    """Fibre."""

    E_f: float
    """Longitudinal fibre modulus, data-sheet value (MPa)."""
    diameter: float
    """Fibre diameter (mm)."""


@dataclass(frozen=True, slots=True)
class Matrix:
    """Neat resin."""

    E_m: float
    """Young modulus (MPa)."""
    nu_m: float
    """Poisson ratio."""


@dataclass(frozen=True, slots=True)
class Material:
    """A material preset: ply, shear law, fibre and matrix."""

    name: str
    description: str
    ply: Ply
    shear_law: ShearLaw
    fiber: Fiber
    matrix: Matrix


_GROUPS = {"ply": Ply, "shear_law": ShearLaw, "fiber": Fiber, "matrix": Matrix}


def _value(entry: dict, where: str) -> float:
    unit = entry["unit"]
    if unit not in _TO_OBJECT_UNIT:
        raise ValueError(f"{where}: unknown unit {unit!r}")
    return float(entry["value"]) / _TO_OBJECT_UNIT[unit]


def _parse(text: str, origin: str) -> Material:
    data = yaml.safe_load(text)
    groups = {}
    for key, cls in _GROUPS.items():
        entries = data[key]
        groups[key] = cls(**{k: _value(e, f"{origin}: {key}.{k}") for k, e in entries.items()})
    return Material(name=data["name"], description=data.get("description", ""), **groups)


@cache
def _presets() -> dict[str, Material]:
    out = {}
    for path in files("inspection").joinpath("assets/materials").iterdir():
        if path.name.endswith(".yml"):
            m = _parse(path.read_text(encoding="utf-8"), path.name)
            if m.name in out:
                raise ValueError(f"duplicate material name {m.name!r} ({path.name})")
            out[m.name] = m
    return out


def list_materials() -> list[str]:
    """Names of the bundled materials, sorted."""
    return sorted(_presets())


def load(name: str) -> Material:
    """Load a bundled material by name.

    Parameters
    ----------
    name
        Material name as :func:`list_materials` reports it, e.g. ``"IM7/8552"``.

    Returns
    -------
    Material
        Frozen; units MPa and mm.

    Raises
    ------
    KeyError
        If no bundled material has that name.
    """
    presets = _presets()
    if name not in presets:
        raise KeyError(f"unknown material {name!r}; available: {sorted(presets)}")
    return presets[name]
