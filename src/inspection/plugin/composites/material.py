"""Material presets.

Each material is one YAML file: the bundled ones in ``inspection/assets/materials``, the
user's own in :func:`user_dir` (``~/.inspection/materials``, or
``$INSPECTION_HOME/materials``). A user material with the name of a bundled one takes its
place; the bundled files are never written. A file holds exactly the properties the
mechanical models need, each with its unit, provenance and source; the loaded
:class:`Material` carries the values only, and :func:`entries` the whole file.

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

import math
import os
import re
import warnings
from dataclasses import dataclass, fields
from functools import cache
from importlib.resources import files
from pathlib import Path

import yaml

__all__ = [
    "Fiber",
    "Material",
    "Matrix",
    "Ply",
    "SCHEMA",
    "ShearLaw",
    "delete_user",
    "entries",
    "is_user",
    "list_materials",
    "load",
    "save_user",
    "user_dir",
]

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


#: The properties every material file holds: ``{group: {property: allowed units}}``.
SCHEMA = {
    group: {
        f.name: (
            ("µm", "mm")
            if f.name == "diameter"
            else (("-",) if f.name in ("nu12", "nu23", "Vf", "K", "n", "nu_m") else ("MPa",))
        )
        for f in fields(cls)
    }
    for group, cls in _GROUPS.items()
}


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


@cache
def _preset_files() -> dict[str, str]:
    out = {}
    for path in files("inspection").joinpath("assets/materials").iterdir():
        if path.name.endswith(".yml"):
            text = path.read_text(encoding="utf-8")
            out[yaml.safe_load(text)["name"]] = text
    return out


def user_dir() -> Path:
    """Folder of the user's material files (not created here)."""
    home = os.environ.get("INSPECTION_HOME")
    return (Path(home) if home else Path.home() / ".inspection") / "materials"


def _user_files() -> dict[str, Path]:
    """The user's material files by material name; unreadable files are skipped."""
    out = {}
    folder = user_dir()
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob("*.yml")):
        try:
            _parse(path.read_text(encoding="utf-8"), path.name)
            out[yaml.safe_load(path.read_text(encoding="utf-8"))["name"]] = path
        except Exception as exc:  # a broken user file must not hide the others
            warnings.warn(f"{path}: skipped, {exc}", stacklevel=2)
    return out


def list_materials() -> list[str]:
    """Names of the bundled and user materials, sorted."""
    return sorted(set(_presets()) | set(_user_files()))


def is_user(name: str) -> bool:
    """Whether ``name`` is the user's material (one that can be edited or deleted)."""
    return name in _user_files()


def load(name: str) -> Material:
    """Load a material by name (the user's first, then the bundled ones).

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
        If no material has that name.
    """
    user = _user_files()
    if name in user:
        return _parse(user[name].read_text(encoding="utf-8"), user[name].name)
    presets = _presets()
    if name not in presets:
        raise KeyError(f"unknown material {name!r}; available: {list_materials()}")
    return presets[name]


def entries(name: str) -> dict:
    """The material file as data: ``name``, ``description`` and, per group, every property
    as ``{value, unit, provenance, source}`` (values in the file's units)."""
    user = _user_files()
    if name in user:
        return yaml.safe_load(user[name].read_text(encoding="utf-8"))
    texts = _preset_files()
    if name not in texts:
        raise KeyError(f"unknown material {name!r}")
    return yaml.safe_load(texts[name])


def _check(data: dict) -> None:
    if not str(data.get("name", "")).strip():
        raise ValueError("the material needs a name")
    for group, props in SCHEMA.items():
        given = data.get(group) or {}
        missing = [p for p in props if p not in given]
        extra = [p for p in given if p not in props]
        if missing or extra:
            raise ValueError(f"{group}: missing {missing}, unknown {extra}")
        for prop, units in props.items():
            entry = given[prop]
            value = entry.get("value")
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"{group}.{prop}: a value is required")
            if entry.get("unit") not in units:
                raise ValueError(f"{group}.{prop}: unit must be one of {units}")


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "material"


def save_user(data: dict) -> Path:
    """Write a user material file and return its path.

    ``data`` is as :func:`entries` returns it. Every property must have a finite value
    and an allowed unit (:data:`SCHEMA`); a material with a missing value is not written.
    Saving under the name of a bundled material makes the user copy take its place.

    Raises
    ------
    ValueError
        If a property is missing, has no value or an unknown unit.
    """
    _check(data)
    _parse(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), "check")
    folder = user_dir()
    folder.mkdir(parents=True, exist_ok=True)
    existing = _user_files().get(data["name"])
    path = existing or folder / f"{_slug(data['name'])}.yml"
    lines = [
        "# User material, written by inspection. Stress and stiffness in MPa.",
        f"name: {yaml.safe_dump(str(data['name']), allow_unicode=True).splitlines()[0]}",
        "description: "
        + yaml.safe_dump(str(data.get("description", "")), allow_unicode=True).splitlines()[0],
    ]
    for group, props in SCHEMA.items():
        lines += ["", f"{group}:"]
        for prop in props:
            e = data[group][prop]
            row = {
                "value": float(e["value"]),
                "unit": e["unit"],
                "provenance": e.get("provenance") or "user",
                "source": e.get("source") or "",
            }
            flow = yaml.safe_dump(row, allow_unicode=True, default_flow_style=True, width=1000)
            lines.append(f"  {prop}: {flow.strip()}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def delete_user(name: str) -> None:
    """Delete the user material ``name`` (a bundled one of that name shows again)."""
    user = _user_files()
    if name not in user:
        raise KeyError(f"{name!r} is not a user material")
    user[name].unlink()
