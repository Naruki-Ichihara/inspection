import dataclasses

import pytest

from inspection.plugin.composites import material


def test_list():
    assert material.list_materials() == ["IM7/8552", "MR50R12M/epoxy", "T800SC/DT120"]


def test_load_values_and_units():
    m = material.load("IM7/8552")
    assert m.name == "IM7/8552"
    assert m.ply.E1 == 159304.380909036  # MPa
    assert m.shear_law.tau_y == 80.15  # MPa
    assert m.fiber.diameter == 0.0052  # mm (5.2 µm in the YAML)
    assert m.matrix.E_m == 4670.0  # MPa


def test_fiber_modulus_is_independent():
    m = material.load("T800SC/DT120")
    assert m.fiber.E_f == 294000.0
    assert m.ply.Vf * m.fiber.E_f != pytest.approx(m.ply.E1, rel=0.05)


def test_frozen():
    m = material.load("IM7/8552")
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.ply.E1 = 0.0


def test_unknown_name():
    with pytest.raises(KeyError, match="available"):
        material.load("no such material")


def test_unknown_unit():
    text = """
name: X
ply: {E1: {value: 1.0, unit: GPa}}
shear_law: {}
fiber: {}
matrix: {}
"""
    with pytest.raises(ValueError, match="unknown unit"):
        material._parse(text, "x.yml")
