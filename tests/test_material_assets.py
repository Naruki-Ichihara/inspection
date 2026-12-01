"""Every material YAML carries exactly the required properties, each fully described."""

from importlib.resources import files

import pytest
import yaml

REQUIRED = {
    "ply": {"E1", "E2", "nu12", "nu23", "G23", "Vf", "alpha_c", "beta_t"},
    "shear_law": {"G12", "tau_y", "K", "n"},
    "fiber": {"E_f", "diameter"},
    "matrix": {"E_m", "nu_m"},
}
ENTRY = {"value", "unit", "provenance", "source"}

FILES = sorted(
    p for p in files("inspection").joinpath("assets/materials").iterdir() if p.name.endswith(".yml")
)


def test_assets_present():
    assert FILES


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_schema(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data.get("name"), str) and data["name"]
    assert set(data) == {"name", "description"} | set(REQUIRED)
    for group, keys in REQUIRED.items():
        assert set(data[group]) == keys, f"{path.name}: {group}"
        for key, entry in data[group].items():
            assert set(entry) == ENTRY, f"{path.name}: {group}.{key}"
            assert isinstance(entry["value"], float), f"{path.name}: {group}.{key}"
