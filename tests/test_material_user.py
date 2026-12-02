"""User materials: saved beside the bundled ones, validated, deletable."""

import copy

import pytest

from inspection.plugin.composites import material as M


def _copy(name="My IM7"):
    d = copy.deepcopy(M.entries("IM7/8552"))
    d["name"] = name
    return d


def test_user_dir_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("INSPECTION_HOME", str(tmp_path / "x"))
    assert M.user_dir() == tmp_path / "x" / "materials"


def test_save_load_delete():
    d = _copy()
    d["ply"]["E1"]["value"] = 160000.0
    path = M.save_user(d)
    assert path.parent == M.user_dir() and path.exists()
    assert "My IM7" in M.list_materials() and M.is_user("My IM7")
    m = M.load("My IM7")
    assert m.ply.E1 == 160000.0
    assert m.fiber.diameter == pytest.approx(0.0052)  # µm converted to mm
    assert M.entries("My IM7")["ply"]["E1"]["value"] == 160000.0
    M.delete_user("My IM7")
    assert "My IM7" not in M.list_materials()


def test_user_copy_shadows_a_bundled_material():
    bundled = M.load("IM7/8552").ply.E2
    d = _copy("IM7/8552")
    d["ply"]["E2"]["value"] = 1234.0
    M.save_user(d)
    assert M.load("IM7/8552").ply.E2 == 1234.0
    M.delete_user("IM7/8552")
    assert M.load("IM7/8552").ply.E2 == bundled
    assert not M.is_user("IM7/8552")


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda d: d["ply"]["E2"].update(value=None), "value is required"),
        (lambda d: d["ply"]["E2"].update(unit="GPa"), "unit"),
        (lambda d: d["ply"].pop("nu23"), "missing"),
        (lambda d: d.update(name=" "), "name"),
    ],
)
def test_incomplete_material_is_not_written(edit, message):
    d = _copy()
    edit(d)
    with pytest.raises(ValueError, match=message):
        M.save_user(d)
    assert not M.user_dir().exists() or not list(M.user_dir().glob("*.yml"))


def test_bundled_material_cannot_be_deleted():
    with pytest.raises(KeyError):
        M.delete_user("IM7/8552")


def test_broken_user_file_is_skipped_with_a_warning():
    M.user_dir().mkdir(parents=True)
    (M.user_dir() / "broken.yml").write_text("name: x\nply: {}\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="skipped"):
        names = M.list_materials()
    assert "x" not in names
