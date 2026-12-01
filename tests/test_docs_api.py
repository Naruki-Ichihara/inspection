"""The API reference generator covers every public name and leaves no reST behind."""

import importlib
import importlib.util
import pathlib
import re

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "scripts" / "gen_api.py"


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("gen_api", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pages(gen, tmp_path_factory):
    out = tmp_path_factory.mktemp("api")
    return {p.stem: p.read_text(encoding="utf-8") for p in gen.generate(out)}


def test_one_page_per_module(gen, pages):
    assert set(pages) == {gen.slug(m) for m, _ in gen.MODULES}


def test_every_public_name_documented(gen, pages):
    for module_name, _ in gen.MODULES:
        text = pages[gen.slug(module_name)]
        for name in importlib.import_module(module_name).__all__:
            assert re.search(rf"^### {re.escape(name)}$", text, re.M), (module_name, name)


def test_no_rest_markup_left(pages):
    for slug, text in pages.items():
        prose = re.sub(r"```.*?```", "", text, flags=re.S)  # code blocks may contain anything
        for pattern in (r":(func|class|mod|data|attr|meth|math):`", r"``", r"^\.\. math::"):
            assert not re.search(pattern, prose, re.M), (slug, pattern)


def test_math_blocks_balanced(pages):
    for slug, text in pages.items():
        assert text.count("$$") % 2 == 0, slug
