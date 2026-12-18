"""The Rust API page (docs/Documentation/rust_api.md) is generated from rust/cpdust/src/lib.rs by
tools/build_rust_api.py: it must match the source, and list every public item rustdoc would."""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("build_rust_api", ROOT / "tools" / "build_rust_api.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # a dataclass needs its module registered
    spec.loader.exec_module(mod)
    return mod


def test_the_page_is_current():
    tool = _tool()
    assert tool.PAGE.read_text(encoding="utf-8") == tool.build(), "run: pixi run build-rust-api"


def test_every_public_item_is_documented_on_the_page():
    tool = _tool()
    src = tool.SOURCE.read_text(encoding="utf-8").split("#[cfg(test)]")[0]
    public = set(re.findall(r"^pub (?:unsafe )?(?:extern \"C\" )?(?:fn|struct|enum) (\w+)", src, re.M))
    _, items = tool.parse(src)
    assert {it.name for it in items} == public
    assert all(it.doc for it in items), [it.name for it in items if not it.doc]
    page = tool.PAGE.read_text(encoding="utf-8")
    for it in items:
        assert f"`{it.name}`" in page and it.signature in page


def test_rustdoc_sections_are_sub_headings_and_summaries_are_first_sentences():
    tool = _tool()
    assert tool._summary("First. Second.\n\nMore.") == "First."
    assert tool._summary("# Safety\nOnly this.") == "Only this."
    assert tool._body("Text.\n\n# Safety\nRules.") == "Text.\n\n#### Safety\nRules."
