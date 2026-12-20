"""The tutorials overview's tables (notebooks/tutorials.toml, rendered by tools/tutorial_tables.py): every notebook has a
row, every feature of the no-hardcoding run has a row, and each row's tutorial section, example file and docs section
exist."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

nbformat = pytest.importorskip("nbformat")
import tutorial_tables as T  # noqa: E402
from build_a_to_z import sections, slugify  # noqa: E402

META = T.load()
NOTEBOOKS = sorted(p.stem for p in (ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))


def _headings(stem: str) -> list[str]:
    return T.headings(nbformat.read(ROOT / "notebooks" / f"{stem}.ipynb", as_version=4))


def _phase_sections() -> list[str]:
    """The "no-hardcoding run, phase N" sections of the CHANGELOG's v0.7.2 section (the run's release)."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    unreleased = text.split("## [0.7.2]", 1)[1].split("\n## [", 1)[0]
    return [s for s in re.split(r"\n(?=### )", unreleased) if "no-hardcoding run, phase" in s.splitlines()[0]]


def _changelog_features() -> list[str]:
    """The features of the run: the bold starts of the bullets in its sections (not the deprecation)."""
    return [m.group(1) for section in _phase_sections() for m in re.finditer(r"^- \*\*(.+?)\*\*", section, re.M)
            if not m.group(1).startswith("Deprecated")]


def _bullets() -> list[str]:
    """Every bullet of the run's sections, without its bold markers."""
    return [m.group(1).replace("**", "") for section in _phase_sections()
            for m in re.finditer(r"^- (.+)$", section, re.M)]


def test_every_notebook_has_one_row_in_order():
    assert [t["notebook"] for t in META["tutorial"]] == NOTEBOOKS


@pytest.mark.parametrize("row", META["tutorial"], ids=lambda r: r["notebook"])
def test_a_tutorial_row_is_complete(row):
    for key in ("learn", "prerequisites", "uses"):
        assert str(row[key]).strip(), (row["notebook"], key)
    assert isinstance(row["synthetic_only"], bool)


def test_every_feature_of_the_run_has_a_tutorial_row():
    features = _changelog_features()
    assert len(features) >= 20  # the sections were found
    rows = [f["changelog"] for f in META["feature"]]
    missing = [f for f in features if f not in rows]
    assert not missing, f"features of the no-hardcoding run without a tutorial row: {missing}"
    stale = [r for r in rows if not any(b.startswith(r) for b in _bullets())]  # a row may add a plain bullet
    assert not stale, f"rows that name no CHANGELOG feature: {stale}"


@pytest.mark.parametrize("row", META["feature"], ids=lambda r: r["changelog"][:40])
def test_a_feature_row_points_at_what_exists(row):
    assert row["notebook"] in NOTEBOOKS
    assert row["section"] in _headings(row["notebook"]), (row["notebook"], row["section"])
    example = row["example"]
    assert example == "synthetic example" or (ROOT / "models" / "examples" / example).is_file(), example
    if example.endswith(".toml"):
        source = "".join(c.source for c in nbformat.read(ROOT / "notebooks" / f"{row['notebook']}.ipynb",
                                                         as_version=4).cells if c.cell_type == "code")
        assert example in source or f'"{Path(example).stem}"' in source, (row["notebook"], example)
    page, _, anchor = row["docs"].partition("#")
    assert (ROOT / "docs" / page).is_file(), page
    assert anchor in {s.anchor for s in sections(page)}, row["docs"]


def test_the_rendered_tables_link_each_section():
    titles = {stem: stem for stem in NOTEBOOKS}
    text = "\n".join(T.render(titles, set(NOTEBOOKS)))
    for row in META["feature"]:
        assert f"({row['notebook']}.md#{slugify(row['section'])})" in text
    assert text.count("\n| ") == len(META["tutorial"]) + len(META["feature"]) + 2  # two header rows


def test_tutorial_links_to_the_docs_resolve():
    """Every ../<page>.md#anchor link of the tutorial notebooks names a page and a heading that exist."""
    bad = []
    for stem in NOTEBOOKS:
        nb = nbformat.read(ROOT / "notebooks" / f"{stem}.ipynb", as_version=4)
        for cell in nb.cells:
            if cell.cell_type != "markdown":
                continue
            for page, anchor in re.findall(r"\]\(\.\./([^)#\s]+\.md)(?:#([^)\s]+))?\)", cell.source):
                if not (ROOT / "docs" / page).is_file():
                    bad.append((stem, page))
                elif anchor and anchor not in {s.anchor for s in sections(page)}:
                    bad.append((stem, f"{page}#{anchor}"))
    assert not bad, bad


def test_the_overview_links_open_each_tutorial_in_a_new_tab():
    text = "\n".join(T.render({stem: stem for stem in NOTEBOOKS}, set(NOTEBOOKS)))
    links = re.findall(r"\]\((\d\d_[^)]+\.md(?:#[^)]*)?)\)(\{[^}]*\})?", text)
    assert len(links) == len(META["tutorial"]) + len(META["feature"])
    assert all(attrs == T.NEW_TAB for _, attrs in links), links
    assert 'target="_blank"' in T.NEW_TAB and 'rel="noopener"' in T.NEW_TAB


def test_tutorial_pages_hide_the_navigation_and_the_table_of_contents():
    import tomllib

    import build_tutorials as B

    front = B.FRONT_MATTER
    assert front.startswith("---\n") and "hide:\n  - navigation\n  - toc\n" in front
    source = (ROOT / "tools" / "build_tutorials.py").read_text(encoding="utf-8")
    assert 'write_text(FRONT_MATTER + ' in source  # the tutorial pages, not index.md
    assert '(OUT / "index.md").write_text("\\n".join(index)' in source
    site = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))["project"]
    assert "navigation.tabs" not in site["theme"].get("features", [])  # no site-wide top-level tabs
    assert "js/tutorial-links.js" in site["extra_javascript"]
    assert (ROOT / "docs" / "js" / "tutorial-links.js").is_file()


def test_no_table_widens_the_page():
    css = (ROOT / "docs" / "styles" / "overrides.css").read_text(encoding="utf-8")
    rule = re.search(r"\.md-typeset table:not\(\[class\]\)\s*\{([^}]*)\}", css)
    assert rule, "the table fallback rule is missing from docs/styles/overrides.css"
    body = " ".join(rule.group(1).split())
    for decl in ("display: block;", "max-width: 100%;", "overflow-x: auto;"):
        assert decl in body
