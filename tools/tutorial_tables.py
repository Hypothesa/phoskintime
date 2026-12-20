#!/usr/bin/env python3
"""The two tables of the tutorials overview (``docs/tutorials/index.md``), from ``notebooks/tutorials.toml``.

``tools/build_tutorials.py`` calls ``render``. The first table lists every tutorial (number, title, what you learn,
prerequisites, the example files and features it uses, whether the synthetic example is all it needs); the second maps
every feature of the no-hardcoding run (CHANGELOG ``[Unreleased]``) to the tutorial section that teaches it, its
example file and its docs section. ``tests/test_tutorial_tables.py`` checks the file against the notebooks, the
CHANGELOG, ``models/examples/`` and the docs. Both tables are written by the one table helper,
``phoskintime.common.utils.display.markdown_table``; every link to a tutorial opens it in a new browser tab.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "notebooks" / "tutorials.toml"
EXAMPLES_URL = "https://github.com/bibymaths/phoskintime/blob/develop/models/examples"


def slugify(text: str) -> str:
    """The heading anchor of the docs (Python-Markdown's toc slug, as ``tools/build_a_to_z.py``)."""
    from build_a_to_z import slugify as slug

    return slug(text)


def load(path: Path = META) -> dict:
    """``{"tutorial": [...], "feature": [...]}`` of the metadata file."""
    with open(path, "rb") as fh:
        meta = tomllib.load(fh)
    return {"tutorial": meta.get("tutorial", []), "feature": meta.get("feature", [])}


def headings(nb) -> list[str]:
    """The markdown headings (``##`` and below) of a notebook, in order."""
    out = []
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            out += [m.group(1).strip() for m in re.finditer(r"^#{2,6}\s+(.+?)\s*$", cell.source, re.M)]
    return out


def docs_label(page: str, anchor: str) -> str:
    """"<page title>: <heading>" of a docs page (under ``docs/``) and a heading anchor; KeyError for a missing one."""
    from build_a_to_z import sections

    secs = sections(page)
    plain = lambda t: re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)  # a heading's links as their text
    title = next((plain(s.title) for s in secs if s.level == 1 and s.anchor), page)
    if not anchor:
        return title
    heading = {s.anchor: plain(s.title) for s in secs}[anchor]
    return f"{title}: {heading}"


#: a link to a tutorial page opens it in a new browser tab (attr_list; docs/js/tutorial-links.js does the same for
#: the site navigation and the other pages)
NEW_TAB = '{target="_blank" rel="noopener"}'


def _example(name: str) -> str:
    if name.endswith(".toml"):
        return f"[`{name}`]({EXAMPLES_URL}/{name})"
    return name


def render(titles: dict[str, str], rendered: set[str], meta: dict | None = None) -> list[str]:
    """The markdown lines of both tables.

    Args:
        titles: ``{notebook stem: title}`` of every tutorial notebook.
        rendered: The stems with a page in ``docs/tutorials/`` (a link only to those).
        meta: The metadata (default: ``load()``).
    """
    from phoskintime.common.utils.display import markdown_table

    meta = meta or load()

    def page(stem: str, text: str, anchor: str = "") -> str:
        if stem not in rendered:
            return text
        return f"[{text}]({stem}.md{'#' + anchor if anchor else ''}){NEW_TAB}"

    tutorials = [{"#": t["notebook"][:2],
                  "tutorial": page(t["notebook"], re.sub(r"^\d+\.\s*", "", titles.get(t["notebook"], t["notebook"]))),
                  "what you learn": t["learn"], "prerequisites": t["prerequisites"],
                  "example files and features used": t["uses"],
                  "synthetic example only": "yes" if t["synthetic_only"] else "no"} for t in meta["tutorial"]]
    features = []
    for f in meta["feature"]:
        stem = f["notebook"]
        doc, _, anchor = f["docs"].partition("#")
        features.append({"feature": f["feature"],
                         "tutorial section": page(stem, f"{stem[:2]}: {f['section']}", slugify(f["section"])),
                         "example file": _example(f["example"]),
                         "docs": f"[{docs_label(doc, anchor)}](../{doc}{'#' + anchor if anchor else ''})"})
    return (["## All tutorials", "", markdown_table(tutorials, max_rows=None),
             "", "## New features and where they are taught", "",
             "Every feature of the no-hardcoding run (the [Changelog](../repository/changelog.md), "
             "`[Unreleased]`), with the tutorial section that teaches it, its example file and its reference "
             "section.", "", markdown_table(features, max_rows=None)])
