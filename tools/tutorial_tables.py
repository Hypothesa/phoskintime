#!/usr/bin/env python3
"""The two tables of the tutorials overview (``docs/tutorials/index.md``), from ``notebooks/tutorials.toml``.

``tools/build_tutorials.py`` calls ``render``. The first table lists every tutorial (number, title, what you learn,
prerequisites, the example files and features it uses, whether the synthetic example is all it needs); the second maps
every feature of the no-hardcoding run (CHANGELOG ``[Unreleased]``) to the tutorial section that teaches it, its
example file and its docs section. ``tests/test_tutorial_tables.py`` checks the file against the notebooks, the
CHANGELOG, ``models/examples/`` and the docs.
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


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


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
    meta = meta or load()

    def page(stem: str, text: str, anchor: str = "") -> str:
        return f"[{_cell(text)}]({stem}.md{'#' + anchor if anchor else ''})" if stem in rendered else _cell(text)

    lines = ["## All tutorials", "",
             "| # | tutorial | what you learn | prerequisites | example files and features used | synthetic example only |",
             "|---|---|---|---|---|---|"]
    for t in meta["tutorial"]:
        stem = t["notebook"]
        title = re.sub(r"^\d+\.\s*", "", titles.get(stem, stem))
        lines.append(f"| {stem[:2]} | {page(stem, title)} | {_cell(t['learn'])} | {_cell(t['prerequisites'])} | "
                     f"{_cell(t['uses'])} | {'yes' if t['synthetic_only'] else 'no'} |")
    lines += ["", "## New features and where they are taught", "",
              "Every feature of the no-hardcoding run (the [Changelog](../repository/changelog.md), "
              "`[Unreleased]`), with the tutorial section that teaches it, its example file and its reference "
              "section.", "",
              "| feature | tutorial section | example file | docs |", "|---|---|---|---|"]
    for f in meta["feature"]:
        stem = f["notebook"]
        section = page(stem, f"{stem[:2]}: {f['section']}", slugify(f["section"]))
        doc, _, anchor = f["docs"].partition("#")
        label = docs_label(doc, anchor)
        lines.append(f"| {_cell(f['feature'])} | {section} | {_example(f['example'])} | "
                     f"[{label}](../{doc}{'#' + anchor if anchor else ''}) |")
    return lines
