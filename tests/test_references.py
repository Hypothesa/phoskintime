"""The references the code cites are the verified set of ``docs/references.toml``, and its docs page is written from it.

- Every DOI in a docstring, comment or string of ``phoskintime/`` (the credits table included) has an entry in
  ``docs/references.toml``, and every entry is cited somewhere: the file is the verified set, nothing more.
- Every entry has its title, first author, year, venue and how it was verified; the author–year citations without a
  DOI are listed as ``[[unverified]]``, with the reason.
- ``docs/Documentation/references.md`` is ``render()`` of the file: ``python tests/test_references.py --write``
  writes it after a change.
"""
from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "references.toml"
PAGE = ROOT / "docs" / "Documentation" / "references.md"
#: a DOI as the code writes it (balanced parentheses included: 10.1016/S0378-4754(00)00270-6)
DOI = re.compile(r"10\.\d{4,9}/(?:[^\s\"'<>`,;\[\]()]|\([^\s()]*\))+")
VERIFIED = {"openalex", "openalex+crossref", "openalex+datacite"}


def cited_dois(root: Path = ROOT / "phoskintime") -> dict[str, list[str]]:
    """DOI -> the places (``file:line``) of the package that cite it: docstrings, other strings and comments."""
    found: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        texts = [(n.lineno, n.value) for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        texts += [(t.start[0], t.string) for t in tokenize.generate_tokens(io.StringIO(src).readline)
                  if t.type == tokenize.COMMENT]
        for line, text in texts:
            for m in DOI.finditer(text):
                found.setdefault(m.group(0).rstrip("."), []).append(f"{path.relative_to(ROOT)}:{line}")
    return found


def load() -> dict:
    with DATA.open("rb") as fh:
        return tomllib.load(fh)


def _cell(text) -> str:
    return str(text).replace("|", "\\|")


def render(data: dict) -> str:
    """The docs page of the references (``docs/Documentation/references.md``)."""
    refs = data["reference"]
    papers = [r for r in refs if r["verified"] != "openalex+datacite"]
    software = [r for r in refs if r["verified"] == "openalex+datacite"]
    lines = [
        "# References in the code",
        "",
        "<!-- Written from docs/references.toml by `python tests/test_references.py --write`; do not edit by hand. -->",
        "",
        "Every work the docstrings, comments and credits of PhosKinTime cite with a DOI, resolved by that DOI and",
        "checked against the citation (title, authors, year, venue; volume, issue and pages where the code gives",
        "them). The data are in `docs/references.toml`; `tests/test_references.py` fails when the code cites a DOI",
        "that is not there. Checked on 2026-12-20.",
        "",
        "How each entry was verified:",
        "",
        "- **openalex**: the DOI resolves in [OpenAlex](https://openalex.org) to a work whose metadata agree with the",
        "  citation.",
        "- **openalex+crossref**: as openalex, except for one field that OpenAlex gives otherwise (the year of the",
        "  online version, a page); Crossref settles it (see the list below).",
        "- **openalex+datacite**: a Zenodo software release. OpenAlex holds the software as one record for all its",
        "  versions; [DataCite](https://datacite.org) gives this DOI's version, year and creators.",
        "",
        "For what to cite when you publish a run, see [Cite](cite.md).",
        "",
        f"## Publications ({len(papers)})",
        "",
        "| key | cited as | title | first author | year | venue | DOI | verified |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in papers:
        venue = r["venue"] + (f", {r['issue']}" if r.get("issue") else "")
        lines.append(f"| `{r['key']}` | {_cell(r['cited_as'])} | {_cell(r['title'])} | {_cell(r['first_author'])} "
                     f"| {r['year']} | {_cell(venue)} | [{r['doi']}](https://doi.org/{r['doi']}) "
                     f"| {r['verified']} ([{r['openalex']}](https://openalex.org/{r['openalex']})) |")
    lines += ["", f"## Software releases ({len(software)})", "",
              "| key | cited as | title | first author | year | version | DOI | OpenAlex record |",
              "|---|---|---|---|---|---|---|---|"]
    for r in software:
        lines.append(f"| `{r['key']}` | {_cell(r['cited_as'])} | {_cell(r['title'])} | {_cell(r['first_author'])} "
                     f"| {r['year']} | {_cell(r['version'])} | [{r['doi']}](https://doi.org/{r['doi']}) "
                     f"| [{r['openalex']}](https://openalex.org/{r['openalex']}) |")
    notes = [r for r in refs if r.get("note") and r["verified"] == "openalex+crossref"]
    lines += ["", "## Where OpenAlex differs from the citation", "",
              "Each was resolved by its DOI and kept as cited; the other source named settles it.", ""]
    lines += [f"- `{r['key']}`: {r['note']}." for r in notes]
    lines += ["", f"## Not verified ({len(data['unverified'])})", "",
              "Citations in the code that could not be verified by a DOI, and why.", "",
              "| key | cited as | where | reason |", "|---|---|---|---|"]
    for u in data["unverified"]:
        lines.append(f"| `{u['key']}` | {_cell(u['cited_as'])} | {_cell(u['where'])} | {_cell(u['reason'])} |")
    return "\n".join(lines) + "\n"


def test_every_doi_the_code_cites_is_verified():
    known = {r["doi"] for r in load()["reference"]}
    cited = cited_dois()
    missing = {d: places for d, places in cited.items() if d not in known}
    assert not missing, f"DOIs cited in phoskintime/ but not in docs/references.toml: {missing}"
    assert known - set(cited) == set(), "entries of docs/references.toml that the code no longer cites"


def test_every_entry_is_complete():
    data = load()
    assert data["format"] == "phoskintime-references/1"
    keys = [r["key"] for r in data["reference"]] + [u["key"] for u in data["unverified"]]
    assert len(keys) == len(set(keys))
    for r in data["reference"]:
        assert r["verified"] in VERIFIED, r["key"]
        assert all(str(r.get(k, "")).strip() for k in ("doi", "title", "first_author", "venue", "cited_as",
                                                     "openalex")), r["key"]
        assert 1800 < r["year"] <= 2026 and re.fullmatch(r"W\d+", r["openalex"]), r["key"]
        assert (r["verified"] == "openalex") == ("note" not in r) or r["verified"] == "openalex+datacite", r["key"]
        if r["verified"] == "openalex+datacite":
            assert r["doi"].startswith("10.5281/zenodo.") and r["version"], r["key"]
    for u in data["unverified"]:
        assert len(u["reason"]) > 40 and u["where"], u["key"]


def test_the_page_is_written_from_the_file():
    assert PAGE.read_text(encoding="utf-8") == render(load()), "run: python tests/test_references.py --write"


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        PAGE.write_text(render(load()), encoding="utf-8")
        print(f"wrote {PAGE}")
    else:
        for doi, places in sorted(cited_dois().items()):
            print(doi, len(places), places[0])
