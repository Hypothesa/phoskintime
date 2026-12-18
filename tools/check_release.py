#!/usr/bin/env python3
"""Check that a release tag can be published: the tag, pixi.toml, pyproject.toml, CITATION.cff, .zenodo.json and the
package's ``__version__`` (phoskintime/__init__.py) name the same version; .zenodo.json agrees with CITATION.cff in
title, creators, licence and keywords; release-notes/<tag>.md
exists without TODO; CHANGELOG.md has a section for the version.

Used by the release workflow (.github/workflows/publish.yml) and before tagging:
    pixi run check-release v0.7.0        # or: python tools/check_release.py --current
"""
import json
import re
import sys
from pathlib import Path

import yaml

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # build_zenodo


def read_versions(root: Path) -> dict:
    """Version recorded in each file (None if missing).

    Args:
        root (Path): The project root.

    Returns:
        dict: File name -> version.
    """
    versions = {}
    pixi = root / "pixi.toml"
    versions["pixi.toml"] = tomllib.loads(pixi.read_text()).get("workspace", {}).get("version") if pixi.exists() else None
    pyproject = root / "pyproject.toml"
    versions["pyproject.toml"] = (tomllib.loads(pyproject.read_text()).get("project", {}).get("version")
                                  if pyproject.exists() else None)
    cff = root / "CITATION.cff"
    m = re.search(r'^version:\s*"?([^"\n]+?)"?\s*$', cff.read_text(), re.M) if cff.exists() else None
    versions["CITATION.cff"] = m.group(1) if m else None
    zen = root / ".zenodo.json"
    versions[".zenodo.json"] = json.loads(zen.read_text()).get("version") if zen.exists() else None
    # phoskintime.__version__: what `import phoskintime` reports (v0.7.1 was nearly tagged with 0.7.0 here)
    init = root / "phoskintime" / "__init__.py"
    m = re.search(r"^__version__\s*=\s*[\"']([^\"']+)[\"']", init.read_text(), re.M) if init.exists() else None
    versions["phoskintime/__init__.py"] = m.group(1) if m else None
    return versions


def zenodo_mismatches(root: Path) -> list:
    """Where .zenodo.json disagrees with CITATION.cff (title, creators, licence, keywords; the version is checked
    against the tag).

    Args:
        root (Path): The project root.

    Returns:
        list: The disagreements, as messages.
    """
    from build_zenodo import zenodo_from_cff

    cff, zen = root / "CITATION.cff", root / ".zenodo.json"
    if not cff.exists() or not zen.exists():
        return []
    want, have = zenodo_from_cff(cff), json.loads(zen.read_text())
    return [f".zenodo.json {key} {have.get(key)!r} differs from CITATION.cff {want[key]!r}"
            for key in ("title", "creators", "license", "keywords") if have.get(key) != want[key]]


def check(root: Path, tag: str) -> list:
    """Problems that block publishing ``tag`` (empty list: ready).

    Args:
        root (Path): The project root.
        tag (str): The release tag, ``vX.Y.Z``.

    Returns:
        list: The problems, as messages.
    """
    problems = []
    if not re.fullmatch(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?", tag):
        problems.append(f'"{tag}" is not a vX.Y.Z tag')
    version = tag[1:] if tag.startswith("v") else tag
    for name, found in read_versions(root).items():
        if found != version:
            problems.append(f"{name} says {found}, the tag says {version}")
    problems += zenodo_mismatches(root)
    notes = root / "release-notes" / f"{tag}.md"
    if not notes.exists():
        problems.append(f"release-notes/{tag}.md is missing")
    elif re.search(r"\bTODO\b", notes.read_text()):
        problems.append(f"release-notes/{tag}.md still has TODO")
    changelog = root / "CHANGELOG.md"
    if not changelog.exists() or not re.search(rf"^## \[?{re.escape(version)}\]? ", changelog.read_text(), re.M):
        problems.append(f"CHANGELOG.md has no section for {version} (git cliff -o CHANGELOG.md --tag {tag})")
    return problems


def main(argv: list) -> int:
    """Command line: ``check_release.py <tag>`` or ``--current`` (the tag of pixi.toml's version)."""
    if len(argv) != 1:
        print(__doc__)
        return 2
    tag = f"v{read_versions(ROOT)['pixi.toml']}" if argv[0] == "--current" else argv[0]
    problems = check(ROOT, tag)
    if problems:
        print(f"release {tag} is not ready:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        return 1
    print(f"release {tag}: versions, Zenodo metadata, changelog and release notes agree")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
