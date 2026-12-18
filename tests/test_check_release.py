"""A6: tools/check_release.py (tag, versions in pixi.toml/pyproject.toml/CITATION.cff/.zenodo.json, release notes,
changelog) and tools/build_zenodo.py (.zenodo.json generated from CITATION.cff)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CFF = '''cff-version: 1.2.0
title: "T: a title"
authors:
  - family-names: Mishra
    given-names: Abhinav
    orcid: "https://orcid.org/0009-0005-3179-7408"
license: BSD-3-Clause
version: "1.2.3"
abstract: >
  An abstract
  over two lines.
keywords:
  - one
  - two
'''


def _project(tmp, version="1.2.3", notes="fine", changelog=True):
    (tmp / "pixi.toml").write_text(f'[workspace]\nversion = "{version}"\n')
    (tmp / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
    (tmp / "CITATION.cff").write_text(CFF.replace("1.2.3", version))
    (tmp / "phoskintime").mkdir()
    (tmp / "phoskintime" / "__init__.py").write_text(f'__version__ = "{version}"\n')
    build = _load("build_zenodo")
    (tmp / ".zenodo.json").write_text(json.dumps(build.zenodo_from_cff(tmp / "CITATION.cff"), indent=2))
    (tmp / "release-notes").mkdir()
    (tmp / "release-notes" / f"v{version}.md").write_text(notes)
    (tmp / "CHANGELOG.md").write_text(f"# Changelog\n\n## [{version}] - 2026-12-02\n" if changelog else "# Changelog\n")


def test_a_consistent_project_is_ready(tmp_path):
    _project(tmp_path)
    assert _load("check_release").check(tmp_path, "v1.2.3") == []


def test_zenodo_is_generated_from_the_citation(tmp_path):
    _project(tmp_path)
    z = json.loads((tmp_path / ".zenodo.json").read_text())
    assert z["title"] == "T: a title" and z["version"] == "1.2.3" and z["license"] == "BSD-3-Clause"
    assert z["creators"] == [{"name": "Mishra, Abhinav", "orcid": "0009-0005-3179-7408"}]
    assert z["upload_type"] == "software" and z["description"] == "An abstract over two lines."
    assert z["keywords"] == ["one", "two"]


def test_problems_are_reported(tmp_path):
    _project(tmp_path, notes="a TODO here", changelog=False)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "9.9.9"\n')
    z = json.loads((tmp_path / ".zenodo.json").read_text())
    z["creators"] = [{"name": "Someone, Else"}]
    z["license"] = "MIT"
    z["title"] = "other"
    (tmp_path / ".zenodo.json").write_text(json.dumps(z))
    text = " | ".join(_load("check_release").check(tmp_path, "v1.2.3"))
    for expected in ("pyproject.toml says 9.9.9", "TODO", "CHANGELOG.md has no section", ".zenodo.json creators",
                     ".zenodo.json license", ".zenodo.json title"):
        assert expected in text, (expected, text)
    assert "is not a vX.Y.Z tag" in " ".join(_load("check_release").check(tmp_path, "1.2"))


def test_the_repository_zenodo_matches_its_citation():
    """Metadata only (the version waits for the release step): title, creators, licence and keywords agree."""
    check = _load("check_release")
    assert (ROOT / ".zenodo.json").is_file()
    assert check.zenodo_mismatches(ROOT) == []
    assert json.loads((ROOT / ".zenodo.json").read_text()) == _load("build_zenodo").zenodo_from_cff(ROOT / "CITATION.cff")


def test_a_stale_package_version_blocks_the_tag(tmp_path):
    _project(tmp_path)
    (tmp_path / "phoskintime" / "__init__.py").write_text('__version__ = "1.2.2"\n')
    assert _load("check_release").check(tmp_path, "v1.2.3") == ["phoskintime/__init__.py says 1.2.2, the tag says 1.2.3"]
