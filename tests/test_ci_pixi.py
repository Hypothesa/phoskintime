"""Every workflow installs the same pinned pixi, the one docs/Learn/install.md shows: an unpinned "latest" read the
manifest and the lock with a newer pixi than the one they are written for (deprecation warnings in the docs deploy)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _versions() -> dict:
    out = {}
    for f in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        found = re.findall(r"^\s*pixi-version:\s*(\S+)", f.read_text(encoding="utf-8"), flags=re.M)
        if found:
            out[f.name] = found
    return out


def test_every_workflow_pins_one_pixi_version():
    versions = _versions()
    assert versions, "no workflow sets pixi-version"
    flat = {v for vs in versions.values() for v in vs}
    assert len(flat) == 1 and re.fullmatch(r"v\d+\.\d+\.\d+", next(iter(flat))), versions


def test_the_install_page_shows_that_version():
    (version,) = {v for vs in _versions().values() for v in vs}
    assert f"pixi {version.lstrip('v')}" in (ROOT / "docs" / "Learn" / "install.md").read_text(encoding="utf-8")
