"""The A-Z index (docs/Documentation/a_to_z.md) is generated from the code and the documentation by
tools/build_a_to_z.py: it must be current, and every key of the code must have its row -- every `[networkmodel]`
config key, every top-level table of a mechanism file and every key each table accepts, every command of the command
line and every table of the newest bundle contract. A new key in the code fails here until the page is rebuilt
(`pixi run python tools/build_a_to_z.py`)."""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("build_a_to_z", ROOT / "tools" / "build_a_to_z.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # a dataclass needs its module registered
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tool():
    return _tool()


@pytest.fixture(scope="module")
def rows(tool):
    """(term, kind) of every row of the page as it is on disk."""
    out = set()
    for line in tool.PAGE.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) == 4 and cells[0] not in ("term", "---"):
            out.add((cells[0].replace("\\|", "|"), cells[1]))
    return out


def test_the_page_is_current(tool):
    assert tool.PAGE.read_text(encoding="utf-8") == tool.build(), "run: pixi run python tools/build_a_to_z.py"


def test_every_row_has_a_line_and_a_link(tool):
    for e in tool.entries():
        assert e.text.strip(), f"{e.term} ({e.kind}): no description"
        assert e.link and e.where, f"{e.term} ({e.kind}): no link"


def test_every_config_key_is_listed(rows):
    from phoskintime.config_loader import _NETWORKMODEL_TOP_LEVEL_KEYS
    from phoskintime.networkmodel.run.options import OPTIONS

    keys = set(_NETWORKMODEL_TOP_LEVEL_KEYS) | {o.key for o in OPTIONS}
    missing = sorted(k for k in keys if (f"`{k}`", "config key, `[networkmodel]`") not in rows)
    assert not missing, f"config keys missing from the A-Z page: {missing}"


def test_every_mechanism_table_and_key_is_listed(tool, rows):
    from phoskintime.networkmodel.model import mechanism

    tables = tool.mechanism_tables()
    # every top-level key of the loader is a table of the index (a new one needs its entry in mechanism_tables)
    assert {t for t in tables if "." not in t} == set(mechanism._TOP)
    missing = []
    for table, (shown, _, keys) in tables.items():
        kind = "mechanism file, sub-table" if "." in table else "mechanism file, top-level"
        if (f"`{shown}`", kind) not in rows:
            missing.append(shown)
        missing += [f"{shown} {k}" for k in sorted(keys or ()) if (f"`{k}`", f"mechanism file, `{shown}`") not in rows]
    assert not missing, f"mechanism-file keys missing from the A-Z page: {missing}"


def test_the_mechanism_key_sets_are_the_loaders(tool):
    """mechanism_tables reads the loader's own sets: spot-check that they are the objects the loader refuses with."""
    from phoskintime.networkmodel.model import inputs, mechanism, observables, templates

    tables = tool.mechanism_tables()
    assert tables["reactions"][2] is mechanism._REACTION
    assert tables["inputs"][2] is inputs._KEYS
    assert tables["observables"][2] is observables._KEYS
    assert tables["complexes"][2] is templates._COMPLEX


def test_every_command_is_listed(tool, rows):
    commands = [c for c, _ in tool.cli_commands()]
    assert {"run", "mechanism check", "mechanism explain", "bundle create"} <= set(commands)
    missing = [c for c in commands if (f"`phoskintime {c}`", "command") not in rows]
    assert not missing, f"commands missing from the A-Z page: {missing}"


def test_every_bundle_table_is_listed(tool, rows):
    version = tool.contract_version()
    assert (ROOT / "contracts" / "phoskintime" / version).is_dir(), "the newest contract is published"
    missing = [t for t in tool.bundle_tables() if (f"`{t}`", f"bundle table (contract {version})") not in rows]
    assert not missing, f"bundle tables missing from the A-Z page: {missing}"


def test_links_point_at_headings_that_exist(tool):
    """Every link's page exists and its anchor is a heading of that page (as the site's anchors are made)."""
    page_dir = tool.PAGE.parent
    for e in tool.entries():
        target, _, anchor = e.link.partition("#")
        path = (page_dir / target).resolve()
        assert path.is_file(), f"{e.term}: {e.link}"
        if anchor:
            rel = path.relative_to(tool.DOCS).as_posix()
            assert anchor in {s.anchor for s in tool.sections(rel)}, f"{e.term}: {e.link}"


def test_slugs_follow_python_markdown(tool):
    assert tool.slugify("Format `phoskintime-mechanism/2`") == "format-phoskintime-mechanism2"
    assert tool.slugify("`[networkmodel.posterior]` and `[networkmodel.posterior.mcmc]`") == \
        "networkmodelposterior-and-networkmodelposteriormcmc"
    assert tool.slugify("Bundle and result files (v0.7.1)") == "bundle-and-result-files-v071"


def test_the_page_is_in_the_nav_and_on_the_home_page():
    nav = (ROOT / "zensical.toml").read_text(encoding="utf-8")
    assert '"Documentation/a_to_z.md"' in nav
    assert "Documentation/a_to_z.md" in (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
