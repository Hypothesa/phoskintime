"""The A-Z index (docs/Documentation/a_to_z.md) is generated from the code and the documentation by
tools/build_a_to_z.py: it must be current, and every key of the code must have its row -- every `[networkmodel]`
config key, every top-level table of a mechanism file and every key each table accepts, every command of the command
line and every table of the newest bundle contract. A new key in the code fails here until the page is rebuilt
(`pixi run python tools/build_a_to_z.py`).

Every entry but a concept has an example, and every example is tested: a config key's line is its default and the
config loader reads it; a mechanism-file key's line is in the model file or the docs fragment it comes from, which loads
(`phoskintime mechanism check`); a command parses against the command line and its `--help` runs (and names the
example's options); a bundle table is read with `api.read_bundle` from a synthetic bundle."""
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
        if len(cells) == 5 and cells[0] not in ("term", "---"):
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



# --- the examples -------------------------------------------------------------------------------------------------

import shlex  # noqa: E402
import subprocess  # noqa: E402
import tomllib  # noqa: E402


def _by_test(tool, test):
    return [e for e in tool.entries() if e.example is not None and e.example.test == test]


def test_every_entry_but_a_concept_has_an_example(tool):
    for e in tool.entries():
        assert (e.example is None) == (e.kind == "concept"), f"{e.term} ({e.kind})"
        if e.example is not None:
            assert e.example.text.strip()


def test_the_examples_are_on_the_page(tool):
    page = tool.PAGE.read_text(encoding="utf-8")
    for e in tool.entries():
        if e.example is not None:
            assert tool.example_cell(e.example) in page, e.term


def test_a_config_example_is_the_default_and_the_config_loader_reads_it(tool):
    from phoskintime.config_loader import _NETWORKMODEL_TOP_LEVEL_KEYS
    from phoskintime.networkmodel.run.options import BY_KEY, coerce

    D = tool._examples_tools()
    entries = _by_test(tool, "config")
    assert {e.key for e in entries} == set(_NETWORKMODEL_TOP_LEVEL_KEYS)
    shipped = tomllib.loads((ROOT / "configs" / "config.toml").read_text(encoding="utf-8"))["networkmodel"]
    for e in entries:
        (key, value), = tomllib.loads(e.example.text).items()
        assert key == e.key
        if key in shipped:
            assert value == shipped[key], key  # the shipped default
        elif key in BY_KEY:
            assert coerce(BY_KEY[key], value) == coerce(BY_KEY[key], BY_KEY[key].default), key
        D.load_config_fragment("[networkmodel]\n" + e.example.text)  # the config loader reads the line


def _parsed_in(table: str, key, text: str, doc: dict, D) -> bool:
    """The example's TOML is in the document: its key's value (a key) or its entry (a table) is one of the doc's."""
    shown = tomllib.loads(text)
    if table == "format":
        return shown == {"format": doc.get("format")}
    if key is not None:
        (k, v), = shown.items()
        return k == key and any(e.get(key) == v for e in D.entries(doc, table))
    if table.startswith("ptm."):
        (name, entry), = shown["ptm"].items()
        entry = {k: v for k, v in entry.items()}
    elif "." in table:
        top, sub = table.split(".")
        # [[bounds]] select = {...} shows an array entry; [[observables.states]] shows the nested array alone
        entry = shown[top][0][sub] if isinstance(shown[top], list) else shown[top][sub][0]
    else:
        entry = shown[table][0] if isinstance(shown[table], list) else shown[table]
    return any(all(e.get(k) == v for k, v in entry.items()) for e in D.entries(doc, table))


def test_a_mechanism_example_comes_from_a_file_or_fragment_that_loads(tool):
    D = tool._examples_tools()
    entries = _by_test(tool, "mechanism")
    assert len(entries) == sum(1 + len(keys or ()) for _, _, keys in tool.mechanism_tables().values())
    sources = {}
    for e in entries:
        ex = e.example
        table = next(t for t, (shown, _, _) in tool.mechanism_tables().items()
                     if e.kind.endswith(f"`{shown}`") or e.term == f"`{shown}`")
        key = None if e.term.strip("`") == tool.mechanism_tables()[table][0] else e.key
        if ex.fragment:
            doc = tomllib.loads(ex.fragment)
        else:
            assert ex.source.startswith("models/"), ex.source
            doc = tomllib.loads((ROOT / ex.source).read_text(encoding="utf-8"))
        assert _parsed_in(table, key, ex.text, doc, D), (e.term, e.kind, ex.text, ex.source)
        sources[(ex.source, ex.fragment, ex.files)] = ex
    for (source, fragment, files), ex in sources.items():
        if fragment:
            base, errors = D.check_fragment(fragment, files=dict(files))
            assert base is not None, (source, errors)
        else:
            assert D.check_file(ROOT / source) == [], source


def test_every_extra_mechanism_example_is_used(tool):
    used = {e.example.fragment for e in _by_test(tool, "mechanism")}
    unused = [text.splitlines()[0] for text, _ in tool.EXTRA_MECHANISM_EXAMPLES if text not in used]
    assert not unused, f"EXTRA_MECHANISM_EXAMPLES no entry uses: {unused}"


_PASS_THROUGH = {"run", "analyze", "simulate", "export"}


def _command(tool, words):
    import typer.main

    from phoskintime.config.cli import app

    cmd, path = typer.main.get_command(app), []
    for w in words:
        if not hasattr(cmd, "commands") or w not in cmd.commands:
            break
        cmd, path = cmd.commands[w], path + [w]
    return cmd, path


#: SGR codes (colour, bold): typer forces rich's terminal mode on GitHub Actions (GITHUB_ACTIONS), so a --help there is
#: coloured and an option such as --workspace is split by codes; the checks read the plain text.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def test_a_command_example_parses_and_its_help_runs(tool, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from phoskintime.config.cli import app

    entries = _by_test(tool, "command")
    assert {e.key for e in entries} == {c for c, _ in tool.cli_commands()}
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    for e in entries:
        words = shlex.split(e.example.text)
        assert words[0] == "phoskintime", e.example.text
        cmd, path = _command(tool, words[1:])
        assert " ".join(path) == e.key, (e.key, e.example.text)
        args = words[1 + len(path):]
        options = [a.split("=")[0] for a in args if a.startswith("--") and a != "--help"]
        if path[0] in _PASS_THROUGH:
            sub = [a for a in args if not a.startswith("-")][:1]  # analyze ensemble, export petab, simulate run
            help_args = path + (sub if path[0] != "run" else []) + ["--help"]
            done = subprocess.run([sys.executable, "-m", "phoskintime.config.cli", *help_args], cwd=ROOT,
                                  capture_output=True, text=True, timeout=300)
            assert done.returncode == 0, (help_args, done.stderr[-2000:])
            text = _ANSI.sub("", done.stdout)
        else:
            res = runner.invoke(app, path + ["--help"])
            assert res.exit_code == 0, (path, res.output)
            text = _ANSI.sub("", res.output)
            if "--help" not in args:  # parse the example (no command runs): every path it names exists here
                for a in args:
                    if a.startswith("-") or a.isdigit():
                        continue
                    target = tmp_path / a
                    if "." in Path(a).name:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.touch()
                    else:
                        target.mkdir(parents=True, exist_ok=True)
                cmd.make_context(" ".join(["phoskintime", *path]), list(args))
        for opt in options:
            assert opt in text, f"{e.example.text}: {opt} is not an option of {' '.join(path)}"
    # the pass-through commands' own parsers take the examples' options
    from phoskintime.config_loader import load_config_toml
    from phoskintime.networkmodel.run.example import write_example_project
    from phoskintime.networkmodel.run.runner import _config_defaults, build_parser
    from phoskintime.networkmodel.sim.__main__ import _parser

    examples = {e.key: shlex.split(e.example.text) for e in entries}
    conf = write_example_project(tmp_path / "project")
    build_parser(_config_defaults(load_config_toml(conf), conf, conf)).parse_args(examples["run"][2:])
    _parser().parse_args(examples["simulate"][2:])


def test_a_bundle_example_reads_the_table(tool, tmp_path):
    from phoskintime.common.bundle.synthetic import write_synthetic_run
    from phoskintime.networkmodel.run import api

    bundle = api.make_bundle(write_synthetic_run(tmp_path / "run"), tmp_path / "run.pkt.zip", zip=True)
    manifest = api.read_bundle(bundle)["manifest"]
    missing = {m["artifact"] for m in manifest.get("missing", [])}
    produced = {f.get("table") for f in manifest["files"] if f.get("kind") == "table"}
    entries = _by_test(tool, "bundle")
    assert {e.key for e in entries} == set(tool.bundle_tables())
    read = 0
    for e in entries:
        assert tool.bundle_columns(e.key), e.key
        code = e.example.text.replace('"run.pkt.zip"', repr(str(bundle)))
        if e.key in produced:
            df = eval(code, {"api": api})  # noqa: S307 - the page's own example
            assert list(df.columns) == tool.bundle_columns(e.key) and len(df) > 0, e.key
            read += 1
        else:  # not in a synthetic run: declared missing by the bundle, or a table of generated forms only
            assert e.key in missing or e.key == "forms", e.key
    assert read >= 10


def test_building_twice_puts_tools_on_the_path_once(tool):
    """tools/ goes on sys.path once however often the page is built: thousands of copies broke the next
    multiprocessing forkserver of the process (test_dirichlet_weights after this file: BrokenPipeError)."""
    tool.entries()
    before = sys.path.count(str(tool.ROOT / "tools"))
    tool.entries()
    tool.entries()
    assert sys.path.count(str(tool.ROOT / "tools")) == before
