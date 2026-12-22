"""The code examples of the documentation pages, checked against the code (the A–Z page's own examples are tested by
``tests/test_a_to_z.py``; the Python library page's by ``tests/test_api_examples.py``; the tutorials are executed by
the notebook tests).

- every TOML example is read by the loader of its file: a mechanism-file fragment by ``phoskintime mechanism check``
  (merged into a model file, ``tools/docs_examples.py``), a config fragment by the config loader, a priors fragment
  by the priors loader, a design file by the design reader;
- every JSON example parses (an excerpt of a larger file is read inside braces);
- every ``phoskintime ...`` line of a shell example names a command of the command line, and every option it gives is
  in that command's help; every ``pixi run <task>`` names a task of pixi.toml; ``pixi run python <file>`` names a
  file the page writes; ``python -m <module>`` names a module;
- every Python example is valid Python (the pseudo-code of the pruning page excepted), and every ``phoskintime``
  name it imports, and every attribute it reads of an imported ``phoskintime`` module, exists.

Examples that are not run here, and why: ``UNTESTED``.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import re
import shlex
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import docs_examples as D  # noqa: E402

PAGES = sorted(p.relative_to(D.DOCS).as_posix() for p in D.DOCS.rglob("*.md") if "tutorials" not in p.parts)
#: the API agent's page, tested by tests/test_api_examples.py
OWN_TESTS = {"Documentation/library.md"}

#: what a TOML example that is part of a larger file needs around it: (page, its first line) -> the text before it
TOML_CONTEXT = {
    ("Learn/your_data.md", 'kinopt = ""'): "[networkmodel]\n",
    # the new rate of the distributive model's dephosphorylation (the page's step 2)
    ("Learn/build_model.md", 'rate = "{E} * {X} / (1 + {X})"'): '[[reactions]]\nkind = "dephosphorylation"\n'
                                                                  'per = "site"\n',
}

#: (page, its first line) -> why the example is not run
UNTESTED = {
    ("Documentation/pruning/README.md", "alpha = max(alpha)"): "pseudo-code of the grouping, not Python",
}

#: the kinds of examples not run at all, and why (reported by test_the_untested_examples_are_listed)
NOT_RUN = {
    "python": "valid Python whose imports exist, but not executed: each reads a run folder, a bundle, an export or "
              "an experiment the page made before (my-project/results, model.xml, petab_export/, ...)",
    "rust": "the cpdust crate's examples, compiled by cargo test in rust/cpdust (not by pytest)",
    "mermaid": "diagrams",
    "csv": "data excerpts; the columns are those the readers' tests check",
    "text": "output excerpts and file layouts",
}


def _blocks(*langs):
    return [b for page in PAGES if page not in OWN_TESTS for b in D.code_blocks(page) if b.lang in langs]


def _first(b) -> str:
    return next((x.strip() for x in b.text.splitlines() if x.strip()), "")


def _id(b) -> str:
    return f"{b.page}:{b.line}"


# --- TOML ---------------------------------------------------------------------------------------------------------


def _kind(doc: dict) -> str:
    from phoskintime.networkmodel.model.mechanism import _TOP

    if str(doc.get("format", "")).startswith("phoskintime-design"):
        return "design"
    if set(doc) & {"networkmodel", "paths", "provenance"}:
        return "config"
    if set(doc) & {"global", "group", "entity", "laplacian", "initialization"}:
        return "priors"
    if set(doc) <= set(_TOP):
        return "mechanism"
    return "unknown"


@pytest.mark.parametrize("block", _blocks("toml"), ids=_id)
def test_a_toml_example_is_read_by_its_loader(block, tmp_path):
    text = TOML_CONTEXT.get((block.page, _first(block)), "") + block.text
    doc = tomllib.loads(text)
    kind = _kind(doc)
    if kind == "mechanism":
        base, errors = D.check_fragment(text)
        assert base is not None, errors[:4]
    elif kind == "config":
        D.load_config_fragment(text)
    elif kind == "priors":
        D.load_priors_fragment(text)
    elif kind == "design":
        from phoskintime.networkmodel.uncertainty.design_file import read

        # the tables the file names, with one row each, as the page describes them
        (tmp_path / "observables.tsv").write_text(
            "observableId\tobservableTransformation\tnoiseFormula\nobs_mrna_A\tlog\t"
            "noiseParameter1_obs_mrna_A + noiseParameter2_obs_mrna_A * abs(obs_mrna_A)\n", encoding="utf-8")
        (tmp_path / "measurements.tsv").write_text(
            "observableId\tsimulationConditionId\ttime\tnoiseParameters\nobs_mrna_A\tc1\t30\t0.1;0.05\n",
            encoding="utf-8")
        (tmp_path / "conditions.tsv").write_text("conditionId\nc1\n", encoding="utf-8")
        (tmp_path / "design.toml").write_text(text, encoding="utf-8")
        design = read(tmp_path / "design.toml")
        assert design.rows and design.interest == doc.get("interest", [])
    else:
        pytest.fail(f"a TOML example of no known file: {sorted(doc)}; add its loader here")


# --- JSON ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("block", _blocks("json"), ids=_id)
def test_a_json_example_parses(block):
    text = block.text.strip().rstrip(",")
    try:
        json.loads(text)
    except json.JSONDecodeError:
        json.loads("{" + text + "}")  # an excerpt: some keys of a larger object


# --- shell lines --------------------------------------------------------------------------------------------------

def _shell_lines(block) -> list:
    """The command lines of a shell example: comments dropped, continuation lines joined."""
    out, cur = [], ""
    for line in block.text.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", line).rstrip()
        if line.endswith("\\"):
            cur += line[:-1] + " "
            continue
        cur += line
        if cur.strip():
            out.append(cur.strip().removeprefix("$ "))
        cur = ""
    return out


def _words(line: str) -> list:
    line = re.sub(r"<[^>]*>", "X", line)  # a placeholder: <run folder>
    line = line.replace("[", " ").replace("]", " ")  # an optional part: [--port 8765]
    return shlex.split(line)


def _commands():
    lines = []
    for b in _blocks("bash", "sh", "shell", "console"):
        for line in _shell_lines(b):
            lines.append((b, line))
    return lines


@cache
def _pixi_tasks() -> set:
    doc = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
    tasks = set(doc.get("tasks", {}))
    for feature in doc.get("feature", {}).values():
        tasks |= set(feature.get("tasks", {}))
    return tasks


@cache
def _typer_root():
    import typer.main

    from phoskintime.config.cli import app

    return typer.main.get_command(app)


def _resolve(words):
    cmd, path = _typer_root(), []
    for w in words:
        if not hasattr(cmd, "commands") or w not in cmd.commands:
            break
        cmd, path = cmd.commands[w], path + [w]
    return cmd, path


_PASS_THROUGH = {"run", "analyze", "simulate", "export"}


#: SGR codes (colour, bold): typer forces rich's terminal mode on GitHub Actions (GITHUB_ACTIONS), so a --help there is
#: coloured and an option such as --workspace is split by codes; the checks read the plain text.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _help_argv(path, rest):
    """The ``python -m`` argv of a pass-through command's help (None: run's parser is built in-process)."""
    from phoskintime.networkmodel.analysis import ANALYSES
    from phoskintime.networkmodel.exchange import EXPORTS

    sub = next((w for w in rest if not w.startswith("-")), None)
    if path[0] == "run":
        return None
    if path[0] == "simulate":
        return ("phoskintime.networkmodel.sim",) + ((sub,) if sub else ()) + ("--help",)
    table = ANALYSES if path[0] == "analyze" else EXPORTS
    if sub is None:
        return ()  # analyze --list / export --list: the list itself
    assert sub in table, f"phoskintime {path[0]} {sub}: not one of {sorted(table)}"
    return (table[sub][0], "--help")


@cache
def _help_text(argv: tuple) -> str:
    if argv == ():
        return "--list"
    done = subprocess.run([sys.executable, "-m", *argv], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, (argv, done.stderr[-2000:])
    return _ANSI.sub("", done.stdout)


def _run_help() -> str:
    from phoskintime.config_loader import load_config_toml
    from phoskintime.networkmodel.run.runner import _config_defaults, build_parser

    conf = ROOT / "configs" / "config.toml"
    return build_parser(_config_defaults(load_config_toml(conf), conf, conf)).format_help()


def _check_phoskintime(words, page) -> None:
    from typer.testing import CliRunner

    from phoskintime.config.cli import app

    cmd, path = _resolve(words)
    assert path or words == ["--help"], f"{' '.join(words)}: no such command"
    rest = words[len(path):]
    options = [w.split("=")[0] for w in rest if w.startswith("-") and w not in ("--help", "-h")]
    if path and path[0] in _PASS_THROUGH:
        argv = _help_argv(path, rest)
        text = _run_help() if argv is None else _help_text(argv)
    else:
        res = CliRunner().invoke(app, path + ["--help"])
        assert res.exit_code == 0, res.output
        text = _ANSI.sub("", res.output)
    for opt in options:
        assert re.search(rf"(?<![\w-]){re.escape(opt)}(?![\w-])", text), \
            f"{page}: phoskintime {' '.join(words)}: {opt} is not an option of phoskintime {' '.join(path)}"


def test_every_command_line_names_a_command_and_its_options():
    lines = _commands()
    assert len(lines) > 60
    # warm the pass-through helps in parallel (each is a python -m ... --help)
    wanted = set()
    for b, line in lines:
        words = _words(line)
        if words[:2] == ["pixi", "run"]:
            words = words[2:]
            if words[:1] == ["-e"]:
                words = words[2:]
        if words[:1] == ["phoskintime"]:
            _, path = _resolve(words[1:])
            if path and path[0] in _PASS_THROUGH and path[0] != "run":
                wanted.add(_help_argv(path, words[1 + len(path):]))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_help_text, sorted(wanted)))
    checked = 0
    for b, line in lines:
        words = _words(line)
        where = f"{b.page}:{b.line}: {line}"
        if words[:2] == ["pixi", "run"]:
            words = words[2:]
            if words[:1] == ["-e"]:
                env = words[1]
                doc = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
                assert env in doc.get("environments", {}), f"{where}: no environment {env!r}"
                words = words[2:]
            if words[0] == "python":
                if words[1] == "-c":
                    compile(words[2], where, "exec")
                else:
                    assert words[1] in (D.DOCS / b.page).read_text(encoding="utf-8").replace(line, ""), \
                        f"{where}: the page does not write {words[1]}"
                checked += 1
                continue
            if words[0] != "phoskintime":
                assert words[0] in _pixi_tasks(), f"{where}: no pixi task {words[0]!r}"
                checked += 1
                continue
        if words[:1] == ["phoskintime"]:
            _check_phoskintime(words[1:], where)
            checked += 1
        elif words[:2] == ["python", "-m"]:
            assert importlib.util.find_spec(words[2]) is not None, f"{where}: no module {words[2]}"
            checked += 1
    assert checked > 60


# --- Python -------------------------------------------------------------------------------------------------------

def _phoskintime_names(tree) -> None:
    """Every phoskintime name a block imports exists, and so does every attribute it reads of an imported module."""
    modules = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("phoskintime"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if not hasattr(mod, alias.name):
                    importlib.import_module(f"{node.module}.{alias.name}")  # a submodule
                obj = getattr(mod, alias.name, None) or importlib.import_module(f"{node.module}.{alias.name}")
                if isinstance(obj, type(sys)):
                    modules[alias.asname or alias.name] = obj
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("phoskintime"):
                    modules[alias.asname or alias.name.split(".")[0]] = importlib.import_module(
                        alias.name if alias.asname else alias.name.split(".")[0])
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
            assert hasattr(modules[node.value.id], node.attr), f"{node.value.id}.{node.attr} does not exist"


@pytest.mark.parametrize("block", _blocks("python"), ids=_id)
def test_a_python_example_is_python_and_its_names_exist(block):
    if (block.page, _first(block)) in UNTESTED:
        pytest.skip(UNTESTED[(block.page, _first(block))])
    tree = ast.parse(block.text, f"{block.page}:{block.line}")
    _phoskintime_names(tree)
    # the third-party modules it imports are installed
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
        for name in names:
            assert importlib.util.find_spec(name.split(".")[0]) is not None, f"{name} is not installed"


def test_the_untested_examples_are_listed():
    """Every fenced block is of a language tested above or listed in NOT_RUN (a new language needs a decision)."""
    tested = {"toml", "json", "python", "bash", "sh", "shell", "console", ""}
    langs = {b.lang for page in PAGES for b in D.code_blocks(page)}
    assert langs - tested - set(NOT_RUN) - {"bibtex"} == set(), "a code block of a language no test reads"
    for key in UNTESTED:
        assert any((b.page, _first(b)) == key for b in _blocks("python")), f"UNTESTED names no block: {key}"
