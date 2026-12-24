#!/usr/bin/env python3
"""The code examples of the documentation pages, and the loaders that test them.

``tools/build_a_to_z.py`` takes the A–Z page's mechanism-file examples from the model files and from the TOML
examples of the Mechanism files page; ``tests/test_a_to_z.py`` and ``tests/test_docs_examples.py`` run them through
the real loaders with the functions here:

- ``code_blocks(page)``: the fenced code blocks of a page under ``docs/`` (language, first line, text, heading);
- ``check_fragment(text)``: a TOML fragment of a mechanism file (a few tables or entries, not a whole file) merged into
  each shipped or example model file in turn (``merge``) and loaded by ``phoskintime mechanism check``'s function
  (``phoskintime.networkmodel.model.explain.check``); the fragment is valid when one of them loads without an error;
- ``load_config_fragment(text)``: a TOML fragment of a config file put into the example project's config and read by
  the config loader (``phoskintime.config_loader.load_config_toml``).
"""
from __future__ import annotations

import re
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
MODELS = ROOT / "models"


@dataclass(frozen=True)
class Block:
    """One fenced code block of a docs page."""

    page: str  # relative to docs/
    line: int  # the line of its opening fence (1-based)
    lang: str
    text: str
    heading: str  # the heading above it ("" before the first)


def code_blocks(page: str) -> list:
    """The fenced code blocks of a page, in order; a block indented under a list item or a tab is dedented."""
    out, fence, lang, start, buf, heading, indent = [], None, "", 0, [], "", 0
    for i, line in enumerate((DOCS / page).read_text(encoding="utf-8").splitlines(), start=1):
        m = re.match(r"^(\s*)(```+|~~~+)\s*([\w+-]*)", line)
        if fence is None:
            if m:
                indent, fence, lang, start, buf = len(m.group(1)), m.group(2), m.group(3), i, []
                continue
            h = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
            if h:
                heading = h.group(1)
        elif re.fullmatch(r"(```+|~~~+)", line.strip()) and line.strip().startswith(fence):  # a closing fence
            out.append(Block(page, start, lang, "\n".join(buf) + "\n", heading))
            fence = None
        else:
            buf.append(line[indent:] if line[:indent].strip() == "" else line)
    return out


def model_files() -> list:
    """The shipped presets and the example files, in the order fragments are tried against them."""
    return sorted(MODELS.glob("*.toml")) + sorted((MODELS / "examples").glob("*.toml"))


# --- merging a fragment into a mechanism file ---------------------------------------------------------------------

def _identity(table: str, entry: dict):
    """What makes an entry of an array of tables the same entry (``None``: every entry is new)."""
    if not isinstance(entry, dict):
        return None
    if table == "reactions":
        return entry.get("kind"), entry.get("per"), entry.get("move")
    if table == "observables":
        return entry.get("layer"), entry.get("compartment")
    if table == "crosstalk":
        return entry.get("site"), entry.get("move"), entry.get("to_state")
    if table == "bounds":
        return None
    return entry.get("id")


def merge(base: dict, fragment: dict, top: bool = True) -> dict:
    """``base`` with ``fragment`` in it: a table updated key by key; an entry of an array of tables updates the base's
    entry with the same identity (``id``; a reaction's kind, per and move; an observable's layer) or is appended. Below
    the top level a list is replaced."""
    out = dict(base)
    for key, value in fragment.items():
        old = out.get(key)
        if top and isinstance(value, list) and value and all(isinstance(e, dict) for e in value) \
                and isinstance(old, list):
            entries = list(old)
            for e in value:
                ident = _identity(key, e)
                hit = next((i for i, o in enumerate(entries) if ident is not None and _identity(key, o) == ident),
                           None)
                if hit is None:
                    entries.append(e)
                else:
                    entries[hit] = merge(entries[hit], e, top=False)
            out[key] = entries
        elif isinstance(value, dict) and isinstance(old, dict):
            out[key] = merge(old, value, top=False)
        else:
            out[key] = value
    return out


def dumps(doc: dict, prefix: str = "") -> str:
    """A parsed TOML document as TOML text (tables as sections, arrays of tables as ``[[...]]``, the rest inline)."""
    def is_table(v):
        return isinstance(v, dict)

    def is_array_of_tables(v):
        return isinstance(v, list) and bool(v) and all(isinstance(x, dict) for x in v)

    lines = [toml_line(k, v) for k, v in doc.items() if not is_table(v) and not is_array_of_tables(v)]
    for k, v in doc.items():
        name = f"{prefix}{_key(k)}"
        if is_table(v):
            lines += ["", f"[{name}]", dumps(v, f"{name}.")]
        elif is_array_of_tables(v):
            for entry in v:
                lines += ["", f"[[{name}]]", dumps(entry, f"{name}.")]
    return "\n".join(lines).strip("\n") + "\n"


def check_file(path) -> list:
    """The errors of a mechanism file (``phoskintime mechanism check``): an empty list when it loads."""
    from phoskintime.networkmodel.model.explain import check

    mech, found = check(path)
    errors = [f"{Path(f.where).name}: {f.message}" for f in found if f.level == "error"]
    return errors or ([] if mech is not None else ["did not load"])


def check_fragment(text: str, bases=None, files: dict | None = None) -> tuple:
    """``(base file, [])`` for the first model file that loads with the fragment merged in, else ``(None, errors)``
    (the errors of each base tried).

    Args:
        text: The fragment (TOML).
        bases: The model files to try (default: ``model_files()``).
        files: Other files to write next to the merged file (name -> text), e.g. an edge set's CSV.
    """
    fragment = tomllib.loads(text)
    errors = []
    with tempfile.TemporaryDirectory(prefix="phoskintime-docs-example-") as tmp:
        for name, content in (files or {}).items():
            (Path(tmp) / name).write_text(content, encoding="utf-8")
        for inp in fragment.get("inputs") or []:  # a ptmcurve drive (T2.2): a small bundle of its series, written here
            if inp.get("kind") == "ptmcurve" and isinstance(inp.get("bundle"), str):
                _ptmcurve_bundle(Path(tmp) / inp["bundle"], inp)
        for base in bases or model_files():
            merged = merge(tomllib.loads(Path(base).read_text(encoding="utf-8")), fragment)
            path = Path(tmp) / Path(base).name
            path.write_text(dumps(merged), encoding="utf-8")
            found = check_file(path)
            if not found:
                return Path(base), []
            errors.append(f"{Path(base).name}: {found[0]}")
    return None, errors


def _ptmcurve_bundle(folder: Path, inp: dict) -> None:
    """A format-3 ptmcurve bundle with a flat curve (and 20 samples) for each series of the input, so that an example
    of kind ptmcurve loads; the values mean nothing."""
    import json

    folder.mkdir(parents=True, exist_ok=True)
    times = [0.0, 10.0, 30.0, 60.0]
    cond = str(inp.get("condition") or "control")
    meta = {"package": "ptmcurve", "version": "0.5.1", "format_version": 3, "grid": times, "ref_time": None,
            "dataset": {"time_unit": "min", "value_type": "log2_fc"}}
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    curves = ["site_id,condition,time,mean,sd,velocity_mean,velocity_sd,interpolated,extrapolated"]
    samples = ["site_id,condition,sample,time,value"]
    for sid in (inp.get("series") or {}).values():
        for t in times:
            curves.append(f"{sid},{cond},{t},0.0,0.1,0.0,0.0,false,false")
            samples += [f"{sid},{cond},{n},{t},0.0" for n in range(20)]
    (folder / "curves.csv").write_text("\n".join(curves) + "\n", encoding="utf-8")
    (folder / "samples.csv").write_text("\n".join(samples) + "\n", encoding="utf-8")


def load_config_fragment(text: str):
    """The config loader's result for the example project's config with the fragment's tables merged in.

    Raises:
        ValueError: The loader refuses the fragment.
    """
    from phoskintime.config_loader import load_config_toml
    from phoskintime.networkmodel.run.example import write_example_project

    fragment = tomllib.loads(text)
    with tempfile.TemporaryDirectory(prefix="phoskintime-docs-config-") as tmp:
        conf = write_example_project(Path(tmp) / "project")
        merged = merge(tomllib.loads(conf.read_text(encoding="utf-8")), fragment)
        conf.write_text(dumps(merged), encoding="utf-8")
        return load_config_toml(conf)


def load_priors_fragment(text: str) -> dict:
    """The priors loader's result (``phoskintime.networkmodel.fit.priors.load_spec``) for the shipped priors file
    ``configs/priors_lognormal.toml`` with the fragment's tables merged in.

    Raises:
        ValueError: The loader refuses the fragment.
    """
    from phoskintime.networkmodel.fit.priors import load_spec

    fragment = tomllib.loads(text)
    base = tomllib.loads((ROOT / "configs" / "priors_lognormal.toml").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="phoskintime-docs-priors-") as tmp:
        path = Path(tmp) / "priors.toml"
        path.write_text(dumps(merge(base, fragment)), encoding="utf-8")
        return load_spec(path)


# --- one-line TOML ------------------------------------------------------------------------------------------------

def toml_value(value) -> str:
    """A value as an inline TOML literal (strings, numbers, booleans, arrays and inline tables)."""
    import json

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_key(k)} = {toml_value(v)}" for k, v in value.items()) + " }" if value else "{}"
    raise TypeError(f"no TOML literal for {value!r}")


def _key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else toml_value(k)


def toml_line(key: str, value) -> str:
    """``key = <value>`` on one line."""
    return f"{_key(key)} = {toml_value(value)}"


# --- where a mechanism-file key is used ---------------------------------------------------------------------------

def entries(doc: dict, table: str) -> list:
    """The entries of a mechanism file's table (``table`` as the A–Z page names it: ``reactions``, ``ptm.<type>``,
    ``bounds.select``, ``edges.kappa``, ...): a list of dicts."""
    if "." in table:
        top, sub = table.split(".", 1)
        if top == "ptm":
            return [v for v in (doc.get("ptm") or {}).values() if isinstance(v, dict)]
        out = []
        for e in (doc.get(top) or []):
            v = e.get(sub) if isinstance(e, dict) else None
            # a sub-table (bounds.select) or an array of them inside each entry (observables.states)
            out.extend([v] if isinstance(v, dict) else [x for x in (v or []) if isinstance(x, dict)]
                       if isinstance(v, list) else [])
        return out
    value = doc.get(table)
    if value is None:
        return []
    return [e for e in (value if isinstance(value, list) else [value]) if isinstance(e, dict)]


def mechanism_blocks(page: str = "Documentation/mechanisms.md") -> list:
    """The TOML blocks of a page that are mechanism-file fragments (not a config, a priors or a design file)."""
    from phoskintime.networkmodel.model.mechanism import _TOP

    out = []
    for b in code_blocks(page):
        if b.lang != "toml":
            continue
        try:
            doc = tomllib.loads(b.text)
        except tomllib.TOMLDecodeError:
            continue
        if doc and set(doc) <= set(_TOP):
            out.append(b)
    return out
