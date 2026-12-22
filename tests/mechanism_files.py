"""Mechanism-file variants the tests build from the shipped examples (written to a temporary folder)."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

from phoskintime.networkmodel.model import mechanism as M

#: the [[parameters]] entry T3 carried up to phase 1 of the no-hardcoding run: tf_scale, read by no formula of T3
TF_SCALE_ENTRY = ('\n[[parameters]]\nid = "tf_scale"\nper = "global"\nsbml = "tf_scale"\nunit = "dimensionless"\n'
                  'tags = ["gain", "tf_gain", "nonnegative"]\nlabel = "TF gain"\n'
                  'bounds = { lower = "if_else(tf_density < 2, 0.5, 0.1)", upper = "if_else(tf_density < 2, 5.0, 2.5)" }\n')


def t3_with_unread_group(folder, name: str = "activator_repressor") -> Path:
    """The T3 example with the unread tf_scale before its Dp_i entry (a file with a group no formula reads)."""
    text = (M.MODELS_DIR / "examples" / f"{name}.toml").read_text(encoding="utf-8")
    anchor = '\n[[parameters]]\nid = "Dp_i"\n'
    assert text.count(anchor) == 1
    out = Path(folder) / f"{name}_unread.toml"
    out.write_text(text.replace(anchor, TF_SCALE_ENTRY + anchor), encoding="utf-8")
    return out


# ---- the shipped family files with the skeleton written out (they take skeleton = "mrna_protein" since round 2) ----
PRESET = M.skeletons_dir() / "mrna_protein.toml"
FORMAT_LINE = 'format = "phoskintime-mechanism/2"\n'


def _blocks(text: str) -> list[tuple[int, int, str]]:
    """(start, end, header) line ranges of the ``[[reactions]]`` / ``[[parameters]]`` blocks (to the blank line)."""
    lines = text.splitlines(keepends=True)
    out, i = [], 0
    while i < len(lines):
        if lines[i].strip() in ("[[reactions]]", "[[parameters]]"):
            j = i + 1
            while j < len(lines) and lines[j].strip() and not lines[j].startswith("["):
                j += 1
            out.append((i, j, lines[i].strip()))
            i = j
        else:
            i += 1
    return out


def _skeleton_form(family: str) -> str:
    """The file of ``family`` written with ``skeleton = "mrna_protein"``: the shipped file, or ``_skeleton_form_of``
    it when it is written out."""
    text = (M.MODELS_DIR / f"{family}.toml").read_text()
    return text if "skeleton" in tomllib.loads(text) else _skeleton_form_of(text)


def _written_out(family: str) -> str:
    """The file of ``family`` with the skeleton written out: the shipped file, or ``_written_out_of`` it when it
    takes the preset."""
    text = (M.MODELS_DIR / f"{family}.toml").read_text()
    return _written_out_of(text) if "skeleton" in tomllib.loads(text) else text


def _written_out_of(text: str) -> str:
    """``text`` (a file with ``skeleton = "mrna_protein"`` or ``[skeleton] preset/without``) with the preset's
    blocks written out, the inverse of ``_skeleton_form_of``: the ``skeleton`` lines dropped, and each preset block
    the file lacks inserted in the preset's order, after the file's block of the preset entry before it (the first
    before the file's first block of that kind)."""
    doc = tomllib.loads(text)
    spec = doc["skeleton"] if isinstance(doc["skeleton"], dict) else {"preset": doc["skeleton"]}
    assert spec["preset"] == "mrna_protein"
    without = set(spec.get("without", []))
    pre_text = PRESET.read_text()
    pre_lines = pre_text.splitlines(keepends=True)
    pre_blocks = [(tomllib.loads("".join(pre_lines[s + 1:e])), "".join(pre_lines[s:e]), h)
                  for s, e, h in _blocks(pre_text)]
    head = re.compile(r'^skeleton = "mrna_protein"\n|^\[skeleton\]\npreset = "mrna_protein"\n(without = \[[^\n]*\]\n)?',
                      re.M)
    text = head.sub("", text, count=1)
    for header, key in (("[[reactions]]", lambda d: (d.get("kind"), d.get("per"))),
                        ("[[parameters]]", lambda d: d.get("id"))):
        lines = text.splitlines(keepends=True)
        own = [(key(tomllib.loads("".join(lines[s + 1:e]))), s, e) for s, e, h in _blocks(text) if h == header]
        at = own[0][1] if own else None
        inserts = []  # (line, text)
        for d, block, h in pre_blocks:
            if h != header or (header == "[[reactions]]" and d["kind"] in without):
                continue
            mine = [x for x in own if x[0] == key(d)]
            if mine:
                at = mine[0][2] + 1  # after the file's own block and its blank line
            else:
                inserts.append((at, block + "\n"))
        for line, block in reversed(inserts):
            lines.insert(line, block)
        text = "".join(lines)
    return text


def _skeleton_form_of(text: str) -> str:
    """``text`` (a family file written out) written with ``skeleton = "mrna_protein"``: its blocks equal to the
    preset's dropped (the others stay, as overrides), the preset's reactions it lacks named in ``without``."""
    pre = tomllib.loads(PRESET.read_text())
    rx = {(r["kind"], r["per"]): r for r in pre["reactions"]}
    par = {p["id"]: p for p in pre["parameters"]}
    lines = text.splitlines(keepends=True)
    drop, kinds = set(), set()
    for s, e, header in _blocks(text):
        d = tomllib.loads("".join(lines[s + 1:e]))
        if header == "[[reactions]]" and (d["kind"], d["per"]) in rx:
            kinds.add(d["kind"])
            if d == rx[(d["kind"], d["per"])]:
                drop.update(range(s, e + 1))
        elif header == "[[parameters]]" and d.get("id") in par and d == par[d["id"]]:
            drop.update(range(s, e + 1))
    without = [k for k, _ in rx if k not in kinds]
    head = '[skeleton]\npreset = "mrna_protein"\nwithout = [' + ", ".join(f'"{k}"' for k in without) + ']\n' \
        if without else 'skeleton = "mrna_protein"\n'
    return "".join(x for n, x in enumerate(lines) if n not in drop).replace(FORMAT_LINE, FORMAT_LINE + head, 1)


def written_out(family: str) -> str:
    """The shipped file of ``family`` with the skeleton preset's blocks written out (the file as shipped up to 0.7.1),
    for the tests that edit the text of a skeleton reaction or group, or count the file's own entries."""
    return _written_out(family)
