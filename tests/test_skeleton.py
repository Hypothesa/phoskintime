"""Skeleton presets (phase 3b): ``skeleton = "mrna_protein"`` takes the mRNA -> protein skeleton from
``models/skeletons/mrna_protein.toml`` (model.mechanism._with_skeleton).

The four shipped files hold the skeleton written out. ``_skeleton_form`` writes each of them with the preset instead
(the blocks equal to the preset's dropped, ``skeleton = "mrna_protein"`` and, where needed, ``without``); it must load
to the same mechanism, and for the distributive family to the same reactions and the same symbolic right-hand side
(model.symbolic). Also: the merge rules, the refusals, and the example models/examples/constant_mrna.toml with its
conservation laws (model.conservation).
"""
from __future__ import annotations

import dataclasses
import re
import tomllib

import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.model import mechanism as M
from tests.test_export_petab import Sys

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


def _differs(a, b) -> list[str]:
    """The fields in which two mechanisms differ (path, sha256 and the skeleton record left out; bounds by text)."""
    def bounds(m):
        return [(k, r.lower.text, r.upper.text, getattr(r.lower_without_data, "text", None),
                 getattr(r.upper_without_data, "text", None), r.doc) for k, r in m.bounds.items()]
    out = [f.name for f in dataclasses.fields(M.Mechanism) if f.name not in ("path", "sha256", "skeleton", "bounds")
           and getattr(a, f.name) != getattr(b, f.name)]
    return out + (["bounds"] if bounds(a) != bounds(b) else [])


def _write(tmp_path, text, name="m.toml"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_the_preset_is_listed():
    assert M.skeleton_presets() == ["mrna_protein"]
    pre = tomllib.loads(PRESET.read_text())
    assert [r["kind"] for r in pre["reactions"]] == ["transcription", "mrna_decay", "translation", "protein_decay"]
    assert [p["id"] for p in pre["parameters"]] == ["A_i", "B_i", "C_i", "D_i"]


@pytest.mark.parametrize("family", sorted(M.MODEL_CODES))
def test_each_shipped_file_with_the_preset_is_the_same_mechanism(family, tmp_path):
    text = _skeleton_form(family)
    assert len(text) < len((M.MODELS_DIR / f"{family}.toml").read_text())  # the preset holds part of it
    mech = M.load(_write(tmp_path, text))
    assert mech.skeleton["preset"] == "mrna_protein" and mech.skeleton["path"] == "models/skeletons/mrna_protein.toml"
    assert _differs(mech, M.builtin(M.MODEL_CODES[family])) == []
    assert mech.skeleton["without"] == (["protein_decay"] if family == "combinatorial" else [])


def test_the_preset_form_has_the_same_reactions_and_symbolic_right_hand_side(tmp_path):
    import sympy as sp

    from phoskintime.networkmodel.model import symbolic as S

    s = Sys(0)
    a = ex.make_plan(s, s.p, model_code=0, mechanism=M.load(_write(tmp_path, _skeleton_form("distributive"))))
    b = ex.make_plan(s, s.p, model_code=0, mechanism=M.builtin(0))  # written out by hand
    assert [(r.id, r.formula, r.reactants, r.products) for r in a.reactions] == \
        [(r.id, r.formula, r.reactants, r.products) for r in b.reactions]
    ra, rb = S.rhs(a), S.rhs(b)
    assert list(ra) == list(rb) and all(sp.simplify(ra[k] - rb[k]) == 0 for k in ra)


def test_overrides_take_the_presets_place_and_without_leaves_reactions_out(tmp_path):
    text = _skeleton_form("distributive").replace(
        'skeleton = "mrna_protein"\n', '[skeleton]\npreset = "mrna_protein"\nwithout = ["protein_decay"]\n')
    text = text.replace('[[reactions]]\nkind = "phosphorylation"', '''[[reactions]]
kind = "translation"
per = "protein"
products = ["P"]
modifiers = ["R"]
rate = "{C} * {R} / (1 + {R})"

[[reactions]]
kind = "phosphorylation"''', 1)
    mech = M.load(_write(tmp_path, text))
    assert [r.kind for r in mech.scope("protein")] == ["transcription", "mrna_decay", "translation"]
    assert mech.scope("protein")[2].rate == "{C} * {R} / (1 + {R})"


@pytest.mark.parametrize("value, match", [
    ('skeleton = "nope"', "not one of"),
    ('skeleton = 3', "preset name or a table"),
    ('[skeleton]\npreset = "mrna_protein"\nwithout = ["phosphorylation"]', "without must list"),
    ('[skeleton]\npreset = "mrna_protein"\nextra = 1', "unknown key"),
])
def test_a_bad_skeleton_is_refused(value, match, tmp_path):
    text = _skeleton_form("distributive").replace('skeleton = "mrna_protein"\n', value + "\n", 1)
    with pytest.raises(M.MechanismError, match=match):
        M.load(_write(tmp_path, text))


def test_the_constant_mrna_example_has_one_conservation_law_per_protein():
    mech = M.load(M.MODELS_DIR / "examples" / "constant_mrna.toml")
    assert mech.skeleton["without"] == ["transcription", "mrna_decay"]
    assert [r.kind for r in mech.reactions] == ["translation", "protein_decay", "phosphorylation",
                                                "dephosphorylation", "phospho_decay"]
    assert M.unused_groups(mech) == ["B_i"]
    s = Sys(0)
    plan = ex.make_plan(s, s.p, model_code=0, mechanism=mech)
    assert plan.conservation_laws == [{"R_EGFR": 1.0}, {"R_MAPK1": 1.0}]
    assert ex.make_plan(s, s.p, model_code=0).conservation_laws == []  # the shipped file: none


def test_explain_names_the_skeleton(tmp_path):
    from phoskintime.networkmodel.model.explain import explain

    out = explain(_write(tmp_path, _skeleton_form("combinatorial")))
    assert "skeleton: mrna_protein (models/skeletons/mrna_protein.toml" in out and "without protein_decay" in out
    assert "skeleton:" not in explain(M.MODELS_DIR / "combinatorial.toml")
