"""Skeleton presets (phase 3b): ``skeleton = "mrna_protein"`` takes the mRNA -> protein skeleton from
``models/skeletons/mrna_protein.toml`` (model.mechanism._with_skeleton).

The four shipped files take the preset (owner decision, round 2: switched once tests/test_skeleton_equivalence.py
showed identical compiled models). ``_written_out`` writes each of them with the preset's blocks written out, as they
were shipped before (``_written_out_of``; ``_skeleton_form_of`` is its inverse); that must load to the same
mechanism, and for the distributive family to the same reactions and the same symbolic right-hand side
(model.symbolic). Also: the merge rules, the refusals, and the example models/examples/constant_mrna.toml with its
conservation laws (model.conservation).
"""
from __future__ import annotations

import dataclasses
import tomllib

import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.model import mechanism as M
from tests.mechanism_files import _skeleton_form, _written_out
from tests.test_export_petab import Sys

PRESET = M.skeletons_dir() / "mrna_protein.toml"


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
    """The shipped file takes the preset (since round 2); written out it loads to the same mechanism."""
    text = _skeleton_form(family)
    assert text == (M.MODELS_DIR / f"{family}.toml").read_text()  # the shipped file is the skeleton form
    assert len(text) < len(_written_out(family))  # the preset holds part of it
    mech = M.builtin(M.MODEL_CODES[family])
    assert mech.skeleton["preset"] == "mrna_protein" and mech.skeleton["path"] == "models/skeletons/mrna_protein.toml"
    assert _differs(mech, M.load(_write(tmp_path, _written_out(family)))) == []
    assert mech.skeleton["without"] == (["protein_decay"] if family == "combinatorial" else [])


def test_the_preset_form_has_the_same_reactions_and_symbolic_right_hand_side(tmp_path):
    import sympy as sp

    from phoskintime.networkmodel.model import symbolic as S

    s = Sys(0)
    a = ex.make_plan(s, s.p, model_code=0, mechanism=M.builtin(0))  # the shipped file, with the preset
    b = ex.make_plan(s, s.p, model_code=0, mechanism=M.load(_write(tmp_path, _written_out("distributive"))))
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
    assert "skeleton:" not in explain(_write(tmp_path, _written_out("combinatorial"), "w.toml"))
