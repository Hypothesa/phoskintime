"""Edge sets and global inputs declared in the mechanism file (no-hardcoding run, phase 4; model.edges, model.inputs).

- Every model has v0.7.x's two edge sets (site_kinases: W; regulators: the TF matrix); the presets declare none and
  are unchanged (their parameter tables and golden records: tests/test_golden_*.py).
- A file's own edge set is read in the formulas of its target's scope (``sum(<id>, ({w}) * {source})``).
- A global input is an SBML boundary species ``U_<id>`` set by its formula, read as ``{input.<id>}``.
- The kinase drive's gain belongs to its input declaration: ``gain = "none"`` gives a drive without c_k.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pytest

from phoskintime.networkmodel.model import edges as E
from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.parameter_table import ParameterTable

EXAMPLES = M.MODELS_DIR / "examples"
FAMILIES = ("distributive", "sequential", "combinatorial", "saturation")
EXPR = '''
[[inputs]]
id = "kinase_drive"
kind = "expr"
value = "1 + 2 * exp(-0.1 * t)"
grid = [0, 5, 10, 30, 60]
source = "user"
'''


def _write(tmp_path, name, text):
    p = tmp_path / f"{name}.toml"
    p.write_text(text, encoding="utf-8")
    return p


def _rr(tmp_path, path, values, name="m"):
    from tests.test_unfitted import _example_edges

    import roadrunner

    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    model = U.build(path, kin, tf, parameters=values, provenance={g: "estimate" for g in values})
    return roadrunner.RoadRunner(str(model.write(tmp_path / f"out_{name}"))), model


def _values(**extra):
    from tests.test_unfitted import VALUES

    return {**VALUES, **extra}


@pytest.mark.parametrize("family", FAMILIES)
def test_the_presets_have_the_two_builtin_edge_sets_and_their_table(family):
    mech = M.load(M.MODELS_DIR / f"{family}.toml")
    assert mech.edges == E.DEFAULT
    assert [s.id for s in mech.edges] == ["site_kinases", "regulators"]
    assert not E.estimated(mech) and not E.own(mech)
    # the parameter table is the eight groups of v0.7.x and the basal rate (N32): no edge groups
    assert ParameterTable.of(mech).ids == ["A_i", "B_i", "C_i", "D_i", "E_i", "c_k", "tf_scale", "Dp_i", "k_basal"]
    assert [a.formula for a in mech.assignments if a.id == "K"] == ["{ck} * {drive}"]


def test_the_examples_load():
    lr = M.load(EXAMPLES / "ligand_receptor.toml")
    assert [s.id for s in lr.edges] == ["site_kinases", "regulators", "ligand_receptor"]
    s = E.get(lr, "ligand_receptor")
    assert (s.source, s.target, s.network, s.weights) == ("input", "kinase", "file", "given")
    assert s.edges == (E.Edge("EGF", "K1", 2.0),)
    assert lr.inputs["EGF"].is_global and lr.inputs["EGF"].kind == "expr"
    ng = M.load(EXAMPLES / "drive_without_gain.toml")
    assert "c_k" not in ParameterTable.of(ng).ids
    assert ng.inputs["kinase_drive"].gain == "none"


def test_a_ligand_raises_its_receptor_kinase(tmp_path):
    text = (EXAMPLES / "ligand_receptor.toml").read_text(encoding="utf-8")
    rr, model = _rr(tmp_path, _write(tmp_path, "lr", text + EXPR), _values())
    assert "U_EGF" in rr.model.getBoundarySpeciesIds()
    for t in (0.0, 7.0, 25.0):
        rr.reset()
        if t:
            rr.simulate(0.0, t, 3)
        u = math.exp(-t / 20.0)
        assert rr["U_EGF"] == pytest.approx(u, rel=1e-12)
        # K1 is the receptor (edge weight 2), K2 has no edge from the ligand: its sum is empty
        assert rr["Kt_K1"] == pytest.approx(rr["ck_K1"] * rr["K_K1"] * (1 + 2.0 * u), rel=1e-12)
        assert rr["Kt_K2"] == pytest.approx(rr["ck_K2"] * rr["K_K2"], rel=1e-12)
    assert np.isfinite(np.asarray(rr.simulate(0.0, 60.0, 13))).all()
    assert any(r.get("id") == "EGF" and r["per"] == "global" for r in model.manifest["inputs"])


def test_a_drive_without_gain_has_no_ck(tmp_path):
    text = (EXAMPLES / "drive_without_gain.toml").read_text(encoding="utf-8")
    text = re.sub(r"\n\[\[inputs\]\]\n(?:(?!\[).*\n?)*", "\n", text)
    text += EXPR.replace('source = "user"\n', 'source = "user"\ngain = "none"\n')
    values = {k: v for k, v in _values().items() if k != "c_k"}
    rr, _model = _rr(tmp_path, _write(tmp_path, "ng", text), values)
    ids = set(rr.model.getGlobalParameterIds())
    assert not {i for i in ids if i.startswith("ck_")}
    for k in ("K1", "K2"):
        assert rr[f"Kt_{k}"] == pytest.approx(rr[f"K_{k}"], rel=1e-15)
    assert rr["S_A_S_2"] == pytest.approx(rr["Kt_K1"] + rr["Kt_K2"], rel=1e-12)  # every weight 1
    assert np.isfinite(np.asarray(rr.simulate(0.0, 60.0, 13))).all()


def test_the_default_drive_keeps_its_gain_bit_for_bit(tmp_path):
    from phoskintime.networkmodel.exchange.sbml import make_plan

    base = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8") + EXPR
    named = base.replace('source = "user"\n', 'source = "user"\ngain = "c_k"\n')
    _, a = _rr(tmp_path, _write(tmp_path, "a", base), _values(), "a")
    _, b = _rr(tmp_path, _write(tmp_path, "b", named), _values(), "b")
    pa = make_plan(a.sys, a.parameters, mechanism=a.mechanism)
    pb = make_plan(b.sys, b.parameters, mechanism=b.mechanism)
    assert pa.assignments == pb.assignments and pa.parameters == pb.parameters and pa.gain == pb.gain == "ck"


def test_an_own_set_into_sites_and_proteins(tmp_path):
    base = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    base = base.replace('formula = "sum(site_kinases, ({w}) * {K})"',
                        'formula = "sum(site_kinases, ({w}) * {K}) + sum(scaffold, ({w}) * {source})"')
    text = base + EXPR + '''
[[edges]]
id = "scaffold"
source = "protein"
target = "site"
edges = [{ source = "B", protein = "A", site = "S_1", weight = 0.25 },
         { source = "NOPE", protein = "A", site = "S_1", weight = 1.0 }]
'''
    rr, model = _rr(tmp_path, _write(tmp_path, "sc", text), _values())
    # A_S_1: kinase K1 (weight 1) plus a quarter of B's total; A_S_2 has no scaffold edge
    assert rr["S_A_S_1"] == pytest.approx(rr["Kt_K1"] + 0.25 * rr["Ptotal_B"], rel=1e-12)
    assert rr["S_A_S_2"] == pytest.approx(rr["Kt_K1"] + rr["Kt_K2"], rel=1e-12)
    assert any("scaffold: 1 of 2 edges" in n for n in model.plan.notes)  # NOPE is not a protein of the model


def test_an_input_is_read_as_a_placeholder(tmp_path):
    base = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    base = base.replace('formula = "{ck} * {drive}"', 'formula = "{ck} * {drive} * {input.L}"')
    text = base + EXPR + '[[inputs]]\nid = "L"\nper = "global"\nkind = "table"\nknots = [0, 10]\nvalues = [1, 3]\n'
    rr, _ = _rr(tmp_path, _write(tmp_path, "ph", text), _values())
    rr.simulate(0.0, 5.0, 2)
    assert rr["U_L"] == pytest.approx(2.0, rel=1e-12)  # linear between the knots
    assert rr["Kt_K2"] == pytest.approx(rr["ck_K2"] * rr["K_K2"] * 2.0, rel=1e-12)


@pytest.mark.parametrize("entry, match", [
    ({"id": "x", "source": "input", "target": "kinase", "edges": [{"source": "U", "target": "K1", "weight": 1}]},
     "not a global input"),
    ({"id": "x", "source": "kinase", "target": "kinase", "edges": [{"source": "K1", "target": "K2", "weight": 1}]},
     "read each"),
    ({"id": "x", "source": "protein", "target": "site", "edges": [{"source": "A", "target": "B", "weight": 1}]},
     "exactly the keys"),
    ({"id": "x", "source": "protein", "target": "protein"}, "either inline"),
    ({"id": "site_kinases", "source": "protein"}, "built-in edge set"),
    ({"id": "forms", "source": "protein", "target": "protein", "edges": []}, "not an edge set"),
    ({"id": "x", "source": "protein", "target": "protein", "weights": "free",
      "edges": [{"source": "A", "target": "B", "weight": 1}]}, "weights must be one of"),
    ({"id": "x", "source": "protein", "target": "protein", "floor": 0.1,
      "edges": [{"source": "A", "target": "B", "weight": 1}]}, "are for weights"),
    ({"id": "x", "source": "protein", "target": "protein", "edges": [{"source": "A", "target": "B", "weight": "w"}]},
     "finite number"),
])
def test_bad_edge_sets_are_refused(entry, match):
    with pytest.raises(E.EdgeError, match=match):
        E.parse_edges([entry], "f.toml", inputs=())


def test_an_edge_file_is_read(tmp_path):
    (tmp_path / "e.csv").write_text("source,target,weight\nA,B,0.5\nB,A,-1\n", encoding="utf-8")
    sets = E.parse_edges([{"id": "x", "source": "protein", "target": "protein", "file": "e.csv"}], "f",
                         base=tmp_path)
    assert sets[-1].edges == (E.Edge("A", "B", 0.5), E.Edge("B", "A", -1.0))
    assert E.record(sets[-1])["edges"][0] == {"source": "A", "target": "B", "weight": 0.5}


def test_a_set_is_read_in_its_target_scope_only(tmp_path):
    base = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    bad = base.replace('formula = "{TFinput} / (1 + abs({TFinput}))"',
                       'formula = "sum(ligand_receptor, {w}) + {TFinput} / (1 + abs({TFinput}))"')
    text = bad + '[[inputs]]\nid = "EGF"\nper = "global"\nkind = "expr"\nvalue = "1"\ngrid = [0, 1]\n' + '''
[[edges]]
id = "ligand_receptor"
source = "input"
target = "kinase"
edges = [{ source = "EGF", target = "K1", weight = 2.0 }]
'''
    with pytest.raises(M.MechanismError, match="read per kinase, not per protein"):
        M.load(_write(tmp_path, "scope", text))


def test_k_without_a_gain_needs_gain_none(tmp_path):
    base = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8").replace(
        'formula = "{ck} * {drive}"', 'formula = "{drive}"')
    with pytest.raises(M.MechanismError, match='gain = \\\\"none\\\\"|gain = "none"'):
        M.load(_write(tmp_path, "k", base))
    ok = base + '[[inputs]]\nid = "kinase_drive"\nkind = "data"\ngain = "none"\n'
    assert M.load(_write(tmp_path, "k2", ok)).inputs["kinase_drive"].gain == "none"
    with pytest.raises(M.MechanismError, match="not a per-kinase group"):
        M.load(_write(tmp_path, "k3", base + '[[inputs]]\nid = "kinase_drive"\nkind = "data"\ngain = "A_i"\n'))


def test_global_input_entries_are_checked():
    from phoskintime.networkmodel.model.inputs import InputError, parse_inputs

    with pytest.raises(InputError, match='per = \\\\"global\\\\"|per = "global"'):
        parse_inputs([{"id": "L", "kind": "expr", "value": "1", "grid": [0, 1]}], "x")
    with pytest.raises(InputError, match="kind must be one of"):
        parse_inputs([{"id": "L", "per": "global", "kind": "data"}], "x")
    with pytest.raises(InputError, match="one series"):
        parse_inputs([{"id": "L", "per": "global", "kind": "table", "knots": [0, 1], "values": {"a": [1, 2]}}], "x")
    with pytest.raises(InputError, match="gain is for the kinase_drive"):
        parse_inputs([{"id": "L", "per": "global", "kind": "expr", "value": "1", "grid": [0, 1], "gain": "c_k"}],
                     "x")
