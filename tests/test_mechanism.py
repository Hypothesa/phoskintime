"""Mechanism files (phoskintime.networkmodel.model.mechanism, models/*.toml; owner decision PHASE_FINAL_ADD5).

- PhosKinTime's four models built from their files equal the plans of v0.7.0's hard-coded builder (recorded reaction
  by reaction: ids, names, reactants, products, modifiers, formulas, reversibility, order);
- the loader refuses invalid files with a message naming the problem;
- a mechanism of another PTM type (models/examples/acetylation_mm.toml) builds, writes valid SBML with its own SBO/GO
  terms, and roadrunner on that SBML equals the plan's right-hand side; its deacetylation differs from distributive's
  dephosphorylation exactly by the saturating law;
- a run's file must name the run's family.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.model import mechanism as mc
from tests.mechanism_files import written_out

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_export_petab import Sys  # noqa: E402

REFERENCE = json.loads((ROOT / "tests" / "fixtures" / "mechanism" / "plans_v070.json").read_text())
EXAMPLE = ROOT / "models" / "examples" / "acetylation_mm.toml"


@pytest.mark.parametrize("model", [0, 1, 2, 4])
def test_the_model_files_reproduce_the_v070_plans(model):
    s = Sys(model)
    plan = ex.make_plan(s, s.p, model_code=model)
    got = [[r.id, r.name, list(r.reactants), list(r.products), list(r.modifiers), r.formula, r.reversible]
           for r in plan.reactions]
    assert got == REFERENCE[str(model)]["reactions"]
    assert plan.mechanism["family"] == ex.MODEL_NAMES[model]
    assert Path(plan.mechanism["path"]) == mc.MODELS_DIR / f"{ex.MODEL_NAMES[model]}.toml"


@pytest.mark.parametrize("family", sorted(mc.MODEL_CODES))
def test_every_builtin_file_loads(family):
    m = mc.load(mc.MODELS_DIR / f"{family}.toml")
    assert m.family == family and m.ptm["name"] == "phosphorylation" and len(m.sha256) == 64


def _write(tmp_path, text: str) -> Path:
    p = tmp_path / "m.toml"
    p.write_text(text, encoding="utf-8")
    return p


BASE = written_out("distributive")  # the skeleton written out: the edits below reach its reactions and groups


@pytest.mark.parametrize("edit, message", [
    (lambda t: t.replace('format = "phoskintime-mechanism/2"', 'format = "x/0"'), "format must be"),
    (lambda t: t.replace('format = "phoskintime-mechanism/2"', 'format = "phoskintime-mechanism/1"'),
     "mechanism convert"),
    (lambda t: t.replace('family = "distributive"', 'family = "zig zag"'), "family must be an identifier"),
    (lambda t: t.replace('sets = "singletons"', 'sets = "pairs"'), "sets must be one of"),
    (lambda t: t.replace('[forms]\nsets = "singletons"', '[forms]\nkind = "singletons"'), "sets is required"),
    (lambda t: t.replace('doc = "mRNA', 'colour = "red"\ndoc = "mRNA'), "unknown key"),
    (lambda t: t.replace('rate = "{B} * {R}"', 'rate = "{B} * {Q}"'), "unknown symbol"),
    (lambda t: t.replace('rate = "{D} * {P}"', 'rate = "{D} * {P} * {X}"'), "unknown symbol"),
    (lambda t: t.replace('rate = "{B} * {R}"', 'rate = "{B} * {R} * {P}"'), "does not list"),
    (lambda t: t.replace('per = "site"\nreactants = ["X"]\nproducts = ["P"]',
                         'per = "state"\nreactants = ["X"]\nproducts = ["P"]'), "per must be one of"),
    (lambda t: t.replace('modifiers = "site_kinases"', 'modifiers = ["R"]'), "no reaction of the modification kind"),
    (lambda t: t.replace('[ptm]\nname = "phosphorylation"', '[ptm]\nname = ""'), "non-empty string"),
])
def test_invalid_files_are_refused(tmp_path, edit, message):
    text = edit(BASE)
    assert text != BASE
    with pytest.raises(mc.MechanismError, match=message):
        mc.load(_write(tmp_path, text))


def test_a_file_of_another_family_is_refused_for_the_run(tmp_path):
    with pytest.raises(mc.MechanismError, match="not the run's model"):
        mc.for_run(str(mc.MODELS_DIR / "sequential.toml"), 0)
    assert mc.for_run("", 2).family == "combinatorial"
    with pytest.raises(mc.MechanismError, match="not found"):
        mc.resolve_path("models/nope.toml", tmp_path / "config.toml")
    assert mc.resolve_path("models/examples/acetylation_mm.toml") == str(EXAMPLE.resolve())


def test_another_ptm_type_builds_validates_and_simulates(tmp_path):
    from phoskintime.networkmodel.exchange import sbml_model as sm

    s = Sys(0)
    plan = ex.make_plan(s, s.p, model_code=0, mechanism=mc.load(EXAMPLE))
    kinds = {r.name.split(" ", 1)[0] for r in plan.reactions}
    assert {"acetylation", "deacetylation", "acetyl_decay"} <= kinds and "phosphorylation" not in kinds
    acet = next(r for r in plan.reactions if r.name.startswith("acetylation"))
    assert acet.sbo == "SBO:0000215" and acet.go == "GO:0006473" and acet.modifiers  # the site's kinases
    res = sm.write_sbml(plan, s, tmp_path / "acetylation.xml")
    assert res["errors"] == 0, res["messages"]
    xml = (tmp_path / "acetylation.xml").read_text(encoding="utf-8")
    assert "GO:0006473" in xml and "SBO:0000215" in xml
    assert ex.verify_rhs(plan, s)["max_abs_rhs_error"] < 1e-12  # roadrunner on the written SBML = the plan

    # the only difference to distributive: deacetylation E·X/(1+X) instead of dephosphorylation E·X
    ref = ex.make_plan(s, s.p, model_code=0)
    y = np.asarray(s.y0(), float)
    d_new = ex.evaluate_reaction_plan_rhs(plan, s, 0.5, y)
    d_ref = ex.evaluate_reaction_plan_rhs(ref, s, 0.5, y)
    expected = np.zeros_like(y)
    for i, g in enumerate(s.idx.proteins):
        off = int(s.idx.offset_y[i])
        E = s.p["E_i"][i]
        for j, _site in enumerate(s.idx.sites[i]):
            x = y[off + 2 + j]
            delta = E * x / (1 + x) - E * x  # change of the deacetylation flux X -> P
            expected[off + 2 + j] -= delta
            expected[off + 1] += delta
    np.testing.assert_allclose(d_new - d_ref, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.skipif(__import__("os").environ.get("PHOSKINTIME_E2E") != "1",
                    reason="end-to-end runner run: set PHOSKINTIME_E2E=1")
def test_a_run_with_its_own_mechanism_file(tmp_path):
    """--mechanism: the fit runs on the file's reactions (the SBML of the PEtab problem has them), the model
    specification records the file with its sha256, and the rebuilt problem's objective at θ̂ is the run's."""
    from tests.synthetic_network import run_networkmodel

    out, conf, rc = run_networkmodel(tmp_path, flags=["--mechanism", str(EXAMPLE)])
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    spec = json.loads((out / "model_spec" / "spec.json").read_text())
    rec = spec["inputs"]["mechanism"]
    assert Path(rec["path"]).name == EXAMPLE.name and rec["sha256"] == mc.load(EXAMPLE).sha256
    xml = (out / "problem" / "petab_v1" / "model.xml").read_text(encoding="utf-8")
    assert "rx_deacetylation_" in xml and "rx_dephosphorylation_" not in xml
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["effective_settings"]["options"]["mechanism"] == str(EXAMPLE.resolve())


# ---- format 2: [forms] and the converter of format-1 files (mechanism v2, step 5) ---------------------------------

def _as_format_1(text: str) -> str:
    """A shipped format-2 file as v0.7.1 wrote it: format 1, no [forms], no [[parameters]]."""
    head = text.split("\n# ---- parameter bounds", 1)[0]
    head = head.replace('format = "phoskintime-mechanism/2"', 'format = "phoskintime-mechanism/1"')
    a = head.index("\n[forms]\n")
    b = head.index("\n[ptm]\n")
    return head[:a] + head[b:] + "\n"


@pytest.mark.parametrize("family,sets", [("distributive", "singletons"), ("sequential", "prefixes"),
                                         ("combinatorial", "subsets"), ("saturation", "singletons")])
def test_the_converter_gives_the_shipped_file(tmp_path, family, sets):
    shipped = mc.load(mc.MODELS_DIR / f"{family}.toml")
    old = tmp_path / "old.toml"
    old.write_text(_as_format_1((mc.MODELS_DIR / f"{family}.toml").read_text()))
    with pytest.raises(mc.MechanismError, match="mechanism convert"):
        mc.load(old)
    new = mc.convert(old, tmp_path / "new.toml")
    m = mc.load(new)
    assert m.forms.sets == sets and m.family == family and m.model_code == shipped.model_code
    def texts(mech):  # a rule's parsed tree compares by identity: compare its text
        return {g: tuple(getattr(e, "text", e) for e in (r.lower, r.upper, r.lower_without_data, r.upper_without_data))
                for g, r in mech.bounds.items()}

    assert m.reactions == shipped.reactions and texts(m) == texts(shipped) and m.groups == shipped.groups
    with pytest.raises(mc.MechanismError, match="exists"):
        mc.convert(old, new)
    with pytest.raises(mc.MechanismError, match="nothing to convert"):
        mc.convert(new, tmp_path / "again.toml")


def test_the_converter_command(tmp_path):
    from typer.testing import CliRunner

    from phoskintime.config.cli import app

    old = tmp_path / "old.toml"
    old.write_text(_as_format_1((mc.MODELS_DIR / "sequential.toml").read_text()))
    r = CliRunner().invoke(app, ["mechanism", "convert", str(old), "--overwrite"])
    assert r.exit_code == 0, r.output
    assert mc.load(old).forms.sets == "prefixes"
    r = CliRunner().invoke(app, ["mechanism", "convert", str(old), "--overwrite"])
    assert r.exit_code == 1 and "nothing to convert" in r.output


def test_a_custom_family_label_needs_its_own_parameters(tmp_path):
    text = BASE.replace('family = "distributive"', 'family = "mine"')
    m = mc.load(_write(tmp_path, text))
    assert m.model_code is None and m.forms.sets == "singletons" and m.bounds
    bare = text.split("\n# ---- parameter bounds", 1)[0] + "\n"
    m = mc.load(_write(tmp_path, bare))
    with pytest.raises(mc.MechanismError, match="declare \\[\\[parameters\\]\\]"):
        mc.bound_rules_of(m)
    assert mc.for_run(str(_write(tmp_path, text)), 2).model_code is None  # a custom label is not a family switch


def test_a_held_value_needs_its_provenance(tmp_path):
    """Owner decision Q7: no default label; a mechanism file's held value says where it comes from."""
    import re as _re

    from phoskintime.networkmodel.model import mechanism as M

    text = (M.MODELS_DIR / "examples" / "site_weighted_activity.toml").read_text()
    # beta0 held at a number instead of KinOpt's β
    held = _re.sub(r'(id = "beta0"(?:(?!\[\[).)*?)value = "kinopt_beta"', r"\1value = 0.5", text, count=1, flags=_re.S)
    assert held != text
    (tmp_path / "a.toml").write_text(held)
    with pytest.raises(M.MechanismError, match="say where it comes from: value_source"):
        M.load(tmp_path / "a.toml")
    ok = held.replace("value = 0.5", 'value = 0.5\nvalue_source = { label = "estimate", reason = "half" }', 1)
    (tmp_path / "b.toml").write_text(ok)
    assert M.load(tmp_path / "b.toml").declared["beta0"]["value_source"] == {"provenance": "estimate", "reason": "half"}
    bad = held.replace("value = 0.5", 'value = 0.5\nvalue_source = "user"', 1)
    (tmp_path / "c.toml").write_text(bad)
    with pytest.raises(M.MechanismError, match="'user' is not a label"):
        M.load(tmp_path / "c.toml")
