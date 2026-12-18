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


@pytest.mark.parametrize("family", sorted(mc.FAMILIES))
def test_every_builtin_file_loads(family):
    m = mc.load(mc.MODELS_DIR / f"{family}.toml")
    assert m.family == family and m.ptm["name"] == "phosphorylation" and len(m.sha256) == 64


def _write(tmp_path, text: str) -> Path:
    p = tmp_path / "m.toml"
    p.write_text(text, encoding="utf-8")
    return p


BASE = (mc.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")


@pytest.mark.parametrize("edit, message", [
    (lambda t: t.replace('format = "phoskintime-mechanism/1"', 'format = "x/0"'), "format must be"),
    (lambda t: t.replace('family = "distributive"', 'family = "zigzag"'), "family must be one of"),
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
