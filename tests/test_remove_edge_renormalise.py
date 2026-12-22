"""``remove_edge`` and its ``renormalise`` option (KNOWN_ISSUES V56; owner decision, no-hardcoding run round 3).

"remove_edge doesn't renormalise by default: the removed kinase's contribution is lost, which is the knockout
meaning. Add renormalise = true as an explicit option meaning 'the remaining kinases take over its share'."

On small synthetic networks, for a kinase edge (``S_<site>``) and a TF edge (``TFinput_<gene>``), with plain weights
and with weights fitted under λ option 4 (``fit.dirichlet``: ``w = s · sign · v / Σ_row v``):

- the default is today's ``remove_edge`` bit for bit (the SBML text of the algorithm before the option, kept here
  as ``_before``), and its meaning: the removed term is zero, the other weights are exactly the model's (under λ
  option 4: their fitted ``v / Σ_row v``, the removed edge's v still counted), the TF degree is kept;
- ``renormalise = true``: the remaining weights are multiplied by ``Σ_row |w| / Σ_rest |w|`` (signs kept), so the
  row sums to its total Σ|w| again, at any v (a posterior draw moves the factor too);
- an edge that is the only one of its row, or whose other edges all have weight 0, is refused with renormalise;
- the option is recorded in the spec (and so in the experiment bundle) only when true, so every spec written before
  it is the same text; the Explorer, the web app's variant syntax and the conditions table read it or refuse it.

The CLI/API equivalence of the option is in ``tests/test_cli_equivalence.py`` (``test_simulate_remove_edge_renormalise``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from phoskintime.networkmodel import sim
from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.sim import conformance
from phoskintime.networkmodel.sim.experiments import Experiment, Perturbation, SpecError, apply_structure

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = conformance.GOLDEN / "distributive.xml"
LIKELIHOOD = M.MODELS_DIR.parent / "configs" / "priors_likelihood.toml"
TIMES = (0.0, 5.0, 30.0, 120.0)

#: sha256 (first 16 hex) of ``apply_structure`` on the golden distributive model at 9818788, before the option
BEFORE_GOLDEN = {("kinase", "MAPK1", "EGFR_T_693"): "9ebcdd428139abcf", ("tf", "MAPK1", "EGFR"): "1cab3a21f11754e1"}


def _before(model, perturbations) -> str:
    """``apply_structure`` for ``remove_edge`` as it was at 9818788 (before ``renormalise``): the regulator's drivers
    in the rule replaced by ``0 dimensionless * driver``."""
    import libsbml

    from phoskintime.networkmodel.sim.experiments import _edge_rule

    doc = libsbml.readSBMLFromString(model.sbml)
    m = doc.getModel()
    for p in perturbations:
        rules = {r.getVariable(): libsbml.formulaToL3String(r.getMath()) for r in m.getListOfRules() if r.isAssignment()}
        var, drivers = _edge_rule(p, model, rules)
        node = m.getAssignmentRule(var).getMath().deepCopy()
        for d in drivers:
            node.replaceIDWithFunction(d, libsbml.parseL3FormulaWithModel(f"0 dimensionless * {d}", m))
        m.getAssignmentRule(var).setMath(node)
    return libsbml.writeSBMLToString(doc)


def _sbml(tmp_path, mechanism=None) -> str:
    """The SBML model of the synthetic example project, with the given mechanism file (λ option 4) or the preset."""
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    conf = api.write_example(tmp_path / "proj")
    args = [] if mechanism is None else ["--mechanism", str(mechanism), "--prior-file", str(LIKELIHOOD),
                                         "--observation-model", "log_fc_gaussian"]
    prob = api.problem(conf, args, work_dir=tmp_path / "w")
    m = model_of(prob.sys)
    m.set_parameters(prob.sys)
    return m.sbml


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """plain: the example's preset; kinase / tf: λ option 4 on the kinase or the TF network. The example's rows:
    B_Y_4 <- K1 (0.7), K2 (0.3); A_S_1 <- K1 alone; A_S_2 <- K1 (1), K2 (0); B <- A (-0.35), T1 (0.3), deg 0.65
    A <- T1 alone (A <- T2 and K1 <- T3 left with V29: T2 and T3 have no data and no regulator)."""
    root = tmp_path_factory.mktemp("remove_edge")
    out = {"plain": _sbml(root / "plain"),
           "kinase": _sbml(root / "kinase", M.MODELS_DIR / "examples" / "dirichlet_weights.toml"),
           "tf": _sbml(root / "tf", M.MODELS_DIR / "examples" / "dirichlet_tf_weights.toml")}
    return {k: sim.FittedModel.from_sbml(v) for k, v in out.items()}


KINASE_EDGE = dict(kinase="K1", site="B_Y_4")
TF_EDGE = dict(tf="A", gene="B")
#: (model, edge, the rule, the w ids of the row (removed first) or None for plain weights)
CASES = [
    ("plain", KINASE_EDGE, "S_B_Y_4", None),
    ("plain", TF_EDGE, "TFinput_B", None),
    ("kinase", KINASE_EDGE, "S_B_Y_4", ("w_site_kinases_B_Y_4_K1", "w_site_kinases_B_Y_4_K2")),
    ("tf", TF_EDGE, "TFinput_B", ("w_regulators_B_A", "w_regulators_B_T1")),
]


def _rr(sbml: str, values: dict | None = None):
    import roadrunner

    rr = roadrunner.RoadRunner(sbml)
    for k, v in (values or {}).items():
        rr[k] = v
    return rr


def _plain_weights(model, var):
    """The (number, driver) pairs of a plain rule, in order: [(0.7, Kt_K1), (0.3, Kt_K2)] for S_B_Y_4."""
    f = model.rules()[var]
    return [(float(w), d) for w, d in re.findall(r"(-?[0-9.]+) dimensionless \* (\w+)", f)]


# ---- the default: the contribution is lost ------------------------------------------------------------------------
@pytest.mark.parametrize("edge, digest", [
    (Perturbation("remove_edge", kinase="MAPK1", site="EGFR_T_693"), BEFORE_GOLDEN[("kinase", "MAPK1", "EGFR_T_693")]),
    (Perturbation("remove_edge", tf="MAPK1", gene="EGFR"), BEFORE_GOLDEN[("tf", "MAPK1", "EGFR")]),
])
def test_the_default_is_todays_remove_edge_on_the_golden_model(edge, digest):
    model = sim.load(GOLDEN)
    for p in (edge, dataclasses.replace(edge, renormalise=False)):
        text = apply_structure(model, [p])
        assert hashlib.sha256(text.encode()).hexdigest()[:16] == digest
        assert text == _before(model, [p])


@pytest.mark.parametrize("name, edge, var, w_ids", CASES)
def test_the_default_is_todays_remove_edge_bit_for_bit(models, name, edge, var, w_ids):
    model = models[name]
    p = Perturbation("remove_edge", **edge)
    assert apply_structure(model, [p]) == _before(model, [p])
    assert apply_structure(model, [Perturbation("remove_edge", **edge, renormalise=False)]) == _before(model, [p])
    a = sim.simulate(model, Experiment("x", (p,), TIMES)).trajectories
    b = sim.simulate(model, Experiment("x", (Perturbation("remove_edge", **edge, renormalise=False),), TIMES)).trajectories
    assert np.array_equal(a["value"].to_numpy(), b["value"].to_numpy())


@pytest.mark.parametrize("name, edge, var, w_ids", CASES)
def test_the_default_loses_the_contribution_and_keeps_the_other_weights(models, name, edge, var, w_ids):
    model = models[name]
    base, cut = _rr(model.sbml), _rr(apply_structure(model, [Perturbation("remove_edge", **edge)]))
    deg = 0.65 if var.startswith("TFinput") else 1.0  # the TF degree is kept
    if w_ids is None:
        (_, d_removed), (w_rest, d_rest) = _plain_weights(model, var)
        assert cut[var] == pytest.approx(w_rest * cut[d_rest] / deg, rel=1e-12)
    else:
        removed, rest = w_ids
        assert cut[rest] == base[rest]  # the fitted weight itself, exactly
        assert cut[var] == pytest.approx(cut[rest] * cut[d_of(var, rest)] / deg, rel=1e-12)
        # at another v (a posterior draw): the remaining w is still s · v_rest / Σ_row v, the removed v counted
        v = {k: model.parameters[k] * f for k, f in zip(_v_ids(w_ids), (2.0, 0.5))}
        moved = _rr(apply_structure(model, [Perturbation("remove_edge", **edge)]), v)
        vr, vk = (v[k] for k in _v_ids(w_ids))
        scale = sum(abs(base[w]) for w in w_ids)
        assert abs(moved[rest]) == pytest.approx(scale * vk / (vr + vk), rel=1e-12)


def d_of(var, w_id):
    """The driver of a λ-4 weight in its rule (``w * driver``)."""
    return {"w_site_kinases_B_Y_4_K2": "Kt_K2", "w_regulators_B_T1": "TFD_T1"}[w_id]


def _v_ids(w_ids):
    return [w.replace("w_", "v_", 1) for w in w_ids]


def test_at_the_centre_the_fitted_and_the_plain_weights_lose_the_same_edge(models):
    """λ option 4 at its start (v at the given shares) is the plain network: the default removal gives the same
    trajectories on both."""
    p = Perturbation("remove_edge", **KINASE_EDGE)
    a = sim.simulate(models["plain"], Experiment("x", (p,), TIMES)).trajectories
    b = sim.simulate(models["kinase"], Experiment("x", (p,), TIMES)).trajectories
    np.testing.assert_allclose(a["value"].to_numpy(), b["value"].to_numpy(), rtol=1e-10)


# ---- renormalise = true: the remaining edges take over the share --------------------------------------------------
@pytest.mark.parametrize("name, edge, var, w_ids", CASES)
def test_renormalise_keeps_the_row_total_and_the_signs(models, name, edge, var, w_ids):
    model = models[name]
    p = Perturbation("remove_edge", **edge, renormalise=True)
    text = apply_structure(model, [p])
    assert f"renormalise_{var}" in sim.FittedModel.from_sbml(text).rules()
    base, cut = _rr(model.sbml), _rr(text)
    deg = 0.65 if var.startswith("TFinput") else 1.0
    factor = cut[f"renormalise_{var}"]
    if w_ids is None:
        (w_removed, _), (w_rest, d_rest) = _plain_weights(model, var)
        total = abs(w_removed) + abs(w_rest)
        assert factor == pytest.approx(total / abs(w_rest), rel=1e-12)
        assert abs(factor * w_rest) == pytest.approx(total, rel=1e-12) and np.sign(factor * w_rest) == np.sign(w_rest)
        assert cut[var] == pytest.approx(factor * w_rest * cut[d_rest] / deg, rel=1e-12)
        return
    removed, rest = w_ids
    total = abs(base[removed]) + abs(base[rest])
    assert abs(factor * cut[rest]) == pytest.approx(total, rel=1e-12)
    assert np.sign(factor * cut[rest]) == np.sign(base[rest])
    assert cut[var] == pytest.approx(factor * cut[rest] * cut[d_of(var, rest)] / deg, rel=1e-12)
    # at another v the factor follows: w_rest · factor = s · sign · v_rest / Σ_rest v = s · sign (one edge left)
    v = {k: model.parameters[k] * f for k, f in zip(_v_ids(w_ids), (2.0, 0.5))}
    moved = _rr(text, v)
    assert abs(moved[f"renormalise_{var}"] * moved[rest]) == pytest.approx(total, rel=1e-12)
    assert moved[var] == pytest.approx(np.sign(base[rest]) * total * moved[d_of(var, rest)] / deg, rel=1e-12)


@pytest.mark.parametrize("name, edge, var, w_ids", CASES)
def test_renormalise_changes_the_prediction_and_the_default_does_not_renormalise(models, name, edge, var, w_ids):
    model = models[name]
    lost = sim.simulate(model, Experiment("x", (Perturbation("remove_edge", **edge),), TIMES)).trajectories
    took = sim.simulate(model, Experiment("x", (Perturbation("remove_edge", **edge, renormalise=True),),
                                          TIMES)).trajectories
    target = "X_B_Y_4" if var.startswith("S_") else "R_B"
    pick = lambda t: t[(t.variable == target) & (t.time > 0)]["value"].to_numpy()  # noqa: E731
    assert not np.allclose(pick(lost), pick(took))


def test_the_only_edge_of_a_row_is_refused_with_renormalise(models):
    """A row with one edge left. With V29's default the example's K1 <- T3 and A <- T2 left (T2, T3: no data, no
    regulator), so A <- T1 is now the single-TF row."""
    model = models["plain"]
    for before, edge, why in (((), dict(kinase="K1", site="A_S_1"), "the only kinase of the site"),
                              ((), dict(kinase="K1", site="A_S_2"), "other edges all have weight 0"),
                              ((), dict(tf="T1", gene="A"), "the only TF of the gene")):
        with pytest.raises(SpecError, match=why) as err:
            apply_structure(model, [*before, Perturbation("remove_edge", **edge, renormalise=True)])
        assert "remove it without renormalise" in str(err.value)
        apply_structure(model, [*before, Perturbation("remove_edge", **edge)])  # the default removes it
    with pytest.raises(SpecError, match="the only kinase of the site"):  # λ option 4 too
        apply_structure(models["kinase"], [Perturbation("remove_edge", kinase="K1", site="A_S_1", renormalise=True)])


def test_a_second_removal_acts_on_the_row_as_the_first_left_it(models):
    model = models["plain"]
    first = Perturbation("remove_edge", kinase="K2", site="B_Y_4", renormalise=True)
    rr = _rr(apply_structure(model, [first]))
    assert rr["S_B_Y_4"] == pytest.approx(1.0 * rr["Kt_K1"], rel=1e-12)  # K1 took over K2's 0.3
    # removing K1 now: no other edge of the row has a weight left
    with pytest.raises(SpecError, match="other edges all have weight 0"):
        apply_structure(model, [first, Perturbation("remove_edge", kinase="K1", site="B_Y_4", renormalise=True)])
    lost_then = [Perturbation("remove_edge", kinase="K2", site="B_Y_4"),
                 Perturbation("remove_edge", kinase="K1", site="B_Y_4", renormalise=True)]
    with pytest.raises(SpecError, match="other edges all have weight 0"):
        apply_structure(model, lost_then)


# ---- the record -----------------------------------------------------------------------------------------------------
def test_the_spec_records_the_option_only_when_true(tmp_path, models):
    for name in conformance.MODELS:  # every golden spec reads and writes back to the same text
        path = conformance.GOLDEN / f"{name}.experiments.json"
        assert sim.write_spec(sim.read_spec(path), tmp_path / "x.json").read_text() == path.read_text()
    e = Experiment("both", (Perturbation("remove_edge", **KINASE_EDGE),
                            Perturbation("remove_edge", **TF_EDGE, renormalise=True)), TIMES)
    d = e.to_dict()
    assert "renormalise" not in d["perturbations"][0] and d["perturbations"][1]["renormalise"] is True
    assert Experiment.from_dict(json.loads(json.dumps(d))) == e
    from phoskintime.networkmodel.sim.bundle import read_bundle, write_bundle

    res = sim.simulate(models["plain"], e)
    back = read_bundle(write_bundle(res, tmp_path / "x.pke.zip"))
    assert [p.renormalise for p in back["experiments"][0].perturbations] == [False, True]


def test_the_option_is_checked():
    with pytest.raises(SpecError, match="renormalise is an option of remove_edge only"):
        Perturbation("knockout", "K1", renormalise=True)
    with pytest.raises(SpecError, match="renormalise must be true or false"):
        Perturbation("remove_edge", kinase="K1", site="B_Y_4", renormalise="yes")
    with pytest.raises(SpecError, match="renormalise must be true or false"):
        Experiment.from_dict({"format": sim.experiments.SPEC_FORMAT, "name": "x", "perturbations": [
            {"kind": "remove_edge", "kinase": "K1", "site": "B_Y_4", "renormalise": 1}]})


def test_the_docs_examples_run(tmp_path):
    """The in-silico page's two remove_edge experiments, on the golden distributive model."""
    page = (ROOT / "docs" / "Documentation" / "experiments.md").read_text(encoding="utf-8")
    blocks = [json.loads(b) for b in re.findall(r"```json\n(.*?)```", page, flags=re.S) if "remove_edge" in b]
    assert blocks, "the page has no remove_edge example"
    experiments = [Experiment.from_dict(d) for b in blocks for d in (b if isinstance(b, list) else [b])]
    assert {p.renormalise for e in experiments for p in e.perturbations if p.kind == "remove_edge"} == {False, True}
    res = sim.simulate(sim.load(GOLDEN), experiments)
    assert res.trajectories.scenario.nunique() == len(experiments)


# ---- where else remove_edge is declared -----------------------------------------------------------------------------
def test_the_explorer_passes_the_option(models):
    from phoskintime.networkmodel.app.explorer import abbreviation, build_experiments, describe, short_name

    spec = {"preset": "custom", "edges": [{"kinase": "K1", "site": "B_Y_4", "renormalise": True},
                                          {"tf": "A", "gene": "B"}]}
    exps = build_experiments(models["plain"], spec, TIMES)
    edges = [p for p in exps[-1].perturbations if p.kind == "remove_edge"]
    assert [p.renormalise for p in edges] == [True, False]
    assert "(renormalised)" in describe(spec) and short_name(spec).count("-rn") == 1
    assert "renormalised" in abbreviation(spec)[1]
    plain = {"preset": "custom", "edges": [{"kinase": "K1", "site": "B_Y_4"}]}
    assert "renormalis" not in describe(plain) + short_name(plain) + " ".join(abbreviation(plain))
    with pytest.raises(SpecError, match="renormalise must be true or false"):
        build_experiments(models["plain"], {"preset": "custom", "edges": [
            {"kinase": "K1", "site": "B_Y_4", "renormalise": "true"}]}, TIMES)


def test_the_variant_syntax_and_a_condition_read_the_option():
    from phoskintime.networkmodel.data.conditions import parse_perturbations
    from phoskintime.networkmodel.sim.panels_bundle import structural_spec

    got = structural_spec("MAPK1->EGFR_T_693, renormalise:MAPK1->EGFR_T_693, renormalise:tf:MYC->ABL2")
    assert [v for v, _, _ in got] == ["no_MAPK1_EGFR_T_693", "no_MAPK1_EGFR_T_693_renormalised",
                                      "no_tf_MYC_ABL2_renormalised"]
    assert [ps[0].renormalise for _, _, ps in got] == [False, True, True]
    assert (got[2][2][0].tf, got[2][2][0].gene) == ("MYC", "ABL2")
    assert parse_perturbations("MAPK1->EGFR_T_693")[0].renormalise is False
    # a condition reads the option too (KNOWN_ISSUES V61, owner decision): tests/test_condition_remove_edge.py
    for cell in ("renormalise:MAPK1->EGFR_T_693",
                 '[{"kind": "remove_edge", "tf": "MYC", "gene": "ABL2", "renormalise": true}]'):
        assert parse_perturbations(cell)[0].renormalise is True
