"""T2.3 (#83): a delayed assignment, the linear chain trick (``delay = { mean, stages }`` in [[assignments]]).

``models/examples/delayed_transcription.toml``: the transcription reads synthDelayed, the synthesis passed through 3
first-order stages with mean delay tau_tx. The model stays an ODE system (roadrunner refuses SBML delay()).
"""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.model import assignments as A
from phoskintime.networkmodel.model import mechanism as M
from tests.policy_pin import pin_data
from tests.test_examples_t1_t3 import _rr

FILE = M.MODELS_DIR / "examples" / "delayed_transcription.toml"


def _state_rates(rr, ids, h: float = 1e-6) -> dict:
    """d/dt of ``ids`` at the current time, by a forward difference over a step h (roadrunner integrates the stages)."""
    t0 = rr.model.getTime()
    before = {i: rr[i] for i in ids}
    rr.integrator.absolute_tolerance, rr.integrator.relative_tolerance = 1e-14, 1e-12
    rr.simulate(t0, t0 + h, 2)
    return {i: (rr[i] - before[i]) / h for i in ids}


def _genes(rr) -> list[str]:
    return [s[2:] for s in rr.model.getFloatingSpeciesIds() if s.startswith("R_")]


def _write(tmp_path, **edit) -> "pathlib.Path":  # noqa: F821
    text = FILE.read_text(encoding="utf-8")
    for old, new in edit.items():
        assert old.replace("_", " ") in text or old in text
        text = text.replace(old, new)
    path = tmp_path / "delayed.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_file_declares_a_three_stage_delay():
    mech = M.load(FILE)
    delayed = [a for a in mech.assignments if a.delay]
    assert [(a.id, a.per, a.delay) for a in delayed] == [("synthDelayed", "protein", ("{tau_tx}", 3))]
    assert mech.declared["tau_tx"]["estimate"] is True
    assert {"delay": {"mean": "{tau_tx}", "stages": 3}}.items() <= next(
        r for r in A.records(mech.assignments) if r["id"] == "synthDelayed").items()


def test_the_chain_is_rate_rules_starting_at_the_input(tmp_path):
    rr = _rr(tmp_path, "delayed_transcription", tau_tx=10.0)
    ids = set(rr.model.getGlobalParameterIds())
    for g in _genes(rr):
        stages = A.stage_ids(f"synthDelayed_{g}", 3)
        assert set(stages) <= ids
        for z in stages:  # each stage starts at the synthesis at t0: a gene at rest stays at rest
            assert rr[z] == pytest.approx(rr[f"synth_{g}"], rel=1e-12)
        assert rr[f"synthDelayed_{g}"] == pytest.approx(rr[stages[-1]], rel=1e-15)
    stages = [z for g in _genes(rr) for z in A.stage_ids(f"synthDelayed_{g}", 3)]
    assert all(abs(r) < 1e-8 for r in _state_rates(rr, stages).values())


def test_the_chain_follows_its_equations(tmp_path):
    rr = _rr(tmp_path, "delayed_transcription", tau_tx=10.0)
    rr.simulate(0.0, 7.0, 8)
    k = 3 / 10.0
    for g in _genes(rr):
        z = A.stage_ids(f"synthDelayed_{g}", 3)
        prev = [f"synth_{g}", *z[:-1]]
        expect = {zi: k * (rr[pi] - rr[zi]) for zi, pi in zip(z, prev)}
        expect[f"R_{g}"] = rr[f"synthDelayed_{g}"] - rr[f"B_{g}"] * rr[f"R_{g}"]
        rates = _state_rates(rr, list(expect))
        for i, v in expect.items():
            assert rates[i] == pytest.approx(v, rel=1e-3, abs=1e-9), i


def test_a_short_delay_gives_the_undelayed_model(tmp_path, monkeypatch):
    import tests.test_examples_t1_t3 as T

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    fast = _rr(tmp_path / "a", "delayed_transcription", tau_tx=1e-4)
    monkeypatch.setattr(T, "EXAMPLES", M.MODELS_DIR)
    plain = _rr(tmp_path / "b", "distributive")
    sel = [s for s in fast.timeCourseSelections if s in plain.timeCourseSelections]
    fast.timeCourseSelections = plain.timeCourseSelections = sel
    np.testing.assert_allclose(np.asarray(fast.simulate(0.0, 60.0, 13)), np.asarray(plain.simulate(0.0, 60.0, 13)),
                               rtol=1e-4, atol=1e-8)


def test_the_fit_estimates_the_delay_and_resets_the_chain(tmp_path):
    from phoskintime.networkmodel.run import api

    conf = pin_data(api.write_example(tmp_path / "proj"))
    prob = api.problem(conf, ["--mechanism", str(FILE)], work_dir=tmp_path / "w")
    sl = prob.layout["tau_tx"]
    assert not prob.fixed_mask[sl].any()
    th = np.array(prob.theta_start, dtype=float)
    f0 = prob.value(th)
    assert np.isfinite(f0)
    other = th.copy()
    other[sl] = other[sl] * 3.0
    assert prob.value(other) != pytest.approx(f0, rel=1e-9)
    # the chain starts again at the input of each θ: no state carried from one evaluation to the next
    assert prob.value(th) == pytest.approx(f0, rel=1e-12)


@pytest.mark.parametrize("policy", ["data", "per_layer", "model_defaults"])
def test_the_chain_starts_at_the_current_parameters(tmp_path, policy):
    """At every start the stages are the input at t0 for the θ being evaluated, not the θ the model was built with
    (review of v0.8.0: under "data" the stages kept the build's values)."""
    import re

    from phoskintime.networkmodel.model.params import unpack_params
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    conf = api.write_example(tmp_path / "proj")
    conf.write_text(re.sub(r'(?m)^initial_condition_policy\s*=.*$', f'initial_condition_policy = "{policy}"',
                           conf.read_text(encoding="utf-8")), encoding="utf-8")
    prob = api.problem(conf, ["--mechanism", str(FILE)], work_dir=tmp_path / "w")
    sys = prob.sys
    m = model_of(sys)
    th = np.array(prob.theta_start, dtype=float)
    for scale in (1.0, 3.0):
        raw = th.copy()
        raw[prob.layout["A_i"]] = th[prob.layout["A_i"]] * scale
        n_model = max(int(sl.stop) for sl in prob.layout.values())
        sys.update(**unpack_params(raw[:n_model], prob.layout))
        m.start(sys, float(np.asarray(prob.solver_times)[0]), sys.y0())
        for g in _genes(m.rr):
            for z in A.stage_ids(f"synthDelayed_{g}", 3):
                assert m.rr[z] == pytest.approx(m.rr[f"synth_{g}"], rel=1e-12), (policy, scale, z)


@pytest.mark.parametrize(("delay", "match"), [
    ('{ mean = "{tau_tx}", stages = 0 }', "whole number from 1"),
    ('{ mean = "{tau_tx}", stages = 2.5 }', "whole number from 1"),
    ('{ mean = -1.0, stages = 3 }', "> 0 min"),
    ('{ mean = "{tau_tx}" }', "delay must be"),
    ('{ mean = "{tau_tx}", stages = 3, lag = 1 }', "delay must be"),
])
def test_a_bad_delay_is_refused(tmp_path, delay, match):
    path = _write(tmp_path, **{'delay = { mean = "{tau_tx}", stages = 3 }': f"delay = {delay}"})
    with pytest.raises(M.MechanismError, match=match):
        M.load(path)


def test_k_cannot_be_delayed():
    with pytest.raises(A.AssignmentError, match="K cannot be delayed"):
        A.parse_assignments([{"id": "K", "per": "kinase", "formula": "{ck} * {drive}",
                              "delay": {"mean": "5", "stages": 2}}], "test")


def test_the_sbml_model_validates(tmp_path):
    from phoskintime.networkmodel.exchange.sbml_model import validate_sbml

    rr = _rr(tmp_path, "delayed_transcription", tau_tx=10.0)
    path = next(tmp_path.glob("out_delayed_transcription*"))
    path = path if path.is_file() else next(path.rglob("*.xml"))
    report = validate_sbml(path)
    assert not report.get("errors"), report
    assert rr["tau_tx"] == 10.0


def test_a_run_with_the_delay_fits_and_exports_to_petab(tmp_path):
    """The synthetic network fitted with the delayed file: the run finishes and its PEtab export reproduces the
    predictions at θ̂ (the chain's stages are rate rules there too, so AMICI and sbmlsim simulate them)."""
    from phoskintime.networkmodel.exchange.petab import export
    from tests.synthetic_network import run_networkmodel

    out, _conf, rc = run_networkmodel(tmp_path / "run", flags=["--mechanism", str(FILE)])
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    ref = export(out, tmp_path / "petab")
    assert ref["observable_self_check_max_rel"] <= 1e-10 and ref["rhs_check"]["max_abs_rhs_error"] < 1e-8
    assert 'variable="tau_tx"' not in (tmp_path / "petab" / "model.xml").read_text()
    # the stages are model states, never estimated: a fitted parameter's value would replace its initial assignment
    import pandas as pd

    pars = pd.read_csv(tmp_path / "petab" / "parameters.tsv", sep="\t")
    assert "tau_tx" in set(pars["parameterId"]) and not pars["parameterId"].str.contains(r"Delayed_.*_d\d").any()


def test_sbmlsim_core_starts_the_chain_at_changed_parameters(tmp_path):
    """The sbmlsim engine sets θ as pre-initialisation changes: sbmlsim-core evaluates the stages' initial
    assignments from them, so the chain starts at the input of the θ evaluated (as SbmlModel.start does)."""
    import libsbml
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator

    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    conf = pin_data(api.write_example(tmp_path / "proj"))
    prob = api.problem(conf, ["--mechanism", str(FILE)], work_dir=tmp_path / "w")
    sbml = tmp_path / "model.xml"
    sbml.write_text(model_of(prob.sys).sbml, encoding="utf-8")
    model = libsbml.readSBMLFromFile(str(sbml)).getModel()
    g = next(model.getSpecies(i).getId()[2:] for i in range(model.getNumSpecies())
             if model.getSpecies(i).getId().startswith("R_"))
    base = model.getParameter(f"A_{g}").getValue()
    sim = Simulator()
    starts = []
    for changes in ({}, {f"A_{g}": 3.0 * base}):
        res = sim.simulate(sbml, Simulation(start=0.0, end=1.0, times=[0.0, 1.0], preinit_changes=changes))
        cols, row = list(res.columns), np.asarray(res.values)[0]
        synth = float(row[cols.index(f"synth_{g}")])
        for z in A.stage_ids(f"synthDelayed_{g}", 3):
            assert float(row[cols.index(z)]) == pytest.approx(synth, rel=1e-9)
        starts.append(synth)
    assert starts[1] > 2.0 * starts[0]  # the change reached the input
