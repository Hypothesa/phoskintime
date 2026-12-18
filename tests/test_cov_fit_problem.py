"""phoskintime.networkmodel.fit.problem on the synthetic example: the refusals of a rebuild that is not the
fitted problem, and the post-hoc checks of the other fit-side modules (time_resolved, empirical Bayes, noise)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.run import api
from phoskintime.networkmodel.fit import problem as pm
from tests.cov_fit_helpers import ROOT, isolated_runtime


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    base = tmp_path_factory.mktemp("cov_fit_problem")
    with isolated_runtime():
        yield api.write_example(base / "project", n_starts=1, cores=1)


def test_a_finalised_problem_keeps_its_layout(project, tmp_path):
    from types import SimpleNamespace

    with isolated_runtime():
        prob = api.problem(project, work_dir=tmp_path / "w")
    assert prob.n_hyper == 0 and prob.n_model == max(s.stop for s in prob.slices.values())
    assert prob.idx is prob.net.idx and prob.numpy_unsupported() == []
    with pytest.raises(pm.ModelSpecError, match="finalize ran twice"):
        prob.finalize(prob.prior)
    with pytest.raises(ValueError, match="changes the θ layout"):
        prob.set_prior(SimpleNamespace(n_hyper=1))
    value = prob.value(prob.theta_start)
    prob.set_prior(prob.prior.independent())
    assert prob.value(prob.theta_start) == pytest.approx(value, rel=1e-12)  # no pools: the same prior


def test_files_of_the_model_specification_serialise_numpy():
    value = json.loads(pm._json_bytes({"a": np.arange(2), "b": np.float32(0.5), "p": Path("x/y")}))
    assert value == {"a": [0, 1], "b": 0.5, "p": "x/y"}
    with pytest.raises(TypeError, match="not JSON serialisable"):
        pm._json_bytes({"o": object()})


@pytest.mark.parametrize("value, recorded, ok", [(1.0 + 1e-10, 1.0, True), (1.0 + 1e-6, 1.0, False),
                                                 (float("nan"), 1.0, False), (1e6 + 1e-3, 1e6, True)])
def test_the_rebuild_check_is_relative(value, recorded, ok):
    if ok:
        pm.check_rebuild(value, recorded, what="f")
    else:
        with pytest.raises(pm.ModelSpecError, match="Rebuild check failed: f is"):
            pm.check_rebuild(value, recorded, what="f")


# ----------------------------------------------------------------------------------------------------- time_resolved
def test_the_continuous_grid_must_end_after_its_start():
    from phoskintime.networkmodel.sim import time_resolved as tr

    knots = np.array([0.0, 1.0, 10.0])
    obs = {"protein": [0.0, 1.0, 10.0], "rna": [4.0], "phospho": [0.0]}
    k_times, labels, c_times, t_end = tr.time_sets(knots, obs, n_log=5, n_lin=3)
    assert t_end == 10.0 and c_times[0] == 0.0 and c_times[-1] == 10.0 and 4.0 in k_times
    assert any("obs_rna" in x for x in labels)
    with pytest.raises(ValueError, match="must be after the first time point"):
        tr.time_sets(knots, obs, t_end=0.0)


def test_the_export_must_reproduce_the_fits_solve(caplog, monkeypatch):
    from types import SimpleNamespace

    from phoskintime.networkmodel.sim import time_resolved as tr

    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    model = SimpleNamespace(run_dir="r", fit_reference=(np.array([0.0, 1.0]), y))
    ev = {"time": np.array([0.0, 1.0]), "y": y.copy()}
    assert tr.fit_check(model, ev)["max_abs_diff"] == 0.0
    assert tr.fit_check(SimpleNamespace(run_dir="r", fit_reference=None), ev) == {"reference": None}
    with pytest.raises(RuntimeError, match="no fit solver time"):
        tr.fit_check(model, {"time": np.array([7.0]), "y": y[:1]})
    with pytest.raises(RuntimeError, match="does not reproduce the fit's solve"):
        tr.fit_check(model, {"time": ev["time"], "y": y * 2})
    # between the agreement bound and the stop bound: exported, with a warning
    near = y.copy()
    near[1, 1] += 0.5 * (tr.FIT_AGREEMENT_REL + tr.FIT_CHECK_REL) * np.abs(y).max()
    monkeypatch.setattr(tr.logger, "propagate", True)
    with caplog.at_level(logging.WARNING):
        out = tr.fit_check(model, {"time": ev["time"], "y": near})
    assert not out["within_bound"] and "differ from the fit's solve" in caplog.text


def test_an_unknown_model_code_is_not_exported(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from phoskintime.networkmodel.sim import time_resolved as tr
    from phoskintime.networkmodel.exchange import sbml

    monkeypatch.setattr(sbml, "fitted_plan", lambda run: (None, None, {}, SimpleNamespace()))
    monkeypatch.setattr("phoskintime.networkmodel.run.run_settings.load_run_settings", lambda run: {"model_code": 3})
    with pytest.raises(ValueError, match="Unknown model_code 3"):
        tr.load_run(tmp_path)


# ------------------------------------------------------------------------------------------------- PEtab export forms
def _export(project, tmp_path, *flags, **kw):
    from phoskintime.networkmodel.exchange import petab

    prob = api.problem(project, list(flags), work_dir=tmp_path / "w")
    eff = {**prob.settings, "baseline_times": dict(prob.sys.baseline_times), "model_code": 0}
    ref = petab.export_problem(prob, prob.theta_start, tmp_path / "v1", eff=eff, **kw)
    return prob, ref, petab


def test_steady_state_runs_export_as_pre_equilibration(project, tmp_path):
    with isolated_runtime():
        prob, ref, petab = _export(project, tmp_path, "--initial-condition-policy", "steady_state_all")
        assert ref["observable_self_check_max_rel"] <= 1e-10
        assert ref["objective_at_theta_hat"] == pytest.approx(prob.value(prob.theta_start), rel=1e-10)
    conditions = pd.read_csv(tmp_path / "v1" / "conditions.tsv", sep="\t").set_index("conditionId")
    assert conditions["preeq_flag"].to_dict() == {"c_pre": 1.0, "c0": 0.0}
    meas = pd.read_csv(tmp_path / "v1" / "measurements.tsv", sep="\t")
    assert set(meas["preequilibrationConditionId"]) == {"c_pre"}
    obs = pd.read_csv(tmp_path / "v1" / "observables.tsv", sep="\t")
    referenced = obs[obs["observableFormula"].str.contains("ref_")]
    # protein and phospho fold changes divide by the rest-point reference; mRNA by R4
    assert len(referenced) == (~obs["observableId"].str.startswith("obs_mrna")).sum()


def test_pooled_fixed_tau_exports_the_members_correlation(project, tmp_path):
    text = (ROOT / "configs" / "priors_lognormal.toml").read_text(encoding="utf-8")
    priors = tmp_path / "fixed_tau.toml"
    priors.write_text(text.replace("[group.D_i]\n", '[group.D_i]\npooling = "fixed_tau"\n'), encoding="utf-8")
    with isolated_runtime():
        prob, ref, petab = _export(project, tmp_path, "--prior-file", priors, log_parameters=True)
        assert prob.n_hyper >= 1 and prob.numpy_unsupported() == []
        pairs = json.loads((tmp_path / "v1" / petab.CORRELATION_FILE).read_text())["prior_correlation"]
        table = pd.read_csv(tmp_path / "v1" / "parameters.tsv", sep="\t")
        for a, b, rho in pairs:
            assert a.startswith("ln_D_") and b.startswith("ln_D_") and {a, b} <= set(table["parameterId"])
            assert 0.0 < rho < 1.0
        problem, _settings = petab.load_sbmlsim(petab.convert(tmp_path / "v1", tmp_path / "v2"))
        assert problem.prior_correlation is not None
        # a later export of the same folder without pooling removes the correlation
        plain = api.problem(project, work_dir=tmp_path / "w2")
        petab.export_problem(plain, plain.theta_start, tmp_path / "v1",
                             eff={**plain.settings, "baseline_times": dict(plain.sys.baseline_times), "model_code": 0})
        assert not (tmp_path / "v1" / petab.CORRELATION_FILE).exists()
        penalty = prob.prior.mode
        object.__setattr__(prob.prior, "mode", "likelihood")
        try:
            assert prob.numpy_unsupported() and petab.refused_settings(prob.settings, {}, prob.prior)
            with pytest.raises(SystemExit, match="PEtab export refused"):
                petab._refuse(prob.settings, {}, prob.prior)
        finally:
            object.__setattr__(prob.prior, "mode", penalty)


@pytest.mark.parametrize("formula, value", [("max(a - 5, 0.5) / b", 0.25), ("-a * 2 + b", -2.0), ("a / 0", np.inf)])
def test_observable_formulas_are_evaluated_without_eval(formula, value):
    import ast

    from phoskintime.networkmodel.exchange.petab import _eval

    assert _eval(formula, {"a": 2.0, "b": 2.0}, ast) == value
    with pytest.raises(ValueError, match="unsupported observable formula"):
        _eval("a if a else b", {"a": 1.0}, ast)
