"""A second in-process run of the runner on the synthetic example, for the branches the first (test_cov_fit_run) does
not take: empirical-Bayes pooling around sbmlsim fits, network preprocessing, sensitivity analysis, and every step
after the fit that must not fail the run (profiles, posterior, fitted model, bundle) made to fail. Also the runner's
failure records and refusals.
"""
from __future__ import annotations

import functools
import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.cov_fit_helpers import ROOT, isolated_runtime, make_project, run_main

SETTINGS = {"observation_model": '"log_fc_gaussian"', "method": '"mcmc"', "fit_tolerance": "1e-6",
            "sensitivity_analysis": "true"}


def _fails(what):
    def _raise(*a, **k):
        raise RuntimeError(f"made to fail: {what}")

    return _raise


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("cov_fit_branches")
    priors = base / "priors_pooled.toml"
    text = (ROOT / "configs" / "priors_likelihood.toml").read_text(encoding="utf-8")
    priors.write_text(text.replace("[group.D_i]\n", '[group.D_i]\npooling = "empirical_bayes"\n'), encoding="utf-8")
    calls = {}
    with isolated_runtime(), pytest.MonkeyPatch.context() as mp:
        import phoskintime.common.bundle
        from phoskintime.networkmodel.uncertainty import empirical_bayes_sbmlsim as eb
        from phoskintime.networkmodel.uncertainty import posterior_sbmlsim, profiles_sbmlsim, sensitivity
        from phoskintime.networkmodel.exchange import sbml

        mp.setattr(eb, "fit_pools_sbmlsim", functools.partial(eb.fit_pools_sbmlsim, max_iter=2))
        mp.setattr(profiles_sbmlsim, "run_profiles", _fails("profiles"))
        mp.setattr(posterior_sbmlsim, "run_posterior", _fails("laplace"))
        mp.setattr(sbml, "write_fitted_model", _fails("fitted model"))
        mp.setattr(phoskintime.common.bundle, "make_bundle", _fails("bundle"))
        mp.setattr(sensitivity, "run_sensitivity_analysis", lambda **kw: calls.setdefault("sensitivity", kw))
        # several repeats: one can end in sbmlsim's SolverFailed on some hardware (KNOWN_ISSUES V43; it did on CI)
        paths, conf = make_project(base, settings=SETTINGS, priors=priors, n_starts=4, profile=True,
                                   profile_indices="0")
        out = run_main(paths, conf, base / "out", "--enable-network-preprocessing",
                       "--network-preprocessing-keep-self-loops", "--export-fluxes")
        yield {"out": out, "calls": calls, "base": base}


@pytest.fixture(scope="module")
def meta(run):
    return json.loads((run["out"] / "metadata.json").read_text())


def _log(run):
    return "".join(p.read_text(errors="replace") for p in run["out"].rglob("*.log"))


def test_steps_after_the_fit_that_fail_are_logged_and_the_run_finishes(run, meta):
    log = _log(run)
    for text in ("[Profile] Profile likelihood failed.", "[Posterior] Laplace posterior failed.",
                 "[Posterior] MCMC skipped: it starts from the Laplace posterior", "Fitted model not written",
                 "Run bundle not written", "--export-fluxes has no effect", "[Complete] All results saved"):
        assert text in log, text
    assert meta["multistart"]["status"] == "complete" and "posterior" not in meta and "profiles" not in meta
    assert (run["out"] / "scalar_objective.csv").is_file()
    assert not list(run["out"].glob("*.pkt.zip")) and not (run["out"] / "mcmc").exists()


def test_sensitivity_is_run_at_the_fitted_parameters(run, meta):
    kw = run["calls"]["sensitivity"]
    assert kw["seed"] == 3 and kw["metric"] and str(kw["output_dir"]) == str(run["out"])
    theta = np.load(run["out"] / "model_spec" / "theta_hat.npy")
    assert np.all(kw["fitted_params"]["c_k"] > 0) and theta.size >= kw["fitted_params"]["c_k"].size


def test_network_preprocessing_keeps_a_pruned_table_for_the_workers(run):
    pruned = pd.read_csv(run["out"] / "networkpruning" / "pruned_network_for_workers.csv")
    original = pd.read_csv(run["base"] / "in" / "kinase_net.csv")
    genes = {str(g).upper() for g in original["GeneID"]}
    assert 0 < len(pruned) and {str(g).upper() for g in pruned.iloc[:, 0]} <= genes


def test_empirical_bayes_pooling_is_recorded_and_the_final_fit_uses_the_pooled_prior(run, meta):
    pooling = meta["pooling"]
    assert pooling["engine"] == "sbmlsim" and pooling["iterations"] == 2
    assert pooling["status"] in ("converged", "empirical_bayes_not_converged")
    assert pooling["variance_factor"] == 1.0  # likelihood mode
    (name, pool), = pooling["pools"].items()
    assert pool["tau"] > 0 and len(pool["members"]) >= 2 and set(pool["shift_vs_none"]) == set(pool["members"])
    last = pooling["history"][-1]
    assert pool["mu"] == pytest.approx(last["mu"][name]) and pool["tau"] == pytest.approx(last["tau"][name])
    resolved = pd.read_csv(next(run["out"].rglob("priors_resolved.csv")))
    members = resolved[resolved["parameter"].isin(pool["members"])]
    assert len(members) == len(pool["members"])
    work = run["out"] / "empirical_bayes"
    assert {p.name for p in work.iterdir()} == {"none", "iter_01", "iter_02"}
    if not pooling["converged"]:
        assert any(f.startswith("NOT CONVERGED") for f in pooling["flags"])


def test_pre_equilibration_is_recorded_for_the_parameters_on_the_system(tmp_path, monkeypatch):
    from phoskintime.networkmodel.run import api, runner

    with isolated_runtime():
        conf = api.write_example(tmp_path / "project", n_starts=1, cores=1)
        prob = api.problem(conf, ["--initial-condition-policy", "steady_state_all"], work_dir=tmp_path / "work")
        out = tmp_path / "out"
        out.mkdir()
        runner._import_runtime_dependencies()
        monkeypatch.setattr(runner, "logger", logging.getLogger("cov_fit"))
        runner._record_pre_equilibration(str(out), prob.sys, prob.idx)
    pre = json.loads((out / "metadata.json").read_text())["pre_equilibration"]
    assert pre["policy"] == "steady_state_all" and pre["drive_time"] == float(prob.sys.kin.grid[0])
    assert pre["at_steady_state"]["max_abs_rate"] < pre["at_data_state"]["max_abs_rate"]
    table = pd.read_csv(out / "initial_conditions_steady_state.csv")
    assert len(table) == prob.sys.y0().size
    assert np.allclose(table["data_y0"], prob.sys.data_y0()) and np.allclose(table["steady_state_y0"], prob.sys.y0())


# ------------------------------------------------------------------------------------- failure records of the runner
def _args(out, **kw):
    return SimpleNamespace(output_dir=str(out), n_starts=1, seed=3, cores=1, fit_engine="sbmlsim", **kw)


def test_a_failed_fit_is_recorded_without_a_fallback(run, tmp_path, monkeypatch):
    from phoskintime.networkmodel.fit import fit_sbmlsim
    from phoskintime.networkmodel.run import runner

    monkeypatch.setattr(runner, "logger", logging.getLogger("cov_fit"))
    monkeypatch.setattr(fit_sbmlsim, "fit", _fails("fit"))
    (tmp_path / "metadata.json").write_text((run["out"] / "metadata.json").read_text())
    with pytest.raises(RuntimeError, match="made to fail: fit"):
        runner._run_fit_sbmlsim(None, None, _args(tmp_path))
    rec = json.loads((tmp_path / "metadata.json").read_text())["multistart"]
    assert rec["status"] == "failed" and rec["error"] == "RuntimeError: made to fail: fit"
    assert rec["runs_dir"] == "optimization/sbmlsim_runs" and rec["engine"] == "sbmlsim"


def test_a_failed_empirical_bayes_loop_keeps_its_record(run, tmp_path, monkeypatch):
    from phoskintime.networkmodel.uncertainty import empirical_bayes_sbmlsim as eb
    from phoskintime.networkmodel.run import runner
    from phoskintime.networkmodel.uncertainty.empirical_bayes import EmpiricalBayesError

    def _raise(*a, on_iteration=None, **k):
        on_iteration({"status": "running", "iterations": 1})
        assert json.loads((tmp_path / "metadata.json").read_text())["pooling"]["status"] == "running"
        error = EmpiricalBayesError("tau reached the floor")
        error.record = {"status": "empirical_bayes_floor"}
        raise error

    monkeypatch.setattr(runner, "logger", logging.getLogger("cov_fit"))
    monkeypatch.setattr(eb, "fit_pools_sbmlsim", _raise)
    (tmp_path / "metadata.json").write_text((run["out"] / "metadata.json").read_text())
    monkeypatch.setattr("phoskintime.networkmodel.run.run_settings.load_run_settings", lambda *a: {})
    with pytest.raises(EmpiricalBayesError, match="floor"):
        runner._empirical_bayes_pooling_sbmlsim(_args(tmp_path), None, None)
    assert json.loads((tmp_path / "metadata.json").read_text())["pooling"]["status"] == "empirical_bayes_floor"


def test_pooling_prior_settings_the_m_step_cannot_use_are_refused():
    from phoskintime.networkmodel.uncertainty.empirical_bayes import EmpiricalBayesError
    from phoskintime.networkmodel.uncertainty.empirical_bayes_sbmlsim import _kappa

    def prior(**kw):
        return SimpleNamespace(**{"mode": "penalty", "aggregation": "sum", "strength": 0.25,
                                  "calibration": {"kappa_1": 0.25}, **kw})

    assert _kappa(prior()) == 0.5
    assert _kappa(prior(mode="likelihood", strength=1.0)) == 1.0
    with pytest.raises(EmpiricalBayesError, match="needs strength 1"):
        _kappa(prior(mode="likelihood", strength=2.0))
    for bad in ({"aggregation": "mean"}, {"calibration": None}, {"mode": "none"}):
        with pytest.raises(EmpiricalBayesError, match="needs mode 'likelihood', or mode 'penalty'"):
            _kappa(prior(**bad))
    with pytest.raises(EmpiricalBayesError, match="pseudo_observations = 1"):
        _kappa(prior(strength=1.0))


@pytest.mark.parametrize("error, status", [
    (RuntimeError("solver"), "empirical_bayes_failed"),
    (None, "empirical_bayes_floor"),
])
def test_the_pooling_loop_restores_or_keeps_the_prior_when_it_fails(tmp_path, monkeypatch, error, status):
    """fit_pools_sbmlsim with the sbmlsim step replaced: a failing inner fit leaves the problem with its own prior;
    a tau at the floor is not a result."""
    from phoskintime.networkmodel.uncertainty import empirical_bayes_sbmlsim as eb
    from phoskintime.networkmodel.uncertainty.empirical_bayes import EmpiricalBayesError

    class Prior:
        mode, aggregation, strength, calibration = "likelihood", "sum", 1.0, {}
        rows = [{"parameter": "D_i[A]"}, {"parameter": "D_i[B]"}]

        def pools(self, kind):
            return {"D_i": [0, 1]}

        def independent(self):
            return "independent"

        def initial_pool_values(self):
            return {"D_i": (0.0, 1.0)}

        def with_pool_values(self, values, **kw):
            return ("pooled", values)

    prior = Prior()
    set_to = []
    problem = SimpleNamespace(prior=prior, idx=SimpleNamespace(kinases=[], proteins=["A", "B"], sites=[[], []]),
                              lower=np.full(2, -50.0), upper=np.full(2, 50.0), set_prior=set_to.append)

    def fake(problem_def, p, theta_start, folder, *, laplace, **kw):
        if not laplace:
            return np.zeros(2), 1.0, {}, None
        if error is not None:
            raise error
        return np.zeros(2), 1.0, {"ln_D_A": 0, "ln_D_B": 1}, np.eye(2) * 1e-30

    monkeypatch.setattr(eb, "_fit_and_laplace", fake)
    if error is None:  # two members at the same value without variance: tau goes to the floor
        monkeypatch.setattr(eb, "run_empirical_bayes", functools.partial(eb.run_empirical_bayes, tau_min=10.0))
    with pytest.raises(EmpiricalBayesError, match="floor" if error is None else "failed: solver") as info:
        eb.fit_pools_sbmlsim(problem, theta0=np.zeros(2), output_dir=tmp_path, eff={}, rtol=1e-8, atol=1e-10)
    assert info.value.record["status"] == status
    if error is None:
        assert set_to[-1][0] == "pooled"
    else:
        assert set_to[-1] is prior and info.value.record["history"] == []


def test_a_run_with_a_setting_without_a_petab_form_stops_before_the_fit(run, tmp_path):
    priors = tmp_path / "priors_fixed_tau.toml"
    text = (ROOT / "configs" / "priors_likelihood.toml").read_text(encoding="utf-8")
    priors.write_text(text.replace("[group.D_i]\n", '[group.D_i]\npooling = "fixed_tau"\n'), encoding="utf-8")
    with isolated_runtime():
        paths, conf = make_project(tmp_path, settings={"observation_model": '"log_fc_gaussian"'}, priors=priors,
                                   n_starts=1)
        with pytest.raises(SystemExit, match="fixed_tau.*has no form in the run's PEtab problem"):
            run_main(paths, conf, tmp_path / "out")
    assert not (tmp_path / "out" / "optimization" / "sbmlsim_runs").exists()


def test_the_pypesto_engine_is_refused_before_any_work_without_amici(tmp_path):
    from phoskintime.networkmodel.fit import fit_pypesto

    if fit_pypesto.available() is None:
        pytest.skip("AMICI and pyPESTO are installed")
    with isolated_runtime():
        paths, conf = make_project(tmp_path, settings={"fit_engine": '"pypesto"'})
        with pytest.raises(SystemExit, match="pixi run -e amici"):
            run_main(paths, conf, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_posterior_sampling_needs_the_likelihood(tmp_path):
    with isolated_runtime():
        paths, conf = make_project(tmp_path, settings={"method": '"laplace"'})
        with pytest.raises(ValueError, match="LK-2"):
            run_main(paths, conf, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_runtime_arguments_helpers(tmp_path):
    from dataclasses import dataclass
    from pathlib import Path

    from phoskintime.networkmodel.run import runner

    @dataclass
    class D:
        path: Path

    value = runner._jsonable_runtime({1: D(Path("a/b")), "s": (1, {2}), "a": np.arange(2), "o": object})
    assert value["1"] == {"path": "a/b"} and value["s"] == [1, [2]] and value["a"] == [0, 1]
    assert isinstance(value["o"], str)
    assert [runner._as_bool(v) for v in (True, " YES ", "off", 0, 2)] == [True, True, False, False, True]
    assert [runner._model_code(m) for m in (2, "Distributive", "successive", "combinatorial", "saturating")] == \
        [2, 0, 1, 2, 4]
    for bad in (7, "?"):  # an unknown model is refused, never replaced by saturation (up to v0.7.3)
        with pytest.raises(ValueError, match="unknown model"):
            runner._model_code(bad)
    assert runner.parse_config_path(["--other", "1"]) is None
    assert runner.parse_config_path(["--conf", "x.toml", "--other"]) == Path("x.toml")
    assert runner._resolve_config_path(None) == (ROOT / "configs" / "config.toml").resolve()
    runner.check_posterior_disabled(SimpleNamespace(posterior_method="none", observation_model="linear_fc_mse"))
    runner.check_posterior_disabled(SimpleNamespace(posterior_method="laplace", observation_model="log_fc_gaussian"))
