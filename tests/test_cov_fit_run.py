"""One in-process run of the runner on the synthetic example inputs (phoskintime.networkmodel.run.example) and what is read from it:
the sbmlsim fit, the profiles, the Laplace and zeus posteriors, the exports and the post-hoc analyses.

The run uses the LK-1 likelihood (log_fc_gaussian, priors_likelihood.toml), two starts, one profiled parameter with a
walk cut to a few refits, and a zeus chain of 20 steps: the numbers are not converged results; the tests check the
relations between the outputs, which hold for any number of steps.
"""
from __future__ import annotations

import functools
import json
import math
import re
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest

from tests.cov_fit_helpers import isolated_runtime, make_project, run_main, small_walk

SETTINGS = {"observation_model": '"log_fc_gaussian"', "method": '"mcmc"', "proteins": '["B"]', "min_steps": 10,
            "max_steps": 20, "checkpoint_every": 10, "laplace_draws": 40, "walkers_per_dim": 2, "chains": 2,
            "profile_restarts": 1, "fit_tolerance": "1e-6"}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The finished run folder; the runtime stays isolated for the whole module (the tests read the run)."""
    from phoskintime.networkmodel.uncertainty import profile_walk

    base = tmp_path_factory.mktemp("cov_fit_run")
    with isolated_runtime(), pytest.MonkeyPatch.context() as mp:
        paths, conf = make_project(base, settings=SETTINGS, priors="priors_likelihood.toml", profile=True,
                                   profile_indices="0")
        mp.setattr(profile_walk, "WalkSettings", small_walk())
        out = run_main(paths, conf, base / "out", "--export-time-resolved", "--export-fluxes")
        yield {"out": out, "conf": conf, "paths": paths, "base": base}


@pytest.fixture(scope="module")
def meta(run):
    return json.loads((run["out"] / "metadata.json").read_text())


@pytest.fixture(scope="module")
def problem(run):
    from phoskintime.networkmodel.model import parameterisation
    from phoskintime.networkmodel.fit.problem import load_problem

    parameterisation.set_mode_from_run(run["out"])
    return load_problem(run["out"])


def _table(run, relative):
    return pd.read_csv(run["out"] / relative)


# --------------------------------------------------------------------------------------------------------------- fit
def test_the_kept_repeat_is_the_lowest_phoskintime_objective(run, meta):
    ms = meta["multistart"]
    s = _table(run, "optimization/multistart_summary.csv")
    assert ms["engine"] == "sbmlsim" and ms["status"] == "complete" and ms["requested"] == len(s) == 2
    ok = s[s["success"].astype(bool)]
    assert ms["completed"] == len(ok) >= 1 and ms["failed"] == len(s) - len(ok)
    best = ok.sort_values("final_objective").iloc[0]
    assert int(best["start_id"]) == ms["best_start_id"] and bool(best["selected_best"])
    assert s["selected_best"].sum() == 1
    assert list(s["seed"]) == [3, 4]
    assert np.allclose(s["engine_cost"], s["sbmlsim_cost"])


def test_theta_hat_is_the_kept_repeat_and_the_rebuilt_objective_is_the_recorded_one(run, meta, problem):
    theta_hat = np.load(run["out"] / "model_spec" / "theta_hat.npy")
    best = _table(run, "optimization/best_fit.csv")
    names = list(problem.parameter_names)
    assert np.array_equal(best[names].iloc[0].to_numpy(float), theta_hat)
    recorded = json.loads((run["out"] / "model_spec" / "fit.json").read_text())["objective"]
    assert problem.value(theta_hat) == pytest.approx(recorded, rel=1e-8)
    s = _table(run, "optimization/multistart_summary.csv")
    assert recorded == pytest.approx(float(s.loc[s["selected_best"], "final_objective"].iloc[0]), rel=1e-12)
    picked = json.loads((run["out"] / "picked_objectives.json").read_text()) if \
        (run["out"] / "picked_objectives.json").is_file() else \
        json.loads(next(run["out"].rglob("picked_objectives.json")).read_text())
    assert picked["scalar_score"] == pytest.approx(recorded, rel=1e-12)
    assert np.all(theta_hat >= problem.lower) and np.all(theta_hat <= problem.upper)


def test_the_run_writes_its_network_and_frechet_outputs(run, problem):
    w = _table(run, "network_W_global.csv")
    assert set(w["Kinase"]) <= set(problem.sys.idx.kinases)
    assert w[w["Site"] == "A_S_2"].set_index("Kinase")["Weight"]["K2"] == 0.0  # KinOpt alpha 0 (vertex weight)
    # KinOpt alpha 0.7 / 0.3 of B Y_4 reach the weight matrix
    by = w[w["Site"] == "B_Y_4"].set_index("Kinase")["Weight"]
    assert by["K1"] > by["K2"] > 0
    sel = _table(run, "optimization/frechet_selection.csv").iloc[0]
    assert bool(sel["selected"])
    total = sel["frechet_protein"] + sel["frechet_rna"] + sel["frechet_phospho"]
    assert sel["frechet_total"] == pytest.approx(total, rel=1e-9)  # the lambdas of the config are 1
    assert (run["out"] / "observations_scaled" / "protein.csv").is_file()
    assert (run["out"] / "model" / "model.xml").is_file()
    assert (run["out"] / "time_resolved" / "knots" / "fluxes.csv").is_file()


def test_a_rerun_of_the_fit_takes_every_repeat_from_its_files(run, meta, problem, monkeypatch):
    from sbmlsim.fit import runner as sbml_runner

    from phoskintime.networkmodel.fit import fit_sbmlsim
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    def _no_fit(*a, **k):
        raise AssertionError("a finished fit must not run a repeat again")

    monkeypatch.setattr(sbml_runner, "run_optimization", _no_fit)
    out = run["out"]
    before = _table(run, "optimization/multistart_summary.csv")
    res = fit_sbmlsim.fit(problem, problem.theta_start, output_dir=out, eff=load_run_settings(out), n_starts=2,
                          seed=3, cores=1)
    assert res["resumed"] == [0, 1] and res["best_start_id"] == meta["multistart"]["best_start_id"]
    assert res["objective"] == "posterior"
    assert np.allclose(res["summary"]["final_objective"], before["final_objective"], rtol=1e-10)


def test_a_pooled_hyperparameter_is_set_to_its_conditional_optimum(problem):
    """_raw_vector: fitted ln values go to their coordinates, parameters without a value stay at theta_start."""
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.exchange.petab import name_map
    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector

    name = problem.parameter_names[0]
    pid = name_map(problem.idx)[name]
    for key, value in ((f"ln_{pid}", math.log(0.25)), (pid, 0.25)):
        raw = _raw_vector(problem, {key: value})
        assert P.to_physical_np(raw[:1])[0] == pytest.approx(0.25, rel=1e-12)
        assert np.array_equal(raw[1:], problem.theta_start[1:])
    assert np.array_equal(_raw_vector(problem, {}), problem.theta_start)


def test_score_repeats_raises_when_every_repeat_failed(problem, tmp_path):
    from phoskintime.networkmodel.fit import fit_sbmlsim

    repeats = [{"start_id": k, "values": {}, "cost": float("nan"), "success": True} for k in (1, 0)]
    with pytest.raises(RuntimeError, match="All 2 sbmlsim repeats failed"):
        fit_sbmlsim.score_repeats(problem, repeats, seed=1, output_dir=tmp_path, engine="sbmlsim", runs_dir="r")
    s = pd.read_csv(tmp_path / "optimization" / "multistart_summary.csv")
    assert list(s["start_id"]) == [0, 1] and not s["success"].any()
    assert not (tmp_path / "optimization" / "best_fit.csv").exists()


def test_fit_once_starts_at_theta_start_and_reports_phoskintimes_data_objective(run, problem, tmp_path):
    from phoskintime.networkmodel.fit import fit_sbmlsim
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    theta_hat = np.asarray(problem.theta_hat, float)
    folder = tmp_path / "once"
    folder.mkdir()
    (folder / "old").write_text("x")
    res = fit_sbmlsim.fit_once(problem, theta_hat, folder, eff=load_run_settings(run["out"]))
    assert not (folder / "old").exists()  # a fresh folder
    assert res["success"]
    data_at_hat = problem.value(theta_hat, prior_off=True)
    assert res["objective"] == pytest.approx(problem.value(res["theta"], prior_off=True), rel=1e-9)
    assert res["objective"] <= data_at_hat + 1e-6  # the data-only fit from theta-hat does not get worse
    assert res["terms"].get("prior", 0.0) == 0.0


@pytest.mark.parametrize("change, message", [
    (lambda spec: spec["parameter_names"].__setitem__(0, "nope[X]"), r"parameter names differ.*lacks \['nope\[X\]'\]"),
    (None, "bounds differ"),
])
def test_a_rebuild_with_another_layout_is_refused(run, tmp_path, change, message):
    from phoskintime.networkmodel.fit import problem as pm

    copy = tmp_path / "run"
    shutil.copytree(run["out"], copy, ignore=shutil.ignore_patterns("mcmc", "plots", "*.zip"))
    spec_dir = pm.spec_dir(copy)
    if change is None:
        np.save(spec_dir / "lower.npy", np.load(spec_dir / "lower.npy") - 1.0)
    else:
        path = spec_dir / "spec.json"
        spec = json.loads(path.read_text())
        change(spec)
        path.write_text(json.dumps(spec))
    with pytest.raises(pm.ModelSpecError, match=message):
        pm.load_problem(copy)


def test_a_run_recorded_in_another_order_loads_by_name(run, problem, tmp_path):
    """Named parameters: the recorded arrays are read by name (model.theta_v07.remap), so a run whose θ was recorded in
    another order (here: reversed) rebuilds to the same problem, θ̂ included, and passes the P2 objective check."""
    from phoskintime.networkmodel.fit import problem as pm

    copy = tmp_path / "run"
    shutil.copytree(run["out"], copy, ignore=shutil.ignore_patterns("mcmc", "plots", "*.zip"))
    d = pm.spec_dir(copy)
    path = d / "spec.json"
    spec = json.loads(path.read_text())
    spec["parameter_names"] = spec["parameter_names"][::-1]
    path.write_text(json.dumps(spec))
    for f in d.glob("*.npy"):
        a = np.load(f)
        if a.shape[-1] == len(spec["parameter_names"]):
            np.save(f, a[..., ::-1])
    again = pm.load_problem(copy)  # check=True: the objective at θ̂ against fit.json
    assert list(again.parameter_names) == list(problem.parameter_names)
    assert np.array_equal(again.theta_hat, problem.theta_hat) and np.array_equal(again.lower, problem.lower)


# ---------------------------------------------------------------------------------------------------------- profiles
def test_profile_points_report_phoskintimes_data_term(run, meta, problem):
    ref = json.loads((run["out"] / "profiles" / "profile_reference.json").read_text())
    s = _table(run, "profiles/profile_likelihood_summary.csv")
    assert meta["profiles"]["engine"] == "sbmlsim" and meta["profiles"]["walk"] == "restarts"
    assert ref["usable"] and ref["observation_model"] == "log_fc_gaussian"
    # chi2(1, 0.95) / 2 nats, times the inflation of n_eff_rule
    assert ref["threshold"] == pytest.approx(3.841458820694124 / 2 * ref["threshold_inflation"], rel=1e-9)
    assert ref["f_ref"] == pytest.approx(min(r["f"] for r in ref["starts"] if r["status"] == "converged"))
    assert ref["f_ref"] <= ref["f_at_theta_hat"] + 1e-6
    assert set(s["parameter_index"]) == {0} and {"reference", "below", "above"} >= set(s["side"])
    assert (s["side"] == "reference").sum() == 1
    ok = s[s["success"].astype(bool)]
    assert np.allclose(ok["delta_objective"], ok["objective_value"] - ref["f_ref"])
    name = problem.parameter_names[0]
    for _, row in ok.iterrows():
        raw = np.asarray(json.loads(row["optimized_free_parameters"]), float)
        assert problem.value(raw, prior_off=True) == pytest.approx(row["objective_value"], abs=1e-3)
        assert row["parameter_name"] == name
    ref_value = float(s.loc[s["side"] == "reference", "grid_value_physical"].iloc[0])
    assert (s.loc[s["side"] == "below", "grid_value_physical"] < ref_value).all()
    assert (s.loc[s["side"] == "above", "grid_value_physical"] > ref_value).all()
    refinement = json.loads((run["out"] / "profiles" / "profile_reference_refinement.json").read_text())
    assert refinement["rounds"] <= refinement["max_rounds"] and len(refinement["history"]) == refinement["rounds"] + 1
    assert any(run["out"].rglob("profile_*.png"))


def test_post_hoc_legacy_walk_writes_into_its_own_folder(run, problem, tmp_path, monkeypatch):
    from sbmlsim.fit import identifiability

    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import run_profiles

    monkeypatch.setattr(identifiability, "ProfileSettings",
                        functools.partial(identifiability.ProfileSettings, max_points=3))

    before = (run["out"] / "profiles" / "profile_likelihood_summary.csv").read_bytes()
    index = len([n for n in problem.parameter_names if not n.startswith("sigma[")])  # sigma_protein: cheap to profile
    res = run_profiles(run["out"], [index], cores=1, out_dir=tmp_path / "posthoc", walk="legacy", rtol=1e-8,
                       atol=1e-10)
    assert (run["out"] / "profiles" / "profile_likelihood_summary.csv").read_bytes() == before
    assert (tmp_path / "posthoc" / "profiles" / "sbmlsim_identifiability.json").is_file()
    assert res["walk"] == {"walk": "legacy", "workers": 1} and res["sbmlsim"] is not None
    s = res["summary"]
    assert set(s["parameter_index"]) == {index} and (s["side"] == "reference").sum() == 1
    ok = s[s["success"].astype(bool)]
    for _, row in ok.iterrows():
        raw = np.asarray(json.loads(row["optimized_free_parameters"]), float)
        assert problem.value(raw, prior_off=True) == pytest.approx(row["objective_value"], abs=1e-3)


def test_profiles_refuse_an_unknown_walk_and_a_fixed_parameter(run, problem, tmp_path):
    from phoskintime.networkmodel.uncertainty import profiles_sbmlsim as ps
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    with pytest.raises(ValueError, match="'restarts' or 'legacy'"):
        ps.run_profiles(run["out"], [0], cores=1, out_dir=tmp_path / "a", walk="grid")
    fixed = [k for k in range(len(problem.parameter_names)) if problem.lower[k] == problem.upper[k]]
    assert fixed, "the synthetic network has a fixed parameter (data-driven TF, N31)"
    reference = json.loads((run["out"] / "profiles" / "profile_reference.json").read_text())
    kw = {"out": tmp_path / "b", "eff": load_run_settings(run["out"]), "rtol": 1e-8, "atol": 1e-10, "cores": 1}
    from phoskintime.networkmodel.fit.problem import load_problem

    data_only = load_problem(run["out"], prior_off=True)
    with pytest.raises(RuntimeError, match="None of the requested parameters is estimated"):
        ps._walk_profiles(data_only, reference, fixed[:1], restarts=0, seed=1, abort_below=None, **kw)
    with pytest.raises(RuntimeError, match="None of the requested parameters is estimated"):
        ps._profiles(data_only, reference, fixed[:1], **{**kw, "out": tmp_path / "c"})


def test_a_failed_reference_refit_is_recorded_and_stops_the_profiles(run, tmp_path, monkeypatch):
    from sbmlsim.fit import runner as sbml_runner

    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import run_profiles

    def _boom(*a, **k):
        raise RuntimeError("solver failed")

    monkeypatch.setattr(sbml_runner, "run_optimization", _boom)
    with pytest.raises(RuntimeError, match="No data-only reference refit converged"):
        run_profiles(run["out"], [0], cores=1, out_dir=tmp_path)
    ref = json.loads((tmp_path / "profiles" / "profile_reference.json").read_text())
    assert not ref["usable"] and ref["status"] == "not_usable" and math.isnan(ref["threshold"])
    assert all(r["status"] == "failed" and "solver failed" in r["stop_reason"] for r in ref["starts"])


# --------------------------------------------------------------------------------------------------------- posterior
def test_the_laplace_posterior_is_lognormal_at_the_kept_repeat(run, meta, problem):
    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import contraction_label

    post = run["out"] / "posterior"
    s, d = pd.read_csv(post / "posterior_summary.csv"), json.loads((post / "posterior_diagnostics.json").read_text())
    draws = pd.read_csv(post / "posterior_samples.csv")
    assert d["method"] == "laplace" and d["draws"] == len(draws) == 40 and set(draws["chain"]) == {0}
    assert d["centre"] == f"sbmlsim run {meta['multistart']['best_start_id']}"
    assert d["clean"] == (not d["problems"]) and d["n_parameters"] == len(s)
    assert 0 < d["rank_tolerance"] <= 1e-8
    assert list(draws.columns[1:]) == list(s["parameter"])
    assert (s["q2.5"] < s["median"]).all() and (s["median"] < s["q97.5"]).all()
    assert (s["mean"] >= s["median"]).all() and (draws.iloc[:, 1:] > 0).all().all()
    assert [contraction_label(c) for c in s["contraction"]] == list(s["identifiability"])
    # the median is the MAP: theta-hat (physical)
    from phoskintime.networkmodel.model import parameterisation as P

    hat = dict(zip(problem.parameter_names, P.to_physical_np(np.asarray(problem.theta_hat, float))))
    assert np.allclose(s["median"], [hat[n] for n in s["parameter"]], rtol=1e-5)


def test_the_laplace_posterior_needs_a_run_fitted_in_sbmlsim(tmp_path):
    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import run_posterior

    with pytest.raises(FileNotFoundError, match="needs the run's sbmlsim fit"):
        run_posterior(tmp_path, tmp_path / "post")
    assert not (tmp_path / "post").exists()


def _settings(run, **changes):
    from phoskintime.networkmodel.run import sections

    return {**sections.read(run["conf"])["mcmc"], **changes}


def test_the_mcmc_samples_the_fits_objective_for_the_proteins_own_parameters(run, meta, problem):
    from phoskintime.networkmodel.uncertainty import posterior_zeus as pz

    folder = run["out"] / "mcmc" / "B"
    diag = json.loads((folder / "diagnostics.json").read_text())
    assert set(meta["posterior_mcmc"]) == {"B"}
    names = diag["parameters"]
    assert names and all(n.endswith("[B]") or n.startswith("Dp_i[B_") for n in names)
    assert diag["nwalkers"] == 2 * len(names) and diag["steps_per_chain"] == [20, 20]
    x, logp = pz.read_chain(folder, 0)
    assert x.shape == (20, diag["nwalkers"], len(names)) and logp.shape == x.shape[:2]
    lay = pz.layout(problem)
    index = [lay.names.index(n) for n in names]
    target = pz.LogPosterior(run["out"], index)
    assert logp[-1, 0] == pytest.approx(target(x[-1, 0]), rel=1e-10)
    assert target(lay.ell_hat[index]) == pytest.approx(-diag["self_check"]["recorded_best"], rel=1e-8)
    assert target(lay.upper[index] + 1.0) == -np.inf and target(np.full(len(index), np.nan)) == -np.inf
    samples = pd.read_csv(folder / "posterior_samples.csv")
    assert np.allclose(np.log(samples[names].to_numpy()), samples[[f"ln {n}" for n in names]].to_numpy())
    assert len(samples) == 2 * 10 * diag["nwalkers"] == diag["n_samples"]  # burn-in 0.5
    summary = pd.read_csv(folder / "posterior_summary.csv")
    assert np.allclose(summary["median"], samples[names].median().to_numpy())
    cmp_table = pd.read_csv(folder / "laplace_vs_mcmc.csv")
    assert np.allclose(cmp_table["sd_ratio_mcmc_over_laplace"], cmp_table["mcmc_sd"] / cmp_table["laplace_sd"])
    assert diag["laplace_form"] == "conditional"
    assert (folder / "corner.png").is_file() and diag["figures"] == ["corner"]


def test_a_resume_continues_the_saved_chains_and_refuses_other_settings(run, tmp_path, monkeypatch):
    from phoskintime.networkmodel.uncertainty import posterior_zeus as pz

    monkeypatch.setattr(pz, "corner", lambda *a: [])  # the figures are tested below

    copy = tmp_path / "run"
    shutil.copytree(run["out"], copy)
    again = pz.run_mcmc(copy, _settings(run))
    assert again["B"]["steps_per_chain"] == [20, 20]
    d = json.loads((copy / "mcmc" / "B" / "diagnostics.json").read_text())
    assert {c["stopped_by"] for c in d["chains"].values()} == {"max_steps (earlier run)"}
    longer = pz.run_mcmc(copy, _settings(run, max_steps=30))
    assert longer["B"]["steps_per_chain"] == [30, 30]
    assert len(list((copy / "mcmc" / "B").glob("chain_0_seg*.h5"))) == 2
    x_first, _ = pz.read_chain(run["out"] / "mcmc" / "B", 0)
    x_all, _ = pz.read_chain(copy / "mcmc" / "B", 0)
    assert np.array_equal(x_all[:20], x_first)
    with pytest.raises(ValueError, match="other settings.*seed"):
        pz.run_mcmc(copy, _settings(run, seed=99))
    with pytest.raises(RuntimeError, match="exceeds max_hours"):
        pz.run_mcmc(copy, _settings(run, max_hours=0.0))


def test_the_mcmc_job_of_the_whole_network_and_a_corner_per_group(run, problem, tmp_path):
    from phoskintime.networkmodel.uncertainty import posterior_zeus as pz

    lay = pz.layout(problem)
    mean, cov = pz.laplace(run["out"], lay, problem)
    free = [i for i, f in enumerate(lay.free) if f]
    jobs = pz.jobs(problem, lay, _settings(run, scope="network"))
    assert list(jobs) == ["network"] and jobs["network"] == free
    assert np.all(np.isfinite(mean[free])) and np.allclose(mean[free], lay.ell_hat[free], atol=1e-5)
    m, c, form = pz.conditional_laplace(mean, cov, free, lay)
    assert form == "joint" and np.allclose(c, cov[np.ix_(free, free)])
    every = pz.jobs(problem, lay, _settings(run, proteins="all"))
    assert "T2" not in every or every["T2"]
    assert sorted(i for ix in every.values() for i in ix) == sorted(
        i for i in free if "[" in lay.names[i] and not lay.names[i].startswith("sigma[") and
        not (lay.names[i].startswith("c_k[") and lay.names[i][4:-1] not in problem.idx.proteins))
    rng = np.random.default_rng(0)
    flat = mean[free] + rng.multivariate_normal(np.zeros(len(free)), np.eye(len(free)) * 1e-4, size=60)
    names = [lay.names[i] for i in free]
    few = [i for i, n in enumerate(names) if n.startswith("c_k[")][:1]
    assert pz.corner(tmp_path, [names[i] for i in few], flat[:, few], mean[free][few], cov[np.ix_(few, few)],
                     lay.ell_hat[free][few]) == ["corner"]
    # more than CORNER_MAX parameters: one figure per group (a few of each, to keep the figures small)
    take = {}
    for j, n in enumerate(names):
        g = n.split("[")[0]
        take.setdefault("turnover" if g in ("A_i", "B_i", "C_i", "D_i", "E_i") else g, []).append(j)
    sizes = {"turnover": 6, "Dp_i": 4, "c_k": 2}
    some = [j for g, ix in take.items() for j in ix[:sizes.get(g, 1)]]
    assert len(some) > pz.CORNER_MAX
    written = pz.corner(tmp_path, [names[j] for j in some], flat[:, some], m[some], c[np.ix_(some, some)],
                        lay.ell_hat[free][some])
    assert {"corner_turnover", "corner_phospho", "corner_kinase", "corner_other"} == set(written)
    assert all((tmp_path / f"{w}.pdf").stat().st_size > 0 for w in written)


def test_mcmc_without_a_laplace_posterior_or_with_a_changed_fit_is_refused(run, tmp_path):
    from phoskintime.networkmodel.uncertainty import posterior_zeus as pz

    copy = tmp_path / "run"
    shutil.copytree(run["out"], copy, ignore=shutil.ignore_patterns("mcmc"))
    s = pd.read_csv(copy / "optimization" / "multistart_summary.csv")
    s["final_objective"] += 1.0
    s.to_csv(copy / "optimization" / "multistart_summary.csv", index=False)
    with pytest.raises(RuntimeError, match="self-check failed"):
        pz.run_mcmc(copy, _settings(run))
    (copy / "posterior" / "posterior.json").unlink()
    with pytest.raises(FileNotFoundError, match="MCMC starts from the Laplace posterior"):
        pz.run_mcmc(copy, _settings(run))


def test_the_mcmc_command_line_with_a_process_pool(run, tmp_path, capsys, monkeypatch):
    from phoskintime.networkmodel.uncertainty import posterior_zeus as pz

    monkeypatch.setattr(pz, "corner", lambda *a: [])

    copy = tmp_path / "run"
    shutil.copytree(run["out"], copy, ignore=shutil.ignore_patterns("mcmc"))
    text = run["conf"].read_text()
    for key, value in (("processes", 2), ("min_steps", 5), ("max_steps", 10), ("checkpoint_every", 5), ("chains", 1)):
        text, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text, count=1)
        assert n == 1, key
    text = text.replace('moves = "differential"', 'moves = "differential+global"')
    conf = tmp_path / "mcmc.toml"
    conf.write_text(text)
    capsys.readouterr()
    assert pz.main(["--run", str(copy), "--conf", str(conf)]) == 0
    assert '"steps_per_chain"' in capsys.readouterr().out
    d = json.loads((copy / "mcmc" / "B" / "diagnostics.json").read_text())
    assert d["steps_per_chain"] == [10] and d["settings"]["processes"] == 2


# ----------------------------------------------------------------------------------------------------------- exports
def test_the_petab_export_of_the_run_is_the_fits_objective(run, problem, tmp_path, capsys):
    from phoskintime.networkmodel.exchange import petab

    capsys.readouterr()
    assert petab.main(["--run", str(run["out"]), "--out", str(tmp_path)]) == 0
    assert '"observable_self_check_max_rel"' in capsys.readouterr().out
    ref = json.loads((tmp_path / "phoskintime_reference.json").read_text())
    assert ref["objective_at_theta_hat"] == pytest.approx(problem.value(np.asarray(problem.theta_hat)), rel=1e-8)
    meas = pd.read_csv(tmp_path / "measurements.tsv", sep="\t")
    rows = pd.read_csv(tmp_path / "phoskintime_reference.tsv", sep="\t")
    assert len(meas) == len(rows) == ref["n_measurements"]
    par = pd.read_csv(tmp_path / "parameters.tsv", sep="\t").set_index("parameterId")
    assert {"sigma_protein", "sigma_mrna", "sigma_phospho"} <= set(par.index)
    assert (par.loc[par["estimate"] == 0, "objectivePriorType"].isna()).all()
    obs = pd.read_csv(tmp_path / "observables.tsv", sep="\t")
    assert set(obs["observableTransformation"]) == {"log"} and set(meas["observableId"]) == set(obs["observableId"])
    with pytest.raises(SystemExit, match="use --overwrite"):
        petab.export(run["out"], tmp_path)
    assert petab.convert(tmp_path, tmp_path / "v2").is_file()


def test_the_sbml_export_command(run, tmp_path, capsys):
    from phoskintime.networkmodel.exchange import sbml

    with pytest.raises(SystemExit):
        sbml.main(["--results", str(tmp_path / "nowhere")])
    assert sbml.main(["--results", str(run["out"]), "--out", str(tmp_path), "--check-only"]) == 0
    assert "Preflight PASS" in capsys.readouterr().out and not list(tmp_path.glob("*.xml"))
    assert sbml.main(["--results", str(run["out"]), "--out", str(tmp_path)]) == 0
    manifest = json.loads((tmp_path / "networkmodel_sbml_manifest.json").read_text())
    edges = pd.read_csv(tmp_path / "networkmodel_reaction_graph_edges.csv")
    assert manifest and {"reactant", "product"} <= set(edges["role"])
    assert (tmp_path / "networkmodel_reactions.xml").stat().st_size > 0
    with pytest.raises(SystemExit):
        sbml.main(["--results", str(run["out"]), "--out", str(tmp_path)])


def test_the_standards_archive_of_the_run(run, tmp_path, capsys):
    from phoskintime.networkmodel.exchange import standards

    assert standards.main(["--run", str(run["out"]), "--out", str(tmp_path), "--sensitivity", "none"]) == 0
    report = json.loads((tmp_path / "phoskintime_model_standards_report.json").read_text())
    assert report["ok"] and report["checks"]["petab_from_archive"]["experiments"] >= 1
    assert report["checks"]["experiments_from_archive"]["max_rel_diff"] <= 1e-12
    with zipfile.ZipFile(tmp_path / "phoskintime_model.omex") as z:
        names = set(z.namelist())
    assert {"model.xml", "equations.md", "petab/problem.yaml", "README.md"} <= names
    assert not any(n.startswith("sensitivity/") for n in names)
    with pytest.raises(SystemExit, match="use --overwrite"):
        standards.export(run["out"], tmp_path)


def test_the_time_resolved_command_reproduces_the_fit(run, tmp_path, capsys):
    from phoskintime.networkmodel.sim import time_resolved

    assert time_resolved.main(["--run-dir", str(run["out"]), "--out-dir", str(tmp_path / "tr"), "--t-end",
                               "2000"]) == 0
    meta = json.loads((tmp_path / "tr" / "metadata.json").read_text())
    assert meta["fit_check"]["within_bound"] and not meta["fluxes"] and meta["n_extrapolated_points"] > 0
    assert meta["time_sets"]["continuous"]["t_end"] == 2000.0
    assert not (tmp_path / "tr" / "knots" / "fluxes.csv").exists()


def test_the_run_bundle_and_read_results(run, tmp_path):
    from phoskintime.networkmodel.run import api

    path = api.bundle_path(run["out"])
    assert path.is_file()
    assert api.check_bundle(path).ok
    made = api.make_bundle(run["out"], tmp_path / "b.pkt.zip", zip=True)
    assert api.check_bundle(made).ok
    results = api.read_results(run["out"])
    s = pd.read_csv(run["out"] / "optimization" / "multistart_summary.csv")
    assert len(results["multistart"]) == len(s)
    assert {"trajectories", "parameters", "metrics", "missing"} <= set(results)


def test_experiments_start_from_the_run_and_its_draws(run, tmp_path):
    from phoskintime.networkmodel import sim

    model = sim.load(run["out"])
    laplace = sim.load_draws(run["out"], "laplace", n=5, seed=1)
    mcmc = sim.load_draws(run["out"], "mcmc", n=5, seed=1, protein="B")
    result = sim.simulate(model, sim.preset("timecourse", model, times=(0.0, 30.0, 120.0)), draws=mcmc)
    assert result.draws["n"] == 5 and result.draws["source"] == "mcmc"
    assert len(laplace) == 5 and set(mcmc.columns) <= set(laplace.columns) <= set(model.parameters)


def test_a_start_that_used_its_budget_is_budget_exhausted_never_a_fit(problem, tmp_path, caplog):
    """Round 4: a start stopped by its evaluation budget has the status budget_exhausted, is not selected, is
    counted in the console, and a run whose every start ran out says so."""
    import logging

    from phoskintime.networkmodel.fit import fit_sbmlsim

    good = {"values": {}, "cost": 1.0, "success": True}
    out = {"values": {}, "cost": 0.5, "success": True, "budget_exhausted": True}  # a lower cost, but not a fit
    with caplog.at_level(logging.WARNING):
        res = fit_sbmlsim.score_repeats(problem, [{"start_id": 0, **out}, {"start_id": 1, **good}], seed=1,
                                        output_dir=tmp_path, engine="sbmlsim", runs_dir="r")
    s = res["summary"].set_index("start_id")
    assert s.loc[0, "convergence_status"] == fit_sbmlsim.BUDGET_EXHAUSTED and not s.loc[0, "success"]
    assert s.loc[1, "convergence_status"] == "converged" and res["best_start_id"] == 1
    assert res["n_budget_exhausted"] == 1 and "BUDGET EXHAUSTED, NOT CONVERGED" in caplog.text
    with pytest.raises(RuntimeError, match="2 of them budget exhausted, not converged"):
        fit_sbmlsim.score_repeats(problem, [{"start_id": k, **out} for k in (0, 1)], seed=1,
                                  output_dir=tmp_path / "all", engine="sbmlsim", runs_dir="r")


def test_the_evaluation_budget_scales_with_the_parameters():
    """Round 4: no global number; per parameter (100, sbmlsim's own rule) unless a fixed budget is set."""
    from phoskintime.networkmodel.fit.fit_sbmlsim import evaluation_budget, lsq_options

    assert evaluation_budget({}, 34) == 3400 and evaluation_budget({}, 187) == 18700
    assert evaluation_budget({"options": {"fit_evaluations_per_parameter": 250}}, 40) == 10000
    assert evaluation_budget({"options": {"fit_max_evaluations": 777}}, 40) == 777
    assert evaluation_budget({}, None) is None
    assert lsq_options({}, 12)["max_nfev"] == 1200 and "max_nfev" not in lsq_options({})
