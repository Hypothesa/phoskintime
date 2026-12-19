"""The runner's main fit in sbmlsim (fit_engine "sbmlsim", phoskintime.networkmodel.fit.fit_sbmlsim; owner decision PHASE_FINAL_ADD4).

On the synthetic network (tests/synthetic_network):

- the run finishes; metadata.json["multistart"] records engine sbmlsim, every repeat, the kept one and the tolerances;
- optimization/multistart_summary.csv holds PhosKinTime's objective of every repeat, and sbmlsim's cost differs from
  it by one constant (the PEtab normalisation constant of the likelihood and the prior);
- θ̂ (model_spec/theta_hat.npy) is the kept repeat, and the rebuilt problem's objective at θ̂ is the recorded one (P2);
- a rerun into the same folder takes every repeat from optimization/sbmlsim_runs (resumable);
- a setting the PEtab problem cannot express stops the run with a message naming the setting.

Runs the runner (minutes), so it runs only with PHOSKINTIME_E2E=1.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from tests.synthetic_network import run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")


def _run(tmp_path, n, flags=(), cores=4, rerun=False):
    return run_networkmodel(tmp_path, cores=cores, settings={"n_starts": n},
                            flags=["--seed", "3", *flags], rerun=rerun)


def test_the_runner_fits_with_sbmlsim_and_resumes(tmp_path):
    out, conf, rc = _run(tmp_path, 4)
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:] if (tmp_path / "run.log").exists() else rc
    meta = json.loads((out / "metadata.json").read_text())
    ms = meta["multistart"]
    assert ms["engine"] == "sbmlsim" and ms["status"] == "complete" and ms["requested"] == 4
    assert ms["completed"] >= 1 and len(ms["starts"]) == 4 and ms["resumed"] == 0
    assert ms["tolerances"]["relative"] > 0 and ms["versions"]["sbmlsim"]
    assert meta["effective_settings"]["fit_engine"] == "sbmlsim"

    s = pd.read_csv(out / "optimization" / "multistart_summary.csv")
    ok = s[s["success"]]
    offset = (ok["sbmlsim_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-5 * max(1.0, float(np.abs(offset).max())), offset
    best = ok.sort_values("final_objective").iloc[0]
    assert int(best["start_id"]) == ms["best_start_id"]

    theta_hat = np.load(out / "model_spec" / "theta_hat.npy")
    fit = json.loads((out / "model_spec" / "fit.json").read_text())
    assert np.isclose(fit["objective"], best["final_objective"], rtol=1e-8, atol=1e-10), (fit, best)
    pars = pd.read_csv(out / "optimization" / "best_fit.csv")
    names = [c for c in pars.columns if c not in ("start_id", "seed", "success", "selected_best")]
    assert np.allclose(pars[names].iloc[0].to_numpy(float), theta_hat, rtol=0, atol=0)

    # resumable: the same command into the same folder runs no repeat again
    out2, _, rc2 = _run(tmp_path, 4, rerun=True)
    assert rc2 == 0, (tmp_path / "run_rerun.log").read_text()[-3000:]
    ms2 = json.loads((out2 / "metadata.json").read_text())["multistart"]
    assert ms2["resumed"] == 4 and ms2["best_start_id"] == ms["best_start_id"]


def test_a_setting_without_a_petab_form_stops_the_sbmlsim_fit(tmp_path):
    """pooling fixed_tau outside mode 'penalty' (the one setting without a PEtab form) stops the run, naming it."""
    from tests.test_objective_np import pooled_priors

    priors = pooled_priors(tmp_path / "priors", "fixed_tau", source="priors_likelihood.toml")
    _out, _conf, rc = _run(tmp_path, 2, flags=["--observation-model", "log_fc_gaussian", "--prior-file", str(priors)],
                           cores=1)
    assert rc != 0
    log = (tmp_path / "run.log").read_text() if (tmp_path / "run.log").exists() else ""
    assert "fixed_tau" in log, log[-3000:]


def test_the_runner_fits_a_data_drive_run_with_sbmlsim(tmp_path):
    """tf_orphan_policy "data_drive" (N31): the driven TF's activity is an input of the PEtab problem; the fit runs and
    sbmlsim's cost differs from PhosKinTime's objective by one constant on every repeat."""
    out, _conf, rc = _run(tmp_path, 3, flags=["--tf-orphan-policy", "data_drive"])
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["regulators"]["data_driven"] and meta["multistart"]["engine"] == "sbmlsim"
    ok = pd.read_csv(out / "optimization" / "multistart_summary.csv").query("success")
    assert len(ok) >= 1
    offset = (ok["sbmlsim_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-5 * max(1.0, float(np.abs(offset).max())), offset


def test_the_runner_profiles_with_sbmlsim(tmp_path):
    """profile_likelihood with fit_engine "sbmlsim" (phoskintime.networkmodel.uncertainty.profiles_sbmlsim): the profile files the
    identifiability report and the bundle read; the threshold rule of the run (linear_fc_mse: chi2(1, .95) f_ref /
    n_eff); every point's objective is PhosKinTime's data term at the point's parameters; each profiled parameter
    gets a label; sbmlsim's own result is kept."""
    from scipy.stats import chi2

    from phoskintime.networkmodel.fit.problem import load_problem

    out, _conf, rc = run_networkmodel(tmp_path, cores=4, profile=True,
                                      settings={"n_starts": 3, "profile_indices": '"0,1,5"'}, flags=["--seed", "3"])
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    prof = out / "profiles"
    ref = json.loads((prof / "profile_reference.json").read_text())
    assert ref["engine"] == "sbmlsim" and ref["usable"] and ref["observation_model"] == "linear_fc_mse"
    assert np.isclose(ref["threshold"], chi2.ppf(0.95, 1) * ref["f_ref"] / ref["n_eff"], rtol=1e-12)
    refinement = json.loads((prof / "profile_reference_refinement.json").read_text())
    assert refinement["rounds"] <= refinement["max_rounds"]
    s = pd.read_csv(prof / "profile_likelihood_summary.csv")
    assert set(s["parameter_index"]) <= {0, 1, 5} and len(s) > 3
    walk = json.loads((prof / "profile_walk.json").read_text())
    assert walk["walk"] == "restarts" and walk["restarts"] == 8 and walk["rounds"]

    pb = load_problem(out, prior_off=True, check=False)
    for _, r in s[s["success"]].iterrows():
        f = pb.value(np.asarray(json.loads(r["optimized_free_parameters"]), float), prior_off=True)
        assert abs(f - r["objective_value"]) <= 1e-6 * max(1.0, abs(f)), (r["parameter_name"], f, r["objective_value"])
    # after the refinement, no point beats the reference by more than the tolerance, except on unstable parameters
    beat = s[s["delta_objective"] < -refinement["tolerance"]]
    assert set(beat["parameter_name"]) <= set(refinement["unstable_parameters"]), beat

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["profiles"]["engine"] == "sbmlsim"
    labels = meta["parameter_status"]["identifiability"]
    assert labels and labels.get("profiles_run", True)
    table = pd.read_csv(out / "parameter_status.csv")
    profiled = set(s["parameter_name"])
    assert profiled <= set(table["parameter"])
    assert table[table["parameter"].isin(profiled)]["label"].notna().all()


def _log_run(tmp_path, *, settings=None):
    from tests.synthetic_network import ROOT

    return run_networkmodel(tmp_path, cores=4, profile=True,
                            flags=["--seed", "3", "--observation-model", "log_fc_gaussian",
                                   "--prior-file", str(ROOT / "configs" / "priors_likelihood.toml"), "--posterior-method", "laplace"],
                            settings={"n_starts": 3, "profile_indices": '"0,1"', "laplace_draws": 100,
                                      **(settings or {})})


def test_log_model_fit_profiles_and_laplace_posterior_in_sbmlsim(tmp_path):
    """observation_model log_fc_gaussian (estimated σ_m) with fit_engine "sbmlsim": the fit (constant offset between
    the objectives), the profiles (likelihood threshold χ²(1, .95)/2) and the Laplace posterior with the layout the
    bundle reads (posterior_samples.csv with chains, posterior_summary.csv, posterior_diagnostics.json)."""
    from phoskintime.common.bundle.build import BuiltTables, _posterior

    out, _conf, rc = _log_run(tmp_path)
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["multistart"]["engine"] == "sbmlsim" and meta["multistart"]["completed"] >= 1
    ok = pd.read_csv(out / "optimization" / "multistart_summary.csv").query("success")
    offset = (ok["sbmlsim_cost"] - ok["final_objective"]).to_numpy()
    # The same function up to a constant, within integration error: with estimated σ_m the fit can take a tiny σ
    # (σ_protein ~ 7e-4 on the noiseless synthetic data), which amplifies the ODE error by 1/σ². Measured on such a
    # run: spread 1.8e-4 nats with sbmlsim at the run's rtol 1e-8, 2.4e-5 at rtol 1e-12 (the rest is JAX at 1e-8);
    # the prior terms differ by exactly one constant.
    assert np.ptp(offset) <= 1e-3, offset

    ref = json.loads((out / "profiles" / "profile_reference.json").read_text())
    assert ref["observation_model"] == "log_fc_gaussian" and np.isclose(ref["threshold"], 1.920729410347062)

    post = out / "posterior"
    diag = json.loads((post / "posterior_diagnostics.json").read_text())
    assert diag["method"] == "laplace" and meta["posterior"]["method"] == "laplace"
    summary = pd.read_csv(post / "posterior_summary.csv")
    names = json.loads((out / "model_spec" / "spec.json").read_text())["parameter_names"]
    sig = [n for n in names if n.startswith("sigma[")]
    assert sig and set(sig) <= set(summary["parameter"])
    assert (summary["q2.5"] <= summary["median"]).all() and (summary["median"] <= summary["q97.5"]).all()
    samples = pd.read_csv(post / "posterior_samples.csv")
    assert sorted(samples["chain"].unique()) == [0] and len(samples) == 100  # laplace_draws independent draws
    # the median of the Laplace log-normal is the MAP (the kept repeat)
    theta_hat = np.load(out / "model_spec" / "theta_hat.npy")
    from phoskintime.networkmodel.model import parameterisation as P

    P.set_mode_from_run(out)
    phys = dict(zip(names, np.asarray(P.to_physical_np(theta_hat), float)))
    med = summary.set_index("parameter")["median"]
    for n in med.index:
        assert np.isclose(med[n], phys[n], rtol=1e-6), (n, med[n], phys[n])
    built = BuiltTables()
    _posterior(out, names, built)
    assert "posterior_draws" in built.arrays


def test_the_runner_fits_estimated_weight_smoothing_with_sbmlsim(tmp_path):
    """weight_smoothing_estimate (λ_kin, λ_tf fitted; PHASE_FINAL_ADD7 item 4): the PEtab problem has λ as SBML
    parameters in the rate laws; the fit runs and sbmlsim's cost differs from PhosKinTime's objective by one constant."""
    out, _conf, rc = _run(tmp_path, 3, flags=["--weight-smoothing-estimate", "true", "--weight-smoothing-kin", "0.3",
                                              "--weight-smoothing-tf", "0.2"])
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    model = (out / "problem" / "petab_v1" / "model.xml").read_text()
    assert 'id="ln_lambda_kin"' in model and "lambda_kin" in model
    ok = pd.read_csv(out / "optimization" / "multistart_summary.csv").query("success")
    assert len(ok) >= 1
    offset = (ok["sbmlsim_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-5 * max(1.0, float(np.abs(offset).max())), offset


def test_the_runner_fits_steady_state_all_with_sbmlsim(tmp_path):
    """initial_condition_policy steady_state_all (PHASE_FINAL_ADD7 item 10): the PEtab problem pre-equilibrates every
    measurement with the drive held at t0 (preeq_flag, t_drive) and the fold-change denominators as reference values;
    the fit runs, and sbmlsim's cost differs from PhosKinTime's objective (roadrunner rest point, PhosKinTime's
    acceptance) by one constant."""
    out, _conf, rc = _run(tmp_path, 3, flags=["--initial-condition-policy", "steady_state_all"])
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    v1 = out / "problem" / "petab_v1"
    assert "preequilibrationConditionId" in (v1 / "measurements.tsv").read_text()
    assert "preeq_flag" in (v1 / "conditions.tsv").read_text()
    ok = pd.read_csv(out / "optimization" / "multistart_summary.csv").query("success")
    assert len(ok) >= 1
    offset = (ok["sbmlsim_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-4 * max(1.0, float(np.abs(offset).max())), offset


def test_the_runner_fits_fixed_tau_pooling_with_sbmlsim(tmp_path):
    """pooling fixed_tau (PHASE_FINAL_ADD7 item 5): the members' marginal prior (mu integrated out) and their
    correlation (prior_correlation.json, applied by exchange.petab.load_sbmlsim); mu is mapped back at its conditional
    optimum, so sbmlsim's cost and PhosKinTime's objective differ by one constant."""
    from tests.test_objective_np import pooled_priors

    out, _conf, rc = _run(tmp_path / "run", 3, flags=["--prior-file", str(pooled_priors(tmp_path, "fixed_tau"))])
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-3000:]
    corr = json.loads((out / "problem" / "petab_v2" / "prior_correlation.json").read_text())["prior_correlation"]
    assert corr and all(0.0 < rho < 1.0 for _a, _b, rho in corr)
    ok = pd.read_csv(out / "optimization" / "multistart_summary.csv").query("success")
    assert len(ok) >= 1
    offset = (ok["sbmlsim_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-5 * max(1.0, float(np.abs(offset).max())), offset


def test_the_fit_levers_come_from_the_run_options():
    """sbmlsim's own optimizer, sampling, timeout, loss and residual, exposed rather than hard-coded.

    `timeout` is the one that bounds a multistart's long tail: a repeat out of time keeps the parameters it
    reached and is recorded as not converged, so it costs the coverage of one start instead of hours of the fit.
    A 64-start fit of a 206-gene model took 45 h with no limit.
    """
    from phoskintime.networkmodel.fit.fit_sbmlsim import fit_settings, lsq_options, run_options

    plain = run_options({})
    assert plain["algorithm"].name == "LEAST_SQUARE"
    assert plain["sampling"].name == "LOGUNIFORM_LHS"
    assert plain["serial"] is False
    assert "timeout" not in plain, "no limit unless one is asked for"
    assert fit_settings({})["loss_function"].name == "LINEAR"
    assert fit_settings({})["residual"].name == "ABSOLUTE"

    asked = {"fit_algorithm": "differential_evolution", "fit_sampling": "uniform", "fit_timeout": 1800.0,
             "fit_serial": True, "fit_loss": "soft_l1", "fit_residual": "normalized_to_baseline"}
    got = run_options(asked)
    assert got["algorithm"].name == "DIFFERENTIAL_EVOLUTION"
    assert got["sampling"].name == "UNIFORM"
    assert got["timeout"] == 1800.0 and got["serial"] is True
    assert fit_settings(asked)["loss_function"].name == "SOFT_L1"
    assert fit_settings(asked)["residual"].name == "NORMALIZED_TO_BASELINE"
    # differential evolution takes no least-squares tolerances
    assert lsq_options(asked) == {}
    assert set(lsq_options({})) == {"ftol", "xtol", "gtol"}


def test_the_runner_fits_a_graph_laplacian_prior_with_sbmlsim(tmp_path):
    """λ option 3 ([[laplacian]] on c_k over shared substrates): the members' multivariate normal on ln θ goes to
    sbmlsim as normal marginals and a correlation (prior_correlation.json), so sbmlsim's cost and PhosKinTime's
    objective (the Laplacian residuals) differ by one constant."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "configs" / "priors_lognormal.toml").read_text(encoding="utf-8")
    priors = tmp_path / "priors_laplacian.toml"
    priors.write_text(text + '\n[[laplacian]]\ngroup = "c_k"\ngraph = "shared_substrates"\nlam = 2.0\n'
                             'source = "test: kinases with common substrates are alike"\n', encoding="utf-8")
    out, _conf, rc = _run(tmp_path / "run", 3, flags=["--prior-file", str(priors)])
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-3000:]
    lap = json.loads((out / "priors_laplacian.json").read_text())["laplacian"]
    assert lap[0]["group"] == "c_k" and lap[0]["edges"]
    corr = json.loads((out / "problem" / "petab_v2" / "prior_correlation.json").read_text())["prior_correlation"]
    assert corr and all(-1.0 < rho < 1.0 for _a, _b, rho in corr)
    meta = json.loads((out / "metadata.json").read_text())
    assert any(t["group"] == "c_k" and t["n_edges"] == len(lap[0]["edges"]) for t in meta_laplacian(meta))
    ok = pd.read_csv(out / "optimization" / "multistart_summary.csv").query("success")
    assert len(ok) >= 1
    offset = (ok["sbmlsim_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-5 * max(1.0, float(np.abs(offset).max())), offset


def meta_laplacian(meta):
    """The [[laplacian]] record wherever metadata.json keeps the prior's record."""
    def walk(x):
        if isinstance(x, dict):
            if "laplacian" in x and isinstance(x["laplacian"], list):
                yield from x["laplacian"]
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
    return list(walk(meta))
