"""``phoskintime run`` over several experimental conditions (issue #82, KNOWN_ISSUES V49).

The owner's decision: *if they're refused, make the runner accept them, with a test that the objective matches the
PEtab export (rel <= 1e-7)*. On the synthetic two-condition input set of ``tests/test_multicondition.py`` ("ctrl"
and "inh": their own kinase drives, "inh" with K2 inhibited to 40 % and measured at fewer times), the runner fits
through the multi-condition PEtab export, every kinetic parameter shared, and

- the objective it reports at θ̂ (``model_spec/fit.json``, the selected repeat of ``multistart_summary.csv``) and
  at θ_start (``phoskintime_reference.json``) is the multi-condition objective of the same problem built again;
- sbmlsim's −log likelihood of the run's own PEtab problem, at θ_start and at θ̂, is that objective's data term
  times ``data_term_factor`` plus ``constant_offset`` (rel <= 1e-7: the two sides integrate with different solvers);
- every output of one trajectory is per condition (``conditions/<id>/``; ``condition`` columns in
  model_trajectories.csv and model_trajectories_dense.csv), and the run's bundle passes ``bundle verify`` and
  carries the conditions;
- under ``steady_state_all`` every condition starts from its own rest point and the run records each one
  (KNOWN_ISSUES V62, fixed); every step after the fit runs per condition (tests/test_multicondition_steps.py).

The runs need ``PHOSKINTIME_E2E=1`` (as tests/test_fit_sbmlsim_runner.py); the pyPESTO run also needs the amici
environment. A single-condition run is unchanged: tests/test_golden_*.py and the e2e tests of the single-condition
runner pin it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.test_multicondition import _write_two_condition_inputs

#: the owner's tolerance for the objective against the PEtab export (sbmlsim integrates the SBML model itself)
PETAB_RTOL = 1e-7
#: the run's objective against the same problem built again in this process (the same code and solver)
SAME_RTOL = 1e-10

e2e = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                         reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")


def _run(folder: Path, *, flags=(), engine: str = "sbmlsim"):
    """The runner on the two-condition input set, smallest settings (2 starts, dense output on, no exports)."""
    from tests.synthetic_network import run_networkmodel

    paths = _write_two_condition_inputs(folder / "in")
    conditions = paths.pop("conditions")
    run_flags = ["--conditions", str(conditions), "--exports", "none", "--dense-trajectory-points", "20",
                 "--fit-engine", engine, *flags]
    out, conf, rc = run_networkmodel(folder, inputs=paths, flags=run_flags, settings={"n_starts": 2})
    return SimpleNamespace(out=out, conf=conf, rc=rc, log=folder / "run.log", paths={**paths,
                           "conditions": conditions}, flags=run_flags)


def _problem(run, work: Path):
    """The run's problem built again in this process from the same config and inputs (``api.problem``)."""
    from phoskintime.networkmodel.run import api

    flags = [a for key, path in run.paths.items() for a in (f"--{key.replace('_', '-')}", str(path))]
    return api.problem(run.conf, flags + [f for f in run.flags if not f.startswith("--conditions")
                                          and f != str(run.paths["conditions"])], work_dir=work)


def _nllh(v1: Path, values: dict, work: Path) -> float:
    """sbmlsim's −log likelihood of the PEtab v1 problem at ``values`` (its estimated parameters)."""
    from sbmlsim.fit.petab_v2.conversion import convert_v1
    from sbmlsim.fit.petab_v2.likelihood import log_likelihood

    v2 = work / "v2"
    if not (v2 / "problem.yaml").is_file():
        convert_v1(v1 / "problem.yaml", v2)
    return -float(log_likelihood(v2 / "problem.yaml", values))


def _estimated(v1: Path) -> pd.DataFrame:
    par = pd.read_csv(v1 / "parameters.tsv", sep="\t")
    return par[par["estimate"].astype(int) == 1]


def _close(a: float, b: float, rtol: float) -> bool:
    return abs(float(a) - float(b)) <= rtol * max(1.0, abs(float(b)))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mc_run")
    r = _run(folder)
    assert r.rc == 0, r.log.read_text(encoding="utf-8")[-4000:]
    return r


@pytest.fixture(scope="module")
def problem(run, tmp_path_factory):
    return _problem(run, tmp_path_factory.mktemp("mc_problem"))


# --------------------------------------------------------------------------------------------------------------------
# the fit
# --------------------------------------------------------------------------------------------------------------------
@e2e
def test_the_run_fits_both_conditions_through_their_petab_problem(run):
    meta = json.loads((run.out / "metadata.json").read_text())
    assert meta["multistart"]["status"] == "complete" and meta["multistart"]["completed"] == 2
    rec = meta["conditions_run"]
    assert rec["ids"] == ["ctrl", "inh"] and rec["condition_specific_parameters"] == 0
    assert sum(rec["data_term_per_condition"].values()) == pytest.approx(rec["data_term"], rel=1e-12)
    v1 = run.out / "problem" / "petab_v1"
    cond = pd.read_csv(v1 / "conditions.tsv", sep="\t")
    assert list(cond["conditionId"]) == ["ctrl", "inh"] and cond.set_index("conditionId").loc["inh", "pf_ck_K2"] == \
        pytest.approx(0.4)
    assert set(pd.read_csv(v1 / "measurements.tsv", sep="\t")["simulationConditionId"]) == {"ctrl", "inh"}


@e2e
def test_the_reported_objective_is_the_multi_condition_objective(run, problem):
    """θ̂ and θ_start: what the run wrote equals the multi-condition objective of the same problem."""
    from phoskintime.networkmodel.data.conditions import MultiConditionObjective

    assert isinstance(problem.numpy_objective(), MultiConditionObjective)
    spec = run.out / "model_spec"
    theta_hat = np.load(spec / "theta_hat.npy")
    fit = json.loads((spec / "fit.json").read_text())
    terms = problem.terms(theta_hat)
    for key in ("objective", "data_term", "prior_term"):
        assert _close(terms[key], fit[key], SAME_RTOL), (key, terms[key], fit[key])
    assert set(fit["per_condition"]) == {"ctrl", "inh"}
    summary = pd.read_csv(run.out / "optimization" / "multistart_summary.csv")
    best = summary[summary["selected_best"]].iloc[0]
    assert _close(best["final_objective"], terms["objective"], SAME_RTOL)
    ref = json.loads((run.out / "problem" / "petab_v1" / "phoskintime_reference.json").read_text())
    start = problem.terms(problem.theta_start)
    assert _close(ref["objective_at_theta_hat"], start["objective"], SAME_RTOL)  # the export is at θ_start
    assert _close(ref["data_term"], start["data_term"], SAME_RTOL)
    assert set(ref["per_condition"]) == {"ctrl", "inh"}


@e2e
def test_the_objective_matches_the_runs_petab_export(run, problem, tmp_path):
    """sbmlsim's −llh of the run's PEtab problem = data term × data_term_factor + constant_offset, rel <= 1e-7, at
    θ_start (the table's nominal values) and at θ̂ (the selected repeat's values, as sbmlsim fitted them)."""
    from sbmlsim.fit.result import OptimizationResult

    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector

    v1 = run.out / "problem" / "petab_v1"
    ref = json.loads((v1 / "phoskintime_reference.json").read_text())
    est = _estimated(v1)
    at_start = {r.parameterId: float(r.nominalValue) for r in est.itertuples()}
    want = ref["data_term_factor"] * problem.terms(problem.theta_start)["data_term"] + ref["constant_offset"]
    got = _nllh(v1, at_start, tmp_path)
    assert _close(got, want, PETAB_RTOL), (got, want)

    meta = json.loads((run.out / "metadata.json").read_text())
    fits = OptimizationResult.from_directory(run.out / "optimization" / "sbmlsim_runs").df_fits
    row = fits[fits["run"] == int(meta["multistart"]["best_start_id"])].iloc[0]
    values = {pid: float(row[pid]) for pid in est["parameterId"]}
    theta_hat = np.load(run.out / "model_spec" / "theta_hat.npy")
    np.testing.assert_allclose(_raw_vector(problem, values), theta_hat, rtol=1e-12)
    want = ref["data_term_factor"] * problem.terms(theta_hat)["data_term"] + ref["constant_offset"]
    got = _nllh(v1, values, tmp_path)
    assert _close(got, want, PETAB_RTOL), (got, want)


# --------------------------------------------------------------------------------------------------------------------
# the steps after the fit
# --------------------------------------------------------------------------------------------------------------------
@e2e
def test_every_output_of_one_trajectory_is_per_condition(run):
    traj = pd.read_csv(run.out / "model_trajectories.csv")
    assert list(traj.columns[:2]) == ["condition", "type"] and set(traj["condition"]) == {"ctrl", "inh"}
    times = traj.groupby("condition")["time"].max()
    assert times["inh"] < times["ctrl"], "each condition on its own time axis ('inh' is measured at fewer times)"
    dense = pd.read_csv(run.out / "model_trajectories_dense.csv")
    assert set(dense["condition"]) == {"ctrl", "inh"}
    # the declared perturbation reaches the outputs: K2's catalytic gain is 40 % in "inh"
    assert not np.allclose(traj[traj["condition"] == "ctrl"].query("time <= 240")["fc_pred"].to_numpy()[:20],
                           traj[traj["condition"] == "inh"].query("time <= 240")["fc_pred"].to_numpy()[:20])
    for cid in ("ctrl", "inh"):
        folder = run.out / "conditions" / cid
        for name in ("network_kinase_inputs.csv", "initial_conditions_y0.csv", "residuals_table.csv",
                     "kinase_activities_dynamic.csv", "S_rates_picked.csv", "goodness_of_fit.png",
                     "diagnostics/dense_kinase_drive.csv", "steady_state_summary/steady_state_convergence.csv",
                     "steady_state_summary/steady_state_protein_summary.csv", "picked_objectives.json"):
            assert (folder / name).is_file(), f"{cid}: {name}"
    for name in ("residuals_table.csv", "kinase_activities_dynamic.csv", "network_kinase_inputs.csv",
                 "initial_conditions_y0.csv"):  # no single-trajectory table at the top of the run
        assert not (run.out / name).exists(), name
    assert not (run.out / "steady_state_summary").exists() and not (run.out / "diagnostics").exists()
    fr = pd.read_csv(run.out / "conditions" / "frechet_by_condition.csv").set_index("condition")
    sel = pd.read_csv(run.out / "optimization" / "frechet_selection.csv")
    assert float(sel["frechet_total"].iloc[0]) == pytest.approx(float(fr["frechet_total"].sum()), rel=1e-12)
    drives = {cid: pd.read_csv(run.out / "conditions" / cid / "network_kinase_inputs.csv", index_col=0)
              for cid in ("ctrl", "inh")}
    assert not np.allclose(drives["ctrl"].to_numpy(), drives["inh"].to_numpy()), "one drive per condition"
    model = run.out / "model"
    assert (model / "model.xml").is_file() and "condition_index" in (model / "model.xml").read_text()
    assert list(pd.read_csv(model / "conditions.tsv", sep="\t")["conditionId"]) == ["ctrl", "inh"]


@e2e
def test_the_bundle_verifies_and_carries_the_conditions(run, tmp_path):
    from phoskintime.common.bundle import check_bundle, make_bundle

    zipped = run.out / f"{run.out.name}.pkt.zip"
    assert zipped.is_file()
    check = check_bundle(zipped)
    assert check.ok, check.errors
    bundle = make_bundle(run.out, tmp_path / "b.pkt")
    assert check_bundle(bundle).ok
    m = json.loads((bundle / "manifest.json").read_text())
    assert [c["id"] for c in m["conditions"]] == ["ctrl", "inh"]
    assert m["conditions"][1]["perturbation"] == "inhibit:K2@0.6"
    for table in ("trajectories", "trajectories_dense"):
        assert set(pd.read_parquet(bundle / "tables" / f"{table}.parquet")["condition"]) == {"ctrl", "inh"}, table
    metrics = pd.read_parquet(bundle / "tables" / "metrics.parquet")
    n_obs = metrics[(metrics["metric"] == "n_obs") & metrics["layer"].isna() & metrics["protein"].isna()]
    by = n_obs.dropna(subset=["condition"]).set_index("condition")["value"]
    assert set(by.index) == {"ctrl", "inh"}
    assert float(n_obs[n_obs["condition"].isna()]["value"].iloc[0]) == by.sum()
    # contract 1.5 (KNOWN_ISSUES V58): both tables carry the condition of each row; later schemas keep them
    assert tuple(int(x) for x in m["bundle_schema"].split(".")) >= (1, 5), m["bundle_schema"]
    missing = {e["artifact"] for e in m["missing"]}
    for table in ("kinase_activity", "steady_state"):
        assert table not in missing, table
        assert set(pd.read_parquet(bundle / "tables" / f"{table}.parquet")["condition"]) == {"ctrl", "inh"}, table
    assert (bundle / "provenance" / "model" / "conditions.tsv").is_file()


@e2e
def test_each_condition_starts_from_its_own_rest_point(tmp_path):
    """KNOWN_ISSUES V62: a steady_state_all run with several conditions fits (each condition pre-equilibrated in
    its own PEtab condition) and records each condition's rest point."""
    r = _run(tmp_path, flags=["--initial-condition-policy", "steady_state_all"])
    assert r.rc == 0, r.log.read_text(encoding="utf-8")[-3000:]
    assert (r.out / "optimization" / "multistart_summary.csv").is_file()
    meta = json.loads((r.out / "metadata.json").read_text(encoding="utf-8"))["pre_equilibration"]
    assert meta["policy"] == "steady_state_all" and sorted(meta["conditions"]) == ["ctrl", "inh"]
    for cid, rec in meta["conditions"].items():
        assert rec["at_steady_state"]["max_abs_rate"] <= rec["tolerance"], cid
        rest = pd.read_csv(r.out / "conditions" / cid / "initial_conditions_steady_state.csv")
        assert len(rest) and np.isfinite(rest["steady_state_y0"]).all(), cid
    assert not (r.out / "initial_conditions_steady_state.csv").exists()


# --------------------------------------------------------------------------------------------------------------------
# the refusals, without a run
# --------------------------------------------------------------------------------------------------------------------
def test_each_refused_step_names_the_setting_to_turn_off():
    """Every step after the fit runs per condition (KNOWN_ISSUES V58), a start at each condition's rest point too
    (KNOWN_ISSUES V62, fixed): nothing is refused."""
    from phoskintime.networkmodel.run.conditions_run import refused_steps

    multi = SimpleNamespace(conditions=(SimpleNamespace(id="a"), SimpleNamespace(id="b")),
                            sys=SimpleNamespace(tf_drive=SimpleNamespace(names=["T1"])))
    prior = SimpleNamespace(pools=lambda pooling: {"g": [0]} if pooling == "empirical_bayes" else {})
    args = SimpleNamespace(profile_likelihood=True, profile_indices="0", posterior_method="mcmc", sensitivity=True,
                           export_time_resolved=True, exports="all", normalize_fc_steady=True,
                           initial_condition_policy="steady_state_all")
    assert refused_steps(args, multi, prior) == []
    args.initial_condition_policy = "data"
    assert refused_steps(args, multi, prior) == []  # every other step runs per condition
    one = SimpleNamespace(conditions=(SimpleNamespace(id="default"),), sys=multi.sys)
    args.initial_condition_policy = "steady_state_all"
    assert refused_steps(args, one, prior) == []  # one condition: the runner's own path, nothing refused


def test_a_condition_on_its_own_time_axis():
    from phoskintime.networkmodel.run.conditions_run import condition_times

    grids = ([0.0, 1.0, 2.0, 4.0], [4.0, 8.0, 16.0], [0.0, 1.0, 2.0, 4.0])
    prot = pd.DataFrame({"time": [0.0, 1.0, 2.0]})
    rna = pd.DataFrame({"time": [8.0]})
    p, r, ph = condition_times(grids, (prot, rna, None), {"protein": 0.0, "rna": 4.0, "phospho": 0.0})
    assert p.tolist() == [0.0, 1.0, 2.0] and r.tolist() == [4.0, 8.0] and ph.tolist() == grids[2]


# --------------------------------------------------------------------------------------------------------------------
# the second engine
# --------------------------------------------------------------------------------------------------------------------
def _amici_missing() -> bool:
    from phoskintime.networkmodel.fit import fit_pypesto

    return fit_pypesto.available() is not None


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1" or _amici_missing(),
                    reason="the pyPESTO run: PHOSKINTIME_E2E=1 in the amici environment")
def test_pypesto_fits_both_conditions_and_matches_the_petab_export(tmp_path):
    """pyPESTO's cost differs from the multi-condition objective by one constant on every repeat, and its −llh at
    θ̂ (sbmlsim's, of the same PEtab problem) is the data term × data_term_factor + constant_offset (rel <= 1e-7)."""
    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector

    r = _run(tmp_path / "p", engine="pypesto")
    assert r.rc == 0, r.log.read_text(encoding="utf-8")[-4000:]
    problem = _problem(r, tmp_path / "w")
    s = pd.read_csv(r.out / "optimization" / "multistart_summary.csv")
    ok = s[s["success"]]
    offset = (ok["pypesto_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-6 * max(1.0, float(np.abs(offset).max())), offset
    theta_hat = np.load(r.out / "model_spec" / "theta_hat.npy")
    fit = json.loads((r.out / "model_spec" / "fit.json").read_text())
    assert _close(problem.terms(theta_hat)["objective"], fit["objective"], SAME_RTOL)
    v1 = r.out / "problem" / "petab_v1"
    ref = json.loads((v1 / "phoskintime_reference.json").read_text())
    best = json.loads((r.out / "optimization" / "pypesto_runs" /
                       f"start_{int(s[s['selected_best']]['start_id'].iloc[0])}.json").read_text())
    np.testing.assert_allclose(_raw_vector(problem, best["x"]), theta_hat, rtol=1e-12)
    want = ref["data_term_factor"] * problem.terms(theta_hat)["data_term"] + ref["constant_offset"]
    assert _close(_nllh(v1, best["x"], tmp_path), want, PETAB_RTOL)
