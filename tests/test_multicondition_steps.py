"""The steps after the fit of a run over several experimental conditions (KNOWN_ISSUES V58, owner decision round 3:
"finish multi-condition after the fit ... make each post-fit step run per condition").

The kinetics are shared, so there are two kinds of step:

- the **parameter steps** -- profile likelihoods, the Laplace posterior, MCMC, empirical-Bayes pooling -- run on the
  joint objective, the sum over the conditions that the fit minimised (``MultiConditionObjective``), through the
  run's multi-condition PEtab problem; no condition is fitted on its own;
- the **prediction steps** -- the sensitivity analysis, the time-resolved export, ``normalize_fc_steady``, the
  data-driven TF drives -- run per condition, each with that condition's own drive, initial state and declared
  perturbations, into ``conditions/<id>/``.

One run on the synthetic two-condition input set of ``tests/test_multicondition.py`` ("ctrl", and "inh" with K2's
catalytic gain at 40 %) takes all of the steps at once, at the smallest settings (the walk of
``tests/cov_fit_helpers.small_walk``, two pooling iterations, a short MCMC of protein B). The runs need
``PHOSKINTIME_E2E=1`` (as tests/test_multicondition_run.py); the problem-level tests below do not.
"""
from __future__ import annotations

from phoskintime.networkmodel.data.time_columns import parse_time_header  # time columns (N37)
import functools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.synthetic_network import ROOT, write_config
from tests.test_multicondition import _write_two_condition_inputs

e2e = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                         reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")

#: the smallest settings that take every step (the MCMC ones are tests/test_cov_fit_run.py's)
SETTINGS = {"observation_model": '"log_fc_gaussian"', "method": '"mcmc"', "proteins": '["B"]', "min_steps": 10,
            "max_steps": 20, "checkpoint_every": 10, "laplace_draws": 40, "walkers_per_dim": 2, "chains": 2,
            "profile_restarts": 1, "fit_tolerance": "1e-6", "sensitivity_analysis": "true",
            "sensitivity_trajectories": 4}


def _project(folder: Path, *, settings=SETTINGS, pooled: bool = True):
    """The two-condition inputs, a config with ``settings`` and the likelihood priors (D_i pooled); with
    ``settings`` empty the repository's own priors file (penalty mode), no pooling."""
    paths = _write_two_condition_inputs(folder / "in")
    conditions = paths.pop("conditions")
    conf = write_config(folder / "config.toml", n_starts=2, profile=bool(settings), profile_indices="0",
                        settings={"output_dir": f'"{(folder / "default_results").as_posix()}"', **settings})
    if not settings:
        return paths, conditions, conf
    priors = folder / "priors.toml"
    text = (ROOT / "configs" / "priors_likelihood.toml").read_text(encoding="utf-8")
    if pooled:
        text = text.replace("[group.D_i]\n", '[group.D_i]\npooling = "empirical_bayes"\n')
    priors.write_text(text, encoding="utf-8")
    conf.write_text(conf.read_text(encoding="utf-8").replace(
        (ROOT / "configs" / "priors_lognormal.toml").as_posix(), priors.as_posix()), encoding="utf-8")
    return paths, conditions, conf


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from tests.cov_fit_helpers import isolated_runtime, run_main, small_walk

    base = tmp_path_factory.mktemp("mc_steps")
    with isolated_runtime(), pytest.MonkeyPatch.context() as mp:
        from phoskintime.networkmodel.uncertainty import empirical_bayes_sbmlsim as eb
        from phoskintime.networkmodel.uncertainty import profile_walk

        mp.setattr(profile_walk, "WalkSettings", small_walk())
        mp.setattr(eb, "fit_pools_sbmlsim", functools.partial(eb.fit_pools_sbmlsim, max_iter=2))
        paths, conditions, conf = _project(base)
        out = run_main(paths, conf, base / "out", "--conditions", conditions, "--exports", "none",
                       "--export-time-resolved", "--dense-trajectory-points", "20")
        yield {"out": out, "conf": conf, "paths": paths, "conditions": conditions}


@pytest.fixture(scope="module")
def meta(run):
    return json.loads((run["out"] / "metadata.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def problem(run):
    from phoskintime.networkmodel.fit.problem import load_problem
    from phoskintime.networkmodel.model import parameterisation

    parameterisation.set_mode_from_run(run["out"])
    return load_problem(run["out"])


def _parts(problem):
    return {cid: part for cid, part, _ov in problem.numpy_objective().parts}


# --------------------------------------------------------------------------------------------------------------------
# the parameter steps: on the joint objective
# --------------------------------------------------------------------------------------------------------------------
@e2e
def test_the_run_takes_every_step(run, meta):
    assert meta["conditions_run"]["n"] == 2 and meta["conditions_run"]["ids"] == ["ctrl", "inh"]
    out = run["out"]
    for name in ("profiles/profile_likelihood_summary.csv", "posterior/posterior_summary.csv",
                 "mcmc/B/diagnostics.json"):
        assert (out / name).is_file(), name
    assert meta["pooling"]["engine"] == "sbmlsim" and meta["pooling"]["iterations"] >= 1


@e2e
def test_the_profiles_score_the_joint_objective(run, problem):
    """The profile reference is the joint data term (the sum over the conditions), not one condition's."""
    ref = json.loads((run["out"] / "profiles" / "profile_reference.json").read_text(encoding="utf-8"))
    theta_hat = np.asarray(problem.theta_hat, float)
    joint = problem.value(theta_hat, prior_off=True)
    assert ref["f_at_theta_hat"] == pytest.approx(joint, rel=1e-10)
    each = [part.value(theta_hat) for part in _parts(problem).values()]
    assert joint == pytest.approx(sum(each), rel=1e-12)
    assert all(abs(v - joint) > 1e-6 * abs(joint) for v in each)  # neither condition alone
    summary = pd.read_csv(run["out"] / "profiles" / "profile_likelihood_summary.csv")
    assert set(summary["side"]) >= {"reference", "below", "above"} and summary["success"].any()


@e2e
def test_the_mcmc_samples_the_joint_posterior(run, problem):
    from phoskintime.networkmodel.uncertainty import posterior_zeus as pz

    folder = run["out"] / "mcmc" / "B"
    diag = json.loads((folder / "diagnostics.json").read_text(encoding="utf-8"))
    x, logp = pz.read_chain(folder, 0)
    lay = pz.layout(problem)
    index = [lay.names.index(n) for n in diag["parameters"]]
    target = pz.LogPosterior(run["out"], index)
    assert logp[-1, 0] == pytest.approx(target(x[-1, 0]), rel=1e-10)
    # the target's objective is the problem's own, which for several conditions is the joint one
    assert target(lay.ell_hat[index]) == pytest.approx(-diag["self_check"]["recorded_best"], rel=1e-8)


@e2e
def test_the_laplace_posterior_covers_the_shared_parameters(run, problem):
    summary = pd.read_csv(run["out"] / "posterior" / "posterior_summary.csv")
    assert len(summary) >= problem.n_model  # the shared kinetic parameters (and the noise σ of the likelihood)
    assert np.isfinite(summary[["mean", "sd", "median", "contraction"]].to_numpy()).all()  # rhat, ess: MCMC only


# --------------------------------------------------------------------------------------------------------------------
# the prediction steps: per condition
# --------------------------------------------------------------------------------------------------------------------
@e2e
def test_the_sensitivity_analysis_runs_per_condition(run):
    out = run["out"]
    assert not (out / "sensitivity_indices.csv").exists()
    tables = {cid: pd.read_csv(out / "conditions" / cid / "sensitivity_indices.csv").set_index("Parameter")
              for cid in ("ctrl", "inh")}
    assert list(tables["ctrl"].index.sort_values()) == list(tables["inh"].index.sort_values())
    common = tables["ctrl"].index
    assert not np.allclose(tables["ctrl"].loc[common, "mu_star"], tables["inh"].loc[common, "mu_star"])


@e2e
def test_the_time_resolved_export_runs_per_condition(run, problem):
    out = run["out"]
    assert not (out / "time_resolved").exists()
    meta, consts = {}, {}
    for cid in ("ctrl", "inh"):
        folder = out / "conditions" / cid / "time_resolved"
        meta[cid] = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        # against the condition's own solve: within the stop bound (FIT_CHECK_REL); the agreement bound 5e-8 is
        # reported by the export (``within_bound``), and on this case "ctrl" agrees to about 7e-8 (KNOWN_ISSUES V58)
        check = meta[cid]["fit_check"]
        assert check["n_times"] > 0 and check["max_rel_diff"] <= check["stop_bound_rel"], check
        consts[cid] = pd.read_csv(folder / "constants.csv").set_index("parameter")["value"]
    # "inh" has K2's catalytic gain at 40 % of the shared fitted value: its own model's constant says so
    k2 = [p for p in consts["ctrl"].index if "K2" in p and p.lower().startswith("c")]
    assert k2, list(consts["ctrl"].index)
    assert consts["inh"][k2[0]] == pytest.approx(0.4 * consts["ctrl"][k2[0]], rel=1e-12)
    # each condition on its own time axis: "inh" is measured at fewer times
    assert max(meta["inh"]["time_sets"]["knots"]["times"]) <= max(meta["ctrl"]["time_sets"]["knots"]["times"])


@e2e
def test_the_runner_writes_each_export_per_condition(run, tmp_path, monkeypatch):
    """The runner's export step (``runner._export_after_run``) with a condition writes into ``conditions/<id>/``
    the archive of that condition's model (tests/test_multicondition_exports.py checks the archive and the web app
    themselves); without one, a multi-condition run is refused by name."""
    import shutil
    from types import SimpleNamespace

    from phoskintime.networkmodel.exchange import standards
    from phoskintime.networkmodel.exchange.standards import ConditionError
    from phoskintime.networkmodel.run.runner import _export_after_run

    # offline and short: no UniProt or GO request, no sensitivity design (the archive's own tests cover them)
    monkeypatch.setattr(standards, "export", functools.partial(standards.export, uniprot=False, gene_ontology=False,
                                                               sensitivity="none"))

    copy = tmp_path / "run"
    shutil.copytree(run["out"], copy, ignore=shutil.ignore_patterns("mcmc", "profiles", "plots", "*.zip"))
    args = SimpleNamespace(output_dir=str(copy))
    written = Path(_export_after_run("standards", args, condition="inh"))
    assert written.is_file() and written.resolve().is_relative_to((copy / "conditions" / "inh").resolve())
    report = json.loads((written.parent / "phoskintime_model_standards_report.json").read_text(encoding="utf-8"))
    assert report["ok"] and report["condition"]["id"] == "inh"
    assert not (copy / "standards").exists()
    with pytest.raises(ConditionError, match="pass condition="):
        _export_after_run("standards", args)


@e2e
def test_the_bundle_is_1_5_with_the_condition_columns(run, tmp_path):
    from phoskintime.common.bundle import check_bundle, make_bundle
    from phoskintime.networkmodel.run import api

    bundle = make_bundle(run["out"], tmp_path / "b.pkt")
    check = check_bundle(bundle)
    assert check.ok, check.errors
    m = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert m["bundle_schema"] == "1.5"
    read = api.read_bundle(bundle)
    for table in ("kinase_activity", "steady_state"):
        assert set(read["tables"][table]["condition"]) == {"ctrl", "inh"}, table
    sens = {e["artifact"]: e["reason"] for e in m["missing"]}.get("sensitivity", "")
    assert "per condition" in sens


# --------------------------------------------------------------------------------------------------------------------
# normalize_fc_steady and the data-driven TFs: per condition, at build (no run)
# --------------------------------------------------------------------------------------------------------------------
def _build(folder: Path, inputs: dict, conditions: Path, conf: Path, *flags):
    from phoskintime.networkmodel.run import api

    args = [a for key, path in inputs.items() for a in (f"--{key.replace('_', '-')}", str(path))]
    return api.problem(conf, [*args, "--conditions", str(conditions), *flags], work_dir=folder)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    from tests.cov_fit_helpers import isolated_runtime

    base = tmp_path_factory.mktemp("mc_build")
    with isolated_runtime():
        paths, conditions, conf = _project(base, settings={}, pooled=False)
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
        yield base, paths, conditions, conf


def test_normalize_fc_steady_divides_each_condition_by_its_own_t0(project):
    base, paths, conditions, conf = project
    p = _build(base / "norm", paths, conditions, conf, "--normalize-fc-steady")
    pho = p.net.df_pho
    for (cid, protein, psite), g in pho.groupby(["condition", "protein", "psite"]):
        g = g.sort_values("time")
        assert float(g["fc"].iloc[0]) == pytest.approx(1.0, rel=1e-12), (cid, protein, psite)
    raw = pd.read_csv(paths["ms"])
    assert set(raw["Condition"]) == {"ctrl", "inh"}


def _with_orphan_tf(base: Path, paths: dict) -> dict:
    """The two-condition inputs plus an orphan TF ``T`` (no sites, so it is data-driven from its mRNA) that regulates
    B; its mRNA differs between the conditions."""
    from phoskintime.networkmodel.run.example import RNA_TIMES as RT

    folder = base / "tf_in"
    folder.mkdir(parents=True, exist_ok=True)
    new = {}
    for key, path in paths.items():
        target = folder / Path(path).name
        target.write_bytes(Path(path).read_bytes())
        new[key] = target
    tf = pd.read_csv(new["tf_net"])
    pd.concat([tf, pd.DataFrame({"Source": ["T"], "Target": ["B"]})]).to_csv(new["tf_net"], index=False)
    rna = pd.read_csv(new["rna"])
    xs = [c for c in rna.columns if parse_time_header(c) is not None]
    rows = []
    for cid, amp in (("ctrl", 0.8), ("inh", 0.2)):
        rows.append({"GeneID": "T", "Condition": cid, **{x: 1.0 + amp * (1.0 - np.exp(-t / 30.0))
                                                         for x, t in zip(xs, RT)}})
    pd.concat([rna, pd.DataFrame(rows)], ignore_index=True).to_csv(new["rna"], index=False)
    with pd.ExcelWriter(new["tfopt"]) as w:
        pd.DataFrame({"mRNA": ["B", "B"], "TF": ["A", "T"], "Value": [1.0, 0.5]}).to_excel(
            w, sheet_name="Alpha Values", index=False)
        pd.DataFrame({"TF": ["A", "T"], "PSite": [None, None], "Value": [1.0, 1.0]}).to_excel(
            w, sheet_name="Beta Values", index=False)
    return new


def test_a_data_driven_tf_follows_each_conditions_own_data(project):
    base, paths, conditions, conf = project
    p = _build(base / "tf", _with_orphan_tf(base, paths), conditions, conf)
    assert "T" in (p.net.tf_info.get("driven") or {})
    parts = _parts(p)
    inputs = p.net.driven_inputs  # model_inputs.csv: the data each condition's drive reads, and its knot
    assert list(inputs.columns)[-1] == "condition" and set(inputs["condition"]) == {"ctrl", "inh"}
    knots_by = {}
    for cid, part in parts.items():
        drive = part.sys.tf_drive
        row = list(drive.names).index("T")
        knots = dict(zip(np.asarray(drive.grid, float), drive.values[row]))
        own = inputs[(inputs["condition"] == cid) & (inputs["protein"] == "T")]
        mean = own.groupby("time")["fc_obs"].mean()  # the drive rule: the mean fc per time, floored at 1e-6
        assert np.array_equal([knots[float(t)] for t in mean.index], np.maximum(mean.to_numpy(), 1e-6)), cid
        assert np.array_equal(own["fc_input"].to_numpy(), [knots[float(t)] for t in own["time"]]), cid
        knots_by[cid] = np.asarray([knots[float(t)] for t in mean.index])
    assert not np.allclose(knots_by["ctrl"], knots_by["inh"]), "one drive per condition"
    # the shared System's drive is the first condition's, as its kinase drive is
    assert np.array_equal(p.sys.tf_drive.values, parts["ctrl"].sys.tf_drive.values)


def test_a_data_driven_tf_matches_the_petab_export(project, tmp_path):
    """The multi-condition PEtab problem selects each condition's own TF drive: sbmlsim's −llh at θ_start is the
    objective's data term times data_term_factor plus constant_offset (rel <= 1e-7, the owner's tolerance)."""
    from tests.test_multicondition_run import PETAB_RTOL, _close, _estimated, _nllh

    from phoskintime.networkmodel.exchange.petab import export_problem

    base, paths, conditions, conf = project
    p = _build(base / "tf_petab", _with_orphan_tf(base, paths), conditions, conf)
    v1 = tmp_path / "v1"
    ref = export_problem(p, np.asarray(p.theta_start, float), v1, eff=p.settings)
    est = _estimated(v1)
    at_start = {r.parameterId: float(r.nominalValue) for r in est.itertuples()}
    want = ref["data_term_factor"] * p.terms(p.theta_start)["data_term"] + ref["constant_offset"]
    got = _nllh(v1, at_start, tmp_path)
    assert _close(got, want, PETAB_RTOL), (got, want)


def test_a_condition_without_the_data_of_a_driven_tf_is_refused_by_name(project):
    base, paths, conditions, conf = project
    inputs = _with_orphan_tf(base, paths)
    rna = pd.read_csv(inputs["rna"])
    rna[~((rna["GeneID"] == "T") & (rna["Condition"] == "inh"))].to_csv(inputs["rna"], index=False)
    with pytest.raises(ValueError, match="condition 'inh': the data-driven TF T"):
        _build(base / "tf_missing", inputs, conditions, conf)
