"""phoskintime.networkmodel.sim (issues #90-#92, #95, #96): experiments on a fitted SBML model, through the library, the command
line and the app; every runtime reproduces the golden trajectories; the layer imports nothing from the fitting stack."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel import sim
from phoskintime.networkmodel.sim import conformance
from phoskintime.networkmodel.sim.bundle import ExperimentBundleError, read_bundle, write_bundle
from phoskintime.networkmodel.sim.experiments import SpecError, apply_structure, parameter_changes
from phoskintime.networkmodel.sim.web import node

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = conformance.GOLDEN / "distributive.xml"
TIMES = (0.0, 5.0, 30.0, 120.0)


@pytest.fixture(scope="module")
def model():
    return sim.load(GOLDEN)


def test_the_layer_imports_nothing_from_the_fitting_stack():
    code = ("import sys; from phoskintime.networkmodel import sim; m = sim.load(r'%s'); "
            "sim.simulate(m, sim.preset('knockout', m, target='MAPK1', times=(0, 10)));"
            "bad = sorted(n for n in sys.modules if n.startswith(('phoskintime.config_loader', 'phoskintime.networkmodel.run.config', "
            "'phoskintime.networkmodel.run.runner', 'phoskintime.networkmodel.fit.problem', 'phoskintime.networkmodel.fit_', "
            "'phoskintime.networkmodel.exchange', 'phoskintime.networkmodel.Posterior', "
            "'phoskintime.networkmodel.fit.priors', 'phoskintime.networkmodel.data.io')));"
            "print(bad); sys.exit(bool(bad))") % GOLDEN
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr[-2000:]


def test_conformance_every_runtime_reproduces_the_golden_trajectories():
    r = conformance.run()
    assert not (r["ok"] == False).any(), r[r["ok"] == False].to_string()  # noqa: E712
    assert set(r["model"]) == set(conformance.MODELS)
    if node() is not None:
        assert (r[r.runtime == "browser"]["max_rel_diff"] <= conformance.TOLERANCE_REL).all()


def test_knockout_edge_removal_and_pulse_change_the_biology_they_name(model):
    base = sim.simulate(model, sim.preset("timecourse", model, times=TIMES)).trajectories
    ko = sim.simulate(model, sim.preset("knockout", model, target="MAPK1", times=TIMES)).trajectories
    edge = sim.Experiment("edge", (sim.Perturbation("remove_edge", kinase="MAPK1", site="EGFR_T_693"),), TIMES)
    cut = sim.simulate(model, edge).trajectories
    pick = lambda t, v: t[t.variable == v]["value"].to_numpy()  # noqa: E731
    # removing MAPK1 -> EGFR T693 changes that site, as does the knockout of MAPK1
    assert not np.allclose(pick(base, "X_EGFR_T_693"), pick(cut, "X_EGFR_T_693"))
    assert not np.allclose(pick(base, "X_EGFR_T_693"), pick(ko, "X_EGFR_T_693"))
    pulse = sim.Experiment("pulse", (sim.Perturbation("pulse", "EGFR", t_off=5.0, tau=10.0),), TIMES)
    sbml = apply_structure(model, pulse.perturbations)
    assert "exp(" in sim.FittedModel.from_sbml(sbml).rules()["K_EGFR"] and sbml != model.sbml
    p = sim.simulate(model, pulse).trajectories
    np.testing.assert_allclose(p[p.time <= 5.0].value, base[base.time <= 5.0].value, rtol=1e-6)  # before withdrawal
    assert not np.allclose(p[p.time == 120.0].value, base[base.time == 120.0].value)


def test_inhibition_window_restores_the_parameter(model):
    p = sim.Perturbation("inhibit", "EGFR", fraction=0.5, t_on=10.0, t_off=60.0)
    before, timed = parameter_changes(model, (p,))
    v = model.parameters["ck_EGFR"]
    assert before == {} and timed == [(10.0, {"ck_EGFR": 0.5 * v}), (60.0, {"ck_EGFR": v})]


def test_unknown_targets_and_specs_are_refused(model):
    with pytest.raises(SpecError, match="no ck_NOPE"):
        sim.simulate(model, sim.preset("knockout", model, target="NOPE"))
    with pytest.raises(SpecError):
        sim.Perturbation("inhibit", "EGFR", fraction=1.5)
    with pytest.raises(SpecError):
        sim.Experiment.from_dict({"format": sim.experiments.SPEC_FORMAT, "name": "x", "colour": "red"})


def test_d5_spec_round_trip(tmp_path, model):
    d5 = sim.preset("d5", model)
    assert len(d5) == len(model.kinases) + len(model.genes)
    assert sim.read_spec(sim.write_spec(d5, tmp_path / "d5.json")) == d5


def test_bands_over_draws_and_the_experiment_bundle(tmp_path, model):
    rng = np.random.default_rng(1)
    draws = pd.DataFrame({k: model.parameters[k] * rng.uniform(0.5, 1.5, 12) for k in ("ck_EGFR", "A_EGFR")})
    draws.attrs = {"source": "test", "n": 12, "seed": 1}
    exp = sim.preset("dose_response", model, target="EGFR", times=TIMES)
    res = sim.simulate(model, exp, draws=draws)
    assert res.trajectories.scenario.nunique() == 7 and res.bands.scenario.nunique() == 7
    b = res.bands[res.bands.time == 30.0].dropna()
    assert (b["q0.025"] <= b["q0.975"]).all()
    out = write_bundle(res, tmp_path / "dose.pke.zip")
    back = read_bundle(out)
    assert back["manifest"]["lineage"]["model_sha256"] == model.sha256 and back["manifest"]["draws"]["n"] == 12
    pd.testing.assert_frame_equal(back["results"], res.trajectories, check_dtype=False)
    with pytest.raises(ExperimentBundleError):
        write_bundle(res, out)


def test_api_and_command_line(tmp_path):
    from phoskintime.networkmodel.run import api

    res = api.simulate(GOLDEN, preset="timecourse", times=TIMES, out=tmp_path / "api")
    assert (tmp_path / "api" / "manifest.json").is_file() and len(res.trajectories)
    cli = [sys.executable, "-m", "phoskintime.config.cli", "simulate"]
    p = subprocess.run([*cli, "run", "--model", str(GOLDEN), "--preset", "knockout", "--target", "MAPK1",
                        "--out", str(tmp_path / "ko.pke.zip")], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    p = subprocess.run([*cli, "show", str(tmp_path / "ko.pke.zip")], cwd=ROOT, capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 0 and "knockout_MAPK1" in p.stdout


@pytest.mark.skipif(node() is None, reason="the browser engine needs Node.js here")
def test_browser_engine_compile_and_go_no_go(tmp_path, model):
    from phoskintime.networkmodel.sim.web import compile_web, go_no_go

    out = compile_web(model, tmp_path / "web")
    for f in ("model.wasm", "model.json", "engine.wasm", "mathlib.wasm", "sbmlsim-core.js", "lineage.json"):
        assert (out / f).is_file(), f
    report = go_no_go(model, repeat=5)
    assert report["go"], report


def test_app_runs_an_experiment_on_a_run(tmp_path):
    from phoskintime.networkmodel.app import backend

    session = backend.Session(tmp_path)
    run = session.workspace / "p" / "runs" / "r1"
    (run / "model").mkdir(parents=True)
    (session.workspace / "p" / "config.toml").write_text((ROOT / "configs" / "config.toml").read_text())
    shutil.copy(GOLDEN, run / "model" / "model.xml")
    (run / "scalar_objective.csv").write_text("scalar_objective\n0.1\n")
    info = session.experiments("p", "r1")
    assert info["available"] and "EGFR" in info["kinases"] and not info["draws"]
    with pytest.raises(ValueError):
        session.start_experiment("p", "r1", "knockout", target="NOPE")
    started = session.start_experiment("p", "r1", "knockout", target="MAPK1")
    for _ in range(600):
        s = session.job_status("p", "r1", backend.EXPERIMENT_JOB)
        if s["state"] != "running":
            break
        import time

        time.sleep(0.5)
    assert s["state"] == "finished", s["log"]
    assert session.experiment_bundle("p", "r1", started["bundle"]).is_file()
    assert session.experiments("p", "r1")["bundles"] == [started["bundle"]]


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
def test_a_fit_writes_its_model_and_experiments_reproduce_it(tmp_path):
    """Acceptance of #90: a run writes model/model.xml (also in its bundle) and the unperturbed experiment reproduces
    the fold changes PhosKinTime reports at the fit."""
    from tests.synthetic_network import run_networkmodel

    out, _conf, rc = run_networkmodel(tmp_path / "run")
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    model = sim.load(out)
    bundle = next(out.glob("*.pkt.zip"))
    assert sim.load(bundle).sha256 == model.sha256
    traj = pd.read_csv(out / "model_trajectories.csv")
    prot = traj[traj.type == "Protein"]
    times = sorted(set(prot.time) | {0.0})
    res = sim.simulate(model, sim.preset("timecourse", model, times=times)).trajectories
    worst = 0.0
    for gene, g in prot.groupby("protein"):
        s = res[res.variable == f"Ptotal_{sim.model.sbml_id(gene)}"].set_index("time")["fold_change"]
        worst = max(worst, float(np.max(np.abs(s.loc[g.time].to_numpy() / g.fc_pred.to_numpy() - 1.0))))
    assert worst < 1e-5, worst
