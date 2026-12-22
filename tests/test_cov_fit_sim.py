"""phoskintime.networkmodel.sim on the golden models: the experiment specification and its refusals, model sources, posterior draws,
experiment bundles with their lineage, the conformance suite's failure reports and ``phoskintime simulate``."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel import sim
from phoskintime.networkmodel.sim import conformance
from phoskintime.networkmodel.sim.__main__ import main as simulate_main
from phoskintime.networkmodel.sim.bundle import ExperimentBundleError, read_bundle, write_bundle
from phoskintime.networkmodel.sim.experiments import SPEC_FORMAT, SpecError, apply_structure, parameter_changes
from phoskintime.networkmodel.sim.model import BUNDLE_MODEL, ModelError

GOLDEN = conformance.GOLDEN / "distributive.xml"
TIMES = (0.0, 5.0, 30.0, 120.0)


@pytest.fixture(scope="module")
def model():
    return sim.load(GOLDEN)


@pytest.mark.parametrize("kwargs, message", [
    ({"kind": "explode"}, "unknown perturbation kind"),
    ({"kind": "inhibit", "target": "MAPK1"}, r"fraction must be in \[0, 1\]"),
    ({"kind": "knockdown", "target": "EGFR", "fraction": 1.5}, r"fraction must be in \[0, 1\]"),
    ({"kind": "set", "target": "ck_MAPK1"}, "needs value"),
    ({"kind": "pulse", "target": "EGFR", "t_off": 0.0, "tau": 10.0}, "needs t_off > 0"),
    ({"kind": "pulse", "target": "EGFR", "t_off": 5.0}, "neither has a default"),
    ({"kind": "pulse", "target": "EGFR", "t_off": 5.0, "tau": 0.0}, "tau > 0"),
    ({"kind": "remove_edge", "kinase": "MAPK1"}, "needs kinase and site, or tf and gene"),
    ({"kind": "inhibit", "target": "MAPK1", "fraction": 0.5, "t_on": 10.0, "t_off": 5.0}, "0 <= t_on < t_off"),
])
def test_a_perturbation_that_means_nothing_is_refused(kwargs, message):
    with pytest.raises(SpecError, match=message):
        sim.Perturbation(**kwargs)


def test_spec_files_round_trip_and_refuse_other_content(tmp_path):
    exp = sim.Experiment("wash", (sim.Perturbation("inhibit", "MAPK1", fraction=0.3, t_on=5.0, t_off=20.0),), TIMES,
                         description="d")
    one = sim.write_spec(exp, tmp_path / "one.json")
    assert sim.read_spec(one) == [exp]
    two = sim.write_spec([exp, sim.Experiment("t")], tmp_path / "two.json")
    assert [e.name for e in sim.read_spec(two)] == ["wash", "t"]
    base = exp.to_dict()
    for change, message in (({"format": "x"}, "not an experiment spec"), ({"extra": 1}, "unknown spec keys"),
                            ({"perturbations": [{"kind": "knockout", "colour": 1}]}, "unknown perturbation key")):
        with pytest.raises(SpecError, match=message):
            sim.Experiment.from_dict({**base, **change})
    # round 4: no output times are built in; an experiment without them takes the run's observed times
    assert sim.Experiment.from_dict({"format": SPEC_FORMAT, "name": "n"}).times == ()


def test_scans_and_presets(model):
    with pytest.raises(SpecError, match="a scan needs"):
        sim.Experiment("x", (sim.Perturbation("knockout", "MAPK1"),), TIMES, scan=(0.1,)).scenarios()
    dose = sim.preset("dose_response", model, target="MAPK1")[0]
    names = [n for n, _ in dose.scenarios()]
    assert names[0] == "dose_MAPK1[0]" and names[-1] == "dose_MAPK1[1]" and len(names) == 7
    assert [p[0].fraction for _, p in dose.scenarios()] == [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    d5 = sim.preset("d5", model)
    assert len(d5) == len(model.kinases) + len(model.genes)
    kd = sim.preset("knockdown", model, target="EGFR", fraction=0.25)[0]
    assert kd.name == "knockdown_EGFR_0.25" and kd.perturbations[0].fraction == 0.25
    pulse = sim.preset("pulse", model, target="EGFR", t_off=7.0, tau=10.0, times=(0, 10))[0]
    assert pulse.times == (0.0, 7.0, 10.0)
    with pytest.raises(SpecError, match="needs a target"):
        sim.preset("knockout", model)
    with pytest.raises(SpecError, match="unknown preset"):
        sim.preset("frobnicate", model, target="MAPK1")


def test_parameter_changes_apply_factor_value_and_washout(model):
    ck = model.parameters["ck_MAPK1"]
    before, timed = parameter_changes(model, [sim.Perturbation("inhibit", "MAPK1", fraction=0.25, t_on=5.0,
                                                               t_off=20.0)])
    assert before == {} and timed == [(5.0, {"ck_MAPK1": 0.75 * ck}), (20.0, {"ck_MAPK1": ck})]
    before, _ = parameter_changes(model, [sim.Perturbation("set", "ck_MAPK1", value=2.5)])
    assert before == {"ck_MAPK1": 2.5}
    before, _ = parameter_changes(model, [sim.Perturbation("knockout", "MAPK1")], values={"ck_MAPK1": 9.0})
    assert before == {"ck_MAPK1": 0.0}
    before, _ = parameter_changes(model, [sim.Perturbation("inhibit", "MAPK1", fraction=0.5)], values={"ck_MAPK1": 8.0})
    assert before == {"ck_MAPK1": 4.0}  # the factor acts on the draw


@pytest.mark.parametrize("perturbation, message", [
    (sim.Perturbation("knockout", "NOPE"), "the model has no ck_NOPE; kinases"),
    (sim.Perturbation("knockdown", "NOPE", fraction=0.5), "the model has no A_NOPE; genes"),
    (sim.Perturbation("set", "zz", value=1.0), "the model has no zz; parameters"),
])
def test_a_target_the_model_does_not_have_is_named(model, perturbation, message):
    with pytest.raises(SpecError, match=message):
        parameter_changes(model, [perturbation])


@pytest.mark.parametrize("perturbation, message", [
    (sim.Perturbation("remove_edge", kinase="MAPK1", site="EGFR_S_1"), "no S_EGFR_S_1; sites"),
    (sim.Perturbation("remove_edge", tf="EGFR", gene="NOPE"), "no TFinput_NOPE; genes"),
    (sim.Perturbation("remove_edge", kinase="NOPE", site="EGFR_T_693"), "does not enter"),
    (sim.Perturbation("pulse", "NOPE", t_off=5.0, tau=10.0), "no kinase drive K_NOPE"),
])
def test_a_structural_change_the_model_cannot_take_is_named(model, perturbation, message):
    with pytest.raises(SpecError, match=message):
        apply_structure(model, [perturbation])


def test_model_sources(tmp_path, model):
    with pytest.raises(ModelError, match="not found"):
        sim.load(tmp_path / "missing")
    with pytest.raises(ModelError, match="no SBML model"):
        sim.load(tmp_path)
    (tmp_path / "bad.xml").write_text("<nothing/>")
    with pytest.raises(ModelError, match="not an SBML model"):
        sim.load(tmp_path / "bad.xml")
    with zipfile.ZipFile(tmp_path / "empty.zip", "w") as z:
        z.writestr("readme.txt", "x")
    with pytest.raises(ModelError, match="holds no model.xml"):
        sim.load(tmp_path / "empty.zip")
    with zipfile.ZipFile(tmp_path / "a.omex", "w") as z:
        z.writestr("model.xml", model.sbml)
    assert sim.load(tmp_path / "a.omex").sha256 == model.sha256
    run = tmp_path / "run"
    (run / "sbml_reactions").mkdir(parents=True)
    (run / "sbml_reactions" / "networkmodel_reactions.xml").write_text(model.sbml)
    assert sim.load(run).sha256 == model.sha256 and "networkmodel_reactions" in sim.load(run).source


def _draw_files(run, model):
    cols = {"chain": [0] * 6, "c_k[MAPK1]": model.parameters["ck_MAPK1"] * np.linspace(0.5, 1.5, 6),
            "A_i[EGFR]": np.full(6, model.parameters["A_EGFR"]), "tf_scale": np.full(6, 1.0),
            "sigma[protein]": np.full(6, 0.1)}
    for folder in (run / "posterior", run / "mcmc" / "network"):
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_csv(folder / "posterior_samples.csv", index=False)


def test_posterior_draws_become_sbml_parameters_and_bands(tmp_path, model):
    _draw_files(tmp_path, model)
    d = sim.load_draws(tmp_path, "laplace", n=4, seed=2)
    assert set(d.columns) == {"ck_MAPK1", "A_EGFR", "tf_scale"} and len(d) == 4
    assert d.attrs["source"] == "laplace" and d.attrs["n"] == 4
    assert np.array_equal(d.to_numpy(), sim.load_draws(tmp_path, "laplace", n=4, seed=2).to_numpy())
    assert len(sim.load_draws(tmp_path, "mcmc", n=100)) == 6
    with pytest.raises(SpecError, match="laplace or mcmc"):
        sim.load_draws(tmp_path, "vi")
    with pytest.raises(SpecError, match="has no mcmc posterior"):
        sim.load_draws(tmp_path, "mcmc", protein="EGFR")
    exp = sim.Experiment("t", times=TIMES)
    res = sim.simulate(GOLDEN, exp, draws=d, variables=["Ptotal_EGFR", "X_EGFR_T_693"])
    q = res.bands[res.bands.variable == "X_EGFR_T_693"]
    assert (q["q0.025"] <= q["q0.5"]).all() and (q["q0.5"] <= q["q0.975"]).all()
    assert q["q0.975"].iloc[-1] > q["q0.025"].iloc[-1]  # the c_k draws spread the site
    assert res.trajectories.groupby("variable")["fold_change"].first().eq(1.0).all()
    with pytest.raises(SpecError, match="parameters the model does not have"):
        sim.simulate(model, exp, draws=pd.DataFrame({"ck_NOPE": [1.0]}))


def test_experiment_bundles_keep_lineage_and_are_checked(tmp_path, model):
    parent = tmp_path / "run.pkt.zip"
    with zipfile.ZipFile(parent, "w") as z:
        z.writestr("manifest.json", json.dumps({"bundle_id": "abc"}))
        z.writestr(BUNDLE_MODEL, model.sbml)
    res = sim.simulate(parent, sim.Experiment("t", times=TIMES))
    out = write_bundle(res, tmp_path / "x.pke.zip")
    man = read_bundle(out)["manifest"]
    assert man["lineage"]["parent_bundle_id"] == "abc" and man["lineage"]["model_sha256"] == model.sha256
    with pytest.raises(ExperimentBundleError, match="exists"):
        write_bundle(res, out)
    # a bundle folder as the parent
    folder = tmp_path / "pkt"
    (folder / "provenance" / "model").mkdir(parents=True)
    (folder / BUNDLE_MODEL).write_text(model.sbml)
    (folder / "manifest.json").write_text(json.dumps({"bundle_id": "def"}))
    d = write_bundle(sim.simulate(folder, sim.Experiment("t", times=TIMES)), tmp_path / "dir_bundle")
    assert read_bundle(d)["manifest"]["lineage"]["parent_bundle_id"] == "def"
    assert read_bundle(d)["bands"].empty
    # a manifest that is no run bundle gives no parent
    (folder / "manifest.json").write_text("{}")
    d2 = write_bundle(sim.simulate(folder, sim.Experiment("t", times=TIMES)), tmp_path / "dir_bundle2")
    assert "parent_bundle_id" not in read_bundle(d2)["manifest"]["lineage"]
    # tampering
    (d / "spec.json").write_text("[]")
    with pytest.raises(ExperimentBundleError, match="spec.json is missing or changed"):
        read_bundle(d)
    m = json.loads((d2 / "manifest.json").read_text())
    (d2 / "manifest.json").write_text(json.dumps({**m, "format": "other"}))
    with pytest.raises(ExperimentBundleError, match="not an experiment bundle"):
        read_bundle(d2)
    with pytest.raises(ExperimentBundleError, match="no manifest.json"):
        read_bundle(tmp_path / "pkt" / "provenance")


def test_the_conformance_suite_reports_a_failing_and_a_missing_scenario(monkeypatch):
    def _bad(runtime, model, experiments):
        got = {k: v for e in experiments for k, v in conformance.simulate_roadrunner(model, e).items()}
        names = sorted(got)
        got[names[0]] = got[names[0]] * 1.01
        del got[names[1]]
        return got

    monkeypatch.setattr(conformance, "_run", _bad)
    r = conformance.run(runtimes=("roadrunner",), models=("distributive",)).sort_values("scenario")
    assert list(r["ok"])[:2] == [False, False] and r["ok"].iloc[2:].all()
    assert list(r["note"])[1] == "scenario or shape missing" and r["max_rel_diff"].iloc[0] > 1e-3

    def _raise(*a):
        raise RuntimeError("engine broke")

    monkeypatch.setattr(conformance, "_run", _raise)
    r = conformance.run(runtimes=("roadrunner",), models=("distributive",))
    assert list(r["ok"]) == [False] and r["note"].iloc[0] == "engine broke"
    monkeypatch.setattr(conformance, "node", lambda: None)
    r = conformance.run(runtimes=("browser",), models=("distributive",))
    assert r["ok"].iloc[0] is None and "Node.js not installed" in r["note"].iloc[0]


def test_simulate_command_run_show_and_exit_codes(tmp_path, model, capsys, monkeypatch):
    _draw_files(tmp_path / "run", model)
    spec = tmp_path / "spec.json"
    out = tmp_path / "ko.pke.zip"
    assert simulate_main(["run", "--model", str(GOLDEN), "--preset", "knockout", "--target", "MAPK1", "--times",
                          "0,5,30", "--draws", str(tmp_path / "run"), "--n-draws", "3", "--out", str(out),
                          "--write-spec", str(spec)]) == 0
    assert "1 scenarios, bands over 3 laplace draws" in capsys.readouterr().out
    assert sorted(read_bundle(out)["results"]["time"].unique()) == [0.0, 5.0, 30.0]
    assert simulate_main(["run", "--model", str(GOLDEN), "--spec", str(spec), "--out", str(tmp_path / "again")]) == 0
    a, b = read_bundle(out)["results"], read_bundle(tmp_path / "again")["results"]
    assert np.allclose(a["value"], b["value"])
    capsys.readouterr()
    assert simulate_main(["show", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["scenarios"] == ["knockout_MAPK1"]
    assert simulate_main(["run", "--model", str(GOLDEN), "--preset", "knockout", "--out", str(tmp_path / "n")]) == 2
    assert "needs a target" in capsys.readouterr().err
    assert simulate_main(["show", str(tmp_path / "again" / "..")]) == 2
    assert simulate_main(["conformance", "--runtimes", "roadrunner"]) == 0
    assert "distributive" in capsys.readouterr().out
    monkeypatch.setattr(conformance, "run", lambda runtimes: pd.DataFrame({"ok": [False]}))
    assert simulate_main(["conformance"]) == 1


@pytest.mark.parametrize("go, code", [(True, 0), (False, 1)])
def test_simulate_web_command_reports_go_or_no_go(tmp_path, monkeypatch, capsys, go, code):
    from phoskintime.networkmodel.sim import web

    monkeypatch.setattr(web, "compile_web", lambda model, out: (out.mkdir(parents=True), out)[1])
    monkeypatch.setattr(web, "go_no_go", lambda model: {"go": go})
    assert simulate_main(["web", "--model", str(GOLDEN), "--out", str(tmp_path / "w"), "--check"]) == code
    assert json.loads((tmp_path / "w" / "go_no_go.json").read_text()) == {"go": go}
    assert simulate_main(["web", "--model", str(GOLDEN), "--out", str(tmp_path / "w2")]) == 0
    assert not (tmp_path / "w2" / "go_no_go.json").exists()
