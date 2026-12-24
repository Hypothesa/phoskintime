"""phoskintime.Model and phoskintime.compare (the facade): each method returns what the function it calls returns
for the same input (an invented study folder, tests.study_synthetic; one small fit for the module)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import phoskintime
from phoskintime.facade import Model, NotFitted, newest_run, runner_args
from tests.study_synthetic import write_study

KINASE, SITE = "K10001", "P10001_S_5"  # an edge of the synthetic study's network
PRIORS = Path(__file__).resolve().parents[1] / "configs" / "priors_likelihood.toml"


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    root = write_study(tmp_path_factory.mktemp("facade") / "s")
    log = root.parent / "run.log"
    # log_fc_gaussian needs priors in mode 'likelihood' (the template's priors file is in mode 'penalty')
    return Model(root).fit(likelihood="log_fc_gaussian", priors=PRIORS, log=log)


def test_the_three_settings_are_the_runner_options(tmp_path):
    pri = tmp_path / "p.toml"
    assert runner_args() == []
    assert runner_args("log_fc_gaussian", "laplace", pri) == [
        "--observation-model", "log_fc_gaussian", "--posterior-method", "laplace", "--prior-file", str(pri.resolve())]


def test_the_newest_finished_run_is_opened(tmp_path):
    def run(path, status):
        path.mkdir(parents=True)
        (path / "metadata.json").write_text(json.dumps({"multistart": {"status": status}}))
        return path

    assert newest_run(tmp_path / "none") is None
    a = run(tmp_path / "r" / "a", "complete")
    run(tmp_path / "r" / "b", "failed")
    assert newest_run(tmp_path / "r") == a
    assert newest_run(run(tmp_path / "single", "complete")) == tmp_path / "single"


def test_a_study_without_a_run(tmp_path):
    root = write_study(tmp_path / "s")
    m = Model(root)
    assert m.run_dir is None
    with pytest.raises(NotFitted, match="fit"):
        m.trajectories()
    with pytest.raises(FileNotFoundError, match="not a study folder"):
        Model(tmp_path / "nothing")


def test_phoskintime_exports_the_facade():
    assert phoskintime.Model is Model and phoskintime.compare.__module__ == "phoskintime.facade"


def test_fit_opens_its_run_and_a_new_model_opens_it_again(fitted):
    assert fitted.run_dir == fitted.root / "results"
    meta = json.loads((fitted.run_dir / "metadata.json").read_text())
    assert meta["effective_settings"]["options"]["observation_model"] == "log_fc_gaussian"
    assert Model(fitted.root).run_dir == fitted.run_dir


def test_the_tables_are_read_results(fitted):
    from phoskintime.networkmodel.run import api

    mine, theirs = fitted.tables(), api.read_results(fitted.run_dir)
    assert set(mine) == set(theirs) and mine["missing"] == theirs["missing"]
    pd.testing.assert_frame_equal(fitted.trajectories(), theirs["trajectories"])
    pd.testing.assert_frame_equal(fitted.steady_state(), theirs["steady_state"])
    par = fitted.parameters()
    pd.testing.assert_frame_equal(par[theirs["parameters"].columns], theirs["parameters"])
    if "parameter_provenance" in theirs:
        assert "provenance" in par
    # a table the run does not have: the reason read_results gives
    with pytest.raises(KeyError, match="sensitivity"):
        fitted.sensitivity()


def test_explain_and_equations(fitted, tmp_path):
    from sbmlode import OdeSystem

    from phoskintime.networkmodel.run import api

    assert fitted.explain() == api.explain_mechanism(fitted.root / "mechanism.toml")
    xml = api.export_sbml(fitted.run_dir, tmp_path / "x")
    assert fitted.equations() == OdeSystem.from_sbml(str(xml)).render("markdown")


def test_plot_fit_is_a_figure(fitted):
    from matplotlib.figure import Figure

    assert isinstance(fitted.plot_fit(), Figure)
    assert isinstance(fitted.plot_fit(site="S_5"), Figure)
    with pytest.raises(KeyError):
        fitted.plot_fit(site="no such site")


def _frames(result):
    return result.trajectories.sort_values(list(result.trajectories.columns[:3])).reset_index(drop=True)


@pytest.mark.parametrize("name,call,options", [
    ("knockout", lambda lab: lab.knockout(KINASE), {"target": KINASE}),
    ("inhibit", lambda lab: lab.inhibit(KINASE, 0.8), {"target": KINASE, "fraction": 0.8}),
    ("pulse", lambda lab: lab.pulse(KINASE, off=30, tau=5), {"target": KINASE, "t_off": 30, "tau": 5}),
    ("knockdown", lambda lab: lab.knockdown("P10001", 0.5), {"target": "P10001", "fraction": 0.5}),
    ("dose_response", lambda lab: lab.dose_response(KINASE), {"target": KINASE}),
])
def test_the_lab_is_api_simulate_with_the_unperturbed_course(fitted, name, call, options):
    from phoskintime.networkmodel import sim
    from phoskintime.networkmodel.run import api

    res = call(fitted.lab)
    fm = sim.load(fitted.run_dir)
    want = api.simulate(fm, sim.preset("timecourse", fm) + sim.preset(name, fm, **options))
    assert "timecourse" in set(res.trajectories["scenario"])
    pd.testing.assert_frame_equal(_frames(res), _frames(want))


def test_pulse_needs_off_and_tau(fitted):
    with pytest.raises(TypeError):
        fitted.lab.pulse(KINASE)  # no default time scale


def test_cut_removes_one_edge(fitted):
    from phoskintime.networkmodel import sim
    from phoskintime.networkmodel.run import api

    res = fitted.lab.cut(KINASE, SITE)
    fm = sim.load(fitted.run_dir)
    exp = sim.Experiment(f"cut_{KINASE}_{SITE}", (sim.Perturbation("remove_edge", kinase=KINASE, site=SITE),))
    pd.testing.assert_frame_equal(_frames(res), _frames(api.simulate(fm, sim.preset("timecourse", fm) + [exp])))


def test_compare_is_compare_runs(fitted):
    from phoskintime.networkmodel.run import api

    pd.testing.assert_frame_equal(phoskintime.compare([fitted]), api.compare_runs([fitted.run_dir]))


def test_next_experiment_reads_the_design_analysis(fitted):
    table = fitted.lab.next_experiment()
    assert list(table["design"]) == ["D1", "D2", "D3", "D4", "D5", "D6"]
    res = json.loads((fitted.run_dir / "analysis" / "design" / fitted.run_dir.name / "experiment_design.json").read_text())
    hat = res["points"]["theta_hat"]
    assert [r.get("rank") for r in (hat.get(d, {}) for d in table["design"])] == list(table["rank"].where(
        table["rank"].notna(), None))


def test_bundle_and_explore_call_their_functions(fitted, tmp_path, monkeypatch):
    from phoskintime.common.bundle import check_bundle
    from phoskintime.networkmodel.app import server

    bundle = fitted.make_bundle(tmp_path / "b.pkt.zip", zip=True)
    assert check_bundle(bundle).ok
    seen = {}
    monkeypatch.setattr(server, "serve", lambda **kw: seen.update(kw) or 0)
    assert fitted.explore(open_browser=False) == 0 and seen == {"source": fitted.run_dir, "open_browser": False}


def test_sensitivity_of_one_observable(fitted):
    from matplotlib.figure import Figure

    from phoskintime.networkmodel.sim.sensitivity import BY_OBSERVABLE_CSV

    f = fitted.run_dir / BY_OBSERVABLE_CSV  # the file sensitivity_by_observable = true writes, invented here
    pd.DataFrame({"Parameter": ["a", "b", "a"], "observable": ["X_P1_S_1", "X_P1_S_1", "X_P1_S_2"],
                  "mu_star": [0.5, 0.1, 0.2], "sigma": [0.1, 0.1, 0.1]}).to_csv(f, index=False)
    try:
        want = pd.read_csv(f).query("observable == 'X_P1_S_1'").reset_index(drop=True)
        pd.testing.assert_frame_equal(fitted.sensitivity("P1_S_1"), want)  # a site
        pd.testing.assert_frame_equal(fitted.sensitivity("X_P1_S_1"), want)  # its observable id
        assert isinstance(fitted.plot_sensitivity("P1_S_1"), Figure)
        with pytest.raises(KeyError, match="P1_S_9"):
            fitted.sensitivity("P1_S_9")
    finally:
        f.unlink()
    with pytest.raises(KeyError, match="sensitivity_by_observable"):
        fitted.sensitivity("P1_S_1")


def test_export_is_export_standards(fitted, tmp_path, monkeypatch):
    from phoskintime.networkmodel.run import api

    seen = {}
    monkeypatch.setattr(api, "export_standards", lambda run, out, **kw: seen.update(run=run, out=out, **kw) or {"ok": 1})
    assert fitted.export(tmp_path / "x", sensitivity="none") == {"ok": 1}
    assert seen == {"run": fitted.run_dir, "out": tmp_path / "x", "sensitivity": "none"}


def test_the_docs_example_runs(fitted):
    """The example of docs/Documentation/python.md, on the fitted study (it opens the run instead of fitting)."""
    import re

    page = (Path(__file__).resolve().parents[1] / "docs" / "Documentation" / "python.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(.*?)```", page, flags=re.S).group(1)
    exec(compile(code, "python.md", "exec"), {"STUDY": fitted.root, "PRIORS": PRIORS, "KINASE": KINASE})


# ---- round 2: the rest of what PhosKinTime already computes, draws or writes ----------------------------------------
@pytest.mark.parametrize("method,table", [("activity", "kinase_activity"), ("starts", "multistart"),
                                          ("quality", "metrics"), ("dense", "trajectories_dense"),
                                          ("forms", "forms")])
def test_the_named_tables_are_read_results(fitted, method, table):
    from phoskintime.networkmodel.run import api

    res = api.read_results(fitted.run_dir)
    if table in res:
        pd.testing.assert_frame_equal(getattr(fitted, method)(), res[table])
    else:  # the reason read_results gives (dense_trajectory_points = 0; a family without generated forms)
        with pytest.raises(KeyError, match=table):
            getattr(fitted, method)()


def test_the_run_files_are_read_as_written(fitted):
    run = fitted.run_dir
    pd.testing.assert_frame_equal(fitted.rates(), pd.read_csv(run / "S_rates_picked.csv"))
    pd.testing.assert_frame_equal(fitted.bounds(),
                                  pd.read_csv(run / "insights/parameters/raw_theta_parameters_near_bounds.csv"))
    cov = fitted.coverage()
    assert set(cov) == {p.stem for p in (run / "insights" / "network").glob("*.csv")}
    figs = fitted.figures()
    assert "goodness_of_fit.png" in figs and all(p.is_file() for p in figs.values())


def test_insights_accumulators_and_temporal_run_their_analyses(fitted):
    sheets = fitted.insights()
    assert list(sheets) == ["1_Refractory_Period", "2_Kinetic_Lag", "3_Saturation", "4_Feedback_Gain"]
    assert "Accumulator" in fitted.accumulators()
    gsa = fitted.temporal(samples=8)
    files = sorted((fitted.run_dir / "analysis" / "temporal").glob("gsa_*.csv"))
    assert set(gsa["protein"]) == {f.stem[4:] for f in files}
    pd.testing.assert_frame_equal(gsa[gsa["protein"] == files[0].stem[4:]].drop(columns="protein")
                                  .reset_index(drop=True), pd.read_csv(files[0]))


def test_subnetworks_and_motifs_read_the_study_network(fitted, tmp_path):
    from phoskintime.networkpruning.api import preprocess_network

    index = fitted.subnetworks(tmp_path / "sub")
    assert index == (tmp_path / "sub" / "INDEX.csv").resolve() and index.is_file()
    edges = pd.read_csv(fitted.run_dir / "study/inputs/kinase_net.csv").rename(
        columns={"GeneID": "protein", "Psite": "psite", "Kinase": "kinase"})
    assert len(fitted.motifs()) == preprocess_network(edges).summary["n_motifs"]


def test_check_verify_and_the_single_exports(fitted, tmp_path):
    from phoskintime import study
    from phoskintime.networkmodel.app.sbgn import maps
    from phoskintime.networkmodel.run import api

    assert fitted.check()["ok"] == study.check(fitted.root)["ok"]
    assert fitted.verify().ok == api.check_bundle(api.bundle_path(fitted.run_dir)).ok
    xml = fitted.sbml(tmp_path / "m")
    def stamped(text):  # the export stamps dcterms created/modified with the time it ran
        import re

        return re.sub(r"<dcterms:W3CDTF>[^<]*</dcterms:W3CDTF>", "", text)

    assert stamped(xml.read_text()) == stamped(api.export_sbml(fitted.run_dir, tmp_path / "m2").read_text())
    assert fitted.petab(tmp_path / "p")["run"] == api.export_petab(fitted.run_dir, tmp_path / "p2")["run"]
    files = fitted.sbgn(tmp_path / "g")
    want = maps(xml.read_text(), fitted.run_dir.name)
    assert {k: p.read_bytes() for k, p in files.items()} == {"pd": want["pd"], "af": want["af"]}


def test_the_lab_runs_files_and_writes_bundles(fitted, tmp_path):
    from phoskintime.networkmodel import sim
    from phoskintime.networkmodel.run import api

    fm = sim.load(fitted.run_dir)
    pd.testing.assert_frame_equal(_frames(fitted.lab.timecourse()), _frames(api.simulate(fm, sim.preset("timecourse", fm))))
    pd.testing.assert_frame_equal(_frames(fitted.lab.interventions()),
                                  _frames(api.simulate(fm, sim.preset("timecourse", fm) + sim.preset("d5", fm))))
    spec = api.write_experiments(sim.preset("knockout", fm, target=KINASE), tmp_path / "exp.json")
    pd.testing.assert_frame_equal(_frames(fitted.lab.run(spec)), _frames(fitted.lab.knockout(KINASE)))
    out = fitted.lab.write(fitted.lab.knockout(KINASE), tmp_path / "ko.pke.zip")
    assert api.read_experiment_bundle(out)


def test_overview_is_the_summary_row(fitted):
    from phoskintime.networkmodel.analysis.summary_table import run_row

    pd.testing.assert_frame_equal(phoskintime.overview({"a": fitted}),
                                  pd.DataFrame([run_row("a", fitted.run_dir, None)]))


def test_posterior_is_load_draws(fitted):
    from phoskintime.networkmodel.sim.experiments import SpecError

    with pytest.raises(SpecError):  # fitted without posterior=: no draws, the error load_draws gives
        fitted.posterior()


def test_the_slow_analyses_forward_their_options_and_read_what_they_wrote(fitted, monkeypatch):
    """profiles, ensemble (phase, flux) and webapp take minutes: their calls are checked here, and the files they
    write are read as written (invented files where the analysis would write them)."""
    from phoskintime.networkmodel.run import api

    run, seen = fitted.run_dir, []

    def fake(name, args, **kw):
        seen.append((name, [str(a) for a in args]))
        if name == "profiles":
            folder = run / "analysis" / "profiles"
            folder.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"parameter": ["A"], "label": ["two-sided"]}).to_csv(folder / f"{run.name}_labels.csv",
                                                                              index=False)
        if name == "ensemble":
            conf = Path(args[args.index("--conf") + 1])
            seen.append(("conf", conf.read_text()))
            for prot in ("P1", "P2"):
                folder = run / "analysis" / "ensemble" / prot
                folder.mkdir(parents=True, exist_ok=True)
                for f in ("bands.csv", "phase_trajectories.csv", "flux.csv"):
                    pd.DataFrame({"time_min": [0.0, 1.0], "x": [1.0, 2.0]}).to_csv(folder / f, index=False)
        return 0

    monkeypatch.setattr(api, "analyze", fake)
    def fake_export(name, args, **kw):
        seen.append((name, list(args)))
        page = Path(args[args.index("--out") + 1]) / "model" / "index.html"  # where panels_bundle.build puts it
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text("<html></html>")
        return 0

    monkeypatch.setattr(api, "export", fake_export)
    try:
        assert list(fitted.profiles(indices=[0, 2], cores=2)["label"]) == ["two-sided"]
        assert seen[-1] == ("profiles", ["--runs", str(run), "--indices", "0,2", "--cores", "2"])
        bands = fitted.ensemble(source="laplace", n_draws=20)
        assert 'source = "laplace"' in seen[-1][1] and "n_draws = 20" in seen[-1][1]
        assert sorted(set(bands["protein"])) == ["P1", "P2"] and len(bands) == 4
        assert len(fitted.phase()) == 4 and len(fitted.flux()) == 4
        page = fitted.webapp(run.parent / "web", genes="P1")
        assert seen[-1] == ("webapp", ["--results", str(run), "--out", str((run.parent / "web").resolve()),
                                       "--genes", "P1"])
        assert page == (run.parent / "web").resolve() / "model" / "index.html"
    finally:
        import shutil

        for sub in ("profiles", "ensemble"):
            shutil.rmtree(run / "analysis" / sub, ignore_errors=True)


def test_explore_without_blocking_serves_and_stops(fitted, tmp_path):
    import urllib.request

    from phoskintime.facade import Served

    served = fitted.explore(block=False, workspace=tmp_path / "ws")
    assert isinstance(served, Served)
    try:
        with urllib.request.urlopen(served.url, timeout=30) as r:
            assert r.status == 200
    finally:
        served.stop()


def test_a_finished_run_is_read_with_its_own_config(fitted):
    from phoskintime.networkmodel.analysis import run_config

    conf = run_config(fitted.run_dir)
    assert conf is not None and conf.is_relative_to(fitted.run_dir)  # <run>/study/config.toml (P-21)
