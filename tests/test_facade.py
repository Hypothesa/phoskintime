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
