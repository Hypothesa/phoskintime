"""The two exports after the run, per condition, for a run over several experimental conditions (KNOWN_ISSUES V58).

A multi-condition run has one model per condition: the shared θ̂ with the condition's own kinase drive, initial state
and declared perturbations. ``exchange.standards.export`` (the COMBINE archive) and ``sim.panels_bundle.build`` (the
portable web app) take ``condition=<id>`` and write that condition's model; without one they refuse, naming the
conditions and the argument. On the synthetic two-condition run of tests/test_multicondition_run.py ("ctrl" and
"inh": their own drives, "inh" with K2's catalytic gain at 40 % and measured at fewer times):

- each condition's archive passes its own checks and its web app verifies;
- the condition's model, simulated in roadrunner, is the trajectory the fit's condition objective integrates;
- "inh"'s model has K2's gain at 0.4 times "ctrl"'s, the two kinase drives differ, and each archive runs on its
  condition's own solver times;
- the web app carries only the condition's observed rows, and its band's members carry the condition's perturbation.

A run of one condition is unchanged (``condition=None`` is the export as before): tests/test_golden_exports.py,
tests/test_exchange_standards.py and tests/test_panels.py pin it. The end-to-end tests need ``PHOSKINTIME_E2E=1``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.test_multicondition_run import _run, e2e

#: the condition's model in roadrunner against the condition objective's own trajectory (both CVODE, the objective
#: at its own tolerances)
TRAJECTORY_RTOL = 1e-5
#: "inh": K2 inhibited by 0.6 (tests/test_multicondition.py)
K2_FACTOR = 0.4


# ---------------------------------------------------------------------------------------------------------------------
# the condition argument, without a run
# ---------------------------------------------------------------------------------------------------------------------
def _fake_run(folder: Path, ids=None, *, table=False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    meta = {} if ids is None or table else {"conditions_run": {"ids": list(ids), "n": len(ids)}}
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    if table and ids is not None:
        (folder / "model").mkdir(exist_ok=True)
        pd.DataFrame({"conditionId": list(ids), "conditionName": list(ids),
                      "condition_index": [float(i) for i in range(len(ids))]}).to_csv(
            folder / "model" / "conditions.tsv", sep="\t", index=False)
    return folder


def test_one_condition_takes_none(tmp_path):
    from phoskintime.networkmodel.exchange.standards import ConditionError, require_condition, run_conditions

    run = _fake_run(tmp_path / "single")
    assert run_conditions(run) == ()
    assert require_condition(run, None, "the web app") is None
    with pytest.raises(ConditionError, match="takes no condition"):
        require_condition(run, "ctrl", "the web app")


@pytest.mark.parametrize("table", [False, True], ids=["metadata", "conditions.tsv"])
def test_several_conditions_need_one(tmp_path, table):
    from phoskintime.networkmodel.exchange.standards import ConditionError, require_condition, run_conditions

    run = _fake_run(tmp_path / "multi", ("ctrl", "inh"), table=table)
    assert run_conditions(run) == ("ctrl", "inh")
    with pytest.raises(ConditionError, match=r"\(ctrl, inh\).*the web app.*condition=<id>"):
        require_condition(run, None, "the web app")
    with pytest.raises(ConditionError, match="no condition 'dmso'"):
        require_condition(run, "dmso", "the web app")
    assert require_condition(run, "inh", "the web app") == "inh"


def test_refusals_before_any_work(tmp_path):
    """Both exports refuse a multi-condition run without a condition before they read anything else."""
    from phoskintime.networkmodel.exchange import standards
    from phoskintime.networkmodel.exchange.standards import ConditionError
    from phoskintime.networkmodel.sim import panels_bundle

    run = _fake_run(tmp_path / "multi", ("ctrl", "inh"))
    with pytest.raises(ConditionError, match="COMBINE archive.*condition=<id>"):
        standards.export(run, tmp_path / "standards")
    with pytest.raises(ConditionError, match="web app.*condition=<id>"):
        panels_bundle.build(run, tmp_path / "webapp")
    assert not (tmp_path / "standards").exists() and not (tmp_path / "webapp").exists()


def test_perturb_draws():
    from phoskintime.networkmodel.sim.panels_bundle import perturb_draws

    frame = pd.DataFrame({"ck_K2": [1.0, 2.0], "A_A": [3.0, 4.0]})
    frame.attrs["source"] = "multistart"
    out = perturb_draws(frame, {"ck_K2": (0.4, 0.0), "absent": (0.0, 1.0)})
    assert out["ck_K2"].tolist() == [0.4, 0.8] and out["A_A"].tolist() == [3.0, 4.0]
    assert out.attrs == {"source": "multistart"} and frame["ck_K2"].tolist() == [1.0, 2.0]


# ---------------------------------------------------------------------------------------------------------------------
# the two-condition run
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from phoskintime.networkmodel.exchange import standards
    from phoskintime.networkmodel.sim import panels_bundle

    folder = tmp_path_factory.mktemp("mc_exports")
    run = _run(folder)
    assert run.rc == 0, run.log.read_text(encoding="utf-8")[-4000:] if run.log.is_file() else run.rc
    out = {"run": run.out, "standards": {}, "webapp": {}}
    for cid in ("ctrl", "inh"):
        base = folder / "exports" / cid
        out["standards"][cid] = standards.export(run.out, base / "standards", overwrite=True, uniprot=False,
                                                 gene_ontology=False, sensitivity="none", condition=cid)
        out["webapp"][cid] = panels_bundle.build(run.out, base / "webapp", condition=cid)
        out[cid] = base
    return out


def _model(path: Path):
    from phoskintime.networkmodel.sim.model import FittedModel

    return FittedModel.from_sbml(path.read_text(encoding="utf-8"), str(path))


@e2e
def test_no_condition_is_refused(exported, tmp_path):
    from phoskintime.networkmodel.exchange import standards
    from phoskintime.networkmodel.exchange.standards import ConditionError
    from phoskintime.networkmodel.sim import panels_bundle

    with pytest.raises(ConditionError, match=r"2 experimental conditions \(ctrl, inh\).*condition=<id>"):
        standards.export(exported["run"], tmp_path / "standards", overwrite=True)
    with pytest.raises(ConditionError, match=r"\(ctrl, inh\).*web app.*condition=<id>"):
        panels_bundle.build(exported["run"], tmp_path / "webapp")


@e2e
def test_archives_pass_their_checks(exported):
    for cid, report in exported["standards"].items():
        assert report["ok"], {k: v for k, v in report["checks"].items() if not v.get("ok", True)}
        assert Path(report["archive"]).is_file()
        assert report["condition"]["id"] == cid and report["condition"]["conditions"] == ["ctrl", "inh"]
        assert report["condition"]["petab"] == "the run's whole multi-condition problem"
        assert report["provenance"]["condition"] == cid
        readme = (exported[cid] / "standards" / "phoskintime_model" / "README.md").read_text(encoding="utf-8")
        assert f"## Condition `{cid}`" in readme and "whole multi-condition PEtab problem" in readme
    assert exported["standards"]["ctrl"]["condition"]["perturbed_parameters"] == {}
    assert exported["standards"]["inh"]["condition"]["perturbed_parameters"] == {"ck_K2": [K2_FACTOR, 0.0]}


@e2e
def test_web_apps_verify(exported):
    from phoskintime.networkmodel.sim import panels_bundle

    for cid, report in exported["webapp"].items():
        assert panels_bundle.verify(report["path"])["contract"] == report["contract"]
        assert f"({cid})" in (Path(report["path"]) / "bundle.json").read_text(encoding="utf-8")


@e2e
def test_condition_models_differ_where_the_condition_acts(exported):
    ctrl = _model(exported["ctrl"] / "standards" / "phoskintime_model" / "model.xml")
    inh = _model(exported["inh"] / "standards" / "phoskintime_model" / "model.xml")
    assert inh.parameters["ck_K2"] == pytest.approx(K2_FACTOR * ctrl.parameters["ck_K2"], rel=1e-12)
    assert inh.parameters["ck_K1"] == ctrl.parameters["ck_K1"]
    shared = [p for p in ctrl.parameters if p.startswith(("A_", "B_", "C_", "D_")) and p in inh.parameters]
    assert shared and all(ctrl.parameters[p] == inh.parameters[p] for p in shared)
    # each condition's own kinase drive: the rules that carry them differ, the merged model's switch is gone
    drives = [v for v in ctrl.rules() if v.startswith("K_")]
    assert drives and any(ctrl.rules()[v] != inh.rules()[v] for v in drives)
    assert "condition_index" not in ctrl.parameters and "condition_index" not in inh.parameters
    # each archive runs on its condition's own solver times
    assert exported["standards"]["inh"]["condition"]["n_times"] < exported["standards"]["ctrl"]["condition"]["n_times"]
    # the web app runs on the same model as the archive
    for cid in ("ctrl", "inh"):
        web = _model(exported[cid] / "webapp" / "sbml" / "model.xml")
        # (the web app's copy is rewritten by libSBML: its values agree to the last digit or two)
        assert web.parameters["ck_K2"] == pytest.approx(_model(
            exported[cid] / "standards" / "phoskintime_model" / "model.xml").parameters["ck_K2"], rel=1e-14)


@e2e
def test_condition_model_is_the_fit(exported):
    """Each condition's model in roadrunner is the trajectory its condition objective integrates at θ̂."""
    import roadrunner

    from phoskintime.networkmodel.exchange.standards import condition_plan

    for cid in ("ctrl", "inh"):
        made = condition_plan(exported["run"], cid)
        times, y = made.part.trajectory(made.problem.theta_hat)
        for xml in (exported[cid] / "standards" / "phoskintime_model" / "model.xml",
                    exported[cid] / "webapp" / "sbml" / "model.xml"):
            rr = roadrunner.RoadRunner(str(xml))
            rr.integrator.relative_tolerance = 1e-10
            rr.integrator.absolute_tolerance = 1e-12
            rr.timeCourseSelections = ["time", *made.plan.state_map]
            got = np.asarray(rr.simulate(times=[float(t) for t in times]))[:, 1:]
            rel = np.max(np.abs(got - y) / np.maximum(np.abs(y), 1e-9))
            assert rel <= TRAJECTORY_RTOL, (cid, xml.parent.name, rel)


@e2e
def test_web_app_data_and_band_are_the_conditions(exported):
    observed = pd.read_csv(exported["run"] / "observations_scaled" / "protein.csv")
    ck = {}
    for cid in ("ctrl", "inh"):
        rows = pd.read_csv(exported[cid] / "webapp" / "sbml" / "data" / "protein" / ".protein.tsv", sep="\t")
        assert set(rows["condition"]) == {cid}
        assert len(rows) == int((observed["condition"] == cid).sum())
        payload = json.loads((Path(exported["webapp"][cid]["path"]) / "bundle.json").read_text(encoding="utf-8"))
        blocks = [p["run"]["uncertainty"] for a in payload["answers"].values() for p in a["panels"].values()
                  if ((p.get("run") or {}).get("uncertainty") or {}).get("draws")]
        assert blocks, "no panel of the web app carries the multistart band"
        with_ck = [b for b in blocks if "ck_K2" in b["parameters"]]
        if with_ck:
            k = with_ck[0]["parameters"].index("ck_K2")
            ck[cid] = np.asarray([d[k] for d in with_ck[0]["draws"]], float)
    if len(ck) == 2:  # the same members, with the condition's perturbation
        np.testing.assert_allclose(ck["inh"], K2_FACTOR * ck["ctrl"], rtol=1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# phoskintime export webapp --condition
# ---------------------------------------------------------------------------------------------------------------------
def test_webapp_command_needs_a_condition_of_a_multi_condition_run(tmp_path, capsys):
    """Without ``--condition`` (or with one the run lacks) the command refuses by name, before any work; a run of
    one condition refuses a condition."""
    from phoskintime.networkmodel.exchange import webapp

    run = _fake_run(tmp_path / "multi", ["ctrl", "inh"])
    assert webapp.main(["--run", str(run)]) == 1
    assert "2 experimental conditions (ctrl, inh)" in capsys.readouterr().err
    assert webapp.main(["--run", str(run), "--condition", "other"]) == 1
    assert "no condition 'other'" in capsys.readouterr().err
    one = _fake_run(tmp_path / "one")
    assert webapp.main(["--run", str(one), "--condition", "ctrl"]) == 1
    assert "takes no condition" in capsys.readouterr().err
    assert not (run / "webapp").exists() and not (run / "conditions").exists()


@e2e
def test_webapp_command_writes_the_conditions_app(exported, capsys):
    """``phoskintime export webapp --run <run> --condition inh`` writes the condition's app into
    ``<run>/conditions/inh/webapp`` (its default folder), the same model as the library's per-condition build."""
    from phoskintime.networkmodel.exchange import webapp

    assert webapp.main(["--run", str(exported["run"]), "--condition", "inh"]) == 0
    where = exported["run"] / "conditions" / "inh" / "webapp"
    assert str(where) in capsys.readouterr().out
    import re

    def text(path):  # the model, without its creation and modification times
        return re.sub(r"<dcterms:W3CDTF>[^<]*</dcterms:W3CDTF>", "", path.read_text(encoding="utf-8"))

    assert text(where / "sbml" / "model.xml") == text(exported["inh"] / "webapp" / "sbml" / "model.xml")
