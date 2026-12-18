"""P1: milestone_profiles.labels gives the runner's labels and fit-inside verdict (tests/test_identifiability_report.py).

The old milestone code ignored the refinement record (unstable parameters), had no rebuild check and evaluated the
verdict whatever the reference status; the fixtures below are those three disagreements (and a plain case). The
milestone path reads the refinement record (profiles/profile_reference_refinement.json) and the fit's data term
(model_spec/fit.json: data_term) from the run folder.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.test_identifiability_report import CASES, NAMES, _inputs, _legacy_runner


def _run_folder(tmp_path, i, *, write_refinement=True, write_picked=True):
    from phoskintime.networkmodel.fit.problem import SPEC_FORMAT

    run = tmp_path / "run"
    (run / "model_spec").mkdir(parents=True)
    (run / "profiles").mkdir()
    ms = run / "model_spec"
    (ms / "spec.json").write_text(json.dumps({"format": SPEC_FORMAT, "parameter_names": NAMES}))
    np.save(ms / "lower.npy", i["xl"])
    np.save(ms / "upper.npy", i["xu"])
    np.save(ms / "theta_hat.npy", i["theta"])
    if write_refinement:
        (run / "profiles" / "profile_reference_refinement.json").write_text(json.dumps(i["refinement"]))
    if write_picked:
        prior = float(i["breakdown"].get("prior", 0.0))
        (ms / "fit.json").write_text(json.dumps({"objective": i["best_f"], "data_term": i["best_f"] - prior,
                                                 "prior_term": prior}))
    return run


@pytest.mark.parametrize("case", ["unstable parameter", "unusable reference", "rebuild mismatch", "plain"])
def test_milestone_and_runner_give_the_same_labels_and_verdict(tmp_path, case):
    from phoskintime.networkmodel.analysis.milestone_profiles import labels
    from phoskintime.networkmodel.utils import parameter_status

    i = _inputs(**CASES[case])
    run = _run_folder(tmp_path, i)
    ident, _, info, gap = _legacy_runner(i["summary"], i["reference"], i["refinement"], NAMES, i["theta"],
                                         i["xl"], i["xu"], i["best_f"], i["breakdown"], 0)
    tab = labels(run, i["summary"], i["reference"]).set_index("parameter")
    assert tab["label"].to_dict() == ident
    st = parameter_status(NAMES, i["theta"], i["xl"], i["xu"], {"x": slice(0, 4)}, None, identifiability=ident,
                          profile_info=info, fit_gap=gap).set_index("parameter")
    for p in tab.index:
        a, b = tab.loc[p, "fit_inside_interval"], st.loc[p, "fit_inside_interval"]
        assert (pd.isna(a) and pd.isna(b)) or a == b, (p, a, b)
        for col, scol in (("value_data_only", "value_data_only"), ("lower", "profile_lower"),
                          ("upper", "profile_upper")):
            x, y = tab.loc[p, col], st.loc[p, scol]
            assert (np.isnan(x) and np.isnan(y)) or np.isclose(x, y), (p, col, x, y)


def test_milestone_refinement_argument_overrides_the_file(tmp_path):
    from phoskintime.networkmodel.analysis.milestone_profiles import labels

    i = _inputs()
    run = _run_folder(tmp_path, i, write_refinement=False)
    tab = labels(run, i["summary"], i["reference"], refinement={"unstable_parameters": ["p0"]}).set_index("parameter")
    assert tab.loc["p0", "label"] == "not assessed (reference unstable)"


def test_milestone_without_the_fit_record_fails_the_rebuild_check(tmp_path):
    from phoskintime.networkmodel.analysis.milestone_profiles import labels

    i = _inputs()
    run = _run_folder(tmp_path, i, write_picked=False)
    tab = labels(run, i["summary"], i["reference"])
    assert set(tab["label"]) == {"not assessed"} and tab["fit_inside_interval"].isna().all()


def test_milestone_main_writes_the_report_table_and_verdicts(tmp_path, monkeypatch):
    import phoskintime.networkmodel.uncertainty.profiles_sbmlsim as ps
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.analysis import milestone_profiles as mp

    i = _inputs(**CASES["unstable parameter"])
    run = _run_folder(tmp_path, i)
    monkeypatch.setattr(P, "set_mode_from_run", lambda run: None)
    monkeypatch.setattr(ps, "run_profiles",
                        lambda run, idx, **kw: {"summary": i["summary"], "reference": i["reference"],
                                                "refinement": i["refinement"]})
    out = tmp_path / "out"
    assert mp.main(["--runs", str(run), "--out", str(out), "--indices", "0,1,2,3"]) == 0
    tab = pd.read_csv(out / "run_labels.csv")
    assert list(tab.columns) == ["parameter", "label", "value_fit", "value_data_only", "lower", "upper",
                                 "n_usable_below", "n_usable_above", "fit_inside_interval", "better_points",
                                 "reference_status", "reference_usable", "rebuild_ok", "note"]
    assert (tab.set_index("parameter").loc[["p1", "p3"], "label"] == "not assessed (reference unstable)").all()
    md = (out / "milestone_profiles.md").read_text()
    assert "| rebuild check | fit inside interval |" in md and "| ok | True |" in md
